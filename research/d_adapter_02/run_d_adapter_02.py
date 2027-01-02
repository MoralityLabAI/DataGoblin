#!/usr/bin/env python3
"""D-ADAPTER-02 Campaign Runner — Part A Locality Capacity Gate & Part B Anti-Interference A/B.

Executes cleanly in `--mode dry_run` (CPU mock, < 45 s) or `--mode gpu_full` (frozen Nanbeige4.3-3B
BF16 + frozen NANCLOUD-02 specialists via `vramorama run`, resumable across stages).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from research.d_adapter_01 import FROZEN_ARENA_ADAPTERS, build_combination_roster  # noqa: E402
from research.d_adapter_01.arena_registry import DAdapterRegistry  # noqa: E402
from research.d_adapter_01.run_d_adapter_01 import (  # noqa: E402
    _evaluate_arm_on_items,
    _load_frozen_adapters,
    _load_real_nb43_model,
)
from research.d_adapter_02 import (  # noqa: E402
    AI_COHORT_ADAPTERS,
    AI_COHORT_ROLES,
    NAIVE_COHORT_ADAPTERS,
    SIBLING_FREEZE_POOL,
)
from research.d_adapter_02.anti_interference_trainer import train_anti_interference_adapter  # noqa: E402
from research.d_adapter_02.build_d_adapter_02_report import build_d_adapter_02_reports  # noqa: E402
from research.d_adapter_02.locality_policy import (  # noqa: E402
    default_screening_policy,
    evaluate_cheap_screening_combo_score,
    evaluate_locality_capacity_gate,
    fit_and_audit_capacity_gated_local_transport,
)
from research.d_adapter_02.locality_probe import probe_per_layer_per_visit_locality  # noqa: E402
from research.nancloud_01.governance_and_telemetry import CANONICAL_HF_REPO, CANONICAL_HF_REVISION  # noqa: E402
from research.nancloud_01.harness_registry import (  # noqa: E402
    RETENTION_CANARY_40,
    RegistryItem,
    verify_retention_canary,
)
from research.nancloud_01.nanbeige43_rei_engine import MockCharTokenizer, MockNanbeige43  # noqa: E402
from research.nancloud_01.run_nancloud_01 import _tokenize_prompt_ids, _write_json  # noqa: E402
from research.nancloud_01.visit_router import holm_bonferroni, paired_root_comparison  # noqa: E402
from research.nancloud_02.pass_conditioned_engine import (  # noqa: E402
    DEFAULT_PC_ALPHA_PER_PASS,
    DEFAULT_PC_RANK_PER_PASS,
    PassConditionedAdapterBank,
    forward_two_pass_pc,
    generate_greedy_pc,
)
from research.nancloud_02.three_cycle_registry import ThreeCycleRegistry, verify_nancloud_02_item  # noqa: E402

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"
DA01_RECEIPTS_DIR = REPO_ROOT / "research" / "d_adapter_01" / "receipts"


def _save_pc_adapter_fp16(bank: PassConditionedAdapterBank, name: str, out_dir: Path) -> dict[str, Any]:
    state, tensor_sha, nbytes = bank.export_adapter_state_fp16(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.pt"
    tmp = p.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, p)
    return {
        "adapter_name": name,
        "file_basename": p.name,
        "dtype": "float16",
        "pass_conditioned": True,
        "tensor_bytes": int(nbytes),
        "tensor_mb": round(nbytes / (1024**2), 4),
        "tensor_sha256": tensor_sha,
        "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "storage_policy": "external_local_cache_not_committed_to_git",
    }


def _render_canary_prompt(c: dict[str, Any]) -> str:
    return (
        "<|im_start|>system\nYou are a concise assistant. Reply with ONLY the exact requested answer.<|im_end|>\n"
        f"<|im_start|>user\n{c['prompt']}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@torch.no_grad()
def _eval_canary_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    pass_weights: tuple[dict[str, float], dict[str, float]],
    base_canary_logits: list[torch.Tensor],
    *,
    device: torch.device,
    limit: int | None = None,
) -> dict[str, Any]:
    items = RETENTION_CANARY_40[:limit] if limit is not None else RETENTION_CANARY_40
    passed = 0
    kls: list[float] = []
    for idx, c in enumerate(items):
        pids = _tokenize_prompt_ids(tokenizer, _render_canary_prompt(c), device)
        gen = generate_greedy_pc(
            model,
            tokenizer,
            bank,
            pids,
            pass_weights=pass_weights,
            max_new_tokens=10,
            stop_on_json_close=False,
            stop_on_newline=True,
            capture_six_coda=False,
        )
        if verify_retention_canary(c, gen["text"]):
            passed += 1
        bl = base_canary_logits[idx].float()
        al = gen["first_token_logits"].float()
        bp = F.softmax(bl, dim=-1).clamp_min(1e-12)
        kl = float(torch.sum(bp * (torch.log(bp) - F.log_softmax(al, dim=-1))).item())
        kls.append(max(0.0, kl))
    bank.rollback_to_base()
    return {
        "n_items": len(items),
        "exact_passed": int(passed),
        "exact_acc": round(float(passed / max(len(items), 1)), 6),
        "mean_kl_vs_base": round(float(np.mean(kls)) if kls else 0.0, 6),
        "max_kl_vs_base": round(float(np.max(kls)) if kls else 0.0, 6),
    }


@torch.no_grad()
def _eval_c1_items_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    items: list[RegistryItem],
    pass_weights: tuple[dict[str, float], dict[str, float]],
    *,
    device: torch.device,
    max_new_tokens: int,
) -> dict[str, Any]:
    passed_vec: list[int] = []
    for it in items:
        pids = _tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device)
        gen = generate_greedy_pc(
            model,
            tokenizer,
            bank,
            pids,
            pass_weights=pass_weights,
            max_new_tokens=max_new_tokens,
            stop_on_json_close=True,
            capture_six_coda=False,
        )
        ver = verify_nancloud_02_item(it, gen["text"])
        passed_vec.append(1 if ver.passed else 0)
    bank.rollback_to_base()
    return {
        "n_items": len(items),
        "verified_passed_count": int(sum(passed_vec)),
        "verified_pass_rate": round(float(np.mean(passed_vec)), 6),
        "per_item_passed": passed_vec,
    }


@torch.no_grad()
def _check_exact_rollback(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    probe_prompt: str,
    adapter_name: str,
    device: torch.device,
) -> float:
    pids = _tokenize_prompt_ids(tokenizer, probe_prompt, device)
    bank.rollback_to_base()
    l_base, _, _ = forward_two_pass_pc(model, pids, bank=bank, pass_weights=({}, {}), logits_to_keep=1)
    # Activate adapter then roll back
    _ = forward_two_pass_pc(
        model, pids, bank=bank, pass_weights=({adapter_name: 1.0}, {adapter_name: 1.0}), logits_to_keep=1
    )
    bank.rollback_to_base()
    l_after, _, _ = forward_two_pass_pc(model, pids, bank=bank, pass_weights=({}, {}), logits_to_keep=1)
    return float((l_base.float() - l_after.float()).abs().max().item())


def run_d_adapter_02(
    *,
    mode: str = "dry_run",
    model_dir: Path | None = None,
    receipts_dir: Path = RECEIPTS_DIR,
    adapters_dir: Path | None = None,
    ai_adapters_dir: Path | None = None,
    work_dir: Path | None = None,
    role_train_cap: int = 128,
    sibling_preserve_per_sib: int = 12,
    retention_anchor_count: int = 24,
) -> dict[str, Any]:
    """Run Part A (per-layer/per-visit locality curves + capacity gate) and Part B (anti-interference A/B)."""
    t_wall0 = time.perf_counter()
    receipts_dir.mkdir(parents=True, exist_ok=True)
    if work_dir is None:
        work_dir = receipts_dir.parent / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    if adapters_dir is None:
        adapters_dir = work_dir / "nancloud02_adapters"
    if ai_adapters_dir is None:
        ai_adapters_dir = work_dir / "ai_adapters"
    ai_adapters_dir.mkdir(parents=True, exist_ok=True)
    is_dry = mode == "dry_run"

    if is_dry:
        torch.set_num_threads(1)
        role_train_cap = 6
        sibling_preserve_per_sib = 2
        retention_anchor_count = 4

    # Write screening policy receipt immediately
    policy_dict = default_screening_policy().to_dict()
    _write_json(receipts_dir / "screening_policy.json", policy_dict)

    device = torch.device("cpu" if is_dry else ("cuda" if torch.cuda.is_available() else "cpu"))
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # Load model & frozen NANCLOUD-02 specialists
    if is_dry:
        torch.manual_seed(42)
        model: Any = MockNanbeige43(vocab_size=128, d=32, n_layers=6).to(device)
        tokenizer: Any = MockCharTokenizer()
        canonical_ckpt = "MockNanbeige43-dry-run"
    else:
        if model_dir is None:
            raise ValueError("--model-dir is required for --mode gpu_full")
        model, tokenizer, _ = _load_real_nb43_model(model_dir, device)
        canonical_ckpt = f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}"

    bank = PassConditionedAdapterBank(
        model,
        rank_per_pass=DEFAULT_PC_RANK_PER_PASS,
        alpha_per_pass=DEFAULT_PC_ALPHA_PER_PASS,
    )
    base_sha_before = bank.hash_frozen_base_weights()
    _load_frozen_adapters(bank, FROZEN_ARENA_ADAPTERS, adapters_dir, mode=mode)

    # Build registries (exact same held-out F1..F4 registry as D-ADAPTER-01 + NANCLOUD-02 C1 splits)
    reg_da = DAdapterRegistry.build(
        calib_traces_per_role=2 if is_dry else 4,
        calib_eval_per_role=1 if is_dry else 3,
        heldout_per_family=2 if is_dry else 9,
        check_nancloud02_disjoint=not is_dry,
    )
    nc2_reg = ThreeCycleRegistry()
    nc2_splits = nc2_reg.build_splits(
        c1_train_per_role=12 if is_dry else 256,
        c1_eval_per_role=2 if is_dry else 12,
        c2_train_total=12 if is_dry else 256,
        c3_train_total=12 if is_dry else 256,
    )
    eval_c1_items = nc2_splits["eval_c1"]

    # =========================================================================
    # PART A: Locality Energy Curves (24 sites) + Capacity Gate + Cheap Screen
    # =========================================================================
    t_partA = time.perf_counter()
    partA_receipt_path = receipts_dir / "partA_locality_curves_and_gate.json"
    if partA_receipt_path.is_file() and not is_dry:
        partA_receipt = json.loads(partA_receipt_path.read_text(encoding="utf-8"))
        partA_seconds = float(partA_receipt["timing_seconds"]["total"])
        print(
            f"[Part A] RESUMED cached locality receipt | gate={partA_receipt['capacity_gate']['gate_status']}",
            flush=True,
        )
    else:
        cal_pids = [_tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device) for it in reg_da.calib_traces]
        ho_pids = [
            _tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device)
            for it in reg_da.heldout_arena[: (4 if is_dry else 12)]
        ]

        loc_res = probe_per_layer_per_visit_locality(
            model,
            bank,
            cal_pids,
            ho_pids,
            list(FROZEN_ARENA_ADAPTERS),
            causal_patch_adapters=list(NAIVE_COHORT_ADAPTERS),
            jvp_max_rank=8 if is_dry else 32,
            chunk_size=4 if is_dry else 8,
        )
        gate_rep = evaluate_locality_capacity_gate(loc_res["site_curves"])

        # Benchmark cheap screening & gated local transport against D-ADAPTER-01 ground-truth 45 fresh combos
        da01_arena_path = DA01_RECEIPTS_DIR / "phase4_heldout_arena_results.json"
        da01_geom_path = DA01_RECEIPTS_DIR / "phase2_intertwiner_and_baselines.json"
        roster = build_combination_roster()
        fresh_combos = roster["fresh_combinations"]
        da01_arena = (
            json.loads(da01_arena_path.read_text(encoding="utf-8"))
            if (da01_arena_path.is_file() and not is_dry)
            else None
        )
        da01_geom = (
            json.loads(da01_geom_path.read_text(encoding="utf-8"))["pair_geometry"]
            if (da01_geom_path.is_file() and not is_dry)
            else None
        )

        cheap_bench = (
            evaluate_cheap_screening_combo_score(
                pair_geometry_da01=da01_geom,
                arena_results_da01=da01_arena,
                fresh_combinations=fresh_combos,
            )
            if (da01_arena is not None and da01_geom is not None)
            else None
        )
        gated_tr = fit_and_audit_capacity_gated_local_transport(
            gate_report=gate_rep,
            local_jvp_cal=loc_res["local_jvp_cal"],
            local_jvp_ho=loc_res["local_jvp_ho"],
            fresh_combinations=fresh_combos[: (6 if is_dry else len(fresh_combos))],
            arena_results_da01=da01_arena,
            pair_geometry_da01=da01_geom,
            max_sites_to_fit=2 if is_dry else 4,
            steps_d=60 if is_dry else 120,
        )
        partA_seconds = round(time.perf_counter() - t_partA, 2)
        partA_receipt = {
            "schema": "d_adapter02.partA_locality_curves_and_gate.v1",
            "mode": mode,
            "jvp_backends": loc_res["jvp_backends"],
            "total_jvp_calls": loc_res["total_jvp_calls"],
            "site_curves": loc_res["site_curves"],
            "capacity_gate": gate_rep,
            "cheap_screening_benchmark": cheap_bench,
            "gated_local_transport": gated_tr,
            "timing_seconds": {**loc_res["timing_seconds"], "total": partA_seconds},
        }
        _write_json(partA_receipt_path, partA_receipt)
        print(
            f"[Part A] DONE | gate={gate_rep['gate_status']} "
            f"({gate_rep['n_sites_passed']}/{gate_rep['n_sites_total']} sites passed) | "
            f"gated_maps={gated_tr['n_sites_fitted']} | {partA_seconds:.1f}s",
            flush=True,
        )
        del loc_res
        if is_cuda:
            torch.cuda.empty_cache()

    # =========================================================================
    # PART B: Explicit Anti-Interference & Retention-Anchored Specialist Training
    # =========================================================================
    t_train0 = time.perf_counter()
    # Prepare disjoint retention prompts (using cal_blind + off-role C1 prompts — NEVER RETENTION_CANARY_40 or F1..F4!)
    ret_prompts = [it.render_prompt_text() for it in nc2_splits["cal_blind"][:retention_anchor_count]]
    if len(ret_prompts) < retention_anchor_count:
        extra = [it.render_prompt_text() for it in reg_da.calib_traces[: retention_anchor_count - len(ret_prompts)]]
        ret_prompts.extend(extra)

    ai_train_logs: dict[str, Any] = {}
    ai_prov_entries: list[dict[str, Any]] = []

    for r_idx, role in enumerate(AI_COHORT_ROLES):
        ai_name = f"rei_ai_{role}"
        ckpt_file = ai_adapters_dir / f"{ai_name}.pt"
        log_file = work_dir / f"train_log_{ai_name}_{mode}.json"

        if ckpt_file.is_file() and log_file.is_file() and not is_dry:
            state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            bank.load_adapter_state_fp16(ai_name, state)
            ai_train_logs[ai_name] = json.loads(log_file.read_text(encoding="utf-8"))
            _, tsha, nbytes = bank.export_adapter_state_fp16(ai_name)
            ai_prov_entries.append(
                {
                    "adapter_name": ai_name,
                    "file_basename": ckpt_file.name,
                    "dtype": "float16",
                    "pass_conditioned": True,
                    "tensor_bytes": int(nbytes),
                    "tensor_mb": round(nbytes / (1024**2), 4),
                    "tensor_sha256": tsha,
                    "file_sha256": hashlib.sha256(ckpt_file.read_bytes()).hexdigest(),
                    "storage_policy": "external_local_cache_not_committed_to_git",
                }
            )
            print(f"  [Part B Train] RESUMED {ai_name}", flush=True)
            continue

        bank.add_adapter(ai_name, seed=700 + r_idx * 41)
        role_items = nc2_splits[f"train_c1_{role}"][:role_train_cap]
        role_ex = [(it.render_prompt_text(), it.gold_response) for it in role_items]

        # Build off-domain sibling preservation pool from OTHER roles' C1 train examples (0 eval/heldout overlap)
        sib_preserve: dict[str, list[tuple[str, str]]] = {}
        frozen_sibs: list[str] = []
        for s_role in ("research", "tool_execution", "retrieval", "curation", "navigation", "verification"):
            if s_role == role:
                continue
            s_name = f"rei_c1_{s_role}"
            if s_name in SIBLING_FREEZE_POOL:
                frozen_sibs.append(s_name)
                s_items = nc2_splits[f"train_c1_{s_role}"][:sibling_preserve_per_sib]
                sib_preserve[s_name] = [(it.render_prompt_text(), it.gold_response) for it in s_items]

        tlog = train_anti_interference_adapter(
            model,
            tokenizer,
            bank,
            ai_name,
            role_examples=role_ex,
            sibling_preserve_examples=sib_preserve,
            retention_prompts=ret_prompts,
            frozen_siblings=frozen_sibs,
            epochs=1 if is_dry else 2,
            grad_accum=2 if is_dry else 8,
            lr=2.5e-4,
            co_inject_prob=0.35,
            interface_align_prob=0.15,
            kl_weight=0.35,
            seed=2027 + r_idx * 17,
            device=device,
        )
        ai_train_logs[ai_name] = tlog
        _write_json(log_file, tlog)
        ai_prov_entries.append(_save_pc_adapter_fp16(bank, ai_name, ai_adapters_dir))
        r0, r1 = tlog["role_loss_initial"], tlog["role_loss_final"]
        print(
            f"  [Part B Train] {ai_name:24s} | role_loss={r0:.3f}->{r1:.3f} "
            f"| sib_loss={tlog['sibling_preserve_loss_mean']:.3f} | ret_kl={tlog['retention_kl_mean']:.4f} "
            f"| {tlog['elapsed_seconds']:.1f}s",
            flush=True,
        )

    partB_train_seconds = round(
        max(time.perf_counter() - t_train0, sum(float(v.get("elapsed_seconds", 0.0)) for v in ai_train_logs.values())),
        2,
    )
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    # =========================================================================
    # PART B Matched Head-to-Head Evaluation (Naive vs Anti-Interference vs Base)
    # =========================================================================
    t_eval0 = time.perf_counter()
    ab_cache_path = work_dir / f"partB_eval_cache_{mode}.json"
    if ab_cache_path.is_file() and not is_dry:
        eval_cache = json.loads(ab_cache_path.read_text(encoding="utf-8"))
    else:
        eval_cache = {"base": {}, "naive": {}, "anti_interference": {}}

    max_tok_ho = 12 if is_dry else 48
    max_tok_c1 = 12 if is_dry else 64
    canary_lim = 4 if is_dry else None

    # Precompute base canary logits once for exact KL calculation
    base_canary_logits: list[torch.Tensor] = []
    canary_items = RETENTION_CANARY_40[:canary_lim] if canary_lim is not None else RETENTION_CANARY_40
    with torch.no_grad():
        bank.rollback_to_base()
        for c in canary_items:
            pids = _tokenize_prompt_ids(tokenizer, _render_canary_prompt(c), device)
            lg, _, _ = forward_two_pass_pc(model, pids, bank=bank, pass_weights=({}, {}), logits_to_keep=1)
            base_canary_logits.append(lg[0].detach().float().cpu())

    # Evaluate frozen base
    if "heldout" not in eval_cache["base"]:
        eval_cache["base"]["heldout"] = _evaluate_arm_on_items(
            model, tokenizer, bank, reg_da.heldout_arena, ({}, {}), device=device, max_new_tokens=max_tok_ho
        )
        eval_cache["base"]["eval_c1"] = _eval_c1_items_pc(
            model, tokenizer, bank, eval_c1_items, ({}, {}), device=device, max_new_tokens=max_tok_c1
        )
        eval_cache["base"]["canary"] = _eval_canary_pc(
            model, tokenizer, bank, ({}, {}), base_canary_logits, device=device, limit=canary_lim
        )
        _write_json(ab_cache_path, eval_cache)

    ho_base_nlls = eval_cache["base"]["heldout"]["per_item_nll"]

    def _eval_cohort(cohort_key: str, cohort_adapters: tuple[str, ...]) -> None:
        c_dict = eval_cache[cohort_key]
        c_dict.setdefault("singles", {})
        c_dict.setdefault("blends", {})
        c_dict.setdefault("cross_pass", {})

        # 1. 4 Singles (heldout F1..F4 + eval_c1 + canary)
        for a in cohort_adapters:
            if a not in c_dict["singles"]:
                pw = ({a: 1.0}, {a: 1.0})
                ho_r = _evaluate_arm_on_items(
                    model,
                    tokenizer,
                    bank,
                    reg_da.heldout_arena,
                    pw,
                    device=device,
                    max_new_tokens=max_tok_ho,
                    base_nlls=ho_base_nlls,
                )
                c1_r = _eval_c1_items_pc(
                    model, tokenizer, bank, eval_c1_items, pw, device=device, max_new_tokens=max_tok_c1
                )
                can_r = _eval_canary_pc(model, tokenizer, bank, pw, base_canary_logits, device=device, limit=canary_lim)
                c_dict["singles"][a] = {"heldout": ho_r, "eval_c1": c1_r, "canary": can_r}
                _write_json(ab_cache_path, eval_cache)
                if is_cuda:
                    torch.cuda.empty_cache()
                print(
                    f"  [AB {cohort_key:17s} single] {a:24s} | ho={ho_r['verified_pass_rate']:.3f} "
                    f"(nll={ho_r['gold_nll_gain']:+.3f}) | c1={c1_r['verified_pass_rate']:.3f} "
                    f"| can={can_r['exact_acc']:.3f} (kl={can_r['mean_kl_vs_base']:.3f})",
                    flush=True,
                )

        # 2. 6 Symmetric Blends (heldout F1..F4 + eval_c1 + canary)
        for a, b in combinations(cohort_adapters, 2):
            key = f"{a}+{b}"
            if key not in c_dict["blends"]:
                pw = ({a: 0.5, b: 0.5}, {a: 0.5, b: 0.5})
                ho_r = _evaluate_arm_on_items(
                    model,
                    tokenizer,
                    bank,
                    reg_da.heldout_arena,
                    pw,
                    device=device,
                    max_new_tokens=max_tok_ho,
                    base_nlls=ho_base_nlls,
                )
                c1_r = _eval_c1_items_pc(
                    model, tokenizer, bank, eval_c1_items, pw, device=device, max_new_tokens=max_tok_c1
                )
                can_r = _eval_canary_pc(model, tokenizer, bank, pw, base_canary_logits, device=device, limit=canary_lim)
                c_dict["blends"][key] = {"heldout": ho_r, "eval_c1": c1_r, "canary": can_r}
                _write_json(ab_cache_path, eval_cache)
                if is_cuda:
                    torch.cuda.empty_cache()
                print(
                    f"  [AB {cohort_key:17s} blend ] {key:42s} | ho={ho_r['verified_pass_rate']:.3f} "
                    f"(nll={ho_r['gold_nll_gain']:+.3f}) | c1={c1_r['verified_pass_rate']:.3f} "
                    f"| can={can_r['exact_acc']:.3f} (kl={can_r['mean_kl_vs_base']:.3f})",
                    flush=True,
                )

        # 3. 12 Ordered Cross-Pass Pairs (heldout F1..F4)
        cp_pairs = list(permutations(cohort_adapters, 2))
        if is_dry:
            cp_pairs = cp_pairs[:4]
        for a, b in cp_pairs:
            key = f"{a}->{b}"
            if key not in c_dict["cross_pass"]:
                pw = ({a: 1.0}, {b: 1.0})
                ho_r = _evaluate_arm_on_items(
                    model,
                    tokenizer,
                    bank,
                    reg_da.heldout_arena,
                    pw,
                    device=device,
                    max_new_tokens=max_tok_ho,
                    base_nlls=ho_base_nlls,
                )
                c_dict["cross_pass"][key] = {"heldout": ho_r}
                _write_json(ab_cache_path, eval_cache)
                if is_cuda:
                    torch.cuda.empty_cache()
                print(
                    f"  [AB {cohort_key:17s} cross ] {key:42s} | ho={ho_r['verified_pass_rate']:.3f} "
                    f"(nll={ho_r['gold_nll_gain']:+.3f})",
                    flush=True,
                )

    _eval_cohort("naive", NAIVE_COHORT_ADAPTERS)
    _eval_cohort("anti_interference", AI_COHORT_ADAPTERS)
    partB_eval_seconds = round(time.perf_counter() - t_eval0, 2)

    # Exact rollback & base SHA-256 verification
    rb_diffs = [
        _check_exact_rollback(model, tokenizer, bank, reg_da.heldout_arena[0].render_prompt_text(), a, device)
        for a in AI_COHORT_ADAPTERS
    ]
    base_sha_after = bank.hash_frozen_base_weights()
    assert base_sha_after == base_sha_before, "Frozen base weights mutated!"

    # Summarize both cohorts & compute matched paired contrasts (pairing each exact role pair across cohorts!)
    def _summarize_cohort(c_dict: dict[str, Any]) -> dict[str, float]:
        s_ho = [v["heldout"]["verified_pass_rate"] for v in c_dict["singles"].values()]
        b_ho = [v["heldout"]["verified_pass_rate"] for v in c_dict["blends"].values()]
        cp_ho = [v["heldout"]["verified_pass_rate"] for v in c_dict["cross_pass"].values()]
        comb_ho = b_ho + cp_ho
        comb_nll = [v["heldout"]["gold_nll_gain"] for v in c_dict["blends"].values()] + [
            v["heldout"]["gold_nll_gain"] for v in c_dict["cross_pass"].values()
        ]
        s_c1 = [v["eval_c1"]["verified_pass_rate"] for v in c_dict["singles"].values()]
        b_c1 = [v["eval_c1"]["verified_pass_rate"] for v in c_dict["blends"].values()]
        s_can = [v["canary"]["exact_acc"] for v in c_dict["singles"].values()]
        b_can = [v["canary"]["exact_acc"] for v in c_dict["blends"].values()]
        s_kl = [v["canary"]["mean_kl_vs_base"] for v in c_dict["singles"].values()]
        b_kl = [v["canary"]["mean_kl_vs_base"] for v in c_dict["blends"].values()]
        return {
            "heldout_singles_pass_mean": round(float(np.mean(s_ho)), 6),
            "heldout_blends_pass_mean": round(float(np.mean(b_ho)), 6),
            "heldout_cross_pass_pass_mean": round(float(np.mean(cp_ho)), 6),
            "heldout_combined_pass_mean": round(float(np.mean(comb_ho)), 6),
            "heldout_combined_pass_max": round(float(np.max(comb_ho)), 6),
            "heldout_combined_nll_gain_mean": round(float(np.mean(comb_nll)), 6),
            "eval_c1_singles_pass_mean": round(float(np.mean(s_c1)), 6),
            "eval_c1_blends_pass_mean": round(float(np.mean(b_c1)), 6),
            "canary_singles_acc_mean": round(float(np.mean(s_can)), 6),
            "canary_blends_acc_mean": round(float(np.mean(b_can)), 6),
            "canary_singles_kl_mean": round(float(np.mean(s_kl)), 6),
            "canary_blends_kl_mean": round(float(np.mean(b_kl)), 6),
        }

    # Build paired vectors across matched role pairs & per-item mean pass across 18 combinations on held-out items
    def _mean_per_item_combined(c_dict: dict[str, Any]) -> list[float]:
        mat = [v["heldout"]["per_item_passed"] for v in c_dict["blends"].values()] + [
            v["heldout"]["per_item_passed"] for v in c_dict["cross_pass"].values()
        ]
        return [float(x) for x in np.mean(np.asarray(mat, dtype=np.float64), axis=0)]

    ai_item_comb = _mean_per_item_combined(eval_cache["anti_interference"])
    nv_item_comb = _mean_per_item_combined(eval_cache["naive"])
    bs_item = [float(x) for x in eval_cache["base"]["heldout"]["per_item_passed"]]

    # Paired across matched combination pairs (18 pairs: 6 blends + 12 cross-pass)
    ai_pair_rates: list[float] = []
    nv_pair_rates: list[float] = []
    for r1, r2 in combinations(AI_COHORT_ROLES, 2):
        ai_pair_rates.append(
            float(
                eval_cache["anti_interference"]["blends"][f"rei_ai_{r1}+rei_ai_{r2}"]["heldout"]["verified_pass_rate"]
            )
        )
        nv_pair_rates.append(
            float(eval_cache["naive"]["blends"][f"rei_c1_{r1}+rei_c1_{r2}"]["heldout"]["verified_pass_rate"])
        )
    for r1, r2 in list(permutations(AI_COHORT_ROLES, 2))[:4] if is_dry else list(permutations(AI_COHORT_ROLES, 2)):
        ai_pair_rates.append(
            float(
                eval_cache["anti_interference"]["cross_pass"][f"rei_ai_{r1}->rei_ai_{r2}"]["heldout"][
                    "verified_pass_rate"
                ]
            )
        )
        nv_pair_rates.append(
            float(eval_cache["naive"]["cross_pass"][f"rei_c1_{r1}->rei_c1_{r2}"]["heldout"]["verified_pass_rate"])
        )

    # Paired across eval_c1 items (mean over 6 blends)
    ai_c1_bl = [
        float(x)
        for x in np.mean(
            np.asarray([v["eval_c1"]["per_item_passed"] for v in eval_cache["anti_interference"]["blends"].values()]),
            axis=0,
        )
    ]
    nv_c1_bl = [
        float(x)
        for x in np.mean(
            np.asarray([v["eval_c1"]["per_item_passed"] for v in eval_cache["naive"]["blends"].values()]),
            axis=0,
        )
    ]

    contrasts = {
        "ai_vs_naive_heldout_combined_by_pair": paired_root_comparison(ai_pair_rates, nv_pair_rates),
        "ai_vs_naive_heldout_combined_by_root": paired_root_comparison(ai_item_comb, nv_item_comb),
        "ai_combined_vs_base_heldout_by_root": paired_root_comparison(ai_item_comb, bs_item),
        "naive_combined_vs_base_heldout_by_root": paired_root_comparison(nv_item_comb, bs_item),
        "ai_vs_naive_eval_c1_blends_by_root": paired_root_comparison(ai_c1_bl, nv_c1_bl),
    }
    adj = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["holm_p"] = round(float(adj[k]), 6)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    host_rss_mib = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)

    ab_receipt = {
        "schema": "d_adapter02.partB_anti_interference_ab.v1",
        "mode": mode,
        "train_logs": ai_train_logs,
        "summary": {
            "base": {
                "heldout_pass_rate": eval_cache["base"]["heldout"]["verified_pass_rate"],
                "eval_c1_pass_rate": eval_cache["base"]["eval_c1"]["verified_pass_rate"],
                "canary_acc": eval_cache["base"]["canary"]["exact_acc"],
            },
            "naive": _summarize_cohort(eval_cache["naive"]),
            "anti_interference": _summarize_cohort(eval_cache["anti_interference"]),
        },
        "paired_contrasts_holm": contrasts,
        "detailed_evals": eval_cache,
        "rollback_and_base_audit": {
            "canonical_checkpoint": canonical_ckpt,
            "base_weights_sha256_before": base_sha_before,
            "base_weights_sha256_after": base_sha_after,
            "base_weights_bit_identical": bool(base_sha_after == base_sha_before),
            "rollback_max_logit_diff": max(rb_diffs) if rb_diffs else 0.0,
        },
        "compute_accounting": {
            "partA_locality_seconds": partA_seconds,
            "partB_train_seconds": partB_train_seconds,
            "partB_eval_seconds": partB_eval_seconds,
            "total_wall_seconds": round(time.perf_counter() - t_wall0, 2),
            "peak_vram_allocated_mib": peak_vram_mib,
            "host_rss_mib": host_rss_mib,
            "cloud_spend_usd": 0.0,
        },
    }
    _write_json(receipts_dir / "partB_anti_interference_ab_results.json", ab_receipt)

    prov_manifest = {
        "schema": "d_adapter02.adapter_provenance_manifest.v1",
        "mode": mode,
        "base_model": canonical_ckpt,
        "base_weights_sha256": base_sha_before,
        "base_weights_bit_identical_after_run": bool(base_sha_after == base_sha_before),
        "rank_per_pass": DEFAULT_PC_RANK_PER_PASS,
        "alpha_per_pass": DEFAULT_PC_ALPHA_PER_PASS,
        "total_params_per_adapter": bank.params_per_adapter(),
        "weights_committed_to_git": False,
        "adapters": ai_prov_entries,
    }
    _write_json(receipts_dir / "adapter_provenance_manifest.json", prov_manifest)

    rep = build_d_adapter_02_reports(receipts_dir=receipts_dir, out_dir=receipts_dir.parent)
    s_ai = ab_receipt["summary"]["anti_interference"]
    s_nv = ab_receipt["summary"]["naive"]
    print(
        f"[D-ADAPTER-02] DONE | locality_gate={partA_receipt['capacity_gate']['gate_status']} "
        f"({partA_receipt['capacity_gate']['n_sites_passed']}/{partA_receipt['capacity_gate']['n_sites_total']}) | "
        f"fresh_comb base={ab_receipt['summary']['base']['heldout_pass_rate']:.3f} "
        f"naive={s_nv['heldout_combined_pass_mean']:.3f} "
        f"anti_int={s_ai['heldout_combined_pass_mean']:.3f} | "
        f"canary_kl naive={s_nv['canary_blends_kl_mean']:.4f} vs ai={s_ai['canary_blends_kl_mean']:.4f} | "
        f"rb={ab_receipt['rollback_and_base_audit']['rollback_max_logit_diff']} | "
        f"wall={ab_receipt['compute_accounting']['total_wall_seconds']}s",
        flush=True,
    )
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    return {"partA": partA_receipt, "partB": ab_receipt, "reports": rep}


def main() -> None:
    p = argparse.ArgumentParser(description="D-ADAPTER-02 Locality Gate & Anti-Interference Campaign")
    p.add_argument("--mode", choices=("dry_run", "gpu_full"), default="dry_run")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--receipts-dir", type=Path, default=RECEIPTS_DIR)
    p.add_argument("--adapters-dir", type=Path, default=None)
    p.add_argument("--ai-adapters-dir", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=None)
    args = p.parse_args()
    run_d_adapter_02(
        mode=args.mode,
        model_dir=args.model_dir,
        receipts_dir=args.receipts_dir,
        adapters_dir=args.adapters_dir,
        ai_adapters_dir=args.ai_adapters_dir,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()
