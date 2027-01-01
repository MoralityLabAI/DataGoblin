#!/usr/bin/env python3
"""NANCLOUD-02 Campaign Runner — Pass-Conditioned Specialists (256-512 Roots/Role) & 3 Wake/Sleep Cycles.

Tests whether Rei wake/sleep specialization and consolidation **compounds** across three consecutive
cycles on frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16 (strictly under `vramorama run`):
  - Cycle 1 (Single-Role Foundations, 6 roles x 256 roots = 1,536 train roots):
      Pass-conditioned untied (p0 r=4, p1 r=4 -> exact 2.56M parity) specialists with interface-alignment
      dropout -> visit-aware discrete & pass-conditioned top-2 cross-pass routing -> Sleep 1 (`rei_sleep_c1`).
  - Cycle 2 (Two-Stage Compositional Workflows, 256 train roots):
      3 family specialists warm-started from `rei_sleep_c1` + `rei_c2_from_base` & `rei_c2_stacked_on_c1`
      controls -> verified C2 + balanced verified C1 replay -> Sleep 2 (`rei_sleep_c2`, ONE 2.56M adapter).
  - Cycle 3 (Three-Stage Compositional & Adversarial Repair, 256 train roots):
      3 family specialists warm-started from `rei_sleep_c2` + `rei_c3_from_base` control -> verified C3 +
      balanced verified C1/C2 replay -> Sleep 3 (`rei_sleep_c3`, ONE 2.56M adapter).
  - Matched held-out evaluations across `eval_c1`, `eval_c2`, `eval_c3`, and `RETENTION_CANARY_40`,
    exact 0.0 rollback across ALL cycle boundaries (`c3->c2`, `c2->c1`, `c3->base`), and fail-closed
    `QUALIFIED_AWAITING_HUMAN_PROMOTION` gate.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import random
import sys
import time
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

from research.nancloud_01.governance_and_telemetry import (  # noqa: E402
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE43_ARCH,
    NanCloudGovernanceBoundary,
    evaluate_nancloud_promotion_gate,
    verify_nanbeige43_checkpoint,
)
from research.nancloud_01.harness_registry import (  # noqa: E402
    RETENTION_CANARY_40,
    RegistryItem,
    audit_nancloud_security_hygiene,
    verify_retention_canary,
)
from research.nancloud_01.nanbeige43_rei_engine import (  # noqa: E402
    TARGET_LAYER_INDICES,
    TARGET_PROJECTIONS,
    MockCharTokenizer,
    MockNanbeige43,
    reinit_rope_float32_nb43,
)
from research.nancloud_01.run_nancloud_01 import (  # noqa: E402
    _check_vramorama_and_host_gates,
    _tokenize_prompt_ids,
    _write_json,
)
from research.nancloud_01.visit_router import (  # noqa: E402
    NanCloudVisitRouter,
    SixCodaVisitCalibrator,
    compute_expert_marginal_value,
    holm_bonferroni,
    paired_root_comparison,
    test_cross_pass_transport_nb43,
)
from research.nancloud_02 import (  # noqa: E402
    C1_ROUTER_ARMS,
    C1_SPECIALIST_NAMES,
    C2_FAMILIES,
    C2_SPECIALIST_NAMES,
    C3_FAMILIES,
    C3_SPECIALIST_NAMES,
    SPECIALIST_ROLES,
)
from research.nancloud_02.pass_conditioned_engine import (  # noqa: E402
    DEFAULT_PC_ALPHA_PER_PASS,
    DEFAULT_PC_RANK_PER_PASS,
    PassConditionedAdapterBank,
    forward_two_pass_pc,
    generate_greedy_pc,
    train_pass_conditioned_adapter_sft,
)
from research.nancloud_02.three_cycle_registry import (  # noqa: E402
    ThreeCycleRegistry,
    verify_nancloud_02_item,
)

NANCLOUD2_DIR = Path(__file__).resolve().parent
RECEIPTS2_DIR = NANCLOUD2_DIR / "receipts"


def _save_pc_adapter_fp16(bank: PassConditionedAdapterBank, name: str, adapters_dir: Path) -> dict[str, Any]:
    state, digest, nbytes = bank.export_adapter_state_fp16(name)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    out_file = adapters_dir / f"{name}.pt"
    tmp = out_file.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, out_file)
    return {
        "adapter_name": name,
        "file_basename": out_file.name,
        "dtype": "float16",
        "pass_conditioned": True,
        "tensor_bytes": int(nbytes),
        "tensor_mb": round(nbytes / (1024**2), 4),
        "tensor_sha256": digest,
        "file_sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        "storage_policy": "external_local_cache_not_committed_to_git",
    }


def _train_or_resume_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    name: str,
    examples: list[tuple[str, str]],
    *,
    adapters_dir: Path,
    mode: str,
    init_from: str | None = None,
    active_frozen_base_adapters: dict[str, float] | None = None,
    epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-4,
    interface_align_prob: float = 0.25,
    seed: int = 42,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    saved_pt = adapters_dir / f"{name}.pt"
    if mode == "gpu_full" and saved_pt.is_file():
        print(f"  [Resume] Loading banked adapter {name} ({saved_pt.name})", flush=True)
        st = torch.load(saved_pt, map_location="cpu", weights_only=True)
        bank.load_adapter_state_fp16(name, st)
        tlog = {"adapter_name": name, "resumed_from_bank": saved_pt.name, "n_examples": len(examples)}
    else:
        bank.add_adapter(name, seed=seed, init_from=init_from)
        tlog = train_pass_conditioned_adapter_sft(
            model,
            tokenizer,
            bank,
            name,
            examples,
            active_frozen_base_adapters=active_frozen_base_adapters,
            epochs=epochs,
            grad_accum=grad_accum,
            lr=lr,
            interface_align_prob=interface_align_prob,
            seed=seed,
            device=device,
        )
        print(
            f"  Trained {name:28s} | ex={tlog['n_examples']:4d} | loss {tlog['loss_initial_mean']:.4f} -> "
            f"{tlog['loss_final_mean']:.4f} | peak={tlog['peak_vram_allocated_mib']} MiB "
            f"| t={tlog['elapsed_seconds']}s",
            flush=True,
        )
    prov = _save_pc_adapter_fp16(bank, name, adapters_dir)
    return tlog, prov


@torch.no_grad()
def _harvest_six_coda_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    items: list[RegistryItem],
    pass_weights: tuple[dict[str, float], dict[str, float]],
    device: torch.device,
) -> np.ndarray:
    vecs: list[np.ndarray] = []
    for it in items:
        ids = _tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device)
        _, coda, _ = forward_two_pass_pc(
            model, ids, bank=bank, pass_weights=pass_weights, capture_six_coda=True, logits_to_keep=1, use_cache=False
        )
        assert coda is not None
        vecs.append(coda)
    bank.rollback_to_base()
    return np.stack(vecs, axis=0)


@torch.no_grad()
def evaluate_items_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    items: list[RegistryItem],
    *,
    per_item_pass_weights: list[tuple[dict[str, float], dict[str, float]]] | None = None,
    fixed_pass_weights: tuple[dict[str, float], dict[str, float]] | None = None,
    max_new_tokens: int = 80,
    capture_six_coda: bool = False,
    device: torch.device,
) -> dict[str, Any]:
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    per_item_passed: list[int] = []
    per_item_parse: list[int] = []
    per_role_hits: dict[str, list[int]] = {}
    per_fam_hits: dict[str, list[int]] = {}
    latencies_ms: list[float] = []
    prompt_toks = 0
    gen_toks = 0
    active_p_per_pass: list[int] = []
    active_p_2pass: list[int] = []
    visits_list: list[np.ndarray] = []

    for idx, it in enumerate(items):
        pw = (
            per_item_pass_weights[idx]
            if per_item_pass_weights is not None
            else (fixed_pass_weights if fixed_pass_weights is not None else ({}, {}))
        )
        ap = bank.active_adapter_params(pw)
        active_p_per_pass.append(ap["active_adapter_params_per_pass_mean"])
        active_p_2pass.append(ap["total_active_branch_params_2passes"])

        ids = _tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device)
        gen = generate_greedy_pc(
            model,
            tokenizer,
            bank,
            ids,
            pass_weights=pw,
            max_new_tokens=max_new_tokens,
            stop_on_json_close=True,
            capture_six_coda=capture_six_coda,
        )
        vres = verify_nancloud_02_item(it, gen["text"])
        p_int = 1 if vres.passed else 0
        per_item_passed.append(p_int)
        per_item_parse.append(1 if vres.parse_ok else 0)
        per_role_hits.setdefault(it.specialist_role, []).append(p_int)
        per_fam_hits.setdefault(it.source_family, []).append(p_int)
        latencies_ms.append(float(gen["latency_ms"]))
        prompt_toks += int(gen["n_prompt_tokens"])
        gen_toks += int(gen["n_generated_tokens"])
        if capture_six_coda and gen["six_coda"] is not None:
            visits_list.append(gen["six_coda"])

    bank.rollback_to_base()
    n = len(items)
    n_pass = sum(per_item_passed)
    tot_toks = prompt_toks + gen_toks
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    host_rss = round(psutil.Process().memory_info().rss / (1024**2), 1)

    return {
        "n_items": n,
        "verified_passed_count": n_pass,
        "verified_pass_rate": round(n_pass / max(1, n), 5),
        "parse_ok_rate": round(sum(per_item_parse) / max(1, n), 5),
        "per_item_passed": per_item_passed,
        "per_role_pass_rate": {k: round(sum(v) / len(v), 5) for k, v in sorted(per_role_hits.items())},
        "per_family_pass_rate": {k: round(sum(v) / len(v), 5) for k, v in sorted(per_fam_hits.items())},
        "tokens": {
            "prompt_tokens_total": prompt_toks,
            "generated_tokens_total": gen_toks,
            "total_tokens": tot_toks,
            "mean_gen_tokens_per_item": round(gen_toks / max(1, n), 2),
        },
        "verified_jobs_per_ktok_generated": round(1000.0 * n_pass / max(1, gen_toks), 4),
        "verified_jobs_per_mtok_total": round(1_000_000.0 * n_pass / max(1, tot_toks), 2),
        "active_parameters": {
            "mean_active_adapter_params_per_pass": round(float(np.mean(active_p_per_pass))) if active_p_per_pass else 0,
            "mean_active_branch_params_2passes": round(float(np.mean(active_p_2pass))) if active_p_2pass else 0,
            "base_model_params_frozen": int(NANBEIGE43_ARCH["total_base_params"]),
        },
        "memory": {"peak_vram_allocated_mib": peak_vram, "host_rss_mib": host_rss},
        "latency": {
            "mean_ms_per_item": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
            "p95_ms_per_item": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        },
        "six_coda_visits": np.stack(visits_list, axis=0) if visits_list else None,
    }


@torch.no_grad()
def evaluate_canary_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    pass_weights: tuple[dict[str, float], dict[str, float]],
    *,
    base_first_logits: list[torch.Tensor] | None,
    device: torch.device,
    max_items: int | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    subset = RETENTION_CANARY_40[:max_items] if max_items is not None else RETENTION_CANARY_40
    passed = 0
    kls: list[float] = []
    logits_out: list[torch.Tensor] = []

    for idx, c in enumerate(subset):
        prompt = (
            "<|im_start|>system\nYou are a concise assistant. Reply with ONLY the exact requested answer.<|im_end|>\n"
            f"<|im_start|>user\n{c['prompt']}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = _tokenize_prompt_ids(tokenizer, prompt, device)
        gen = generate_greedy_pc(
            model,
            tokenizer,
            bank,
            ids,
            pass_weights=pass_weights,
            max_new_tokens=10,
            stop_on_json_close=False,
            stop_on_newline=True,
            capture_six_coda=False,
        )
        if verify_retention_canary(c, gen["text"]):
            passed += 1
        lg = gen["first_token_logits"]
        logits_out.append(lg)
        if base_first_logits is not None:
            p_base = F.softmax(base_first_logits[idx], dim=-1).clamp_min(1e-12)
            kl = float(torch.sum(p_base * (torch.log(p_base) - F.log_softmax(lg, dim=-1))).item())
            kls.append(max(0.0, kl))

    bank.rollback_to_base()
    return (
        {
            "n_items": len(subset),
            "exact_passed": passed,
            "exact_acc": round(passed / max(1, len(subset)), 5),
            "mean_kl_vs_base": round(float(np.mean(kls)), 6) if kls else 0.0,
            "max_kl_vs_base": round(float(np.max(kls)), 6) if kls else 0.0,
        },
        logits_out,
    )


def _strip(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k != "six_coda_visits"}


@torch.no_grad()
def _probe_logits_diff(
    model: Any,
    bank: PassConditionedAdapterBank,
    probe_ids: torch.Tensor,
    pw_a: tuple[dict[str, float], dict[str, float]],
    ref_logits: torch.Tensor,
) -> float:
    lg, _, _ = forward_two_pass_pc(model, probe_ids, bank=bank, pass_weights=pw_a, logits_to_keep=1, use_cache=False)
    bank.rollback_to_base()
    return float(torch.max(torch.abs(lg.float() - ref_logits.float())).item())


def _sample_verified_episodes(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    items: list[RegistryItem],
    adapter_name: str,
    *,
    max_verify_items: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    sub = items[:max_verify_items]
    pw = ({adapter_name: 1.0}, {adapter_name: 1.0})
    ev = evaluate_items_pc(
        model, tokenizer, bank, sub, fixed_pass_weights=pw, max_new_tokens=max_new_tokens, device=device
    )
    verified = [
        (it.render_prompt_text(), it.gold_response) for i, it in enumerate(sub) if ev["per_item_passed"][i] == 1
    ]
    return verified, {"qualified": len(verified), "rejected": len(sub) - len(verified), "checked": len(sub)}


def run_nancloud_02_campaign(
    *,
    mode: str,
    model_dir: Path | None,
    cache_dir: Path,
    cb_examples_dir: Path | None,
    lease_id: str,
    out_receipts_dir: Path,
    c1_train_per_role: int = 256,
    c1_cal_per_role: int = 6,
    c1_dev_per_role: int = 6,
    c1_eval_per_role: int = 12,
    c2_train_total: int = 256,
    c2_dev_total: int = 18,
    c2_eval_total: int = 36,
    c3_train_total: int = 256,
    c3_dev_total: int = 18,
    c3_eval_total: int = 36,
    c1_epochs: int = 2,
    c23_spec_epochs: int = 3,
    sleep_epochs: int = 2,
    verify_cap_per_c1_role: int = 64,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    torch.manual_seed(20261231)
    np.random.seed(20261231)
    random.seed(20261231)

    boundary = NanCloudGovernanceBoundary(experiment_id="NANCLOUD-02")
    adapters_dir = cache_dir / "adapters"
    out_receipts_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PHASE 0: 3-Cycle Registry Build, Security Audit, Checkpoint Lock & Parity
    # =========================================================================
    print(
        f"[NANCLOUD-02 Phase 0] Building 3-Cycle Deduplicated Registry (mode={mode}, C1={c1_train_per_role}/role)...",
        flush=True,
    )
    registry = ThreeCycleRegistry(cb_examples_dir=cb_examples_dir, seed=20261231)
    splits = registry.build_splits(
        c1_train_per_role=c1_train_per_role,
        c1_cal_per_role=c1_cal_per_role,
        c1_dev_per_role=c1_dev_per_role,
        c1_eval_per_role=c1_eval_per_role,
        c2_train_total=c2_train_total,
        c2_dev_total=c2_dev_total,
        c2_eval_total=c2_eval_total,
        c3_train_total=c3_train_total,
        c3_dev_total=c3_dev_total,
        c3_eval_total=c3_eval_total,
    )
    reg_manifest = registry.export_manifest()
    _write_json(out_receipts_dir / "three_cycle_registry_manifest.json", reg_manifest)

    sec_audit = audit_nancloud_security_hygiene(NANCLOUD2_DIR)
    assert sec_audit["passed"], f"Security audit failed: {sec_audit['findings']}"
    _write_json(out_receipts_dir / "security_hygiene_audit.json", sec_audit)
    print(
        f"[Phase 0] Registry OK: {reg_manifest['deduplication_and_custody']['unique_roots_assigned']} unique roots, "
        "overlaps=0, sealed_reads=0, security_clean=True",
        flush=True,
    )

    if mode == "gpu_full":
        assert model_dir is not None
        chk = verify_nanbeige43_checkpoint(model_dir, verify_weight_shards=True)
        if not chk["all_files_verified"]:
            raise RuntimeError(f"Nanbeige4.3 SHA mismatch: {chk['mismatches']}")
        vram_gate = _check_vramorama_and_host_gates(lease_id)
        device = torch.device("cuda:0")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t_load = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
        ).to(device)
        model.eval()
        reinit_rope_float32_nb43(model, device)
        load_secs = round(time.perf_counter() - t_load, 2)
        max_new_tok = 80
        canary_limit = None
        grad_accum_main = 8
        k_pca = 8
    else:
        chk = {"all_files_verified": True, "mode": "cpu_dry_run", "mismatches": []}
        vram_gate = {"mode": "cpu_dry_run", "spill_mib": 0}
        device = torch.device("cpu")
        t_load = time.perf_counter()
        tokenizer = MockCharTokenizer()
        model = MockNanbeige43(vocab_size=128, d=32, n_layers=6).to(device)
        model.eval()
        load_secs = round(time.perf_counter() - t_load, 2)
        max_new_tok = 10
        canary_limit = 6
        grad_accum_main = 2
        k_pca = 4

    probe_ids = _tokenize_prompt_ids(tokenizer, splits["cal_blind"][0].render_prompt_text(), device)
    with torch.no_grad():
        stock_lg = model.lm_head(model.model(input_ids=probe_ids, use_cache=False).last_hidden_state[:, -1, :])
        custom_lg, probe_coda, _ = forward_two_pass_pc(
            model, probe_ids, capture_six_coda=True, logits_to_keep=1, use_cache=False
        )
    stock_diff = float(torch.max(torch.abs(stock_lg.float() - custom_lg.float())).item())
    assert stock_diff == 0.0 and probe_coda is not None and probe_coda.shape[0] == 6

    bank = PassConditionedAdapterBank(
        model,
        layer_indices=TARGET_LAYER_INDICES if mode == "gpu_full" else None,
        projections=TARGET_PROJECTIONS,
        rank_per_pass=DEFAULT_PC_RANK_PER_PASS if mode == "gpu_full" else 2,
        alpha_per_pass=DEFAULT_PC_ALPHA_PER_PASS if mode == "gpu_full" else 4.0,
    )
    sha_before = bank.hash_frozen_base_weights()
    rb0 = _probe_logits_diff(model, bank, probe_ids, ({}, {}), stock_lg)
    assert rb0 == 0.0

    # Pass-conditioned backward gate: verify BOTH p0 AND p1 receive gradients across all 48 modules!
    bank.add_adapter("_pc_gate", seed=999)
    bank.trainable_parameters("_pc_gate")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lg_g, _, _ = forward_two_pass_pc(
        model,
        probe_ids,
        bank=bank,
        pass_weights=({"_pc_gate": 1.0}, {"_pc_gate": 1.0}),
        use_checkpoint=True,
        logits_to_keep=1,
    )
    F.cross_entropy(lg_g.float(), torch.tensor([10], dtype=torch.long, device=device)).backward()
    bwd_peak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    nz_p0 = sum(
        1
        for w in bank.wrappers.values()
        if w.lora_B_p0["_pc_gate"].grad is not None and float(w.lora_B_p0["_pc_gate"].grad.abs().max()) > 0.0
    )
    nz_p1 = sum(
        1
        for w in bank.wrappers.values()
        if w.lora_B_p1["_pc_gate"].grad is not None and float(w.lora_B_p1["_pc_gate"].grad.abs().max()) > 0.0
    )
    assert nz_p0 == len(bank.wrappers) and nz_p1 == len(bank.wrappers), f"p0={nz_p0}, p1={nz_p1}"
    bank.remove_adapter("_pc_gate")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    phase0_rec = {
        "schema": "nancloud02.phase0_gates.v1",
        "mode": mode,
        "canonical_checkpoint": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "vramorama_gate": vram_gate,
        "model_load_seconds": load_secs,
        "stock_vs_pc_diff": stock_diff,
        "initial_rollback_diff": rb0,
        "base_weights_sha_before": sha_before,
        "pc_backward_gate": {"p0_nonzero_grads": nz_p0, "p1_nonzero_grads": nz_p1, "peak_vram_mib": bwd_peak},
        "adapter_cost_summary": bank.cost_summary(),
    }
    _write_json(out_receipts_dir / "phase0_gates.json", phase0_rec)
    print(
        f"[Phase 0] PASSED: stock_diff=0.0, rb=0.0, p0_grads={nz_p0}, p1_grads={nz_p1}, peak={bwd_peak} MiB", flush=True
    )

    # =========================================================================
    # PHASE 1 (CYCLE 1): 6 Pass-Conditioned Specialists (256/role) -> Routing -> Sleep 1
    # =========================================================================
    print("[NANCLOUD-02 Phase 1] Cycle 1: 6-coda calibration & 6 pass-conditioned specialists...", flush=True)
    cal_items = splits["cal_blind"]
    H_cal_base = _harvest_six_coda_pc(model, tokenizer, bank, cal_items, ({}, {}), device)
    calibrator = SixCodaVisitCalibrator(k_per_visit=k_pca)
    cal_summary = calibrator.fit_blind(H_cal_base)
    base_transport = test_cross_pass_transport_nb43(H_cal_base[:, 2, :], H_cal_base[:, 5, :], rank=k_pca)

    adapter_provenance: list[dict[str, Any]] = []
    c1_train_logs: dict[str, Any] = {}
    for r_idx, role in enumerate(SPECIALIST_ROLES):
        aname = f"rei_c1_{role}"
        ex_pairs = [(it.render_prompt_text(), it.gold_response) for it in splits[f"train_c1_{role}"]]
        tlog, prov = _train_or_resume_pc(
            model,
            tokenizer,
            bank,
            aname,
            ex_pairs,
            adapters_dir=adapters_dir,
            mode=mode,
            epochs=c1_epochs,
            grad_accum=grad_accum_main,
            lr=3e-4,
            interface_align_prob=0.25,
            seed=1000 + r_idx * 97,
            device=device,
        )
        c1_train_logs[aname] = tlog
        adapter_provenance.append(prov)

    # Matched held-out eval cohorts across all 3 cycles
    dev_c1, eval_c1 = splits["dev_c1"], splits["eval_c1"]
    dev_c2, eval_c2 = splits["dev_c2"], splits["eval_c2"]
    dev_c3, eval_c3 = splits["dev_c3"], splits["eval_c3"]

    # Evaluate frozen base on all 3 held-out cohorts + canary ONCE
    print("[Cycle 1] Evaluating frozen base + 6 pass-conditioned specialists on dev_c1 & eval_c1...", flush=True)
    dev_c1_evals: dict[str, dict[str, Any]] = {}
    eval_c1_arms: dict[str, dict[str, Any]] = {}
    for arm in C1_ROUTER_ARMS:
        pw = ({}, {}) if arm == "base" else ({arm: 1.0}, {arm: 1.0})
        cap = arm == "base"
        dev_c1_evals[arm] = evaluate_items_pc(
            model,
            tokenizer,
            bank,
            dev_c1,
            fixed_pass_weights=pw,
            max_new_tokens=max_new_tok,
            capture_six_coda=cap,
            device=device,
        )
        eval_c1_arms[arm] = evaluate_items_pc(
            model,
            tokenizer,
            bank,
            eval_c1,
            fixed_pass_weights=pw,
            max_new_tokens=max_new_tok,
            capture_six_coda=cap,
            device=device,
        )
        print(
            f"  [C1 Arm] {arm:22s} | dev={dev_c1_evals[arm]['verified_pass_rate']:.3f} | "
            f"eval_c1={eval_c1_arms[arm]['verified_pass_rate']:.3f} "
            f"(jobs/ktok={eval_c1_arms[arm]['verified_jobs_per_ktok_generated']:.2f})",
            flush=True,
        )

    ev_base_c2 = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c2,
        fixed_pass_weights=({}, {}),
        max_new_tokens=max_new_tok,
        capture_six_coda=True,
        device=device,
    )
    ev_base_c3 = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c3,
        fixed_pass_weights=({}, {}),
        max_new_tokens=max_new_tok,
        capture_six_coda=True,
        device=device,
    )
    canary_base, base_canary_logits = evaluate_canary_pc(
        model, tokenizer, bank, ({}, {}), base_first_logits=None, device=device, max_items=canary_limit
    )
    print(
        f"  [Base Baseline] eval_c1={eval_c1_arms['base']['verified_pass_rate']:.3f} | "
        f"eval_c2={ev_base_c2['verified_pass_rate']:.3f} | eval_c3={ev_base_c3['verified_pass_rate']:.3f} | "
        f"canary={canary_base['exact_acc']:.3f}",
        flush=True,
    )

    # Fit 6-coda visit-aware router on dev_c1
    H_dev_c1 = dev_c1_evals["base"]["six_coda_visits"]
    H_ev_c1 = eval_c1_arms["base"]["six_coda_visits"]
    assert H_dev_c1 is not None and H_ev_c1 is not None
    X_p0_dev1 = calibrator.transform(H_dev_c1, visit_indices=(0, 1, 2))
    X_full_dev1 = calibrator.transform(H_dev_c1, visit_indices=(0, 1, 2, 3, 4, 5))
    X_p0_ev1 = calibrator.transform(H_ev_c1, visit_indices=(0, 1, 2))
    X_full_ev1 = calibrator.transform(H_ev_c1, visit_indices=(0, 1, 2, 3, 4, 5))
    U_dev1 = np.stack([dev_c1_evals[a]["per_item_passed"] for a in C1_ROUTER_ARMS], axis=1).astype(np.float64)
    U_ev1 = np.stack([eval_c1_arms[a]["per_item_passed"] for a in C1_ROUTER_ARMS], axis=1).astype(np.float64)

    c1_router = NanCloudVisitRouter(
        "nc02_c1_router", arm_names=C1_ROUTER_ARMS, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35
    )
    c1_router_log = c1_router.fit(X_p0_dev1, X_full_dev1, U_dev1)
    best_single_c1 = max(C1_ROUTER_ARMS, key=lambda a: dev_c1_evals[a]["verified_pass_rate"])

    rng_np = np.random.default_rng(20261231)
    perm1 = rng_np.permutation(len(X_full_dev1))
    shuf_r1 = NanCloudVisitRouter("nc02_shuf_c1", arm_names=C1_ROUTER_ARMS, l2_reg=4.0, max_weight_norm=4.0)
    shuf_r1.fit(X_p0_dev1[perm1], X_full_dev1[perm1], U_dev1)

    unif_c1_w = {a: 1.0 / len(C1_SPECIALIST_NAMES) for a in C1_SPECIALIST_NAMES}
    ev_c1_uniform = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c1,
        fixed_pass_weights=(unif_c1_w, unif_c1_w),
        max_new_tokens=max_new_tok,
        device=device,
    )
    ev_c1_discrete = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c1,
        per_item_pass_weights=c1_router.route_discrete(X_full_ev1),
        max_new_tokens=max_new_tok,
        device=device,
    )
    cp1_pw, cp1_pairs = c1_router.route_top2_cross_pass(
        X_p0_ev1, X_full_ev1, always_pair_distinct=False, close_margin_threshold=0.30
    )
    ev_c1_top2_cp = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, per_item_pass_weights=cp1_pw, max_new_tokens=max_new_tok, device=device
    )
    ev_c1_top2_blend = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c1,
        per_item_pass_weights=c1_router.route_top2_blend(X_full_ev1),
        max_new_tokens=max_new_tok,
        device=device,
    )
    ev_c1_shuffled = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c1,
        per_item_pass_weights=shuf_r1.route_discrete(X_full_ev1),
        max_new_tokens=max_new_tok,
        device=device,
    )

    # Zero-shot pass-conditioned cross-pass routing on unseen eval_c2 & eval_c3!
    H_c2_b, H_c3_b = ev_base_c2["six_coda_visits"], ev_base_c3["six_coda_visits"]
    assert H_c2_b is not None and H_c3_b is not None
    c2_zs_pw, _ = c1_router.route_top2_cross_pass(
        calibrator.transform(H_c2_b, visit_indices=(0, 1, 2)),
        calibrator.transform(H_c2_b, visit_indices=(0, 1, 2, 3, 4, 5)),
        always_pair_distinct=True,
    )
    c3_zs_pw, _ = c1_router.route_top2_cross_pass(
        calibrator.transform(H_c3_b, visit_indices=(0, 1, 2)),
        calibrator.transform(H_c3_b, visit_indices=(0, 1, 2, 3, 4, 5)),
        always_pair_distinct=True,
    )
    ev_c1_top2_cp_zs_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, per_item_pass_weights=c2_zs_pw, max_new_tokens=max_new_tok, device=device
    )
    ev_c1_top2_cp_zs_c3 = evaluate_items_pc(
        model, tokenizer, bank, eval_c3, per_item_pass_weights=c3_zs_pw, max_new_tokens=max_new_tok, device=device
    )
    c1_marginal = compute_expert_marginal_value(
        X_p0_dev1, X_full_dev1, U_dev1, X_full_ev1, U_ev1, arm_names=C1_ROUTER_ARMS
    )

    print(
        f"  [C1 Routing] discrete={ev_c1_discrete['verified_pass_rate']:.3f} | "
        f"pc_top2_cp={ev_c1_top2_cp['verified_pass_rate']:.3f} | "
        f"pc_top2_blend={ev_c1_top2_blend['verified_pass_rate']:.3f} | "
        f"uniform={ev_c1_uniform['verified_pass_rate']:.3f} | shuf={ev_c1_shuffled['verified_pass_rate']:.3f} | "
        f"zs_c2_cp={ev_c1_top2_cp_zs_c2['verified_pass_rate']:.3f} "
        f"| zs_c3_cp={ev_c1_top2_cp_zs_c3['verified_pass_rate']:.3f}",
        flush=True,
    )

    # Sleep 1: Verified-Only Consolidation into ONE 2.56M pass-conditioned adapter `rei_sleep_c1`!
    print("[Cycle 1 Sleep] Harvesting native-verifier-qualified C1 trajectories...", flush=True)
    c1_verified_buffer: list[tuple[str, str]] = []
    c1_verify_stats: dict[str, Any] = {}
    for role in SPECIALIST_ROLES:
        aname = f"rei_c1_{role}"
        ver_eps, vst = _sample_verified_episodes(
            model,
            tokenizer,
            bank,
            splits[f"train_c1_{role}"],
            aname,
            max_verify_items=verify_cap_per_c1_role,
            max_new_tokens=max_new_tok,
            device=device,
        )
        c1_verified_buffer.extend(ver_eps)
        c1_verify_stats[role] = vst
    if not c1_verified_buffer:
        if mode == "gpu_full":
            raise RuntimeError("Fail-closed: 0 verified C1 episodes for Sleep 1!")
        c1_verified_buffer = [(it.render_prompt_text(), it.gold_response) for it in dev_c1[:6]]

    sleep1_log, sleep1_prov = _train_or_resume_pc(
        model,
        tokenizer,
        bank,
        "rei_sleep_c1",
        c1_verified_buffer,
        adapters_dir=adapters_dir,
        mode=mode,
        epochs=sleep_epochs,
        grad_accum=grad_accum_main,
        lr=3e-4,
        interface_align_prob=0.15,
        seed=2001,
        device=device,
    )
    adapter_provenance.append(sleep1_prov)
    s1_w = ({"rei_sleep_c1": 1.0}, {"rei_sleep_c1": 1.0})
    with torch.no_grad():
        sleep1_probe_lg, _, _ = forward_two_pass_pc(model, probe_ids, bank=bank, pass_weights=s1_w, logits_to_keep=1)
        bank.rollback_to_base()
    rb_s1_base = _probe_logits_diff(model, bank, probe_ids, ({}, {}), stock_lg)
    assert rb_s1_base == 0.0

    ev_s1_c1 = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, fixed_pass_weights=s1_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s1_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=s1_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s1_c3 = evaluate_items_pc(
        model, tokenizer, bank, eval_c3, fixed_pass_weights=s1_w, max_new_tokens=max_new_tok, device=device
    )
    canary_s1, _ = evaluate_canary_pc(
        model, tokenizer, bank, s1_w, base_first_logits=base_canary_logits, device=device, max_items=canary_limit
    )
    print(
        f"  [Sleep 1 rei_sleep_c1] eval_c1={ev_s1_c1['verified_pass_rate']:.3f} | "
        f"eval_c2={ev_s1_c2['verified_pass_rate']:.3f} | eval_c3={ev_s1_c3['verified_pass_rate']:.3f} | "
        f"canary={canary_s1['exact_acc']:.3f} (KL={canary_s1['mean_kl_vs_base']:.5f})",
        flush=True,
    )

    phase1_rec = {
        "schema": "nancloud02.phase1_cycle1.v1",
        "six_coda_calibration": cal_summary,
        "base_cross_pass_transport_nb43": base_transport,
        "c1_specialist_train_logs": c1_train_logs,
        "c1_individual_eval_c1": {a: _strip(eval_c1_arms[a]) for a in C1_ROUTER_ARMS},
        "c1_router_log": c1_router_log,
        "c1_best_single_dev": best_single_c1,
        "c1_routing_policies_eval_c1": {
            "fixed_base": _strip(eval_c1_arms["base"]),
            "fixed_best_single_dev": _strip(eval_c1_arms[best_single_c1]),
            "fixed_uniform_mix": _strip(ev_c1_uniform),
            "visit_aware_discrete": _strip(ev_c1_discrete),
            "visit_aware_pc_top2_cross_pass": _strip(ev_c1_top2_cp),
            "visit_aware_pc_top2_blend": _strip(ev_c1_top2_blend),
            "shuffled_visit_ctrl": _strip(ev_c1_shuffled),
        },
        "c1_pc_top2_cross_pass_distinct_pairs": sum(1 for a0, a1 in cp1_pairs if a0 != a1),
        "c1_zeroshot_pc_top2_cross_pass": {
            "eval_c2": _strip(ev_c1_top2_cp_zs_c2),
            "eval_c3": _strip(ev_c1_top2_cp_zs_c3),
        },
        "c1_expert_marginal_value": c1_marginal,
        "sleep1_verify_stats": c1_verify_stats,
        "sleep1_verified_buffer_size": len(c1_verified_buffer),
        "sleep1_train_log": sleep1_log,
        "sleep1_rollback_to_base_diff": rb_s1_base,
        "sleep1_evals": {
            "eval_c1": _strip(ev_s1_c1),
            "eval_c2": _strip(ev_s1_c2),
            "eval_c3": _strip(ev_s1_c3),
            "canary": canary_s1,
        },
    }
    _write_json(out_receipts_dir / "phase1_cycle1_wake_sleep.json", phase1_rec)

    # Free C1 specialist weights from VRAM (still banked safely on disk!) to keep memory super tidy
    for aname in C1_SPECIALIST_NAMES:
        bank.remove_adapter(aname)
    gc.collect()

    # =========================================================================
    # PHASE 2 (CYCLE 2): 3 C2 Compositional Specialists + Controls -> Sleep 2 (with Verified C1 Replay)
    # =========================================================================
    print("[NANCLOUD-02 Phase 2] Cycle 2: Compositional Wake 2 -> Verified Replay Sleep 2...", flush=True)
    c2_train_logs: dict[str, Any] = {}
    c2_all_train_pairs: list[tuple[str, str]] = []
    for f_idx, fam in enumerate(C2_FAMILIES):
        aname = f"rei_c2_{fam}"
        pairs = [(it.render_prompt_text(), it.gold_response) for it in splits[f"train_c2_{fam}"]]
        c2_all_train_pairs.extend(pairs)
        tlog, prov = _train_or_resume_pc(
            model,
            tokenizer,
            bank,
            aname,
            pairs,
            adapters_dir=adapters_dir,
            mode=mode,
            init_from="rei_sleep_c1",
            epochs=c23_spec_epochs,
            grad_accum=max(2, grad_accum_main // 2),
            lr=2.5e-4,
            interface_align_prob=0.15,
            seed=3000 + f_idx * 97,
            device=device,
        )
        c2_train_logs[aname] = tlog
        adapter_provenance.append(prov)

    # Matched Cycle-2 Controls: (a) from frozen base, (b) NANCLOUD-01-style naive stacked residual atop frozen C1
    c2_fb_log, c2_fb_prov = _train_or_resume_pc(
        model,
        tokenizer,
        bank,
        "rei_c2_from_base",
        c2_all_train_pairs,
        adapters_dir=adapters_dir,
        mode=mode,
        init_from=None,
        epochs=c1_epochs,
        grad_accum=grad_accum_main,
        lr=3e-4,
        interface_align_prob=0.15,
        seed=3501,
        device=device,
    )
    adapter_provenance.append(c2_fb_prov)

    c2_st_log, c2_st_prov = _train_or_resume_pc(
        model,
        tokenizer,
        bank,
        "rei_c2_stacked_delta",
        c2_all_train_pairs,
        adapters_dir=adapters_dir,
        mode=mode,
        init_from=None,
        active_frozen_base_adapters={"rei_sleep_c1": 1.0},
        epochs=c1_epochs,
        grad_accum=grad_accum_main,
        lr=3e-4,
        interface_align_prob=0.0,
        seed=3502,
        device=device,
    )
    adapter_provenance.append(c2_st_prov)

    # Route Cycle-2 specialists on eval_c2 using 6-coda dev_c2 features
    c2_arms = ("rei_sleep_c1", *C2_SPECIALIST_NAMES)
    dev_c2_evals = {
        a: evaluate_items_pc(
            model,
            tokenizer,
            bank,
            dev_c2,
            fixed_pass_weights=({a: 1.0}, {a: 1.0}),
            max_new_tokens=max_new_tok,
            capture_six_coda=(a == "rei_sleep_c1"),
            device=device,
        )
        for a in c2_arms
    }
    H_dev_c2 = _harvest_six_coda_pc(model, tokenizer, bank, dev_c2, ({}, {}), device)
    X_p0_d2 = calibrator.transform(H_dev_c2, visit_indices=(0, 1, 2))
    X_full_d2 = calibrator.transform(H_dev_c2, visit_indices=(0, 1, 2, 3, 4, 5))
    U_d2 = np.stack([dev_c2_evals[a]["per_item_passed"] for a in c2_arms], axis=1).astype(np.float64)
    c2_router = NanCloudVisitRouter("nc02_c2_router", arm_names=c2_arms, l2_reg=4.0, max_weight_norm=4.0)
    c2_router.fit(X_p0_d2, X_full_d2, U_d2)
    X_full_ev2 = calibrator.transform(H_c2_b, visit_indices=(0, 1, 2, 3, 4, 5))
    ev_c2_routed = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c2,
        per_item_pass_weights=c2_router.route_discrete(X_full_ev2),
        max_new_tokens=max_new_tok,
        device=device,
    )

    # Harvest verified-only Cycle-2 trajectories across all 3 C2 specialists
    c2_verified_buffer: list[tuple[str, str]] = []
    c2_verify_stats: dict[str, Any] = {}
    for fam in C2_FAMILIES:
        aname = f"rei_c2_{fam}"
        ver_eps, vst = _sample_verified_episodes(
            model,
            tokenizer,
            bank,
            splits[f"train_c2_{fam}"],
            aname,
            max_verify_items=len(splits[f"train_c2_{fam}"]),
            max_new_tokens=max_new_tok,
            device=device,
        )
        c2_verified_buffer.extend(ver_eps)
        c2_verify_stats[fam] = vst
    if not c2_verified_buffer:
        if mode == "gpu_full":
            raise RuntimeError("Fail-closed: 0 verified C2 episodes for Sleep 2!")
        c2_verified_buffer = [(it.render_prompt_text(), it.gold_response) for it in dev_c2[:6]]

    # Sleep 2 (`rei_sleep_c2`, ONE 2.56M adapter): Warm-start from `rei_sleep_c1` + balanced verified C1 replay + C2!
    rng_rep = random.Random(20262)
    n_c1_rep2 = min(len(c1_verified_buffer), max(len(c2_verified_buffer), 192))
    c1_replay_s2 = rng_rep.sample(c1_verified_buffer, n_c1_rep2)
    sleep2_pool = [*c1_replay_s2, *c2_verified_buffer]
    sleep2_log, sleep2_prov = _train_or_resume_pc(
        model,
        tokenizer,
        bank,
        "rei_sleep_c2",
        sleep2_pool,
        adapters_dir=adapters_dir,
        mode=mode,
        init_from="rei_sleep_c1",
        epochs=sleep_epochs,
        grad_accum=grad_accum_main,
        lr=2.5e-4,
        interface_align_prob=0.10,
        seed=4002,
        device=device,
    )
    adapter_provenance.append(sleep2_prov)
    s2_w = ({"rei_sleep_c2": 1.0}, {"rei_sleep_c2": 1.0})
    with torch.no_grad():
        sleep2_probe_lg, _, _ = forward_two_pass_pc(model, probe_ids, bank=bank, pass_weights=s2_w, logits_to_keep=1)
        bank.rollback_to_base()
    rb_s2_to_s1 = _probe_logits_diff(model, bank, probe_ids, s1_w, sleep1_probe_lg)
    rb_s2_to_base = _probe_logits_diff(model, bank, probe_ids, ({}, {}), stock_lg)
    assert rb_s2_to_s1 == 0.0 and rb_s2_to_base == 0.0

    # Matched held-out evaluations for Sleep 2 + Controls
    fb2_w = ({"rei_c2_from_base": 1.0}, {"rei_c2_from_base": 1.0})
    st2_w = ({"rei_sleep_c1": 1.0, "rei_c2_stacked_delta": 1.0}, {"rei_sleep_c1": 1.0, "rei_c2_stacked_delta": 1.0})
    ev_fb2_c1 = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, fixed_pass_weights=fb2_w, max_new_tokens=max_new_tok, device=device
    )
    ev_fb2_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=fb2_w, max_new_tokens=max_new_tok, device=device
    )
    ev_st2_c1 = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, fixed_pass_weights=st2_w, max_new_tokens=max_new_tok, device=device
    )
    ev_st2_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=st2_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s2_c1 = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, fixed_pass_weights=s2_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s2_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=s2_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s2_c3 = evaluate_items_pc(
        model, tokenizer, bank, eval_c3, fixed_pass_weights=s2_w, max_new_tokens=max_new_tok, device=device
    )
    canary_s2, _ = evaluate_canary_pc(
        model, tokenizer, bank, s2_w, base_first_logits=base_canary_logits, device=device, max_items=canary_limit
    )
    print(
        f"  [Sleep 2 rei_sleep_c2] eval_c1={ev_s2_c1['verified_pass_rate']:.3f} | "
        f"eval_c2={ev_s2_c2['verified_pass_rate']:.3f} (routed={ev_c2_routed['verified_pass_rate']:.3f}, "
        f"from_base={ev_fb2_c2['verified_pass_rate']:.3f}, stacked={ev_st2_c2['verified_pass_rate']:.3f}) | "
        f"eval_c3={ev_s2_c3['verified_pass_rate']:.3f} | "
        f"canary={canary_s2['exact_acc']:.3f} (KL={canary_s2['mean_kl_vs_base']:.5f})",
        flush=True,
    )

    phase2_rec = {
        "schema": "nancloud02.phase2_cycle2.v1",
        "c2_specialist_train_logs": c2_train_logs,
        "c2_from_base_train_log": c2_fb_log,
        "c2_stacked_delta_train_log": c2_st_log,
        "c2_routed_eval_c2": _strip(ev_c2_routed),
        "sleep2_verify_stats": c2_verify_stats,
        "sleep2_pool_composition": {"c1_verified_replay": len(c1_replay_s2), "c2_verified": len(c2_verified_buffer)},
        "sleep2_train_log": sleep2_log,
        "rollback_c2_to_c1_diff": rb_s2_to_s1,
        "rollback_c2_to_base_diff": rb_s2_to_base,
        "controls_evals": {
            "c2_from_base": {"eval_c1": _strip(ev_fb2_c1), "eval_c2": _strip(ev_fb2_c2)},
            "c2_stacked_on_c1": {"eval_c1": _strip(ev_st2_c1), "eval_c2": _strip(ev_st2_c2)},
        },
        "sleep2_evals": {
            "eval_c1": _strip(ev_s2_c1),
            "eval_c2": _strip(ev_s2_c2),
            "eval_c3": _strip(ev_s2_c3),
            "canary": canary_s2,
        },
    }
    _write_json(out_receipts_dir / "phase2_cycle2_wake_sleep.json", phase2_rec)

    for aname in (*C2_SPECIALIST_NAMES, "rei_c2_from_base", "rei_c2_stacked_delta"):
        bank.remove_adapter(aname)
    gc.collect()

    # =========================================================================
    # PHASE 3 (CYCLE 3): 3 C3 Multi-Stage & Repair Specialists -> Sleep 3 (C1+C2 Replay)
    # =========================================================================
    print("[NANCLOUD-02 Phase 3] Cycle 3: Multi-Stage Wake 3 -> Verified Replay Sleep 3...", flush=True)
    c3_train_logs: dict[str, Any] = {}
    c3_all_train_pairs: list[tuple[str, str]] = []
    for f_idx, fam in enumerate(C3_FAMILIES):
        aname = f"rei_c3_{fam}"
        pairs = [(it.render_prompt_text(), it.gold_response) for it in splits[f"train_c3_{fam}"]]
        c3_all_train_pairs.extend(pairs)
        tlog, prov = _train_or_resume_pc(
            model,
            tokenizer,
            bank,
            aname,
            pairs,
            adapters_dir=adapters_dir,
            mode=mode,
            init_from="rei_sleep_c2",
            epochs=c23_spec_epochs,
            grad_accum=max(2, grad_accum_main // 2),
            lr=2.5e-4,
            interface_align_prob=0.15,
            seed=5000 + f_idx * 97,
            device=device,
        )
        c3_train_logs[aname] = tlog
        adapter_provenance.append(prov)

    c3_fb_log, c3_fb_prov = _train_or_resume_pc(
        model,
        tokenizer,
        bank,
        "rei_c3_from_base",
        c3_all_train_pairs,
        adapters_dir=adapters_dir,
        mode=mode,
        init_from=None,
        epochs=c1_epochs,
        grad_accum=grad_accum_main,
        lr=3e-4,
        interface_align_prob=0.15,
        seed=5501,
        device=device,
    )
    adapter_provenance.append(c3_fb_prov)

    # Route Cycle-3 specialists on eval_c3
    c3_arms = ("rei_sleep_c2", *C3_SPECIALIST_NAMES)
    dev_c3_evals = {
        a: evaluate_items_pc(
            model,
            tokenizer,
            bank,
            dev_c3,
            fixed_pass_weights=({a: 1.0}, {a: 1.0}),
            max_new_tokens=max_new_tok,
            device=device,
        )
        for a in c3_arms
    }
    H_dev_c3 = _harvest_six_coda_pc(model, tokenizer, bank, dev_c3, ({}, {}), device)
    X_p0_d3 = calibrator.transform(H_dev_c3, visit_indices=(0, 1, 2))
    X_full_d3 = calibrator.transform(H_dev_c3, visit_indices=(0, 1, 2, 3, 4, 5))
    U_d3 = np.stack([dev_c3_evals[a]["per_item_passed"] for a in c3_arms], axis=1).astype(np.float64)
    c3_router = NanCloudVisitRouter("nc02_c3_router", arm_names=c3_arms, l2_reg=4.0, max_weight_norm=4.0)
    c3_router.fit(X_p0_d3, X_full_d3, U_d3)
    X_full_ev3 = calibrator.transform(H_c3_b, visit_indices=(0, 1, 2, 3, 4, 5))
    ev_c3_routed = evaluate_items_pc(
        model,
        tokenizer,
        bank,
        eval_c3,
        per_item_pass_weights=c3_router.route_discrete(X_full_ev3),
        max_new_tokens=max_new_tok,
        device=device,
    )

    c3_verified_buffer: list[tuple[str, str]] = []
    c3_verify_stats: dict[str, Any] = {}
    for fam in C3_FAMILIES:
        aname = f"rei_c3_{fam}"
        ver_eps, vst = _sample_verified_episodes(
            model,
            tokenizer,
            bank,
            splits[f"train_c3_{fam}"],
            aname,
            max_verify_items=len(splits[f"train_c3_{fam}"]),
            max_new_tokens=max_new_tok,
            device=device,
        )
        c3_verified_buffer.extend(ver_eps)
        c3_verify_stats[fam] = vst
    if not c3_verified_buffer:
        if mode == "gpu_full":
            raise RuntimeError("Fail-closed: 0 verified C3 episodes for Sleep 3!")
        c3_verified_buffer = [(it.render_prompt_text(), it.gold_response) for it in dev_c3[:6]]

    # Sleep 3 (`rei_sleep_c3`, ONE 2.56M adapter): Warm-start from `rei_sleep_c2` + balanced C1/C2/C3 replay!
    rng_rep3 = random.Random(20263)
    n_rep3 = max(len(c3_verified_buffer), 160)
    c1_rep_s3 = rng_rep3.sample(c1_verified_buffer, min(len(c1_verified_buffer), n_rep3))
    c2_rep_s3 = rng_rep3.sample(c2_verified_buffer, min(len(c2_verified_buffer), n_rep3))
    sleep3_pool = [*c1_rep_s3, *c2_rep_s3, *c3_verified_buffer]
    sleep3_log, sleep3_prov = _train_or_resume_pc(
        model,
        tokenizer,
        bank,
        "rei_sleep_c3",
        sleep3_pool,
        adapters_dir=adapters_dir,
        mode=mode,
        init_from="rei_sleep_c2",
        epochs=sleep_epochs,
        grad_accum=grad_accum_main,
        lr=2.0e-4,
        interface_align_prob=0.10,
        seed=6003,
        device=device,
    )
    adapter_provenance.append(sleep3_prov)
    s3_w = ({"rei_sleep_c3": 1.0}, {"rei_sleep_c3": 1.0})
    fb3_w = ({"rei_c3_from_base": 1.0}, {"rei_c3_from_base": 1.0})

    ev_fb3_c1 = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, fixed_pass_weights=fb3_w, max_new_tokens=max_new_tok, device=device
    )
    ev_fb3_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=fb3_w, max_new_tokens=max_new_tok, device=device
    )
    ev_fb3_c3 = evaluate_items_pc(
        model, tokenizer, bank, eval_c3, fixed_pass_weights=fb3_w, max_new_tokens=max_new_tok, device=device
    )

    ev_s3_c1 = evaluate_items_pc(
        model, tokenizer, bank, eval_c1, fixed_pass_weights=s3_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s3_c2 = evaluate_items_pc(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=s3_w, max_new_tokens=max_new_tok, device=device
    )
    ev_s3_c3 = evaluate_items_pc(
        model, tokenizer, bank, eval_c3, fixed_pass_weights=s3_w, max_new_tokens=max_new_tok, device=device
    )
    canary_s3, _ = evaluate_canary_pc(
        model, tokenizer, bank, s3_w, base_first_logits=base_canary_logits, device=device, max_items=canary_limit
    )

    # Exact 0.0 Rollback Verification Across ALL Cycle Boundaries!
    rb_s3_to_s2 = _probe_logits_diff(model, bank, probe_ids, s2_w, sleep2_probe_lg)
    rb_s3_to_s1 = _probe_logits_diff(model, bank, probe_ids, s1_w, sleep1_probe_lg)
    rb_s3_to_base = _probe_logits_diff(model, bank, probe_ids, ({}, {}), stock_lg)
    sha_after = bank.hash_frozen_base_weights()
    assert rb_s3_to_s2 == 0.0 and rb_s3_to_s1 == 0.0 and rb_s3_to_base == 0.0 and sha_after == sha_before

    # Combined 3-cycle matched held-out contrasts (Holm-Bonferroni)
    all_base = eval_c1_arms["base"]["per_item_passed"] + ev_base_c2["per_item_passed"] + ev_base_c3["per_item_passed"]
    all_s1 = ev_s1_c1["per_item_passed"] + ev_s1_c2["per_item_passed"] + ev_s1_c3["per_item_passed"]
    all_s2 = ev_s2_c1["per_item_passed"] + ev_s2_c2["per_item_passed"] + ev_s2_c3["per_item_passed"]
    all_s3 = ev_s3_c1["per_item_passed"] + ev_s3_c2["per_item_passed"] + ev_s3_c3["per_item_passed"]

    contrasts = {
        "sleep_c1_vs_base_all3": paired_root_comparison(all_s1, all_base),
        "sleep_c2_vs_sleep_c1_all3": paired_root_comparison(all_s2, all_s1),
        "sleep_c3_vs_sleep_c2_all3": paired_root_comparison(all_s3, all_s2),
        "sleep_c3_vs_base_all3": paired_root_comparison(all_s3, all_base),
        "sleep_c2_vs_stacked_on_c2": paired_root_comparison(ev_s2_c2["per_item_passed"], ev_st2_c2["per_item_passed"]),
        "sleep_c2_vs_from_base_on_c1": paired_root_comparison(
            ev_s2_c1["per_item_passed"], ev_fb2_c1["per_item_passed"]
        ),
        "sleep_c3_vs_from_base_on_c1": paired_root_comparison(
            ev_s3_c1["per_item_passed"], ev_fb3_c1["per_item_passed"]
        ),
        "sleep_c3_vs_from_base_on_c3": paired_root_comparison(
            ev_s3_c3["per_item_passed"], ev_fb3_c3["per_item_passed"]
        ),
        "c1_pc_top2_cp_vs_base_zs_c2": paired_root_comparison(
            ev_c1_top2_cp_zs_c2["per_item_passed"], ev_base_c2["per_item_passed"]
        ),
        "c1_discrete_vs_base_c1": paired_root_comparison(
            ev_c1_discrete["per_item_passed"], eval_c1_arms["base"]["per_item_passed"]
        ),
    }
    holm_p = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["holm_p"] = holm_p[k]

    c1_ret_delta_s3 = ev_s3_c1["verified_pass_rate"] - ev_s1_c1["verified_pass_rate"]
    human_gate = evaluate_nancloud_promotion_gate(
        boundary=boundary,
        base_weights_sha_before=sha_before,
        base_weights_sha_after=sha_after,
        rollback_max_logit_diff=rb_s3_to_base,
        c2_to_c1_rollback_diff=max(rb_s3_to_s2, rb_s3_to_s1, rb_s2_to_s1),
        sealed_reads=registry.sealed_reads,
        root_overlap_count=reg_manifest["deduplication_and_custody"]["pairwise_root_and_fingerprint_overlaps"],
        legacy_cli_security_clean=sec_audit["passed"],
        eval_pass_rate=float(np.mean(all_s3)),
        base_pass_rate=float(np.mean(all_base)),
        retention_canary_rate=canary_s3["exact_acc"],
        c1_retention_delta=c1_ret_delta_s3,
    )

    def _macro(c1r: float, c2r: float, c3r: float) -> float:
        return round((c1r + c2r + c3r) / 3.0, 5)

    compounding_table = {
        "base": {
            "eval_c1": eval_c1_arms["base"]["verified_pass_rate"],
            "eval_c2": ev_base_c2["verified_pass_rate"],
            "eval_c3": ev_base_c3["verified_pass_rate"],
            "macro_3cycle": _macro(
                eval_c1_arms["base"]["verified_pass_rate"],
                ev_base_c2["verified_pass_rate"],
                ev_base_c3["verified_pass_rate"],
            ),
            "pooled_all3": round(float(np.mean(all_base)), 5),
            "canary": canary_base["exact_acc"],
            "mean_kl": 0.0,
        },
        "rei_sleep_c1": {
            "eval_c1": ev_s1_c1["verified_pass_rate"],
            "eval_c2": ev_s1_c2["verified_pass_rate"],
            "eval_c3": ev_s1_c3["verified_pass_rate"],
            "macro_3cycle": _macro(
                ev_s1_c1["verified_pass_rate"], ev_s1_c2["verified_pass_rate"], ev_s1_c3["verified_pass_rate"]
            ),
            "pooled_all3": round(float(np.mean(all_s1)), 5),
            "canary": canary_s1["exact_acc"],
            "mean_kl": canary_s1["mean_kl_vs_base"],
        },
        "rei_sleep_c2": {
            "eval_c1": ev_s2_c1["verified_pass_rate"],
            "eval_c2": ev_s2_c2["verified_pass_rate"],
            "eval_c3": ev_s2_c3["verified_pass_rate"],
            "macro_3cycle": _macro(
                ev_s2_c1["verified_pass_rate"], ev_s2_c2["verified_pass_rate"], ev_s2_c3["verified_pass_rate"]
            ),
            "pooled_all3": round(float(np.mean(all_s2)), 5),
            "canary": canary_s2["exact_acc"],
            "mean_kl": canary_s2["mean_kl_vs_base"],
        },
        "rei_sleep_c3": {
            "eval_c1": ev_s3_c1["verified_pass_rate"],
            "eval_c2": ev_s3_c2["verified_pass_rate"],
            "eval_c3": ev_s3_c3["verified_pass_rate"],
            "macro_3cycle": _macro(
                ev_s3_c1["verified_pass_rate"], ev_s3_c2["verified_pass_rate"], ev_s3_c3["verified_pass_rate"]
            ),
            "pooled_all3": round(float(np.mean(all_s3)), 5),
            "canary": canary_s3["exact_acc"],
            "mean_kl": canary_s3["mean_kl_vs_base"],
        },
    }

    phase3_rec = {
        "schema": "nancloud02.phase3_cycle3_and_compounding.v1",
        "mode": mode,
        "c3_specialist_train_logs": c3_train_logs,
        "c3_from_base_train_log": c3_fb_log,
        "c3_routed_eval_c3": _strip(ev_c3_routed),
        "sleep3_verify_stats": c3_verify_stats,
        "sleep3_pool_composition": {
            "c1_verified_replay": len(c1_rep_s3),
            "c2_verified_replay": len(c2_rep_s3),
            "c3_verified": len(c3_verified_buffer),
        },
        "sleep3_train_log": sleep3_log,
        "controls_evals": {
            "c3_from_base": {"eval_c1": _strip(ev_fb3_c1), "eval_c2": _strip(ev_fb3_c2), "eval_c3": _strip(ev_fb3_c3)},
        },
        "sleep3_evals": {
            "eval_c1": _strip(ev_s3_c1),
            "eval_c2": _strip(ev_s3_c2),
            "eval_c3": _strip(ev_s3_c3),
            "canary": canary_s3,
        },
        "compounding_trajectory": compounding_table,
        "paired_contrasts_holm": contrasts,
        "rollback_audit": {
            "c3_to_c2_max_logit_diff": rb_s3_to_s2,
            "c3_to_c1_max_logit_diff": rb_s3_to_s1,
            "c2_to_c1_max_logit_diff": rb_s2_to_s1,
            "c3_to_base_max_logit_diff": rb_s3_to_base,
            "base_weights_sha_before": sha_before,
            "base_weights_sha_after": sha_after,
            "base_weights_bit_identical": sha_before == sha_after,
        },
        "human_promotion_gate": human_gate,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
    }
    _write_json(out_receipts_dir / "phase3_cycle3_and_compounding.json", phase3_rec)

    prov_manifest = {
        "schema": "nancloud02.adapter_provenance_manifest.v1",
        "mode": mode,
        "base_model": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "base_weights_sha256": sha_before,
        "base_weights_bit_identical_after_run": sha_before == sha_after,
        "pass_conditioned": True,
        "rank_per_pass": bank.rank_per_pass,
        "alpha_per_pass": bank.alpha_per_pass,
        "total_params_per_adapter": bank.params_per_adapter(),
        "weights_committed_to_git": False,
        "adapters": adapter_provenance,
    }
    _write_json(out_receipts_dir / "adapter_provenance_manifest.json", prov_manifest)
    print(
        f"[NANCLOUD-02 COMPLETE] wall={phase3_rec['total_wall_seconds']}s | "
        f"base={compounding_table['base']['macro_3cycle']:.3f} -> "
        f"sleep1={compounding_table['rei_sleep_c1']['macro_3cycle']:.3f} -> "
        f"sleep2={compounding_table['rei_sleep_c2']['macro_3cycle']:.3f} -> "
        f"sleep3={compounding_table['rei_sleep_c3']['macro_3cycle']:.3f} | "
        f"rb={rb_s3_to_base}/{rb_s3_to_s2}/{rb_s3_to_s1} | gate={human_gate['lifecycle_state']}",
        flush=True,
    )
    return phase3_rec


def main() -> None:
    p = argparse.ArgumentParser(description="NANCLOUD-02 Pass-Conditioned 3-Cycle Wake/Sleep Foundry")
    p.add_argument("--mode", choices=["cpu_dry_run", "gpu_full"], default="cpu_dry_run")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--cb-examples-dir", type=Path, default=None)
    p.add_argument("--receipts-dir", type=Path, default=RECEIPTS2_DIR)
    p.add_argument("--lease-id", type=str, default="auto")
    p.add_argument("--c1-train-per-role", type=int, default=256)
    p.add_argument("--c1-eval-per-role", type=int, default=12)
    p.add_argument("--c2-train", type=int, default=256)
    p.add_argument("--c2-eval", type=int, default=36)
    p.add_argument("--c3-train", type=int, default=256)
    p.add_argument("--c3-eval", type=int, default=36)
    p.add_argument("--c1-epochs", type=int, default=2)
    p.add_argument("--c23-spec-epochs", type=int, default=3)
    p.add_argument("--sleep-epochs", type=int, default=2)
    p.add_argument("--verify-cap-per-c1-role", type=int, default=64)
    args = p.parse_args()
    run_nancloud_02_campaign(
        mode=args.mode,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        cb_examples_dir=args.cb_examples_dir,
        lease_id=args.lease_id,
        out_receipts_dir=args.receipts_dir,
        c1_train_per_role=args.c1_train_per_role,
        c1_eval_per_role=args.c1_eval_per_role,
        c2_train_total=args.c2_train,
        c2_eval_total=args.c2_eval,
        c3_train_total=args.c3_train,
        c3_eval_total=args.c3_eval,
        c1_epochs=args.c1_epochs,
        c23_spec_epochs=args.c23_spec_epochs,
        sleep_epochs=args.sleep_epochs,
        verify_cap_per_c1_role=args.verify_cap_per_c1_role,
    )


if __name__ == "__main__":
    main()
