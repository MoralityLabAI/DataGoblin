#!/usr/bin/env python3
"""NANCLOUD-01 — Unified Rei Specialist Foundry Campaign Runner (Frozen Nanbeige4.3-3B BF16).

Executes the full NANCLOUD-01 protocol (either `--mode cpu_dry_run` on MockNanbeige43 or
`--mode gpu_full` on local RTX 5080 strictly under a `vramorama run` lease):
  - Phase 0: 12-file Nanbeige4.3-3B@1839e48b SHA-256 lock, VRAMorama/commit/spill gate,
             unified harness registry build + global root deduplication + security audit,
             exact 0.0 parity vs stock NanbeigeModel, 0.0 rollback parity, BF16 LoRA backward gate.
  - Phase 1: Readout-blind 6-coda visit calibration (`cal_blind`) & empirical Nanbeige4.3 cross-pass
             transport audit (contrasted against CentiBeige 222f55b7 & 4.2 REI-META-01 0d0cf38b).
  - Phase 2: Sequential Rei adapter cultivation for all 6 specialists (`research`, `tool_execution`,
             `retrieval`, `curation`, `navigation`, `verification`), banking individual FP16
             checkpoints BEFORE combination, measuring per-adapter transport, native verifier pass
             rates, jobs/token, active params, peak memory, and latency.
  - Phase 3: Visit-aware routing qualification (`visit_aware_discrete`, `visit_aware_top2_cross_pass`,
             `visit_aware_top2_blend`) vs `fixed_base`, `fixed_best_single_dev`, `fixed_uniform_mix`,
             and `shuffled_visit_ctrl`; leave-one-expert-out marginal value; Holm-Bonferroni CIs.
  - Phase 4: Complete Rei awake/sleep consolidation (`rei_sft_consolidated_c1`, verified-only filter),
             separate Cycle-2 multi-specialist compositional learning (`rei_c2_from_base` vs
             `rei_c2_on_c1_sft`), retention canary (`RETENTION_CANARY_40` exact + KL drift),
             Cycle-1 retention, exact 0.0 base + modular rollback, and fail-closed human gate.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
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

from research.nancloud_01 import (  # noqa: E402
    ALL_ROUTER_ARMS,
    SPECIALIST_ADAPTER_NAMES,
    SPECIALIST_ROLES,
)
from research.nancloud_01.governance_and_telemetry import (  # noqa: E402
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE43_ARCH,
    RECEIPTS_DIR,
    NanCloudGovernanceBoundary,
    available_observer_telemetry_priors,
    evaluate_nancloud_promotion_gate,
    verify_nanbeige43_checkpoint,
    write_governance_and_telemetry_receipts,
)
from research.nancloud_01.harness_registry import (  # noqa: E402
    RETENTION_CANARY_40,
    RegistryItem,
    UnifiedHarnessRegistry,
    audit_nancloud_security_hygiene,
    verify_registry_item,
    verify_retention_canary,
)
from research.nancloud_01.nanbeige43_rei_engine import (  # noqa: E402
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    TARGET_LAYER_INDICES,
    TARGET_PROJECTIONS,
    MockCharTokenizer,
    MockNanbeige43,
    NanCloudAdapterBank,
    forward_two_pass_nanbeige43,
    generate_greedy_visit_aware,
    reinit_rope_float32_nb43,
    train_rei_adapter_sft,
)
from research.nancloud_01.visit_router import (  # noqa: E402
    SIX_CODA_VISIT_NAMES,
    NanCloudVisitRouter,
    SixCodaVisitCalibrator,
    compute_expert_marginal_value,
    holm_bonferroni,
    paired_root_comparison,
    test_cross_pass_transport_nb43,
)

NANCLOUD_DIR = Path(__file__).resolve().parent


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_vramorama_bin() -> str | None:
    on_path = shutil.which("vramorama")
    if on_path:
        return on_path
    fallback = (
        Path.home() / "OneDrive" / "Documents" / "GitHub" / "vramorama" / "target" / "release" / "vramorama.exe"
    )
    return str(fallback) if fallback.is_file() else None


def _run_json_cmd(cmd: list[str]) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False, shell=False)
        out = proc.stdout.strip()
        return json.loads(out) if out else {"rc": proc.returncode, "stderr": proc.stderr.strip()[:300]}
    except Exception as exc:
        return {"error": str(exc)}


def _check_vramorama_and_host_gates(expected_lease: str) -> dict[str, Any]:
    lease_env = os.environ.get("VRAMORAMA_LEASE", "").strip()
    owner_env = os.environ.get("VRAMORAMA_OWNER", "").strip()
    lease_id = lease_env if expected_lease == "auto" else expected_lease
    if not lease_id:
        raise RuntimeError("Fail-closed: VRAMORAMA_LEASE is unset; launch GPU runs strictly via `vramorama run`!")

    vbin = _find_vramorama_bin()
    leases_info: dict[str, Any] = {}
    lease_found = False
    lease_state = "unknown"
    spill_mib = 0

    if vbin:
        leases_info = _run_json_cmd([vbin, "leases", "--json"])
        for entry in leases_info.get("leases", []):
            if str(entry.get("id", "")).startswith(lease_id[:8]):
                lease_found = True
                lease_state = str(entry.get("state", "unknown")).lower()
        for sp in leases_info.get("spilled", []):
            spill_mib += int(sp.get("shared_mib", 0) or sp.get("spilled_mib", 0) or 1)

    if vbin and leases_info.get("leases") and not (lease_found and lease_state in {"holding", "admitted", "pending"}):
        raise RuntimeError(f"Fail-closed: VRAMorama lease {lease_id!r} not active ({lease_found}, {lease_state})")

    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    commit_pct = 100.0 * (vm.used + sm.used) / max(vm.total + sm.total, 1e-6)
    if commit_pct >= 92.0:
        raise RuntimeError(f"Fail-closed: host commit charge {commit_pct:.1f}% >= 92.0%")
    if spill_mib > 0:
        raise RuntimeError(f"Fail-closed: non-zero VRAM spill detected ({spill_mib} MiB)")

    return {
        "vramorama_lease_id": lease_id,
        "vramorama_owner": owner_env or "nancloud-01",
        "lease_state": lease_state if lease_found else "env_verified",
        "spill_mib": int(spill_mib),
        "host_free_ram_gib": round(vm.available / (1024**3), 2),
        "host_commit_pct": round(commit_pct, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
        "gpu_total_mib": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0
        ),
    }


def _tokenize_prompt_ids(tokenizer: Any, prompt: str, device: torch.device) -> torch.Tensor:
    add_sp = not prompt.startswith("<|im_start|>")
    ids = tokenizer.encode(prompt, add_special_tokens=add_sp)
    return torch.tensor([ids], dtype=torch.long, device=device)


def _save_adapter_fp16(bank: NanCloudAdapterBank, adapter_name: str, adapters_dir: Path) -> dict[str, Any]:
    state, digest, nbytes = bank.export_adapter_state_fp16(adapter_name)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    out_file = adapters_dir / f"{adapter_name}.pt"
    tmp = out_file.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, out_file)
    return {
        "adapter_name": adapter_name,
        "file_basename": out_file.name,
        "dtype": "float16",
        "tensor_bytes": int(nbytes),
        "tensor_mb": round(nbytes / (1024**2), 4),
        "tensor_sha256": digest,
        "file_sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        "storage_policy": "external_local_cache_not_committed_to_git",
    }


@torch.no_grad()
def _harvest_six_coda(
    model: Any,
    tokenizer: Any,
    bank: NanCloudAdapterBank,
    items: list[RegistryItem],
    pass_weights: tuple[dict[str, float], dict[str, float]],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    vecs: list[np.ndarray] = []
    for it in items:
        ids = _tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device)
        _, sc, _ = forward_two_pass_nanbeige43(
            model,
            ids,
            bank=bank,
            pass_weights=pass_weights,
            capture_six_coda=True,
            use_checkpoint=False,
            logits_to_keep=1,
            use_cache=False,
        )
        assert sc is not None
        vecs.append(sc)
    bank.rollback_to_base()
    return np.stack(vecs, axis=0)


@torch.no_grad()
def evaluate_items_policy(
    model: Any,
    tokenizer: Any,
    bank: NanCloudAdapterBank,
    items: list[RegistryItem],
    *,
    fixed_pass_weights: tuple[dict[str, float], dict[str, float]] | None = None,
    per_item_pass_weights: list[tuple[dict[str, float], dict[str, float]]] | None = None,
    max_new_tokens: int = 44,
    capture_six_coda: bool = False,
    device: torch.device,
) -> dict[str, Any]:
    """Run live greedy generation with native verifiers, measuring jobs/token, memory, latency & active params."""
    assert (fixed_pass_weights is None) ^ (per_item_pass_weights is None)
    model.eval()
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    passed_vec: list[int] = []
    exact_vec: list[int] = []
    parse_vec: list[int] = []
    latencies_ms: list[float] = []
    gen_tokens_total = 0
    prompt_tokens_total = 0
    visits_list: list[np.ndarray] = []
    per_role_pass: dict[str, list[int]] = {}
    per_adapter_pass: dict[str, list[int]] = {}
    active_params_per_item: list[int] = []
    unique_active_params_per_item: list[int] = []

    for idx, it in enumerate(items):
        pw = fixed_pass_weights if fixed_pass_weights is not None else per_item_pass_weights[idx]  # type: ignore[index]
        ap = bank.active_adapter_params(pw)
        active_params_per_item.append(ap["active_adapter_params_per_pass_mean"])
        unique_active_params_per_item.append(ap["unique_active_adapter_params"])

        ids = _tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device)
        gen = generate_greedy_visit_aware(
            model,
            tokenizer,
            bank,
            ids,
            pass_weights=pw,
            max_new_tokens=max_new_tokens,
            stop_on_json_close=True,
            capture_six_coda=capture_six_coda,
        )
        ver = verify_registry_item(it, gen["text"])
        p_int = 1 if ver.passed else 0
        passed_vec.append(p_int)
        exact_vec.append(1 if ver.exact_match else 0)
        parse_vec.append(1 if ver.parse_ok else 0)
        latencies_ms.append(float(gen["latency_ms"]))
        gen_tokens_total += int(gen["n_generated_tokens"])
        prompt_tokens_total += int(gen["n_prompt_tokens"])
        per_role_pass.setdefault(it.specialist_role, []).append(p_int)
        per_adapter_pass.setdefault(it.adapter_id, []).append(p_int)
        if capture_six_coda and gen["six_coda"] is not None:
            visits_list.append(gen["six_coda"])

    bank.rollback_to_base()
    n = len(items)
    n_passed = int(sum(passed_vec))
    total_tokens = prompt_tokens_total + gen_tokens_total
    peak_vram_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    peak_vram_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if is_cuda else 0.0
    host_rss = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)

    return {
        "n_items": n,
        "verified_passed_count": n_passed,
        "verified_pass_rate": round(n_passed / max(1, n), 5),
        "exact_match_rate": round(sum(exact_vec) / max(1, n), 5),
        "parse_ok_rate": round(sum(parse_vec) / max(1, n), 5),
        "per_item_passed": passed_vec,
        "per_role_pass_rate": {k: round(sum(v) / max(1, len(v)), 5) for k, v in sorted(per_role_pass.items())},
        "per_adapter_pass_rate": {k: round(sum(v) / max(1, len(v)), 5) for k, v in sorted(per_adapter_pass.items())},
        "tokens": {
            "prompt_tokens_total": prompt_tokens_total,
            "generated_tokens_total": gen_tokens_total,
            "total_tokens": total_tokens,
            "mean_gen_tokens_per_item": round(gen_tokens_total / max(1, n), 2),
        },
        "verified_jobs_per_ktok_generated": round(1000.0 * n_passed / max(1, gen_tokens_total), 4),
        "verified_jobs_per_mtok_total": round(1_000_000.0 * n_passed / max(1, total_tokens), 2),
        "active_parameters": {
            "mean_active_adapter_params_per_pass": (
                round(float(np.mean(active_params_per_item))) if active_params_per_item else 0
            ),
            "mean_unique_active_adapter_params": (
                round(float(np.mean(unique_active_params_per_item))) if unique_active_params_per_item else 0
            ),
            "base_model_params_frozen": int(NANBEIGE43_ARCH["total_base_params"]),
        },
        "memory": {
            "peak_vram_allocated_mib": peak_vram_alloc,
            "peak_vram_reserved_mib": peak_vram_res,
            "host_rss_mib": host_rss,
        },
        "latency": {
            "mean_ms_per_item": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
            "p95_ms_per_item": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
            "ms_per_generated_token": round(sum(latencies_ms) / max(1, gen_tokens_total), 2),
        },
        "six_coda_visits": np.stack(visits_list, axis=0) if visits_list else None,
    }


@torch.no_grad()
def evaluate_retention_canary(
    model: Any,
    tokenizer: Any,
    bank: NanCloudAdapterBank,
    pass_weights: tuple[dict[str, float], dict[str, float]],
    *,
    base_first_logits: list[torch.Tensor] | None,
    device: torch.device,
    max_items: int | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Measure general retention accuracy and first-token KL(P_base || P_arm) on RETENTION_CANARY_40."""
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
        gen = generate_greedy_visit_aware(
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
            log_p_base = torch.log(p_base)
            log_p_arm = F.log_softmax(lg, dim=-1)
            kl = float(torch.sum(p_base * (log_p_base - log_p_arm)).item())
            kls.append(max(0.0, kl))

    bank.rollback_to_base()
    summary = {
        "n_items": len(subset),
        "exact_passed": passed,
        "exact_acc": round(passed / max(1, len(subset)), 5),
        "mean_kl_vs_base": round(float(np.mean(kls)), 6) if kls else 0.0,
        "max_kl_vs_base": round(float(np.max(kls)), 6) if kls else 0.0,
    }
    return summary, logits_out


def _strip_eval_for_receipt(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k != "six_coda_visits"}


def _oof_discrete_dev_indices(
    X_p0_dev: np.ndarray,
    X_full_dev: np.ndarray,
    U_dev: np.ndarray,
    n_folds: int = 4,
) -> np.ndarray:
    n = len(X_full_dev)
    oof_idx = np.zeros(n, dtype=np.int64)
    for f in range(n_folds):
        val_mask = (np.arange(n) % n_folds) == f
        tr_mask = ~val_mask
        rf = NanCloudVisitRouter(f"oof_fold_{f}", arm_names=ALL_ROUTER_ARMS, l2_reg=4.0)
        rf.fit(X_p0_dev[tr_mask], X_full_dev[tr_mask], U_dev[tr_mask])
        oof_idx[val_mask] = rf.route_discrete_indices(X_full_dev[val_mask])
    return oof_idx


def run_nancloud_campaign(
    *,
    mode: str,
    model_dir: Path | None,
    cache_dir: Path,
    cb_examples_dir: Path | None,
    lease_id: str,
    out_receipts_dir: Path,
    train_per_role: int,
    cal_per_role: int,
    dev_per_role: int,
    eval_per_role: int,
    c2_train: int,
    c2_eval: int,
    epochs: int,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    torch.manual_seed(20261231)
    np.random.seed(20261231)
    random.seed(20261231)

    boundary = NanCloudGovernanceBoundary()
    adapters_dir = cache_dir / "adapters"
    out_receipts_dir.mkdir(parents=True, exist_ok=True)
    write_governance_and_telemetry_receipts(out_receipts_dir)

    # =========================================================================
    # PHASE 0: Registry Build, Security Audit, Checkpoint Lock, Parity & Backward Gate
    # =========================================================================
    print(f"[NANCLOUD-01 Phase 0] Building Unified Harness Adapter Registry (mode={mode})...", flush=True)
    registry = UnifiedHarnessRegistry(cb_examples_dir=cb_examples_dir, seed=20261231)
    splits = registry.build_deduplicated_splits(
        train_per_role=train_per_role,
        cal_per_role=cal_per_role,
        dev_per_role=dev_per_role,
        eval_per_role=eval_per_role,
        c2_train=c2_train,
        c2_eval=c2_eval,
    )
    reg_manifest = registry.export_manifest()
    _write_json(out_receipts_dir / "unified_registry_manifest.json", reg_manifest)

    sec_audit = audit_nancloud_security_hygiene(NANCLOUD_DIR)
    assert sec_audit["passed"], f"Security hygiene audit failed: {sec_audit['findings']}"
    _write_json(out_receipts_dir / "security_hygiene_audit.json", sec_audit)
    print(
        f"[Phase 0] Registry OK: {reg_manifest['deduplication_and_custody']['unique_roots_assigned']} unique roots, "
        f"overlaps=0, sealed_reads=0, security_clean=True",
        flush=True,
    )

    if mode == "gpu_full":
        assert model_dir is not None, "--model-dir required for gpu_full"
        chk = verify_nanbeige43_checkpoint(model_dir, verify_weight_shards=True)
        if not chk["all_files_verified"]:
            raise RuntimeError(f"Fail-closed Nanbeige4.3-3B SHA mismatch: {chk['mismatches']}")
        vram_gate = _check_vramorama_and_host_gates(lease_id)

        device = torch.device("cuda:0")
        print("[Phase 0] Loading frozen Nanbeige4.3-3B@1839e48b BF16 onto RTX 5080...", flush=True)
        t_load = time.perf_counter()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
        ).to(device)
        model.eval()
        reinit_rope_float32_nb43(model, device)
        load_secs = round(time.perf_counter() - t_load, 2)
        max_new_tok = 80
        canary_limit = None
    else:
        chk = {"all_files_verified": True, "mode": "cpu_dry_run_mock_nb43", "mismatches": []}
        vram_gate = {"mode": "cpu_dry_run", "spill_mib": 0, "gpu_vram_mib": 0}
        device = torch.device("cpu")
        t_load = time.perf_counter()
        tokenizer = MockCharTokenizer()
        model = MockNanbeige43(vocab_size=128, d=32, n_layers=6).to(device)
        model.eval()
        load_secs = round(time.perf_counter() - t_load, 2)
        max_new_tok = 10
        canary_limit = 6

    # Verify exact 0.0 logit parity vs stock `model.model` BEFORE wrapping!
    probe_ids = _tokenize_prompt_ids(tokenizer, splits["cal_blind"][0].render_prompt_text(), device)
    with torch.no_grad():
        stock_out = model.model(input_ids=probe_ids, use_cache=False)
        stock_lg = model.lm_head(stock_out.last_hidden_state[:, -1, :])
        custom_lg, probe_coda, _ = forward_two_pass_nanbeige43(
            model, probe_ids, capture_six_coda=True, logits_to_keep=1, use_cache=False
        )
    stock_vs_custom_diff = float(torch.max(torch.abs(stock_lg.float() - custom_lg.float())).item())
    assert stock_vs_custom_diff == 0.0, f"Explicit 2-pass Nanbeige4.3 mismatch: {stock_vs_custom_diff}"
    assert probe_coda is not None and probe_coda.shape[0] == 6

    # Install adapter bank & verify 0.0 rollback parity + base SHA-256 lock!
    bank = NanCloudAdapterBank(
        model,
        layer_indices=TARGET_LAYER_INDICES if mode == "gpu_full" else None,
        projections=TARGET_PROJECTIONS,
        rank=DEFAULT_LORA_RANK if mode == "gpu_full" else 4,
        alpha=DEFAULT_LORA_ALPHA if mode == "gpu_full" else 8.0,
    )
    sha_before = bank.hash_frozen_base_weights()
    bank.rollback_to_base()
    with torch.no_grad():
        wrapped_lg, _, _ = forward_two_pass_nanbeige43(
            model, probe_ids, bank=bank, pass_weights=({}, {}), logits_to_keep=1, use_cache=False
        )
    rollback_diff_p0 = float(torch.max(torch.abs(wrapped_lg.float() - stock_lg.float())).item())
    assert rollback_diff_p0 == 0.0, f"Initial rollback parity failed: {rollback_diff_p0}"

    # Verify LoRA checkpointed backward gate on multi-token completion
    bank.add_adapter("_gate_probe", seed=999)
    bank.set_active_weights({"_gate_probe": 1.0})
    bank.trainable_parameters("_gate_probe")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lg_gate, _, _ = forward_two_pass_nanbeige43(
        model,
        probe_ids,
        bank=bank,
        pass_weights=({"_gate_probe": 1.0}, {"_gate_probe": 1.0}),
        use_checkpoint=True,
        logits_to_keep=1,
        use_cache=False,
    )
    loss_gate = F.cross_entropy(lg_gate.float(), torch.tensor([10], dtype=torch.long, device=device))
    loss_gate.backward()
    bwd_peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    nonzero_b_grads = sum(
        1
        for w in bank.wrappers.values()
        if w.lora_B["_gate_probe"].grad is not None
        and float(w.lora_B["_gate_probe"].grad.abs().max().item()) > 0.0
    )
    assert nonzero_b_grads == len(bank.wrappers), f"Expected all {len(bank.wrappers)} grads, got {nonzero_b_grads}"
    bank.remove_adapter("_gate_probe")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    phase0_rec = {
        "schema": "nancloud.phase0_gates_and_parity.v1",
        "mode": mode,
        "canonical_checkpoint": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "checkpoint_lock": {
            "all_files_verified": chk["all_files_verified"],
            "mismatches": chk["mismatches"],
        },
        "vramorama_gate": vram_gate,
        "security_hygiene_passed": sec_audit["passed"],
        "registry_manifest_sha256": reg_manifest["manifest_sha256"],
        "model_load_seconds": load_secs,
        "stock_vs_explicit_2pass_max_logit_diff": stock_vs_custom_diff,
        "rollback_max_logit_diff": rollback_diff_p0,
        "base_weights_sha_before": sha_before,
        "lora_backward_gate": {
            "passed": True,
            "wrapped_modules_with_nonzero_grad": nonzero_b_grads,
            "peak_vram_allocated_mib": bwd_peak_mib,
        },
        "adapter_cost_summary": bank.cost_summary(),
    }
    _write_json(out_receipts_dir / "phase0_gates_and_parity.json", phase0_rec)
    print(
        f"[Phase 0] PASSED: stock_diff={stock_vs_custom_diff}, rb_diff={rollback_diff_p0}, "
        f"bwd_peak_vram={bwd_peak_mib} MiB, grads={nonzero_b_grads}/{len(bank.wrappers)}",
        flush=True,
    )

    # =========================================================================
    # PHASE 1: Readout-Blind 6-Coda Calibration & Nanbeige4.3 Cross-Pass Transport
    # =========================================================================
    print("[NANCLOUD-01 Phase 1] Running readout-blind 6-coda visit calibration on cal_blind...", flush=True)
    cal_items = splits["cal_blind"]
    H_cal_base = _harvest_six_coda(model, tokenizer, bank, cal_items, ({}, {}), device)
    k_pca = 8 if mode == "gpu_full" else 4
    calibrator = SixCodaVisitCalibrator(k_per_visit=k_pca)
    cal_summary = calibrator.fit_blind(H_cal_base)
    base_transport = test_cross_pass_transport_nb43(H_cal_base[:, 2, :], H_cal_base[:, 5, :], rank=k_pca)

    telemetry_priors = available_observer_telemetry_priors()
    phase1_rec = {
        "schema": "nancloud.phase1_six_coda_calibration.v1",
        "mode": mode,
        "readout_blind_fit": True,
        "n_calibration_roots": len(cal_items),
        "six_coda_visits": list(SIX_CODA_VISIT_NAMES),
        "visit_calibration": cal_summary,
        "base_cross_pass_transport_nb43": base_transport,
        "centibeige_reference_comparison": {
            "centibeige_exit_scale_ratio": telemetry_priors["centibeige"]["cross_loop_exit_scale_ratio_p1_over_p0"],
            "centibeige_polar_rot_deg": telemetry_priors["centibeige"]["cross_pass_polar_rot_deg"],
            "nb42_rei_meta_01_exit_scale_ratio": 8.90,
            "nb42_rei_meta_01_polar_rot_deg": 83.1,
            "live_nb43_exit_scale_ratio": base_transport["scale_ratio_p1_over_p0"],
            "live_nb43_polar_rot_deg": base_transport["polar_rot_mean_angle_deg"],
            "pass_geometry_assumed_invariant": False,
        },
    }
    _write_json(out_receipts_dir / "phase1_six_coda_calibration.json", phase1_rec)
    print(
        f"[Phase 1] PASSED: NB4.3 live scale_jump={base_transport['scale_ratio_p1_over_p0']}x, "
        f"rot={base_transport['polar_rot_mean_angle_deg']} deg, "
        f"transport_invariant={base_transport['transport_invariant_hypothesis_supported']}",
        flush=True,
    )

    # =========================================================================
    # PHASE 2: Sequential Rei Specialist Cultivation (6 Roles) & Individual Banking
    # =========================================================================
    print("[NANCLOUD-01 Phase 2] Cultivating 6 Rei specialist adapters sequentially & banking...", flush=True)
    train_logs: dict[str, Any] = {}
    adapter_provenance: list[dict[str, Any]] = []
    adapter_transports: dict[str, Any] = {"base": base_transport}

    for r_idx, role in enumerate(SPECIALIST_ROLES):
        aname = f"rei_{role}"
        saved_pt = adapters_dir / f"{aname}.pt"
        train_items = splits[f"train_{role}"]
        ex_pairs = [(it.render_prompt_text(), it.gold_response) for it in train_items]

        if mode == "gpu_full" and saved_pt.is_file():
            print(f"  [Phase 2] Resuming banked adapter {aname} ({saved_pt.name})", flush=True)
            st = torch.load(saved_pt, map_location="cpu", weights_only=True)
            bank.load_adapter_state_fp16(aname, st)
            tlog = {"adapter_name": aname, "resumed_from_bank": saved_pt.name, "n_examples": len(ex_pairs)}
        else:
            bank.add_adapter(aname, seed=100 + r_idx * 101)
            tlog = train_rei_adapter_sft(
                model,
                tokenizer,
                bank,
                aname,
                ex_pairs,
                epochs=epochs,
                grad_accum=4 if mode == "gpu_full" else 2,
                lr=3e-4,
                weight_decay=0.01,
                seed=100 + r_idx * 101,
                device=device,
            )
            print(
                f"  Trained {aname:20s} | ex={tlog['n_examples']} | loss {tlog['loss_initial_mean']:.4f} -> "
                f"{tlog['loss_final_mean']:.4f} | peak={tlog['peak_vram_allocated_mib']} MiB "
                f"| t={tlog['elapsed_seconds']}s",
                flush=True,
            )
        train_logs[aname] = tlog
        adapter_provenance.append(_save_adapter_fp16(bank, aname, adapters_dir))

        H_cal_a = _harvest_six_coda(model, tokenizer, bank, cal_items, ({aname: 1.0}, {aname: 1.0}), device)
        adapter_transports[aname] = test_cross_pass_transport_nb43(H_cal_a[:, 2, :], H_cal_a[:, 5, :], rank=k_pca)

    # Verify 0.0 rollback & base SHA-256 after all 6 specialists are banked!
    bank.rollback_to_base()
    with torch.no_grad():
        post_p2_lg, _, _ = forward_two_pass_nanbeige43(
            model, probe_ids, bank=bank, pass_weights=({}, {}), logits_to_keep=1, use_cache=False
        )
    rb_diff_p2 = float(torch.max(torch.abs(post_p2_lg.float() - stock_lg.float())).item())
    sha_p2 = bank.hash_frozen_base_weights()
    assert rb_diff_p2 == 0.0 and sha_p2 == sha_before

    # Evaluate base + all 6 individual specialists on `dev_routing` and `eval_confirm`
    print("[Phase 2] Evaluating frozen base + 6 banked Rei specialists on dev_routing & eval_confirm...", flush=True)
    dev_items = splits["dev_routing"]
    eval_items = splits["eval_confirm"]
    dev_evals: dict[str, dict[str, Any]] = {}
    ev_evals: dict[str, dict[str, Any]] = {}

    for arm in ALL_ROUTER_ARMS:
        pw = ({}, {}) if arm == "base" else ({arm: 1.0}, {arm: 1.0})
        cap = arm == "base"
        dev_evals[arm] = evaluate_items_policy(
            model,
            tokenizer,
            bank,
            dev_items,
            fixed_pass_weights=pw,
            max_new_tokens=max_new_tok,
            capture_six_coda=cap,
            device=device,
        )
        ev_evals[arm] = evaluate_items_policy(
            model,
            tokenizer,
            bank,
            eval_items,
            fixed_pass_weights=pw,
            max_new_tokens=max_new_tok,
            capture_six_coda=cap,
            device=device,
        )
        print(
            f"  Arm {arm:20s} | dev={dev_evals[arm]['verified_pass_rate']:.3f} | "
            f"eval={ev_evals[arm]['verified_pass_rate']:.3f} "
            f"(jobs/ktok_gen={ev_evals[arm]['verified_jobs_per_ktok_generated']:.2f}, "
            f"lat={ev_evals[arm]['latency']['mean_ms_per_item']:.1f}ms) | "
            f"roles={ev_evals[arm]['per_role_pass_rate']}",
            flush=True,
        )

    # Retention canary baseline on frozen base
    canary_base, base_canary_logits = evaluate_retention_canary(
        model, tokenizer, bank, ({}, {}), base_first_logits=None, device=device, max_items=canary_limit
    )
    print(
        f"  [Canary] frozen base: {canary_base['exact_passed']}/{canary_base['n_items']} "
        f"({canary_base['exact_acc']:.3f})",
        flush=True,
    )

    phase2_rec = {
        "schema": "nancloud.phase2_specialist_bank.v1",
        "mode": mode,
        "base_weights_bit_identical": sha_p2 == sha_before,
        "post_train_rollback_max_logit_diff": rb_diff_p2,
        "adapter_training_logs": train_logs,
        "cross_pass_transport_by_adapter": adapter_transports,
        "dev_routing_individual_arms": {a: _strip_eval_for_receipt(dev_evals[a]) for a in ALL_ROUTER_ARMS},
        "eval_confirm_individual_arms": {a: _strip_eval_for_receipt(ev_evals[a]) for a in ALL_ROUTER_ARMS},
        "retention_canary_base": canary_base,
    }
    _write_json(out_receipts_dir / "phase2_specialist_bank.json", phase2_rec)

    # =========================================================================
    # PHASE 3: Visit-Aware Routing Qualification (Discrete -> Top-2 Cross-Pass)
    #          + Fixed-Best & Uniform-Mixture Controls + Expert Marginal Value
    # =========================================================================
    print("[NANCLOUD-01 Phase 3] Qualifying visit-aware discrete & top-2 cross-pass routing...", flush=True)
    H_dev_base = dev_evals["base"]["six_coda_visits"]
    H_ev_base = ev_evals["base"]["six_coda_visits"]
    assert H_dev_base is not None and H_ev_base is not None

    X_p0_dev = calibrator.transform(H_dev_base, visit_indices=(0, 1, 2))
    X_full_dev = calibrator.transform(H_dev_base, visit_indices=(0, 1, 2, 3, 4, 5))
    X_p0_ev = calibrator.transform(H_ev_base, visit_indices=(0, 1, 2))
    X_full_ev = calibrator.transform(H_ev_base, visit_indices=(0, 1, 2, 3, 4, 5))

    U_dev = np.stack([dev_evals[a]["per_item_passed"] for a in ALL_ROUTER_ARMS], axis=1).astype(np.float64)
    U_ev = np.stack([ev_evals[a]["per_item_passed"] for a in ALL_ROUTER_ARMS], axis=1).astype(np.float64)

    router = NanCloudVisitRouter(
        "nancloud_visit_router", arm_names=ALL_ROUTER_ARMS, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35
    )
    router_fit_log = router.fit(X_p0_dev, X_full_dev, U_dev)

    rng_np = np.random.default_rng(20261231)
    perm_dev = rng_np.permutation(len(X_full_dev))
    shuf_router = NanCloudVisitRouter("shuffled_visit_ctrl", arm_names=ALL_ROUTER_ARMS, l2_reg=4.0, max_weight_norm=4.0)
    shuf_router.fit(X_p0_dev[perm_dev], X_full_dev[perm_dev], U_dev)

    # Control 1: Fixed-Best single specialist selected strictly on `dev_routing`
    best_single_dev = max(
        ALL_ROUTER_ARMS,
        key=lambda a: (dev_evals[a]["verified_pass_rate"], dev_evals[a]["exact_match_rate"]),
    )

    # Control 2: Fixed Uniform-Mixture across all 6 banked specialists
    unif_w = {a: 1.0 / len(SPECIALIST_ADAPTER_NAMES) for a in SPECIALIST_ADAPTER_NAMES}
    ev_uniform = evaluate_items_policy(
        model,
        tokenizer,
        bank,
        eval_items,
        fixed_pass_weights=(unif_w, unif_w),
        max_new_tokens=max_new_tok,
        device=device,
    )

    # Policy 1: Visit-aware Discrete Routing (live execution on eval_confirm)
    disc_pw = router.route_discrete(X_full_ev)
    disc_idx = router.route_discrete_indices(X_full_ev)
    ev_discrete = evaluate_items_policy(
        model, tokenizer, bank, eval_items, per_item_pass_weights=disc_pw, max_new_tokens=max_new_tok, device=device
    )

    # Policy 2: Visit-aware Top-2 Cross-Pass Composition (Pass-0 specialist -> Pass-1 specialist!)
    top2_cp_pw, top2_cp_pairs = router.route_top2_cross_pass(
        X_p0_ev, X_full_ev, always_pair_distinct=False, close_margin_threshold=0.25
    )
    ev_top2_cross_pass = evaluate_items_policy(
        model, tokenizer, bank, eval_items, per_item_pass_weights=top2_cp_pw, max_new_tokens=max_new_tok, device=device
    )

    # Policy 3: Visit-aware Top-2 Sparse Blend control (<= 2 active adapters in same pass)
    top2_blend_pw = router.route_top2_blend(X_full_ev)
    ev_top2_blend = evaluate_items_policy(
        model,
        tokenizer,
        bank,
        eval_items,
        per_item_pass_weights=top2_blend_pw,
        max_new_tokens=max_new_tok,
        device=device,
    )

    # Control 3: Shuffled-visit null control
    shuf_pw = shuf_router.route_discrete(X_full_ev)
    ev_shuffled = evaluate_items_policy(
        model, tokenizer, bank, eval_items, per_item_pass_weights=shuf_pw, max_new_tokens=max_new_tok, device=device
    )

    # Oracle ceiling across the 7 single arms (explicitly labeled ceiling, NEVER a deployable policy!)
    oracle_any_single = U_ev.max(axis=1)

    policies_p3: dict[str, dict[str, Any]] = {
        "fixed_base": ev_evals["base"],
        "fixed_best_single_dev": ev_evals[best_single_dev],
        "fixed_uniform_mix": ev_uniform,
        "visit_aware_discrete": ev_discrete,
        "visit_aware_top2_cross_pass": ev_top2_cross_pass,
        "visit_aware_top2_blend": ev_top2_blend,
        "shuffled_visit_ctrl": ev_shuffled,
    }
    for pname, pev in policies_p3.items():
        print(
            f"  [Routing] {pname:28s} | pass={pev['verified_pass_rate']:.3f} "
            f"({pev['verified_passed_count']}/{pev['n_items']}) "
            f"| jobs/ktok={pev['verified_jobs_per_ktok_generated']:.2f} "
            f"| active_p={pev['active_parameters']['mean_unique_active_adapter_params']:,} "
            f"| lat={pev['latency']['mean_ms_per_item']:.1f}ms",
            flush=True,
        )

    # Leave-one-expert-out marginal value across all 6 specialists
    marginal_val = compute_expert_marginal_value(
        X_p0_dev, X_full_dev, U_dev, X_full_ev, U_ev, arm_names=ALL_ROUTER_ARMS
    )

    p_base = ev_evals["base"]["per_item_passed"]
    p_best = ev_evals[best_single_dev]["per_item_passed"]
    p_unif = ev_uniform["per_item_passed"]
    p_disc = ev_discrete["per_item_passed"]
    p_cp = ev_top2_cross_pass["per_item_passed"]
    p_blend = ev_top2_blend["per_item_passed"]
    p_shuf = ev_shuffled["per_item_passed"]

    contrasts_p3 = {
        "discrete_vs_base": paired_root_comparison(p_disc, p_base),
        "discrete_vs_fixed_best": paired_root_comparison(p_disc, p_best),
        "discrete_vs_uniform_mix": paired_root_comparison(p_disc, p_unif),
        "discrete_vs_shuffled": paired_root_comparison(p_disc, p_shuf),
        "top2_cross_pass_vs_base": paired_root_comparison(p_cp, p_base),
        "top2_cross_pass_vs_discrete": paired_root_comparison(p_cp, p_disc),
        "top2_cross_pass_vs_uniform_mix": paired_root_comparison(p_cp, p_unif),
        "top2_cross_pass_vs_top2_blend": paired_root_comparison(p_cp, p_blend),
    }
    holm_p3 = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts_p3.items()})
    for k in contrasts_p3:
        contrasts_p3[k]["holm_p"] = holm_p3[k]

    distinct_pair_count = sum(1 for a0, a1 in top2_cp_pairs if a0 != a1)
    phase3_rec = {
        "schema": "nancloud.phase3_visit_routing.v1",
        "mode": mode,
        "best_single_arm_on_dev": best_single_dev,
        "router_fit_log": router_fit_log,
        "discrete_selection_counts": {a: int(np.sum(disc_idx == j)) for j, a in enumerate(ALL_ROUTER_ARMS)},
        "top2_cross_pass_distinct_pair_count": distinct_pair_count,
        "top2_cross_pass_sample_pairs": [list(p) for p in top2_cp_pairs[:12]],
        "eval_confirm_policies": {k: _strip_eval_for_receipt(v) for k, v in policies_p3.items()},
        "oracle_ceiling_any_single_arm_not_a_policy": {
            "verified_pass_rate": round(float(oracle_any_single.mean()), 5),
            "passed_count": int(oracle_any_single.sum()),
            "n_items": len(eval_items),
        },
        "expert_marginal_value": marginal_val,
        "paired_contrasts_eval_confirm": contrasts_p3,
    }
    _write_json(out_receipts_dir / "phase3_visit_routing.json", phase3_rec)

    # =========================================================================
    # PHASE 4: Complete Rei Awake/Sleep Cycle (Verified-Only Consolidation ->
    #          Cycle-2 Multi-Specialist Compositional Learning -> Retention & Rollback)
    # =========================================================================
    print("[NANCLOUD-01 Phase 4] Running Rei verified-only consolidation & Cycle-2 compositional cycle...", flush=True)
    # 4A. Verified-Only Consolidation Pool (strictly filtering by independent native verifiers!)
    oof_idx = _oof_discrete_dev_indices(X_p0_dev, X_full_dev, U_dev, n_folds=4)
    qual_examples: list[tuple[str, str]] = []
    dev_oof_qual = 0
    for i, it in enumerate(dev_items):
        chosen_arm = ALL_ROUTER_ARMS[int(oof_idx[i])]
        if dev_evals[chosen_arm]["per_item_passed"][i] == 1:
            dev_oof_qual += 1
            qual_examples.append((it.render_prompt_text(), it.gold_response))

    # Also filter specialist training splits through each specialist's native verifier!
    train_qual_counts: dict[str, dict[str, int]] = {}
    for role in SPECIALIST_ROLES:
        aname = f"rei_{role}"
        t_items = splits[f"train_{role}"]
        t_ev = evaluate_items_policy(
            model,
            tokenizer,
            bank,
            t_items,
            fixed_pass_weights=({aname: 1.0}, {aname: 1.0}),
            max_new_tokens=max_new_tok,
            device=device,
        )
        q_cnt = 0
        for i, it in enumerate(t_items):
            if t_ev["per_item_passed"][i] == 1:
                q_cnt += 1
                qual_examples.append((it.render_prompt_text(), it.gold_response))
        train_qual_counts[role] = {"qualified": q_cnt, "rejected": len(t_items) - q_cnt, "total": len(t_items)}

    # Guard for CPU mock dry-run where random weights may pass 0 items: record honestly and still exercise trainer!
    consolidation_filter_fallback_mock = False
    if len(qual_examples) == 0:
        if mode == "gpu_full":
            raise RuntimeError("Fail-closed: 0 native-verifier-qualified episodes for consolidation on GPU!")
        consolidation_filter_fallback_mock = True
        qual_examples = [(it.render_prompt_text(), it.gold_response) for it in dev_items[:6]]

    print(
        f"  [Consolidation] dev_oof_qualified={dev_oof_qual}/{len(dev_items)}, "
        f"train_verified={train_qual_counts}, total_qualified_episodes={len(qual_examples)}",
        flush=True,
    )

    bank.add_adapter("rei_sft_consolidated_c1", seed=404)
    c1_sft_log = train_rei_adapter_sft(
        model,
        tokenizer,
        bank,
        "rei_sft_consolidated_c1",
        qual_examples,
        epochs=max(2, epochs - 2),
        grad_accum=6 if mode == "gpu_full" else 2,
        lr=3e-4,
        weight_decay=0.01,
        seed=404,
        device=device,
    )
    adapter_provenance.append(_save_adapter_fp16(bank, "rei_sft_consolidated_c1", adapters_dir))
    H_cal_sft = _harvest_six_coda(
        model, tokenizer, bank, cal_items, ({"rei_sft_consolidated_c1": 1.0}, {"rei_sft_consolidated_c1": 1.0}), device
    )
    sft_transport = test_cross_pass_transport_nb43(H_cal_sft[:, 2, :], H_cal_sft[:, 5, :], rank=k_pca)

    ev_c1_sft_on_c1 = evaluate_items_policy(
        model,
        tokenizer,
        bank,
        eval_items,
        fixed_pass_weights=({"rei_sft_consolidated_c1": 1.0}, {"rei_sft_consolidated_c1": 1.0}),
        max_new_tokens=max_new_tok,
        device=device,
    )
    canary_c1_sft, _ = evaluate_retention_canary(
        model,
        tokenizer,
        bank,
        ({"rei_sft_consolidated_c1": 1.0}, {"rei_sft_consolidated_c1": 1.0}),
        base_first_logits=base_canary_logits,
        device=device,
        max_items=canary_limit,
    )
    print(
        f"  [C1 SFT Consolidated] eval_confirm={ev_c1_sft_on_c1['verified_pass_rate']:.3f} | "
        f"canary={canary_c1_sft['exact_acc']:.3f} (KL={canary_c1_sft['mean_kl_vs_base']:.5f})",
        flush=True,
    )

    # 4B. Separate Cycle-2 Multi-Specialist Compositional Learning (`train_c2` -> `eval_c2`)
    train_c2 = splits["train_c2"]
    eval_c2 = splits["eval_c2"]
    c2_pairs = [(it.render_prompt_text(), it.gold_response) for it in train_c2]

    bank.add_adapter("rei_c2_from_base", seed=505)
    c2_from_base_log = train_rei_adapter_sft(
        model,
        tokenizer,
        bank,
        "rei_c2_from_base",
        c2_pairs,
        active_frozen_base_adapters={},
        epochs=epochs,
        grad_accum=4 if mode == "gpu_full" else 2,
        lr=3e-4,
        weight_decay=0.01,
        seed=505,
        device=device,
    )
    adapter_provenance.append(_save_adapter_fp16(bank, "rei_c2_from_base", adapters_dir))

    bank.add_adapter("rei_c2_on_c1_sft", seed=606)
    c2_on_c1_log = train_rei_adapter_sft(
        model,
        tokenizer,
        bank,
        "rei_c2_on_c1_sft",
        c2_pairs,
        active_frozen_base_adapters={"rei_sft_consolidated_c1": 1.0},
        epochs=epochs,
        grad_accum=4 if mode == "gpu_full" else 2,
        lr=3e-4,
        weight_decay=0.01,
        seed=606,
        device=device,
    )
    adapter_provenance.append(_save_adapter_fp16(bank, "rei_c2_on_c1_sft", adapters_dir))

    # Evaluate Cycle-1 Retention on `eval_confirm`
    c1_w = {"rei_sft_consolidated_c1": 1.0}
    c2b_w = {"rei_c2_from_base": 1.0}
    c1c2_w = {"rei_sft_consolidated_c1": 1.0, "rei_c2_on_c1_sft": 1.0}
    ev_c2_base_on_c1 = evaluate_items_policy(
        model, tokenizer, bank, eval_items, fixed_pass_weights=(c2b_w, c2b_w), max_new_tokens=max_new_tok, device=device
    )
    ev_c1_plus_c2_on_c1 = evaluate_items_policy(
        model,
        tokenizer,
        bank,
        eval_items,
        fixed_pass_weights=(c1c2_w, c1c2_w),
        max_new_tokens=max_new_tok,
        device=device,
    )
    canary_c1c2, _ = evaluate_retention_canary(
        model,
        tokenizer,
        bank,
        (c1c2_w, c1c2_w),
        base_first_logits=base_canary_logits,
        device=device,
        max_items=canary_limit,
    )

    # Evaluate Zero-Shot & Trained Cycle-2 on `eval_c2` (including Top-2 Cross-Pass routing!)
    ev_base_c2 = evaluate_items_policy(
        model,
        tokenizer,
        bank,
        eval_c2,
        fixed_pass_weights=({}, {}),
        max_new_tokens=max_new_tok,
        capture_six_coda=True,
        device=device,
    )
    H_c2_base = ev_base_c2["six_coda_visits"]
    assert H_c2_base is not None
    X_p0_c2 = calibrator.transform(H_c2_base, visit_indices=(0, 1, 2))
    X_full_c2 = calibrator.transform(H_c2_base, visit_indices=(0, 1, 2, 3, 4, 5))

    c2_top2_pw, c2_top2_pairs = router.route_top2_cross_pass(X_p0_c2, X_full_c2, always_pair_distinct=True)
    ev_top2_cp_zeroshot_c2 = evaluate_items_policy(
        model, tokenizer, bank, eval_c2, per_item_pass_weights=c2_top2_pw, max_new_tokens=max_new_tok, device=device
    )
    ev_c1_sft_zeroshot_c2 = evaluate_items_policy(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=(c1_w, c1_w), max_new_tokens=max_new_tok, device=device
    )
    ev_c2_base_on_c2 = evaluate_items_policy(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=(c2b_w, c2b_w), max_new_tokens=max_new_tok, device=device
    )
    ev_c1_plus_c2_on_c2 = evaluate_items_policy(
        model, tokenizer, bank, eval_c2, fixed_pass_weights=(c1c2_w, c1c2_w), max_new_tokens=max_new_tok, device=device
    )

    # 4C. Exact 0.0 Base Rollback + Cycle-2 -> Cycle-1 Modular Rollback + Human Promotion Gate
    bank.rollback_to_base()
    with torch.no_grad():
        final_rb_lg, _, _ = forward_two_pass_nanbeige43(
            model, probe_ids, bank=bank, pass_weights=({}, {}), logits_to_keep=1, use_cache=False
        )
    final_rb_diff = float(torch.max(torch.abs(final_rb_lg.float() - stock_lg.float())).item())
    sha_after = bank.hash_frozen_base_weights()
    assert final_rb_diff == 0.0 and sha_after == sha_before

    with torch.no_grad():
        c1_only_lg, _, _ = forward_two_pass_nanbeige43(
            model,
            probe_ids,
            bank=bank,
            pass_weights=({"rei_sft_consolidated_c1": 1.0}, {"rei_sft_consolidated_c1": 1.0}),
            logits_to_keep=1,
            use_cache=False,
        )
        c1_rb_from_c2_lg, _, _ = forward_two_pass_nanbeige43(
            model,
            probe_ids,
            bank=bank,
            pass_weights=(
                {"rei_sft_consolidated_c1": 1.0, "rei_c2_on_c1_sft": 0.0},
                {"rei_sft_consolidated_c1": 1.0, "rei_c2_on_c1_sft": 0.0},
            ),
            logits_to_keep=1,
            use_cache=False,
        )
    c2_to_c1_rb_diff = float(torch.max(torch.abs(c1_only_lg.float() - c1_rb_from_c2_lg.float())).item())
    bank.rollback_to_base()

    c1_ret_delta = ev_c1_plus_c2_on_c1["verified_pass_rate"] - ev_c1_sft_on_c1["verified_pass_rate"]
    best_c1_eval_rate = max(
        ev_discrete["verified_pass_rate"],
        ev_top2_cross_pass["verified_pass_rate"],
        ev_c1_sft_on_c1["verified_pass_rate"],
    )
    human_gate = evaluate_nancloud_promotion_gate(
        boundary=boundary,
        base_weights_sha_before=sha_before,
        base_weights_sha_after=sha_after,
        rollback_max_logit_diff=final_rb_diff,
        c2_to_c1_rollback_diff=c2_to_c1_rb_diff,
        sealed_reads=registry.sealed_reads,
        root_overlap_count=reg_manifest["deduplication_and_custody"]["pairwise_root_and_fingerprint_overlaps"],
        legacy_cli_security_clean=sec_audit["passed"],
        eval_pass_rate=best_c1_eval_rate,
        base_pass_rate=ev_evals["base"]["verified_pass_rate"],
        retention_canary_rate=canary_c1_sft["exact_acc"],
        c1_retention_delta=c1_ret_delta,
    )

    p_c1sft = ev_c1_sft_on_c1["per_item_passed"]
    p_c1c2_c1 = ev_c1_plus_c2_on_c1["per_item_passed"]
    p_c2b_c1 = ev_c2_base_on_c1["per_item_passed"]
    p_b_c2 = ev_base_c2["per_item_passed"]
    p_cp_c2 = ev_top2_cp_zeroshot_c2["per_item_passed"]
    p_sft_c2 = ev_c1_sft_zeroshot_c2["per_item_passed"]
    p_c1c2_c2 = ev_c1_plus_c2_on_c2["per_item_passed"]
    p_c2b_c2 = ev_c2_base_on_c2["per_item_passed"]

    contrasts_p4 = {
        "c1_sft_vs_base_on_c1": paired_root_comparison(p_c1sft, p_base),
        "c1_sft_vs_discrete_on_c1": paired_root_comparison(p_c1sft, p_disc),
        "c1_ret_c1c2_vs_c1_sft": paired_root_comparison(p_c1c2_c1, p_c1sft),
        "c1_ret_c1c2_vs_base_c2": paired_root_comparison(p_c1c2_c1, p_c2b_c1),
        "c2_zeroshot_top2_cp_vs_base": paired_root_comparison(p_cp_c2, p_b_c2),
        "c2_zeroshot_c1_sft_vs_base": paired_root_comparison(p_sft_c2, p_b_c2),
        "c2_trained_c1c2_vs_base_c2": paired_root_comparison(p_c1c2_c2, p_c2b_c2),
    }
    holm_p4 = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts_p4.items()})
    for k in contrasts_p4:
        contrasts_p4[k]["holm_p"] = holm_p4[k]

    phase4_rec = {
        "schema": "nancloud.phase4_consolidation_and_cycle2.v1",
        "mode": mode,
        "consolidation_verified_only": True,
        "consolidation_mock_fallback_used": consolidation_filter_fallback_mock,
        "consolidation_yield": {
            "dev_oof_qualified": dev_oof_qual,
            "dev_total": len(dev_items),
            "train_specialist_verified": train_qual_counts,
            "total_qualified_episodes": len(qual_examples),
        },
        "training_logs": {
            "rei_sft_consolidated_c1": c1_sft_log,
            "rei_c2_from_base": c2_from_base_log,
            "rei_c2_on_c1_sft": c2_on_c1_log,
        },
        "consolidated_c1_cross_pass_transport": sft_transport,
        "cycle1_retention_eval_confirm": {
            "base": _strip_eval_for_receipt(ev_evals["base"]),
            "visit_aware_discrete": _strip_eval_for_receipt(ev_discrete),
            "visit_aware_top2_cross_pass": _strip_eval_for_receipt(ev_top2_cross_pass),
            "rei_sft_consolidated_c1": _strip_eval_for_receipt(ev_c1_sft_on_c1),
            "base_plus_c2_from_base": _strip_eval_for_receipt(ev_c2_base_on_c1),
            "c1_sft_plus_c2_delta": _strip_eval_for_receipt(ev_c1_plus_c2_on_c1),
        },
        "cycle2_compositional_eval_c2": {
            "base_zeroshot": _strip_eval_for_receipt(ev_base_c2),
            "top2_cross_pass_zeroshot": _strip_eval_for_receipt(ev_top2_cp_zeroshot_c2),
            "top2_cross_pass_sample_pairs": [list(p) for p in c2_top2_pairs[:12]],
            "c1_sft_zeroshot": _strip_eval_for_receipt(ev_c1_sft_zeroshot_c2),
            "base_plus_c2_from_base": _strip_eval_for_receipt(ev_c2_base_on_c2),
            "c1_sft_plus_c2_delta": _strip_eval_for_receipt(ev_c1_plus_c2_on_c2),
        },
        "retention_canary_summary": {
            "base": canary_base,
            "rei_sft_consolidated_c1": canary_c1_sft,
            "c1_sft_plus_c2_delta": canary_c1c2,
        },
        "paired_contrasts": contrasts_p4,
        "base_weights_sha_before": sha_before,
        "base_weights_sha_after": sha_after,
        "base_weights_bit_identical": sha_before == sha_after,
        "final_rollback_max_logit_diff": final_rb_diff,
        "cycle2_to_cycle1_modular_rollback_max_logit_diff": c2_to_c1_rb_diff,
        "human_promotion_gate": human_gate,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
    }
    _write_json(out_receipts_dir / "phase4_consolidation_and_cycle2.json", phase4_rec)

    prov_manifest = {
        "schema": "nancloud.adapter_provenance_manifest.v1",
        "mode": mode,
        "base_model": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "base_weights_sha256": sha_before,
        "base_weights_bit_identical_after_run": sha_before == sha_after,
        "adapter_rank": bank.rank,
        "adapter_alpha": bank.alpha,
        "layer_indices": list(bank.layer_indices),
        "target_projections": list(bank.projections),
        "weights_committed_to_git": False,
        "adapters": adapter_provenance,
    }
    _write_json(out_receipts_dir / "adapter_provenance_manifest.json", prov_manifest)
    print(
        f"[NANCLOUD-01 COMPLETE] wall={phase4_rec['total_wall_seconds']}s | "
        f"base_identical={sha_before == sha_after} | rb_diff={final_rb_diff} | "
        f"c2_to_c1_rb={c2_to_c1_rb_diff} | gate={human_gate['lifecycle_state']} "
        f"(human_approved={human_gate['human_approved']})",
        flush=True,
    )
    return phase4_rec


def main() -> None:
    p = argparse.ArgumentParser(description="NANCLOUD-01 Unified Rei Specialist Foundry Runner")
    p.add_argument("--mode", choices=["cpu_dry_run", "gpu_full"], default="cpu_dry_run")
    p.add_argument("--model-dir", type=Path, default=None, help="Verified Nanbeige4.3-3B@1839e48b directory.")
    p.add_argument("--cache-dir", type=Path, required=True, help="External cache dir for FP16 specialist adapters.")
    p.add_argument("--cb-examples-dir", type=Path, default=None, help="Lint-clean cb_examples_v1 directory.")
    p.add_argument("--receipts-dir", type=Path, default=RECEIPTS_DIR)
    p.add_argument("--lease-id", type=str, default="auto")
    p.add_argument("--train-per-role", type=int, default=32)
    p.add_argument("--cal-per-role", type=int, default=6)
    p.add_argument("--dev-per-role", type=int, default=6)
    p.add_argument("--eval-per-role", type=int, default=8)
    p.add_argument("--c2-train", type=int, default=24)
    p.add_argument("--c2-eval", type=int, default=18)
    p.add_argument("--epochs", type=int, default=6)
    args = p.parse_args()
    run_nancloud_campaign(
        mode=args.mode,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        cb_examples_dir=args.cb_examples_dir,
        lease_id=args.lease_id,
        out_receipts_dir=args.receipts_dir,
        train_per_role=args.train_per_role,
        cal_per_role=args.cal_per_role,
        dev_per_role=args.dev_per_role,
        eval_per_role=args.eval_per_role,
        c2_train=args.c2_train,
        c2_eval=args.c2_eval,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
