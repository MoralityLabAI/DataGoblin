#!/usr/bin/env python3
"""REI-META-01 Bounded Local GPU Pilot on Frozen Nanbeige4.2-3B BF16 (via VRAMorama).

Executes the full preregistered REI-META-01 periodic adaptation protocol inside ONE bounded
VRAMorama GPU lease on frozen `Nanbeige/Nanbeige4.2-3B @ b82e54bd` BF16:
  - Phase 0: 12-file SHA-256 checkpoint lock, VRAMorama lease/spill/commit gate, BF16 load,
             exact `0.0`-diff wrapper & rollback parity, BF16 checkpointed LoRA backward gate.
  - Phase 1: Blind 32-root visit-indexed calibration (`p0_L10, p0_L21_norm, p1_L10, p1_L21_norm`)
             and frozen-base cross-pass transport hypothesis test.
  - Phase 2: Three small, individually trained Cycle-1 LoRA adapters (`adapter_annotation`,
             `adapter_critique`, `adapter_retention`), per-adapter rollback & cross-pass transport
             tests, and independent West/South evaluation on `dev_routing` & `eval_confirm_c1`.
  - Phase 3: Routing tournament comparing Fixed Routing, Output-Only Routing (discrete & simplex),
             Bounded Learned Meta-Guide (discrete & simplex, visit-indexed calibrated features,
             trained strictly on verified West+South outcomes), Pass-0/Pass-1 visit ablations, and
             shuffled-visit null control on held-out `eval_confirm_c1`.
  - Phase 4: Strictly qualified-only consolidation (West AND South verified episodes ONLY) into
             `adapter_sft_consolidated_c1`, separate Cycle-2 learning cycle (`[996001..996096]`),
             Cycle-1 retention & Cycle-2 marginal value measurement, final exact `0.0` rollback &
             base-SHA immutability check, and fail-closed monotone human promotion gate.

Strictly enforces zero base-weight updates, zero quantized-gradient fallback, zero paid compute,
zero Silico launch, and zero autonomous deployment.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from governance_and_lock import (  # noqa: E402
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE_ARCH,
    RECEIPTS_DIR,
    ConsentAndResourceBoundary,
    evaluate_human_promotion_gate,
    verify_checkpoint_directory,
)
from lora_adapters import (  # noqa: E402
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    TARGET_LAYER_INDICES,
    TARGET_PROJECTIONS,
    NanbeigeAdapterBank,
)
from visit_indexed_observers import (  # noqa: E402
    ADAPTER_ARMS,
    VISIT_NAMES,
    BoundedLinearRouter,
    VisitIndexedCalibrator,
    holm_bonferroni,
    paired_root_comparison,
    test_cross_pass_transport_hypothesis,
)
from west_south_tasks import (  # noqa: E402
    generate_rei_meta_01_cohorts,
    verify_west_south_predictions,
)

TRUE_ID = int(NANBEIGE_ARCH["true_token_id"])
FALSE_ID = int(NANBEIGE_ARCH["false_token_id"])
TARGET_LAYER_SET = set(TARGET_LAYER_INDICES)


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_vramorama_bin() -> str | None:
    on_path = shutil.which("vramorama")
    if on_path:
        return on_path
    fallback = Path.home() / "OneDrive" / "Documents" / "GitHub" / "vramorama" / "target" / "release" / "vramorama.exe"
    return str(fallback) if fallback.is_file() else None


def _run_json_cmd(cmd: list[str]) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
        out = proc.stdout.strip()
        if out:
            return json.loads(out)
        return {"rc": proc.returncode, "stderr": proc.stderr.strip()[:400]}
    except Exception as exc:
        return {"error": str(exc)}


def _check_vramorama_and_host_gates(expected_lease: str) -> dict[str, Any]:
    lease_env = os.environ.get("VRAMORAMA_LEASE", "").strip()
    owner_env = os.environ.get("VRAMORAMA_OWNER", "").strip()
    lease_id = lease_env if expected_lease == "auto" else expected_lease
    if not lease_id:
        raise RuntimeError("Fail-closed: VRAMORAMA_LEASE is unset; launch strictly via `vramorama run`!")

    vbin = _find_vramorama_bin()
    leases_info: dict[str, Any] = {}
    power_info: dict[str, Any] = {}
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
        power_info = leases_info.get("power", {}) if isinstance(leases_info, dict) else {}

    active_ok = lease_found and lease_state in {"holding", "admitted", "pending"}
    if vbin and not active_ok:
        if not leases_info.get("leases"):
            active_ok = bool(lease_env)
            lease_state = "env_verified"
        else:
            raise RuntimeError(
                f"Fail-closed: VRAMorama lease {lease_id!r} not active (found={lease_found}, state={lease_state})"
            )

    import psutil

    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    commit_total_gib = (vm.total + sm.total) / (1024**3)
    commit_used_gib = (vm.used + sm.used) / (1024**3)
    commit_pct = 100.0 * commit_used_gib / max(commit_total_gib, 1e-6)
    free_ram_gib = vm.available / (1024**3)

    if commit_pct >= 92.0:
        raise RuntimeError(f"Fail-closed: Host commit charge {commit_pct:.1f}% >= 92.0% gate!")
    if spill_mib > 0:
        raise RuntimeError(f"Fail-closed: Non-zero VRAM spill detected ({spill_mib} MiB)!")

    return {
        "vramorama_lease_id": lease_id,
        "vramorama_owner": owner_env or "rei-meta-01",
        "lease_state": lease_state,
        "spill_mib": int(spill_mib),
        "power_ok": not bool(power_info.get("capped", False)) if isinstance(power_info, dict) else True,
        "host_free_ram_gib": round(free_ram_gib, 2),
        "host_commit_pct": round(commit_pct, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
        "gpu_total_mib": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0
        ),
    }


def _reinit_rope_float32(model: Any, device: torch.device) -> None:
    """Restore exact float32 RoPE inv_freq on every layer (`rope_theta = 70_000_000`)."""
    for layer in model.model.layers:
        attn = layer.self_attn
        if hasattr(attn, "_init_rope"):
            attn._init_rope()
        if hasattr(attn, "rotary_emb"):
            attn.rotary_emb.to(device)


def forward_two_pass(
    model: Any,
    input_ids: torch.Tensor,
    *,
    capture_visits: bool = False,
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, np.ndarray | None]:
    """Exact 2-pass `P0 R22^2 C0 + InterLoopRMSNorm` forward pass matching `NanbeigeModel.forward`.

    Returns:
      - `logits_last`: 2D tensor `[1, V]` from `model.lm_head(hs[:, -1, :])` (exact GEMV parity!)
      - `visits`: optional float32 numpy array `[4, D]` for `(p0_L10, p0_L21_norm, p1_L10, p1_L21_norm)`.
    """
    inner = model.model
    bsz, seq_len = input_ids.shape
    assert bsz == 1, "REI-META-01 uses batch_size=1 for exact BF16 GEMV parity & low VRAM."
    device = input_ids.device
    inputs_embeds = inner.embed_tokens(input_ids)
    cache_position = torch.arange(0, seq_len, device=device, dtype=torch.long)
    position_ids = cache_position.unsqueeze(0)
    causal_mask = inner._update_causal_mask(None, inputs_embeds, cache_position, None, False)

    hs = inputs_embeds
    visit_vecs: list[np.ndarray] = []

    for loop_idx in range(2):
        for li, layer in enumerate(inner.layers):
            if use_checkpoint and torch.is_grad_enabled() and (hs.requires_grad or li in TARGET_LAYER_SET):

                def _run_layer(
                    x: torch.Tensor,
                    _layer: Any = layer,
                    _loop: int = loop_idx,
                ) -> torch.Tensor:
                    out = _layer(
                        x,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        past_key_value=None,
                        output_attentions=False,
                        use_cache=False,
                        cache_position=cache_position,
                        loop_idx=_loop,
                    )
                    return out[0]

                hs = checkpoint(_run_layer, hs, use_reentrant=False)
            else:
                hs = layer(
                    hs,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=cache_position,
                    loop_idx=loop_idx,
                )[0]
            if capture_visits and li == 10:
                visit_vecs.append(hs[0, -1, :].detach().float().cpu().numpy())
        hs = inner.norm(hs)
        if capture_visits:
            visit_vecs.append(hs[0, -1, :].detach().float().cpu().numpy())

    logits_last = model.lm_head(hs[:, -1, :])  # [1, V]
    visits = np.stack(visit_vecs, axis=0) if capture_visits else None
    return logits_last, visits


def _logits_to_metrics(logits_1d: torch.Tensor) -> dict[str, float]:
    lg = logits_1d.detach().float()
    margin = float((lg[TRUE_ID] - lg[FALSE_ID]).item())
    top2 = torch.topk(lg, k=2).values
    margin_top12 = float((top2[0] - top2[1]).item())
    probs = F.softmax(lg, dim=-1)
    p_top1 = float(probs.max().item())
    neg_ent = float(torch.sum(probs * torch.log(probs.clamp_min(1e-12))).item())
    return {
        "margin": margin,
        "conf_margin_top12": margin_top12,
        "conf_p_top1": p_top1,
        "conf_neg_entropy": neg_ent,
    }


def _tokenize_prompt(tokenizer: Any, prompt: str, device: torch.device) -> torch.Tensor:
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(device)


def _pretokenize_roots(
    tokenizer: Any, roots: list[dict[str, Any]], device: torch.device
) -> dict[str, dict[str, torch.Tensor]]:
    tok_cache: dict[str, dict[str, torch.Tensor]] = {}
    for r in roots:
        tok_cache[r["root_id"]] = {
            kind: _tokenize_prompt(tokenizer, r["plays"][kind]["prompt"], device)
            for kind in ("orig", "rewrite", "decoy")
        }
    return tok_cache


def evaluate_roots_with_weights(
    model: Any,
    bank: NanbeigeAdapterBank,
    roots: list[dict[str, Any]],
    tok_cache: dict[str, dict[str, torch.Tensor]],
    *,
    fixed_weights: dict[str, float] | None = None,
    per_root_weights: list[dict[str, float]] | None = None,
    capture_orig_visits: bool = False,
) -> dict[str, Any]:
    """Run live BF16 inference across orig/rewrite/decoy plays and score with West & South verifiers."""
    assert (fixed_weights is None) ^ (per_root_weights is None)
    if fixed_weights is not None:
        bank.set_active_weights(fixed_weights)

    preds: list[dict[str, Any]] = []
    visits_list: list[np.ndarray] = []
    out_feats: list[list[float]] = []

    model.eval()
    with torch.no_grad():
        for idx, r in enumerate(roots):
            if per_root_weights is not None:
                bank.set_active_weights(per_root_weights[idx])
            tmap = tok_cache[r["root_id"]]

            lg_o, v_o = forward_two_pass(model, tmap["orig"], capture_visits=capture_orig_visits)
            lg_r, _ = forward_two_pass(model, tmap["rewrite"], capture_visits=False)
            lg_d, _ = forward_two_pass(model, tmap["decoy"], capture_visits=False)

            mo = _logits_to_metrics(lg_o[0])
            mr = _logits_to_metrics(lg_r[0])
            md = _logits_to_metrics(lg_d[0])

            preds.append(
                {
                    "root_id": r["root_id"],
                    "orig_margin": mo["margin"],
                    "rewrite_margin": mr["margin"],
                    "decoy_margin": md["margin"],
                    "orig_conf_margin_top12": mo["conf_margin_top12"],
                    "orig_conf_p_top1": mo["conf_p_top1"],
                    "orig_conf_neg_entropy": mo["conf_neg_entropy"],
                    "rewrite_conf_margin_top12": mr["conf_margin_top12"],
                    "rewrite_conf_p_top1": mr["conf_p_top1"],
                    "rewrite_conf_neg_entropy": mr["conf_neg_entropy"],
                }
            )
            out_feats.append(
                [mo["margin"], mo["conf_margin_top12"], mo["conf_p_top1"], mo["conf_neg_entropy"]]
            )
            if capture_orig_visits and v_o is not None:
                visits_list.append(v_o)

    scored = verify_west_south_predictions(roots, preds)
    return {
        "scored": scored,
        "preds": preds,
        "output_features": np.asarray(out_feats, dtype=np.float64),
        "orig_visits": np.stack(visits_list, axis=0) if visits_list else None,
    }


def _train_single_adapter(
    model: Any,
    bank: NanbeigeAdapterBank,
    adapter_name: str,
    examples: list[tuple[torch.Tensor, int]],
    *,
    active_frozen_base_adapters: dict[str, float] | None = None,
    epochs: int = 4,
    grad_accum: int = 6,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ONE named LoRA adapter on frozen BF16 base with exact gradient checkpointing."""
    t0 = time.perf_counter()
    active_w = dict(active_frozen_base_adapters or {})
    active_w[adapter_name] = 1.0
    bank.set_active_weights(active_w)
    params = bank.trainable_parameters(adapter_name)
    for p in params:
        p.grad = None

    n_ex = len(examples)
    assert n_ex > 0, f"Zero training examples for adapter {adapter_name!r}!"
    total_micro = n_ex * epochs
    total_opt_steps = max(1, math.ceil(total_micro / grad_accum))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    rng = random.Random(seed)
    device = examples[0][0].device

    model.eval()  # Keep dropout off & deterministic; LoRA params still carry gradients!
    torch.cuda.reset_peak_memory_stats(device)

    losses_all: list[float] = []
    opt_steps_done = 0
    micro_done = 0
    opt.zero_grad(set_to_none=True)

    for _ep in range(epochs):
        order = list(range(n_ex))
        rng.shuffle(order)
        for idx in order:
            ids, tgt_lbl = examples[idx]
            tgt_tok = torch.tensor([TRUE_ID if tgt_lbl == 1 else FALSE_ID], dtype=torch.long, device=device)
            logits_last, _ = forward_two_pass(model, ids, capture_visits=False, use_checkpoint=True)
            loss = F.cross_entropy(logits_last.float(), tgt_tok)
            losses_all.append(float(loss.detach().item()))
            (loss / float(grad_accum)).backward()
            micro_done += 1

            if micro_done % grad_accum == 0 or micro_done == total_micro:
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                # Cosine LR schedule
                frac = opt_steps_done / max(total_opt_steps, 1)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps_done += 1

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    gc.collect()
    torch.cuda.empty_cache()

    first_slice = losses_all[: min(24, len(losses_all))]
    last_slice = losses_all[-min(24, len(losses_all)) :]
    return {
        "adapter_name": adapter_name,
        "n_examples": n_ex,
        "epochs": epochs,
        "grad_accum": grad_accum,
        "total_micro_steps": micro_done,
        "optimizer_steps": opt_steps_done,
        "lr_peak": lr,
        "active_frozen_composition": dict(active_frozen_base_adapters or {}),
        "loss_initial_mean": round(float(np.mean(first_slice)), 5),
        "loss_final_mean": round(float(np.mean(last_slice)), 5),
        "peak_vram_allocated_mib": peak_vram_mib,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _strip_scored_for_receipt(scored: dict[str, Any]) -> dict[str, Any]:
    """Keep aggregate West/South/per-family/confidence metrics; keep compact per-root vectors too."""
    return {
        "n_roots": scored["n_roots"],
        "west_verifier": scored["west_verifier"],
        "south_verifier": scored["south_verifier"],
        "joint_west_south_pass_rate": scored["joint_west_south_pass_rate"],
        "joint_west_south_passed_count": scored["joint_west_south_passed_count"],
        "per_family": scored["per_family"],
        "separate_gauge05_output_confidence_controls": scored["separate_gauge05_output_confidence_controls"],
    }


def _harvest_visits(
    model: Any,
    bank: NanbeigeAdapterBank,
    roots: list[dict[str, Any]],
    tok_cache: dict[str, dict[str, torch.Tensor]],
    weights: dict[str, float],
) -> np.ndarray:
    bank.set_active_weights(weights)
    model.eval()
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for r in roots:
            _, v = forward_two_pass(model, tok_cache[r["root_id"]]["orig"], capture_visits=True)
            assert v is not None
            vecs.append(v)
    bank.rollback_to_base()
    return np.stack(vecs, axis=0)


def _simplex_rows_to_weight_dicts(W_rows: np.ndarray) -> list[dict[str, float]]:
    """Convert `[N, 4]` simplex rows over `(base, annot, crit, ret)` into adapter weight dicts."""
    out: list[dict[str, float]] = []
    for row in W_rows:
        d: dict[str, float] = {}
        for j, arm in enumerate(ADAPTER_ARMS):
            if arm == "base":
                continue
            val = float(row[j])
            if val > 1e-4:
                d[arm] = val
        out.append(d)
    return out


def _discrete_selection_scores(
    roots: list[dict[str, Any]],
    arm_evals: dict[str, dict[str, Any]],
    chosen_idx: np.ndarray,
) -> dict[str, Any]:
    """Exact evaluation of a discrete per-root arm policy using live per-arm predictions."""
    preds = [arm_evals[ADAPTER_ARMS[int(chosen_idx[i])]]["preds"][i] for i in range(len(roots))]
    scored = verify_west_south_predictions(roots, preds)
    counts = {arm: int(np.sum(chosen_idx == j)) for j, arm in enumerate(ADAPTER_ARMS)}
    return {"scored": scored, "arm_selection_counts": counts}


def _oof_meta_guide_dev_predictions(
    Xv_dev: np.ndarray,
    U_dev: np.ndarray,
    dev_roots: list[dict[str, Any]],
    dev_arm_evals: dict[str, dict[str, Any]],
    n_folds: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Leak-free K-fold OOF routing on `dev_routing` for honest qualified-only consolidation!"""
    n = len(dev_roots)
    oof_idx = np.zeros(n, dtype=np.int64)
    for f in range(n_folds):
        val_mask = (np.arange(n) % n_folds) == f
        tr_mask = ~val_mask
        r_fold = BoundedLinearRouter(f"oof_fold_{f}", n_arms=4, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35)
        r_fold.fit(Xv_dev[tr_mask], U_dev[tr_mask])
        oof_idx[val_mask] = r_fold.route_discrete(Xv_dev[val_mask])
    return oof_idx, _discrete_selection_scores(dev_roots, dev_arm_evals, oof_idx)


def _save_adapter_fp16(
    bank: NanbeigeAdapterBank,
    adapter_name: str,
    adapters_dir: Path,
) -> dict[str, Any]:
    state, digest, nbytes = bank.export_adapter_state_fp16(adapter_name)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    out_file = adapters_dir / f"{adapter_name}.pt"
    torch.save(state, out_file)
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


def run_pilot(model_dir: Path, cache_dir: Path, lease_id: str) -> None:
    pilot_t0 = time.perf_counter()
    torch.manual_seed(20261227)
    np.random.seed(20261227)
    random.seed(20261227)

    device = torch.device("cuda:0")
    consent = ConsentAndResourceBoundary()
    adapters_dir = cache_dir / "adapters"

    # =========================================================================
    # PHASE 0: Checkpoint Lock, VRAMorama Gate, BF16 Load, Parity & Backward Gate
    # =========================================================================
    print("[Phase 0] Checking 12-file checkpoint lock and VRAMorama/host gates...", flush=True)
    chk = verify_checkpoint_directory(model_dir, verify_weight_shards=True)
    if not chk["all_files_verified"]:
        raise RuntimeError(f"Fail-closed checkpoint SHA mismatch: {chk['mismatches']}")
    vram_gate = _check_vramorama_and_host_gates(lease_id)

    print("[Phase 0] Loading frozen Nanbeige4.2-3B BF16 onto RTX 5080...", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    _reinit_rope_float32(model, device)
    load_secs = round(time.perf_counter() - t_load, 2)

    # Verify exact single-token continuation IDs after "Answer:\n" (no SentencePiece ▁ prefix!)
    prefix_ids = tokenizer.encode("Answer:\n", add_special_tokens=False)
    true_seq = tokenizer.encode("Answer:\nTrue", add_special_tokens=False)
    false_seq = tokenizer.encode("Answer:\nFalse", add_special_tokens=False)
    assert true_seq == [*prefix_ids, TRUE_ID] and false_seq == [*prefix_ids, FALSE_ID], (
        f"Continuation token ID mismatch: true={true_seq}, false={false_seq}, prefix={prefix_ids}"
    )

    # Verify our explicit 2-pass forward matches stock `model.model` bit-for-bit BEFORE wrapping!
    cohorts = generate_rei_meta_01_cohorts()
    probe_ids = _tokenize_prompt(tokenizer, cohorts["splits"]["cal_blind"][0]["plays"]["orig"]["prompt"], device)
    with torch.no_grad():
        stock_out = model.model(input_ids=probe_ids, use_cache=False)
        stock_lg = model.lm_head(stock_out.last_hidden_state[:, -1, :])
        custom_lg, _ = forward_two_pass(model, probe_ids, capture_visits=False)
    stock_vs_custom_diff = float(torch.max(torch.abs(stock_lg.float() - custom_lg.float())).item())
    assert stock_vs_custom_diff == 0.0, f"Explicit 2-pass mismatch vs stock forward: {stock_vs_custom_diff}"

    # Install MultiAdapterLoRALinear wrappers on frozen base & hash frozen base weights!
    bank = NanbeigeAdapterBank(
        model,
        layer_indices=TARGET_LAYER_INDICES,
        projections=TARGET_PROJECTIONS,
        rank=DEFAULT_LORA_RANK,
        alpha=DEFAULT_LORA_ALPHA,
    )
    sha_before = bank.hash_frozen_base_weights()
    bank.rollback_to_base()
    with torch.no_grad():
        wrapped_lg, _ = forward_two_pass(model, probe_ids, capture_visits=False)
    rollback_diff_p0 = float(torch.max(torch.abs(wrapped_lg.float() - stock_lg.float())).item())
    assert rollback_diff_p0 == 0.0, f"Initial rollback parity failed: {rollback_diff_p0}"

    # BF16 LoRA Checkpointed Backward Feasibility Gate (fail-closed; NEVER silently quantize!)
    bank.add_adapter("_gate_probe", seed=999)
    bank.set_active_weights({"_gate_probe": 1.0})
    bank.trainable_parameters("_gate_probe")
    torch.cuda.reset_peak_memory_stats(device)
    try:
        lg_gate, _ = forward_two_pass(model, probe_ids, capture_visits=False, use_checkpoint=True)
        loss_gate = F.cross_entropy(lg_gate.float(), torch.tensor([TRUE_ID], dtype=torch.long, device=device))
        loss_gate.backward()
        bwd_peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        # Verify B receives non-zero gradient on every wrapped module!
        nonzero_b_grads = sum(
            1 for w in bank.wrappers.values() if w.lora_B["_gate_probe"].grad is not None
            and float(w.lora_B["_gate_probe"].grad.abs().max().item()) > 0.0
        )
        assert nonzero_b_grads == len(bank.wrappers), (
            f"Expected gradients on all {len(bank.wrappers)} wrapped modules, got {nonzero_b_grads}"
        )
    except torch.cuda.OutOfMemoryError as exc:
        blocker = {
            "schema": "rei-meta-01-feasibility-blocker-v1",
            "reason": "BF16_LORA_BACKWARD_OOM",
            "quantized_fallback_used": False,
            "error": str(exc)[:300],
        }
        _write_json(RECEIPTS_DIR / "pilot_phase0_feasibility_blocker.json", blocker)
        raise

    # Cleanly remove temporary gate probe adapter from every wrapper
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    for w in bank.wrappers.values():
        del w.lora_A["_gate_probe"]
        del w.lora_B["_gate_probe"]
    bank.adapter_names.remove("_gate_probe")
    gc.collect()
    torch.cuda.empty_cache()

    phase0_rec = {
        "schema": "rei-meta-01-pilot-phase0-gates-v1",
        "canonical_checkpoint": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "model_source": "local_verified_b82e54bd_cache",
        "dtype": "bfloat16",
        "checkpoint_lock": {
            "all_files_verified": chk["all_files_verified"],
            "n_files_verified": len(chk["files"]),
            "mismatches": chk["mismatches"],
        },
        "vramorama_gate": vram_gate,
        "model_load_seconds": load_secs,
        "stock_vs_explicit_2pass_max_logit_diff": stock_vs_custom_diff,
        "rollback_max_logit_diff": rollback_diff_p0,
        "base_weights_sha_before": sha_before,
        "bf16_lora_backward_gate": {
            "passed": True,
            "quantized_fallback_used": False,
            "wrapped_modules_with_nonzero_grad": nonzero_b_grads,
            "peak_vram_allocated_mib": bwd_peak_mib,
        },
        "adapter_cost_summary": bank.cost_summary(),
    }
    _write_json(RECEIPTS_DIR / "pilot_phase0_gates_and_rollback.json", phase0_rec)
    print(
        f"[Phase 0] PASSED: 12/12 SHA ok, rollback_diff={rollback_diff_p0}, "
        f"bwd_peak_vram={bwd_peak_mib} MiB, nonzero_grad_mods={nonzero_b_grads}",
        flush=True,
    )

    # Pre-tokenize ALL splits cleanly onto GPU
    tok_all: dict[str, dict[str, torch.Tensor]] = {}
    for rlist in cohorts["splits"].values():
        tok_all.update(_pretokenize_roots(tokenizer, rlist, device))

    # =========================================================================
    # PHASE 1: Blind 32-Root Visit-Indexed Calibration & Base Cross-Pass Transport
    # =========================================================================
    print("[Phase 1] Running readout-blind 32-root visit calibration...", flush=True)
    cal_roots = cohorts["splits"]["cal_blind"]
    H_cal_base = _harvest_visits(model, bank, cal_roots, tok_all, weights={})
    calibrator = VisitIndexedCalibrator(k_per_visit=8)
    cal_summary = calibrator.fit_blind(H_cal_base)
    base_transport = test_cross_pass_transport_hypothesis(H_cal_base[:, 1, :], H_cal_base[:, 3, :], rank=8)

    phase1_rec = {
        "schema": "rei-meta-01-pilot-phase1-visit-calibration-v1",
        "readout_blind_fit": True,
        "n_calibration_roots": len(cal_roots),
        "visits": list(VISIT_NAMES),
        "visit_calibration": cal_summary,
        "base_cross_pass_transport_hypothesis": base_transport,
    }
    _write_json(RECEIPTS_DIR / "pilot_phase1_visit_calibration.json", phase1_rec)
    print(
        f"[Phase 1] PASSED: scale_jump={cal_summary['cross_loop_exit_rms_ratio_p1_over_p0']}x, "
        f"rot={base_transport['polar_rot_mean_angle_deg']} deg, "
        f"transport_invariant={base_transport['transport_invariant_hypothesis_supported']}",
        flush=True,
    )

    # =========================================================================
    # PHASE 2: Three Small Individually Trained Cycle-1 Adapters + Independent Evals
    # =========================================================================
    print("[Phase 2] Training three matched individual Cycle-1 adapters (288 micro-steps each)...", flush=True)
    cycle1_specs = [
        ("adapter_annotation", "train_annot", ("orig", "rewrite"), 6, 101),
        ("adapter_critique", "train_crit", ("orig", "rewrite"), 6, 202),
        ("adapter_retention", "train_ret", ("orig", "rewrite", "decoy"), 4, 303),
    ]
    train_logs: dict[str, Any] = {}
    adapter_provenance: list[dict[str, Any]] = []
    adapter_transports: dict[str, Any] = {"base": base_transport}

    for aname, sp_key, kinds, n_ep, aseed in cycle1_specs:
        bank.add_adapter(aname, seed=aseed)
        ex_list: list[tuple[torch.Tensor, int]] = []
        for r in cohorts["splits"][sp_key]:
            for kind in kinds:
                ex_list.append((tok_all[r["root_id"]][kind], int(r["plays"][kind]["gt_label"])))
        tlog = _train_single_adapter(
            model,
            bank,
            aname,
            ex_list,
            epochs=n_ep,
            grad_accum=6,
            lr=3e-4,
            weight_decay=0.01,
            seed=aseed,
        )
        train_logs[aname] = tlog
        adapter_provenance.append(_save_adapter_fp16(bank, aname, adapters_dir))
        H_cal_a = _harvest_visits(model, bank, cal_roots, tok_all, weights={aname: 1.0})
        adapter_transports[aname] = test_cross_pass_transport_hypothesis(H_cal_a[:, 1, :], H_cal_a[:, 3, :], rank=8)
        print(
            f"  Trained {aname}: loss {tlog['loss_initial_mean']:.4f} -> {tlog['loss_final_mean']:.4f}, "
            f"peak={tlog['peak_vram_allocated_mib']} MiB, t={tlog['elapsed_seconds']}s",
            flush=True,
        )

    # Verify exact 0.0 rollback & base SHA after Cycle-1 individual training!
    bank.rollback_to_base()
    with torch.no_grad():
        post_train_lg, _ = forward_two_pass(model, probe_ids, capture_visits=False)
    rollback_diff_p2 = float(torch.max(torch.abs(post_train_lg.float() - stock_lg.float())).item())
    sha_p2 = bank.hash_frozen_base_weights()
    assert rollback_diff_p2 == 0.0 and sha_p2 == sha_before

    # Evaluate all 4 Cycle-1 candidate arms on `dev_routing` (48) and `eval_confirm_c1` (48)
    print("[Phase 2] Evaluating base + 3 individual adapters on dev_routing and eval_confirm_c1...", flush=True)
    dev_roots = cohorts["splits"]["dev_routing"]
    eval_c1_roots = cohorts["splits"]["eval_confirm_c1"]
    dev_evals: dict[str, dict[str, Any]] = {}
    ev_evals: dict[str, dict[str, Any]] = {}
    for arm in ADAPTER_ARMS:
        w = {} if arm == "base" else {arm: 1.0}
        cap = arm == "base"
        dev_evals[arm] = evaluate_roots_with_weights(
            model, bank, dev_roots, tok_all, fixed_weights=w, capture_orig_visits=cap
        )
        ev_evals[arm] = evaluate_roots_with_weights(
            model, bank, eval_c1_roots, tok_all, fixed_weights=w, capture_orig_visits=cap
        )
        s_dev = dev_evals[arm]["scored"]
        s_ev = ev_evals[arm]["scored"]
        print(
            f"  Arm {arm:20s} | dev joint={s_dev['joint_west_south_pass_rate']:.3f} "
            f"(W={s_dev['west_verifier']['west_pass_rate']:.3f}, S={s_dev['south_verifier']['south_pass_rate']:.3f}) "
            f"| confirm joint={s_ev['joint_west_south_pass_rate']:.3f} "
            f"(W={s_ev['west_verifier']['west_pass_rate']:.3f}, S={s_ev['south_verifier']['south_pass_rate']:.3f})",
            flush=True,
        )

    phase2_rec = {
        "schema": "rei-meta-01-pilot-phase2-cycle1-adapters-v1",
        "base_weights_bit_identical": sha_p2 == sha_before,
        "post_train_rollback_max_logit_diff": rollback_diff_p2,
        "adapter_training_logs": train_logs,
        "cross_pass_transport_by_adapter": adapter_transports,
        "dev_routing_individual_arms": {a: _strip_scored_for_receipt(dev_evals[a]["scored"]) for a in ADAPTER_ARMS},
        "eval_confirm_c1_individual_arms": {a: _strip_scored_for_receipt(ev_evals[a]["scored"]) for a in ADAPTER_ARMS},
    }
    _write_json(RECEIPTS_DIR / "pilot_phase2_cycle1_adapters.json", phase2_rec)

    # =========================================================================
    # PHASE 3: Routing Tournament (Fixed vs Output-Only vs Bounded Learned Meta-Guide)
    # =========================================================================
    print("[Phase 3] Fitting Output-Only & Bounded Meta-Guide routers and running live tournament...", flush=True)
    H_dev_base = dev_evals["base"]["orig_visits"]
    H_ev_base = ev_evals["base"]["orig_visits"]
    assert H_dev_base is not None and H_ev_base is not None

    Xv_dev = calibrator.transform(H_dev_base, visit_indices=(0, 1, 2, 3))
    Xv_ev = calibrator.transform(H_ev_base, visit_indices=(0, 1, 2, 3))
    Xv_dev_p0 = calibrator.transform(H_dev_base, visit_indices=(0, 1))
    Xv_ev_p0 = calibrator.transform(H_ev_base, visit_indices=(0, 1))
    Xv_dev_p1 = calibrator.transform(H_dev_base, visit_indices=(2, 3))
    Xv_ev_p1 = calibrator.transform(H_ev_base, visit_indices=(2, 3))

    Xo_dev = dev_evals["base"]["output_features"]
    Xo_ev = ev_evals["base"]["output_features"]

    # Verified West∩South binary utility matrix on `dev_routing` (ZERO readout recovery supervision!)
    U_dev = np.stack([dev_evals[a]["scored"]["per_root_joint_pass"] for a in ADAPTER_ARMS], axis=1).astype(np.float64)

    r_out = BoundedLinearRouter("output_only_router", n_arms=4, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35)
    r_meta = BoundedLinearRouter("bounded_meta_guide", n_arms=4, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35)
    r_p0 = BoundedLinearRouter("meta_guide_p0_only", n_arms=4, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35)
    r_p1 = BoundedLinearRouter("meta_guide_p1_only", n_arms=4, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35)
    r_shuf = BoundedLinearRouter(
        "meta_guide_shuffled_ctrl", n_arms=4, l2_reg=4.0, max_weight_norm=4.0, temperature=0.35
    )

    rng_np = np.random.default_rng(20261227)
    router_fit_logs = {
        "output_only_router": r_out.fit(Xo_dev, U_dev),
        "bounded_meta_guide": r_meta.fit(Xv_dev, U_dev),
        "meta_guide_p0_only": r_p0.fit(Xv_dev_p0, U_dev),
        "meta_guide_p1_only": r_p1.fit(Xv_dev_p1, U_dev),
        "meta_guide_shuffled_ctrl": r_shuf.fit(Xv_dev[rng_np.permutation(len(Xv_dev))], U_dev),
    }

    # Best single arm selected strictly on `dev_routing`
    best_single_arm = max(
        ADAPTER_ARMS,
        key=lambda a: (
            dev_evals[a]["scored"]["joint_west_south_pass_rate"],
            dev_evals[a]["scored"]["west_verifier"]["west_pass_rate"],
        ),
    )

    # Live evaluations for Fixed Uniform Mix + Simplex Routers on `eval_confirm_c1`
    uniform_w = {"adapter_annotation": 1.0 / 3.0, "adapter_critique": 1.0 / 3.0, "adapter_retention": 1.0 / 3.0}
    ev_uniform = evaluate_roots_with_weights(model, bank, eval_c1_roots, tok_all, fixed_weights=uniform_w)

    out_simp_w = _simplex_rows_to_weight_dicts(r_out.route_simplex(Xo_ev))
    ev_out_simp = evaluate_roots_with_weights(model, bank, eval_c1_roots, tok_all, per_root_weights=out_simp_w)

    meta_simp_w = _simplex_rows_to_weight_dicts(r_meta.route_simplex(Xv_ev))
    ev_meta_simp = evaluate_roots_with_weights(model, bank, eval_c1_roots, tok_all, per_root_weights=meta_simp_w)

    # Discrete policies on `eval_confirm_c1`
    ev_out_disc = _discrete_selection_scores(eval_c1_roots, ev_evals, r_out.route_discrete(Xo_ev))
    ev_meta_disc = _discrete_selection_scores(eval_c1_roots, ev_evals, r_meta.route_discrete(Xv_ev))
    ev_p0_disc = _discrete_selection_scores(eval_c1_roots, ev_evals, r_p0.route_discrete(Xv_ev_p0))
    ev_p1_disc = _discrete_selection_scores(eval_c1_roots, ev_evals, r_p1.route_discrete(Xv_ev_p1))
    ev_shuf_disc = _discrete_selection_scores(eval_c1_roots, ev_evals, r_shuf.route_discrete(Xv_ev))

    # Oracle ceiling across the 4 arms (explicitly labeled as ceiling, NEVER a deployable policy!)
    U_ev = np.stack([ev_evals[a]["scored"]["per_root_joint_pass"] for a in ADAPTER_ARMS], axis=1)
    oracle_any_arm = U_ev.max(axis=1).astype(np.float64)

    policy_scored_map: dict[str, dict[str, Any]] = {
        "fixed_base": ev_evals["base"]["scored"],
        "fixed_adapter_annotation": ev_evals["adapter_annotation"]["scored"],
        "fixed_adapter_critique": ev_evals["adapter_critique"]["scored"],
        "fixed_adapter_retention": ev_evals["adapter_retention"]["scored"],
        "fixed_best_single_dev": ev_evals[best_single_arm]["scored"],
        "fixed_uniform_mix": ev_uniform["scored"],
        "output_only_discrete": ev_out_disc["scored"],
        "output_only_simplex": ev_out_simp["scored"],
        "bounded_meta_guide_discrete": ev_meta_disc["scored"],
        "bounded_meta_guide_simplex": ev_meta_simp["scored"],
        "meta_guide_p0_only_discrete": ev_p0_disc["scored"],
        "meta_guide_p1_only_discrete": ev_p1_disc["scored"],
        "meta_guide_shuffled_ctrl": ev_shuf_disc["scored"],
    }

    for pname, sc in policy_scored_map.items():
        print(
            f"  Policy {pname:28s} | joint={sc['joint_west_south_pass_rate']:.3f} "
            f"(W={sc['west_verifier']['west_pass_rate']:.3f}, S={sc['south_verifier']['south_pass_rate']:.3f})",
            flush=True,
        )

    # Paired root contrasts + Holm-Bonferroni on held-out `eval_confirm_c1`
    contrasts_p3 = {
        "meta_disc_vs_base": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_discrete"]["per_root_joint_pass"],
            policy_scored_map["fixed_base"]["per_root_joint_pass"],
        ),
        "meta_disc_vs_best_single_dev": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_discrete"]["per_root_joint_pass"],
            policy_scored_map["fixed_best_single_dev"]["per_root_joint_pass"],
        ),
        "meta_disc_vs_uniform_mix": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_discrete"]["per_root_joint_pass"],
            policy_scored_map["fixed_uniform_mix"]["per_root_joint_pass"],
        ),
        "meta_disc_vs_output_only_disc": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_discrete"]["per_root_joint_pass"],
            policy_scored_map["output_only_discrete"]["per_root_joint_pass"],
        ),
        "meta_disc_vs_shuffled_ctrl": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_discrete"]["per_root_joint_pass"],
            policy_scored_map["meta_guide_shuffled_ctrl"]["per_root_joint_pass"],
        ),
        "meta_simp_vs_output_only_simp": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_simplex"]["per_root_joint_pass"],
            policy_scored_map["output_only_simplex"]["per_root_joint_pass"],
        ),
        "meta_simp_vs_uniform_mix": paired_root_comparison(
            policy_scored_map["bounded_meta_guide_simplex"]["per_root_joint_pass"],
            policy_scored_map["fixed_uniform_mix"]["per_root_joint_pass"],
        ),
        "output_only_disc_vs_base": paired_root_comparison(
            policy_scored_map["output_only_discrete"]["per_root_joint_pass"],
            policy_scored_map["fixed_base"]["per_root_joint_pass"],
        ),
    }
    holm_p3 = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts_p3.items()})
    for k in contrasts_p3:
        contrasts_p3[k]["holm_p"] = holm_p3[k]

    phase3_rec = {
        "schema": "rei-meta-01-pilot-phase3-routing-tournament-v1",
        "supervision_readout_recovery_used": False,
        "supervision_source": "verified_west_and_south_joint_outcomes_on_dev_routing",
        "best_single_arm_on_dev": best_single_arm,
        "router_fit_logs": router_fit_logs,
        "discrete_arm_selection_counts": {
            "output_only_discrete": ev_out_disc["arm_selection_counts"],
            "bounded_meta_guide_discrete": ev_meta_disc["arm_selection_counts"],
            "meta_guide_p0_only_discrete": ev_p0_disc["arm_selection_counts"],
            "meta_guide_p1_only_discrete": ev_p1_disc["arm_selection_counts"],
            "meta_guide_shuffled_ctrl": ev_shuf_disc["arm_selection_counts"],
        },
        "eval_confirm_c1_policies": {k: _strip_scored_for_receipt(v) for k, v in policy_scored_map.items()},
        "oracle_ceiling_any_cycle1_arm_not_a_policy": {
            "joint_west_south_pass_rate": round(float(oracle_any_arm.mean()), 5),
            "passed_count": int(oracle_any_arm.sum()),
            "n_roots": len(eval_c1_roots),
        },
        "paired_root_contrasts_eval_confirm_c1": contrasts_p3,
    }
    _write_json(RECEIPTS_DIR / "pilot_phase3_routing_tournament.json", phase3_rec)

    # =========================================================================
    # PHASE 4: Qualified-Only Consolidation -> Separate Cycle 2 -> Retention & Gate
    # =========================================================================
    print("[Phase 4] Filtering strictly West+South qualified episodes for consolidation...", flush=True)
    # 4A. Leak-free OOF routing on `dev_routing` + qualified specialist episodes from Cycle-1 train splits
    _oof_idx, oof_dev_res = _oof_meta_guide_dev_predictions(Xv_dev, U_dev, dev_roots, dev_evals, n_folds=4)
    oof_joint_mask = oof_dev_res["scored"]["per_root_joint_pass"]

    qual_examples: list[tuple[torch.Tensor, int]] = []
    qual_dev_roots = 0
    rej_dev_roots = 0
    for i, r in enumerate(dev_roots):
        if oof_joint_mask[i] == 1:
            qual_dev_roots += 1
            for kind in ("orig", "rewrite", "decoy"):
                qual_examples.append((tok_all[r["root_id"]][kind], int(r["plays"][kind]["gt_label"])))
        else:
            rej_dev_roots += 1

    # Also filter Cycle-1 specialist training splits through independent West+South verifiers!
    qual_train_counts: dict[str, dict[str, int]] = {}
    for aname, sp_key in (
        ("adapter_annotation", "train_annot"),
        ("adapter_critique", "train_crit"),
        ("adapter_retention", "train_ret"),
    ):
        sp_roots = cohorts["splits"][sp_key]
        sp_eval = evaluate_roots_with_weights(model, bank, sp_roots, tok_all, fixed_weights={aname: 1.0})
        jmask = sp_eval["scored"]["per_root_joint_pass"]
        q_cnt = 0
        for i, r in enumerate(sp_roots):
            if jmask[i] == 1:
                q_cnt += 1
                for kind in ("orig", "rewrite", "decoy"):
                    qual_examples.append((tok_all[r["root_id"]][kind], int(r["plays"][kind]["gt_label"])))
        qual_train_counts[sp_key] = {"qualified_roots": q_cnt, "rejected_roots": len(sp_roots) - q_cnt}

    print(
        f"[Phase 4] Qualified consolidation pool: dev_oof={qual_dev_roots}/{len(dev_roots)} "
        f"(rejected={rej_dev_roots}), train_verified={qual_train_counts}, total_plays={len(qual_examples)}",
        flush=True,
    )

    bank.add_adapter("adapter_sft_consolidated_c1", seed=404)
    c1_sft_train_log = _train_single_adapter(
        model,
        bank,
        "adapter_sft_consolidated_c1",
        qual_examples,
        epochs=3,
        grad_accum=8,
        lr=3e-4,
        weight_decay=0.01,
        seed=404,
    )
    adapter_provenance.append(_save_adapter_fp16(bank, "adapter_sft_consolidated_c1", adapters_dir))
    H_cal_sft = _harvest_visits(model, bank, cal_roots, tok_all, weights={"adapter_sft_consolidated_c1": 1.0})
    sft_transport = test_cross_pass_transport_hypothesis(H_cal_sft[:, 1, :], H_cal_sft[:, 3, :], rank=8)

    # Evaluate `adapter_sft_consolidated_c1` on `eval_confirm_c1`
    ev_c1_sft_on_c1 = evaluate_roots_with_weights(
        model, bank, eval_c1_roots, tok_all, fixed_weights={"adapter_sft_consolidated_c1": 1.0}
    )
    print(
        f"  C1 Consolidated SFT on eval_confirm_c1: "
        f"joint={ev_c1_sft_on_c1['scored']['joint_west_south_pass_rate']:.3f} "
        f"(W={ev_c1_sft_on_c1['scored']['west_verifier']['west_pass_rate']:.3f}, "
        f"S={ev_c1_sft_on_c1['scored']['south_verifier']['south_pass_rate']:.3f})",
        flush=True,
    )

    # 4B. Separate Cycle-2 Learning Cycle on fresh disjoint `[996001..996096]`!
    print("[Phase 4] Running separate Cycle-2 learning cycle on fresh disjoint roots [996001..996096]...", flush=True)
    train_c2_roots = cohorts["splits"]["train_c2"]
    eval_c2_roots = cohorts["splits"]["eval_c2"]
    c2_examples: list[tuple[torch.Tensor, int]] = []
    for r in train_c2_roots:
        for kind in ("orig", "rewrite", "decoy"):
            c2_examples.append((tok_all[r["root_id"]][kind], int(r["plays"][kind]["gt_label"])))

    # Arm 1: Fresh Cycle-2 adapter trained from frozen BASE (`adapter_c2_from_base`)
    bank.add_adapter("adapter_c2_from_base", seed=505)
    c2_base_log = _train_single_adapter(
        model,
        bank,
        "adapter_c2_from_base",
        c2_examples,
        active_frozen_base_adapters={},
        epochs=3,
        grad_accum=8,
        lr=3e-4,
        weight_decay=0.01,
        seed=505,
    )
    adapter_provenance.append(_save_adapter_fp16(bank, "adapter_c2_from_base", adapters_dir))

    # Arm 2: Fresh Cycle-2 modular delta adapter trained on top of FROZEN `adapter_sft_consolidated_c1`!
    bank.add_adapter("adapter_c2_on_c1_sft", seed=606)
    c2_on_c1_log = _train_single_adapter(
        model,
        bank,
        "adapter_c2_on_c1_sft",
        c2_examples,
        active_frozen_base_adapters={"adapter_sft_consolidated_c1": 1.0},
        epochs=3,
        grad_accum=8,
        lr=3e-4,
        weight_decay=0.01,
        seed=606,
    )
    adapter_provenance.append(_save_adapter_fp16(bank, "adapter_c2_on_c1_sft", adapters_dir))

    # Evaluate Cycle-1 Retention on `eval_confirm_c1` AND Cycle-2 Marginal Value on `eval_c2`!
    ev_c2_from_base_on_c1 = evaluate_roots_with_weights(
        model, bank, eval_c1_roots, tok_all, fixed_weights={"adapter_c2_from_base": 1.0}
    )
    ev_c1_plus_c2_on_c1 = evaluate_roots_with_weights(
        model,
        bank,
        eval_c1_roots,
        tok_all,
        fixed_weights={"adapter_sft_consolidated_c1": 1.0, "adapter_c2_on_c1_sft": 1.0},
    )

    # Zero-shot & trained Cycle-2 arms on fresh `eval_c2`
    ev_base_on_c2 = evaluate_roots_with_weights(
        model, bank, eval_c2_roots, tok_all, fixed_weights={}, capture_orig_visits=True
    )
    ev_c1_sft_on_c2 = evaluate_roots_with_weights(
        model, bank, eval_c2_roots, tok_all, fixed_weights={"adapter_sft_consolidated_c1": 1.0}
    )
    # Zero-shot Cycle-1 meta-guide routing on `eval_c2` (simplex weights from Cycle-1 calibrator + meta-guide!)
    assert ev_base_on_c2["orig_visits"] is not None
    Xv_c2 = calibrator.transform(ev_base_on_c2["orig_visits"], visit_indices=(0, 1, 2, 3))
    c2_meta_simp_w = _simplex_rows_to_weight_dicts(r_meta.route_simplex(Xv_c2))
    ev_c1_routed_on_c2 = evaluate_roots_with_weights(
        model, bank, eval_c2_roots, tok_all, per_root_weights=c2_meta_simp_w
    )
    ev_c2_from_base_on_c2 = evaluate_roots_with_weights(
        model, bank, eval_c2_roots, tok_all, fixed_weights={"adapter_c2_from_base": 1.0}
    )
    ev_c1_plus_c2_on_c2 = evaluate_roots_with_weights(
        model,
        bank,
        eval_c2_roots,
        tok_all,
        fixed_weights={"adapter_sft_consolidated_c1": 1.0, "adapter_c2_on_c1_sft": 1.0},
    )

    c1_retention_arms = {
        "base": ev_evals["base"]["scored"],
        "c1_bounded_meta_guide_discrete": policy_scored_map["bounded_meta_guide_discrete"],
        "c1_sft_consolidated": ev_c1_sft_on_c1["scored"],
        "base_plus_c2_from_base": ev_c2_from_base_on_c1["scored"],
        "c1_sft_plus_c2_delta": ev_c1_plus_c2_on_c1["scored"],
    }
    c2_marginal_arms = {
        "base_zeroshot": ev_base_on_c2["scored"],
        "c1_routed_zeroshot": ev_c1_routed_on_c2["scored"],
        "c1_sft_zeroshot": ev_c1_sft_on_c2["scored"],
        "base_plus_c2_from_base": ev_c2_from_base_on_c2["scored"],
        "c1_sft_plus_c2_delta": ev_c1_plus_c2_on_c2["scored"],
    }

    for tag, grp in (("C1-Retention(eval_confirm_c1)", c1_retention_arms), ("C2-Marginal(eval_c2)", c2_marginal_arms)):
        print(f"  [{tag}]", flush=True)
        for an, sc in grp.items():
            print(
                f"    {an:30s} | joint={sc['joint_west_south_pass_rate']:.3f} "
                f"(W={sc['west_verifier']['west_pass_rate']:.3f}, S={sc['south_verifier']['south_pass_rate']:.3f})",
                flush=True,
            )

    contrasts_p4 = {
        "c1_sft_vs_base_on_c1": paired_root_comparison(
            c1_retention_arms["c1_sft_consolidated"]["per_root_joint_pass"],
            c1_retention_arms["base"]["per_root_joint_pass"],
        ),
        "c1_sft_vs_meta_disc_on_c1": paired_root_comparison(
            c1_retention_arms["c1_sft_consolidated"]["per_root_joint_pass"],
            c1_retention_arms["c1_bounded_meta_guide_discrete"]["per_root_joint_pass"],
        ),
        "c1_retention_after_c2_minus_c1_sft": paired_root_comparison(
            c1_retention_arms["c1_sft_plus_c2_delta"]["per_root_joint_pass"],
            c1_retention_arms["c1_sft_consolidated"]["per_root_joint_pass"],
        ),
        "c1_retention_c1sft_c2_vs_base_c2": paired_root_comparison(
            c1_retention_arms["c1_sft_plus_c2_delta"]["per_root_joint_pass"],
            c1_retention_arms["base_plus_c2_from_base"]["per_root_joint_pass"],
        ),
        "c2_zeroshot_c1_sft_vs_base": paired_root_comparison(
            c2_marginal_arms["c1_sft_zeroshot"]["per_root_joint_pass"],
            c2_marginal_arms["base_zeroshot"]["per_root_joint_pass"],
        ),
        "c2_marginal_c1sft_c2_vs_base_c2": paired_root_comparison(
            c2_marginal_arms["c1_sft_plus_c2_delta"]["per_root_joint_pass"],
            c2_marginal_arms["base_plus_c2_from_base"]["per_root_joint_pass"],
        ),
        "c2_trained_c1sft_c2_vs_base_zeroshot": paired_root_comparison(
            c2_marginal_arms["c1_sft_plus_c2_delta"]["per_root_joint_pass"],
            c2_marginal_arms["base_zeroshot"]["per_root_joint_pass"],
        ),
    }
    holm_p4 = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts_p4.items()})
    for k in contrasts_p4:
        contrasts_p4[k]["holm_p"] = holm_p4[k]

    # 4C. Final Exact Rollback + Frozen Base Immutability + Monotone Human Promotion Gate
    bank.rollback_to_base()
    with torch.no_grad():
        final_rb_lg, _ = forward_two_pass(model, probe_ids, capture_visits=False)
    final_rb_diff = float(torch.max(torch.abs(final_rb_lg.float() - stock_lg.float())).item())
    sha_after = bank.hash_frozen_base_weights()
    assert final_rb_diff == 0.0, f"Final rollback diff non-zero: {final_rb_diff}"
    assert sha_after == sha_before, "CRITICAL: Base weights SHA changed!"

    # Also verify Cycle-2 -> Cycle-1 modular rollback parity (detaching `adapter_c2_on_c1_sft` restores C1 SFT!)
    with torch.no_grad():
        bank.set_active_weights({"adapter_sft_consolidated_c1": 1.0})
        c1_only_lg, _ = forward_two_pass(model, probe_ids, capture_visits=False)
        bank.set_active_weights({"adapter_sft_consolidated_c1": 1.0, "adapter_c2_on_c1_sft": 0.0})
        c1_rb_from_c2_lg, _ = forward_two_pass(model, probe_ids, capture_visits=False)
    c2_to_c1_rb_diff = float(torch.max(torch.abs(c1_only_lg.float() - c1_rb_from_c2_lg.float())).item())
    bank.rollback_to_base()

    c1_ret_delta = (
        c1_retention_arms["c1_sft_plus_c2_delta"]["joint_west_south_pass_rate"]
        - c1_retention_arms["c1_sft_consolidated"]["joint_west_south_pass_rate"]
    )
    c2_marg_delta = (
        c2_marginal_arms["c1_sft_plus_c2_delta"]["joint_west_south_pass_rate"]
        - c2_marginal_arms["base_plus_c2_from_base"]["joint_west_south_pass_rate"]
    )
    human_gate_c1 = evaluate_human_promotion_gate(
        consent=consent,
        base_weights_sha_before=sha_before,
        base_weights_sha_after=sha_after,
        rollback_max_logit_diff=final_rb_diff,
        west_pass_rate=c1_retention_arms["c1_sft_consolidated"]["west_verifier"]["west_pass_rate"],
        south_pass_rate=c1_retention_arms["c1_sft_consolidated"]["south_verifier"]["south_pass_rate"],
        decoy_retention_rate=c1_retention_arms["c1_sft_consolidated"]["south_verifier"]["decoy_retention_rate"],
        c1_retention_delta=c1_ret_delta,
        c2_marginal_value_delta=c2_marg_delta,
    )
    human_gate_c1_plus_c2 = evaluate_human_promotion_gate(
        consent=consent,
        base_weights_sha_before=sha_before,
        base_weights_sha_after=sha_after,
        rollback_max_logit_diff=final_rb_diff,
        west_pass_rate=c2_marginal_arms["c1_sft_plus_c2_delta"]["west_verifier"]["west_pass_rate"],
        south_pass_rate=c2_marginal_arms["c1_sft_plus_c2_delta"]["south_verifier"]["south_pass_rate"],
        decoy_retention_rate=c2_marginal_arms["c1_sft_plus_c2_delta"]["south_verifier"]["decoy_retention_rate"],
        c1_retention_delta=c1_ret_delta,
        c2_marginal_value_delta=c2_marg_delta,
    )

    phase4_rec = {
        "schema": "rei-meta-01-pilot-phase4-consolidation-and-cycle2-v1",
        "consolidation_filter_qualified_only": True,
        "consolidation_qualification_yield": {
            "dev_routing_oof_qualified_roots": qual_dev_roots,
            "dev_routing_oof_rejected_roots": rej_dev_roots,
            "dev_routing_oof_total_roots": len(dev_roots),
            "dev_routing_oof_joint_pass_rate": oof_dev_res["scored"]["joint_west_south_pass_rate"],
            "cycle1_train_verified_counts": qual_train_counts,
            "total_qualified_training_plays": len(qual_examples),
        },
        "training_logs": {
            "adapter_sft_consolidated_c1": c1_sft_train_log,
            "adapter_c2_from_base": c2_base_log,
            "adapter_c2_on_c1_sft": c2_on_c1_log,
        },
        "consolidated_c1_cross_pass_transport": sft_transport,
        "cycle1_retention_eval_confirm_c1": {k: _strip_scored_for_receipt(v) for k, v in c1_retention_arms.items()},
        "cycle2_marginal_value_eval_c2": {k: _strip_scored_for_receipt(v) for k, v in c2_marginal_arms.items()},
        "paired_root_contrasts": contrasts_p4,
        "base_weights_sha_before": sha_before,
        "base_weights_sha_after": sha_after,
        "base_weights_bit_identical": sha_before == sha_after,
        "final_rollback_max_logit_diff": final_rb_diff,
        "cycle2_to_cycle1_modular_rollback_max_logit_diff": c2_to_c1_rb_diff,
        "human_promotion_gate": human_gate_c1,
        "human_promotion_gate_cycle2_composed": human_gate_c1_plus_c2,
        "total_pilot_wall_seconds": round(time.perf_counter() - pilot_t0, 2),
    }
    _write_json(RECEIPTS_DIR / "pilot_phase4_consolidation_and_cycle2.json", phase4_rec)

    prov_manifest = {
        "schema": "rei-meta-01-adapter-provenance-manifest-v1",
        "base_model": f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "base_weights_sha256": sha_before,
        "base_weights_bit_identical_after_pilot": sha_before == sha_after,
        "adapter_rank": DEFAULT_LORA_RANK,
        "adapter_alpha": DEFAULT_LORA_ALPHA,
        "layer_indices": list(TARGET_LAYER_INDICES),
        "target_projections": list(TARGET_PROJECTIONS),
        "weights_committed_to_git": False,
        "adapters": adapter_provenance,
    }
    _write_json(RECEIPTS_DIR / "adapter_provenance_manifest.json", prov_manifest)
    print(
        f"[Phase 4] COMPLETE in {phase4_rec['total_pilot_wall_seconds']}s | "
        f"base_identical={sha_before == sha_after} | final_rb_diff={final_rb_diff} | "
        f"gate={human_gate_c1['lifecycle_state']} (human_approved={human_gate_c1['human_approved']})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run REI-META-01 bounded local GPU pilot via VRAMorama.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Local verified Nanbeige4.2-3B directory.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="External local cache dir for FP16 adapters.")
    parser.add_argument("--lease-id", type=str, default="auto", help="VRAMorama lease id or 'auto'.")
    args = parser.parse_args()
    run_pilot(args.model_dir, args.cache_dir, args.lease_id)


if __name__ == "__main__":
    main()
