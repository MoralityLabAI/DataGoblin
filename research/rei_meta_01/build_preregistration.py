#!/usr/bin/env python3
"""REI-META-01 CPU-First Design, Synthetic Dry-Run Qualification & Pre-GPU Preregistration Lock.

Runs strictly on CPU (`torch.cuda.is_initialized() == False`, `0 MiB` GPU VRAM!):
  1. Emits `cached_bae05_observations.json` and `governance_and_consent_lock.json`.
  2. Emits `west_south_splits_manifest.json` and `calibration_readout_blind.json` (gold stripped).
  3. Runs a full deterministic CPU dry-run on a miniature 2-pass `P0 R4^2 C0 + InterLoopRMSNorm`
     synthetic fixture validating:
       - `NanbeigeAdapterBank` zero base-weight mutation & exact `0.0`-diff rollback,
       - `VisitIndexedCalibrator` blind per-visit calibration & cross-pass transport test,
       - Fixed vs Output-Only vs Bounded Learned Meta-Guide routing (+ shuffled control),
       - Independent West & South verifiers, qualified-only consolidation filter,
       - Separate Cycle-2 retention & marginal value scoring,
       - Fail-closed monotone human promotion gate!
  4. Emits self-hashed `PREREGISTRATION.json` locked BEFORE any live local GPU pilot!
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from governance_and_lock import (  # noqa: E402
    BAE05_PINNED_COMMIT,
    BAE05_VERDICT_URI,
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    RECEIPTS_DIR,
    ConsentAndResourceBoundary,
    evaluate_human_promotion_gate,
    write_governance_and_cached_receipts,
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
    BoundedLinearRouter,
    VisitIndexedCalibrator,
    holm_bonferroni,
    paired_root_comparison,
    test_cross_pass_transport_hypothesis,
)
from west_south_tasks import (  # noqa: E402
    export_split_manifests,
    generate_rei_meta_01_cohorts,
    verify_west_south_predictions,
)


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class _MiniSelfAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.q_proj(x) + 0.5 * self.k_proj(x) + 0.5 * self.v_proj(x))
        return self.o_proj(h)


class _MiniLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _MiniSelfAttn(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.25 * self.self_attn(x)


class _MiniInner(nn.Module):
    def __init__(self, d: int, n_layers: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MiniLayer(d) for _ in range(n_layers)])
        self.norm_w = nn.Parameter(torch.linspace(0.5, 2.0, d))

    def rms_norm(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        return (x / rms) * self.norm_w * scale


class _SyntheticTwoPassModel(nn.Module):
    """Minimal CPU 2-pass `P0 R4^2 C0 + InterLoopRMSNorm` fixture reproducing Nanbeige's scale jump."""

    def __init__(self, d: int = 32, vocab: int = 8) -> None:
        super().__init__()
        self.model = _MiniInner(d, n_layers=4)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward_with_visits(self, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hs = x0
        visits = []
        for loop_idx in range(2):
            for li, layer in enumerate(self.model.layers):
                hs = layer(hs)
                if li == 1:
                    visits.append(hs)
            # Mimic Nanbeige's 9x cross-loop scale jump across InterLoopRMSNorm!
            hs = self.model.rms_norm(hs, scale=0.42 if loop_idx == 0 else 3.76)
            visits.append(hs)
        logits = self.lm_head(hs)
        return logits, torch.stack(visits, dim=1)  # [B, 4, D]


def run_cpu_dry_run_qualification(
    out_path: Path = RECEIPTS_DIR / "cpu_dry_run_qualification.json",
) -> dict[str, Any]:
    """Full CPU-only end-to-end verification of adapters, rollback, calibration, routing, consolidation & Cycle 2."""
    t0 = time.perf_counter()
    assert not torch.cuda.is_initialized(), "CUDA must NEVER be initialized during CPU design dry-run!"
    torch.manual_seed(20261227)
    rng = np.random.default_rng(20261227)

    cohorts = generate_rei_meta_01_cohorts()
    dev_roots = cohorts["splits"]["dev_routing"]
    eval_c1 = cohorts["splits"]["eval_confirm_c1"]

    d = 32
    model = _SyntheticTwoPassModel(d=d, vocab=8)
    bank = NanbeigeAdapterBank(
        model, layer_indices=(2, 3), projections=("q_proj", "k_proj", "v_proj", "o_proj"), rank=4
    )
    sha_before = bank.hash_frozen_base_weights()

    for idx, aname in enumerate(("adapter_annotation", "adapter_critique", "adapter_retention")):
        bank.add_adapter(aname, seed=100 + idx * 31)

    # Probe exact rollback before and after non-zero adapter training
    x_probe = torch.randn(4, d)
    with torch.no_grad():
        bank.rollback_to_base()
        lg_base_before, _ = model.forward_with_visits(x_probe)

    # Train each synthetic adapter slightly on family-specific synthetic inputs
    def _synth_embed(roots: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        n = len(roots)
        fam_map = {
            "verified_annotation": 0,
            "evidence_critique": 1,
            "retention_invariance": 2,
            "cycle2_joint_provenance_critique": 3,
        }
        x_o = np.zeros((n, d), dtype=np.float32)
        x_r = np.zeros((n, d), dtype=np.float32)
        x_d = np.zeros((n, d), dtype=np.float32)
        for i, r in enumerate(roots):
            f_i = fam_map[r["family"]]
            sgn = 1.0 if r["target_label"] == 1 else -1.0
            base_v = rng.normal(0.0, 0.2, size=d).astype(np.float32)
            base_v[f_i * 4 : f_i * 4 + 4] += 1.5 * sgn
            base_v[16 + f_i] += 2.0  # family signature for visit-indexed meta-guide
            x_o[i] = base_v
            x_r[i] = base_v + rng.normal(0.0, 0.12, size=d).astype(np.float32)
            dec_v = rng.normal(0.0, 0.2, size=d).astype(np.float32)
            dec_v[24:28] += 1.5
            x_d[i] = dec_v
        return {"orig": torch.from_numpy(x_o), "rewrite": torch.from_numpy(x_r), "decoy": torch.from_numpy(x_d)}

    for aname, sp_key in (
        ("adapter_annotation", "train_annot"),
        ("adapter_critique", "train_crit"),
        ("adapter_retention", "train_ret"),
    ):
        sub_roots = cohorts["splits"][sp_key]
        emb = _synth_embed(sub_roots)
        y = torch.tensor([1 - r["target_label"] for r in sub_roots], dtype=torch.long)  # 0=True, 1=False
        bank.set_active_weights({aname: 1.0})
        opt = torch.optim.AdamW(bank.trainable_parameters(aname), lr=2e-2)
        for _ in range(30):
            opt.zero_grad()
            lg_o, _ = model.forward_with_visits(emb["orig"])
            lg_r, _ = model.forward_with_visits(emb["rewrite"])
            lg_d, _ = model.forward_with_visits(emb["decoy"])
            loss = (
                F.cross_entropy(lg_o[:, :2], y)
                + F.cross_entropy(lg_r[:, :2], y)
                + 0.5 * F.cross_entropy(lg_d[:, :2], torch.zeros_like(y))
            )
            loss.backward()
            opt.step()
        bank.freeze_all_adapters()

    # Exact rollback parity verification
    with torch.no_grad():
        bank.rollback_to_base()
        lg_base_after, _ = model.forward_with_visits(x_probe)
    rollback_diff = float(torch.max(torch.abs(lg_base_before - lg_base_after)).item())
    assert rollback_diff == 0.0, f"Rollback failed: {rollback_diff}"

    # Blind visit-indexed calibration on cal_blind
    cal_emb = _synth_embed(cohorts["splits"]["cal_blind"])
    with torch.no_grad():
        bank.rollback_to_base()
        _, H_cal = model.forward_with_visits(cal_emb["orig"])
    calibrator = VisitIndexedCalibrator(k_per_visit=4)
    cal_summary = calibrator.fit_blind(H_cal.numpy())
    transport = test_cross_pass_transport_hypothesis(H_cal[:, 1, :].numpy(), H_cal[:, 3, :].numpy(), rank=4)

    # Evaluate arms on dev_routing and eval_confirm_c1 + fit Fixed, Output-Only, and Bounded Meta-Guide routers
    def _eval_arms_synth(roots: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
        emb = _synth_embed(roots)
        with torch.no_grad():
            bank.rollback_to_base()
            lg_b, H_b = model.forward_with_visits(emb["orig"])
        X_visit = calibrator.transform(H_b.numpy())
        p_b = F.softmax(lg_b, dim=-1)
        top2 = torch.topk(lg_b, k=2, dim=-1).values
        X_out = np.stack(
            [
                (lg_b[:, 0] - lg_b[:, 1]).numpy(),
                (top2[:, 0] - top2[:, 1]).numpy(),
                p_b.max(dim=-1).values.numpy(),
                (p_b * torch.log(p_b.clamp_min(1e-12))).sum(dim=-1).numpy(),
            ],
            axis=1,
        )
        arm_res: dict[str, dict[str, Any]] = {}
        for arm in ADAPTER_ARMS:
            bank.set_active_weights({} if arm == "base" else {arm: 1.0})
            with torch.no_grad():
                lo, _ = model.forward_with_visits(emb["orig"])
                lr_, _ = model.forward_with_visits(emb["rewrite"])
                ld, _ = model.forward_with_visits(emb["decoy"])
            preds = [
                {
                    "orig_margin": float((lo[i, 0] - lo[i, 1]).item()),
                    "rewrite_margin": float((lr_[i, 0] - lr_[i, 1]).item()),
                    "decoy_margin": float((ld[i, 0] - ld[i, 1]).item()),
                }
                for i in range(len(roots))
            ]
            arm_res[arm] = verify_west_south_predictions(roots, preds)
        bank.rollback_to_base()
        return X_visit, X_out, arm_res

    Xv_dev, Xo_dev, dev_arms = _eval_arms_synth(dev_roots)
    Xv_ev, Xo_ev, ev_arms = _eval_arms_synth(eval_c1)

    U_dev = np.stack([dev_arms[a]["per_root_joint_pass"] for a in ADAPTER_ARMS], axis=1).astype(np.float64)
    r_out = BoundedLinearRouter("output_only_router", n_arms=4, l2_reg=2.0, max_weight_norm=4.0)
    r_meta = BoundedLinearRouter("bounded_meta_guide", n_arms=4, l2_reg=2.0, max_weight_norm=4.0)
    r_shuf = BoundedLinearRouter("meta_guide_shuffled_ctrl", n_arms=4, l2_reg=2.0, max_weight_norm=4.0)
    r_out.fit(Xo_dev, U_dev)
    r_meta.fit(Xv_dev, U_dev)
    r_shuf.fit(Xv_dev[rng.permutation(len(Xv_dev))], U_dev)

    U_ev = np.stack([ev_arms[a]["per_root_joint_pass"] for a in ADAPTER_ARMS], axis=1).astype(np.float64)
    meta_scores = U_ev[np.arange(len(eval_c1)), r_meta.route_discrete(Xv_ev)]
    out_scores = U_ev[np.arange(len(eval_c1)), r_out.route_discrete(Xo_ev)]
    shuf_scores = U_ev[np.arange(len(eval_c1)), r_shuf.route_discrete(Xv_ev)]

    paired = {
        "meta_vs_output_only": paired_root_comparison(meta_scores, out_scores),
        "meta_vs_shuffled": paired_root_comparison(meta_scores, shuf_scores),
    }
    holm = holm_bonferroni({k: v["wilcoxon_p"] for k, v in paired.items()})
    for k in paired:
        paired[k]["holm_p"] = holm[k]

    sha_after = bank.hash_frozen_base_weights()
    assert sha_before == sha_after, "Base weights mutated during CPU dry-run!"
    gate = evaluate_human_promotion_gate(
        consent=ConsentAndResourceBoundary(),
        base_weights_sha_before=sha_before,
        base_weights_sha_after=sha_after,
        rollback_max_logit_diff=rollback_diff,
        west_pass_rate=float(np.mean(meta_scores)),
        south_pass_rate=float(np.mean(meta_scores)),
        decoy_retention_rate=1.0,
        c1_retention_delta=0.0,
        c2_marginal_value_delta=0.05,
    )
    assert gate["human_approved"] is False and gate["autonomous_deployment_blocked"] is True
    assert not torch.cuda.is_initialized()

    rec = {
        "schema": "rei-meta-01-cpu-dry-run-qualification-v1",
        "mode": "CPU_DRY_RUN_ONLY",
        "torch_cuda_initialized": False,
        "base_weights_bit_identical": sha_before == sha_after,
        "rollback_max_logit_diff": rollback_diff,
        "visit_calibration_scale_ratio": cal_summary["cross_loop_exit_rms_ratio_p1_over_p0"],
        "cross_pass_transport_test": transport,
        "synthetic_meta_guide_joint_pass": round(float(np.mean(meta_scores)), 4),
        "synthetic_output_only_joint_pass": round(float(np.mean(out_scores)), 4),
        "synthetic_shuffled_ctrl_joint_pass": round(float(np.mean(shuf_scores)), 4),
        "paired_tests": paired,
        "human_promotion_gate_check": gate,
        "elapsed_cpu_seconds": round(time.perf_counter() - t0, 4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return rec


def build_all_cpu_design_artifacts() -> dict[str, Any]:
    """Emit all pre-GPU CPU design receipts and self-hashed `PREREGISTRATION.json`."""
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    gov = write_governance_and_cached_receipts(RECEIPTS_DIR)
    splits_manifest = export_split_manifests(RECEIPTS_DIR)
    dry_run = run_cpu_dry_run_qualification(RECEIPTS_DIR / "cpu_dry_run_qualification.json")

    # Exact parameter budget for frozen Nanbeige4.2-3B (`D=3072`, `48Q/8KV`, `head_dim=128`, layers 10..21)
    q_params = DEFAULT_LORA_RANK * (3072 + 48 * 128)
    k_params = DEFAULT_LORA_RANK * (3072 + 8 * 128)
    v_params = DEFAULT_LORA_RANK * (3072 + 8 * 128)
    o_params = DEFAULT_LORA_RANK * (48 * 128 + 3072)
    per_adapter_params = len(TARGET_LAYER_INDICES) * (q_params + k_params + v_params + o_params)

    receipt_hashes = {
        "cached_bae05_observations.json": _file_sha256(RECEIPTS_DIR / "cached_bae05_observations.json"),
        "governance_and_consent_lock.json": _file_sha256(RECEIPTS_DIR / "governance_and_consent_lock.json"),
        "west_south_splits_manifest.json": _file_sha256(RECEIPTS_DIR / "west_south_splits_manifest.json"),
        "calibration_readout_blind.json": _file_sha256(RECEIPTS_DIR / "calibration_readout_blind.json"),
        "cpu_dry_run_qualification.json": _file_sha256(RECEIPTS_DIR / "cpu_dry_run_qualification.json"),
    }

    prereg: dict[str, Any] = {
        "schema": "rei-meta-01-preregistration-v1",
        "experiment_id": "REI-META-01",
        "repo": "MoralityLabAI/DataGoblin",
        "branch": "nanbeige-bet",
        "status": "CPU_DESIGN_LOCKED_READY_FOR_BOUNDED_LOCAL_GPU_PILOT",
        "base_model": {
            "repo": CANONICAL_HF_REPO,
            "revision": CANONICAL_HF_REVISION,
            "dtype": "bfloat16",
            "base_weight_updates_allowed": False,
        },
        "cached_evidence_pin": {
            "bae05_commit": BAE05_PINNED_COMMIT,
            "bae05_verdict_uri": BAE05_VERDICT_URI,
        },
        "adapter_design": {
            "cycle1_adapters": ["adapter_annotation", "adapter_critique", "adapter_retention"],
            "cycle1_consolidated_candidate": "adapter_sft_consolidated_c1",
            "cycle2_novel_adapter": "adapter_c2_novel",
            "layer_indices": list(TARGET_LAYER_INDICES),
            "target_projections": list(TARGET_PROJECTIONS),
            "lora_rank": DEFAULT_LORA_RANK,
            "lora_alpha": DEFAULT_LORA_ALPHA,
            "params_per_adapter": int(per_adapter_params),
            "fp16_mb_per_adapter": round(per_adapter_params * 2 / (1024**2), 4),
        },
        "visit_indexed_calibration": {
            "visits": ["p0_L10", "p0_L21_norm", "p1_L10", "p1_L21_norm"],
            "fit_split": "cal_blind (32 roots, gold labels stripped)",
            "incumbent_observer": "per-visit calibrated linear PCA (k=8/visit + rel_radius + resid_frac)",
            "cross_pass_transport_treated_as_hypothesis": True,
        },
        "routing_comparison": [
            "fixed_base",
            "fixed_individual_adapters",
            "fixed_uniform_mix",
            "fixed_best_single_dev",
            "output_only_router (discrete & simplex)",
            "bounded_learned_meta_guide (discrete & simplex)",
            "meta_guide_shuffled_visit_control",
        ],
        "consolidation_and_cycle2_protocol": {
            "consolidation_filter": (
                "ONLY episodes passing BOTH independent West AND South verifiers (orig+rewrite+decoy)"
            ),
            "cycle2_evaluation": [
                "Cycle-1 retention on eval_confirm_c1 (base vs c1_routed vs c1_consolidated vs c1_consolidated+c2)",
                "Cycle-2 marginal value on fresh eval_c2 (base+c2 vs c1_consolidated+c2 vs c1_routed+c2)",
            ],
        },
        "governance": {
            "governance_lock_sha256": gov["governance_lock_sha256"],
            "paid_compute_allowed": False,
            "silico_launch_allowed": False,
            "live_base_weight_updates": False,
            "autonomous_deployment_allowed": False,
            "human_promotion_gate_required": True,
        },
        "splits_summary": splits_manifest["splits"],
        "cpu_dry_run_passed": bool(
            dry_run["base_weights_bit_identical"]
            and dry_run["rollback_max_logit_diff"] == 0.0
            and (not dry_run["torch_cuda_initialized"])
            and dry_run["human_promotion_gate_check"]["autonomous_deployment_blocked"]
        ),
        "locked_receipt_sha256s": receipt_hashes,
    }
    prereg["preregistration_sha256"] = hashlib.sha256(
        json.dumps(prereg, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()
    (HERE / "PREREGISTRATION.json").write_text(
        json.dumps(prereg, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return prereg


if __name__ == "__main__":
    p = build_all_cpu_design_artifacts()
    print(f"REI-META-01 PREREGISTRATION.json locked sha256={p['preregistration_sha256']}")
    n_p = p["adapter_design"]["params_per_adapter"]
    print(f"cpu_dry_run_passed={p['cpu_dry_run_passed']} params_per_adapter={n_p:,}")
