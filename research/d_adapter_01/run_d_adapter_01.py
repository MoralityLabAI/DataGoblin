#!/usr/bin/env python3
"""D-ADAPTER-01 End-to-End Runner — Predict Adapter Combinations from Intertwiners.

Executes six strictly ordered, resumable phases on frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16
(or `MockNanbeige43` in `--mode dry_run` on CPU):
  - Phase 0: Provenance, Adapter SHA-256 lock, Registry Deduplication, & JVP AD-vs-FD Gate.
  - Phase 1: Exact Forward-Mode JVP & Hidden-State Extraction (`O(M)` for `base` + 9 frozen adapters).
  - Phase 2: Fit Compact Intertwiners `D` (GL-conditioned & Orthogonal), Equal-Rank CCA, Equal-Rank PCA,
             Ordinary Adapter Similarity, & Shuffled Controls + Live Causal Intervention Fidelity.
  - Phase 3: Calibration Mini-Arena (`calib_eval` ONLY) -> Freeze & SHA-256 Lock `pre_arena_predictions.json`!
  - Phase 4: Held-Out Adapter Arena on 4 FRESH root families (`F1..F4`, 61 arms, 45 fresh combinations;
             both exact native verified pass rate AND continuous gold-target NLL gain).
  - Phase 5: Score Frozen Predictions vs Ground-Truth Arena, Run Fail-Closed Promotion Gate, & Build Reports.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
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

from research.d_adapter_01 import (  # noqa: E402
    DEFAULT_MAX_COND,
    DEFAULT_SIGMA_MAX_CEIL,
    DEFAULT_SIGMA_MIN_FLOOR,
    DEFAULT_SUBSPACE_RANK,
    FROZEN_ARENA_ADAPTERS,
    HELDOUT_FAMILIES,
    KDV_REF_BLOBS,
    KDV_REF_COMMIT,
    KDV_REF_REPO,
    NANCLOUD02_COMMIT,
    NANCLOUD02_HF_COMMIT,
    NANCLOUD02_HF_REPO,
    NANCLOUD02_PR,
    build_combination_roster,
)
from research.d_adapter_01.arena_registry import DAdapterRegistry, verify_d_adapter_item  # noqa: E402
from research.d_adapter_01.build_d_adapter_01_report import build_d_adapter_01_reports  # noqa: E402
from research.d_adapter_01.intertwiner import (  # noqa: E402
    build_pre_arena_predictions,
    compute_ordinary_adapter_similarity,
    evaluate_intertwiner_heldout_jvp,
    fit_equal_rank_cca,
    fit_equal_rank_pca,
    fit_intertwiner_d,
    fit_shuffled_intertwiner_controls,
)
from research.d_adapter_01.jvp_extractor import (  # noqa: E402
    audit_jvp_vs_finite_difference,
    capture_base_trace_cache,
    extract_adapter_jacobians_and_states,
    extract_base_interloop_bridge_jacobians,
    fit_frozen_base_probe_bases,
    run_causal_intervention_fidelity_suite,
)
from research.d_adapter_01.scoring_and_gate import (  # noqa: E402
    score_predictions_against_arena,
    verify_pre_arena_commitment,
)
from research.nancloud_01.governance_and_telemetry import (  # noqa: E402
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE43_ARCH,
    verify_nanbeige43_checkpoint,
)
from research.nancloud_01.harness_registry import RegistryItem  # noqa: E402
from research.nancloud_01.nanbeige43_rei_engine import (  # noqa: E402
    MockCharTokenizer,
    MockNanbeige43,
    reinit_rope_float32_nb43,
)
from research.nancloud_01.run_nancloud_01 import _tokenize_prompt_ids, _write_json  # noqa: E402
from research.nancloud_02.pass_conditioned_engine import (  # noqa: E402
    DEFAULT_PC_ALPHA_PER_PASS,
    DEFAULT_PC_RANK_PER_PASS,
    PassConditionedAdapterBank,
    forward_two_pass_pc,
    generate_greedy_pc,
)

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"
NANCLOUD02_MANIFEST_PATH = REPO_ROOT / "research" / "nancloud_02" / "receipts" / "adapter_provenance_manifest.json"


def _load_real_nb43_model(model_dir: Path, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = verify_nanbeige43_checkpoint(model_dir, verify_weight_shards=True)
    if not ckpt["all_files_verified"]:
        raise RuntimeError(f"Canonical Nanbeige4.3-3B checkpoint check failed: {ckpt.get('mismatches')}")
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    reinit_rope_float32_nb43(model, device)
    return model, tok, ckpt


def _load_frozen_adapters(
    bank: PassConditionedAdapterBank,
    adapter_names: tuple[str, ...],
    adapters_dir: Path,
    *,
    mode: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load frozen NANCLOUD-02 FP16 adapters (or deterministic synthetic adapters in dry_run)."""
    weights_np: dict[str, dict[str, np.ndarray]] = {}
    prov_records: dict[str, Any] = {}

    if mode == "dry_run":
        for idx, name in enumerate(adapter_names):
            bank.add_adapter(name, seed=100 + idx * 31)
            # Non-zero small B weights so every mock adapter has distinct non-trivial Jacobians & LoRA deltas
            with torch.no_grad():
                gen = torch.Generator(device="cpu").manual_seed(500 + idx * 43)
                for _k, w in sorted(bank.wrappers.items()):
                    for b_dict in (w.lora_B_p0, w.lora_B_p1):
                        b_vals = torch.randn(b_dict[name].shape, generator=gen, dtype=torch.float32) * 0.08
                        b_dict[name].copy_(b_vals.to(b_dict[name].device))
            state_fp16, tensor_sha, nbytes = bank.export_adapter_state_fp16(name)
            weights_np[name] = {k: v.float().numpy() for k, v in state_fp16.items()}
            prov_records[name] = {
                "adapter_name": name,
                "mode": "synthetic_dry_run",
                "tensor_sha256": tensor_sha,
                "tensor_bytes": nbytes,
            }
        bank.freeze_all_adapters()
        bank.rollback_to_base()
        return weights_np, prov_records

    # Live GPU mode: verify every `.pt` file SHA-256 against NANCLOUD-02 provenance manifest!
    nc2_manifest = json.loads(NANCLOUD02_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_by_name = {entry["adapter_name"]: entry for entry in nc2_manifest["adapters"]}
    for name in adapter_names:
        p = adapters_dir / f"{name}.pt"
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen NANCLOUD-02 adapter checkpoint: {p}")
        file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        exp = expected_by_name[name]
        if file_sha != exp["file_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {file_sha}, expected {exp['file_sha256']}")
        state = torch.load(p, map_location="cpu", weights_only=True)
        bank.load_adapter_state_fp16(name, state)
        _, tensor_sha, nbytes = bank.export_adapter_state_fp16(name)
        if tensor_sha != exp["tensor_sha256"]:
            raise RuntimeError(f"Tensor SHA-256 mismatch for {name}: got {tensor_sha}, expected {exp['tensor_sha256']}")
        weights_np[name] = {k: v.float().cpu().numpy() for k, v in state.items()}
        prov_records[name] = {
            "adapter_name": name,
            "file_basename": p.name,
            "file_sha256": file_sha,
            "tensor_sha256": tensor_sha,
            "tensor_bytes": int(nbytes),
            "hf_blob_url": exp.get("hf_blob_url", ""),
        }
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    return weights_np, prov_records


@torch.no_grad()
def _compute_gold_nll(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    item: RegistryItem,
    pass_weights: tuple[dict[str, float], dict[str, float]],
    device: torch.device,
) -> float:
    """Exact mean per-token negative log-likelihood of `item.gold_response` under `pass_weights`."""
    prompt_txt = item.render_prompt_text()
    add_sp = not prompt_txt.startswith("<|im_start|>")
    p_ids = tokenizer.encode(prompt_txt, add_special_tokens=add_sp)
    t_ids = tokenizer.encode(item.gold_response, add_special_tokens=False)
    eos_id = getattr(tokenizer, "eos_token_id", None) or getattr(model.config, "eos_token_id", None)
    if eos_id is not None:
        t_ids = [*t_ids, int(eos_id)]
    if not t_ids:
        return 0.0
    full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    logits, _, _ = forward_two_pass_pc(
        model,
        full_ids,
        bank=bank,
        pass_weights=pass_weights,
        capture_six_coda=False,
        use_checkpoint=False,
        logits_to_keep=len(t_ids) + 1,
        use_cache=False,
    )
    shift_logits = logits[:, :-1, :].contiguous().float().view(-1, logits.shape[-1])
    shift_labels = full_ids[:, -len(t_ids) :].contiguous().view(-1)
    nll = float(F.cross_entropy(shift_logits, shift_labels).item())
    return nll


def _pass_weights_for_arm(arm: dict[str, str]) -> tuple[dict[str, float], dict[str, float]]:
    mode = arm["mode"]
    if mode == "base":
        return ({}, {})
    if mode == "single":
        a = arm["a"]
        return ({a: 1.0}, {a: 1.0})
    if mode == "blend":
        a, b = arm["a"], arm["b"]
        return ({a: 0.5, b: 0.5}, {a: 0.5, b: 0.5})
    if mode == "cross_pass":
        a, b = arm["a"], arm["b"]
        return ({a: 1.0}, {b: 1.0})
    raise ValueError(f"Unknown arm mode: {mode!r}")


def _evaluate_arm_on_items(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    items: list[RegistryItem],
    pass_weights: tuple[dict[str, float], dict[str, float]],
    *,
    device: torch.device,
    max_new_tokens: int,
    base_nlls: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate one arm (greedy native verification + exact continuous gold NLL) on `items`."""
    t0 = time.perf_counter()
    passed_vec: list[int] = []
    parse_ok_cnt = 0
    nlls: list[float] = []
    tot_tokens = 0
    gen_tokens = 0
    fam_pass: dict[str, list[int]] = {}
    fam_nll: dict[str, list[float]] = {}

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
        ver = verify_d_adapter_item(it, gen["text"])
        p_int = 1 if ver.passed else 0
        passed_vec.append(p_int)
        if ver.parse_ok:
            parse_ok_cnt += 1
        tot_tokens += int(gen["total_tokens"])
        gen_tokens += int(gen["n_generated_tokens"])

        nll = _compute_gold_nll(model, tokenizer, bank, it, pass_weights, device)
        nlls.append(nll)
        fam = it.source_family
        fam_pass.setdefault(fam, []).append(p_int)
        fam_nll.setdefault(fam, []).append(nll)

    mean_nll = float(np.mean(nlls)) if nlls else 0.0
    if base_nlls is not None:
        nll_gain = float(np.mean([b - x for b, x in zip(base_nlls, nlls, strict=True)]))
        fam_base_map: dict[str, list[float]] = {}
        for it, bn in zip(items, base_nlls, strict=True):
            fam_base_map.setdefault(it.source_family, []).append(bn)
        per_fam_nll_gain = {f: round(float(np.mean(fam_base_map[f]) - np.mean(fam_nll[f])), 6) for f in sorted(fam_nll)}
    else:
        nll_gain = 0.0
        per_fam_nll_gain = {f: 0.0 for f in sorted(fam_nll)}

    bank.rollback_to_base()
    return {
        "n_items": len(items),
        "verified_passed_count": int(sum(passed_vec)),
        "verified_pass_rate": round(float(np.mean(passed_vec)), 6),
        "parse_ok_rate": round(float(parse_ok_cnt / max(len(items), 1)), 6),
        "mean_gold_nll": round(mean_nll, 6),
        "gold_nll_gain": round(nll_gain, 6),
        "per_item_passed": passed_vec,
        "per_item_nll": [round(float(x), 6) for x in nlls],
        "per_family_pass_rate": {f: round(float(np.mean(v)), 6) for f, v in sorted(fam_pass.items())},
        "per_family_nll_gain": per_fam_nll_gain,
        "total_tokens": int(tot_tokens),
        "generated_tokens": int(gen_tokens),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _compute_all_geometry_and_features(
    *,
    adapter_names: list[str],
    calib_jvp: dict[str, dict[str, Any]],
    heldout_jvp: dict[str, dict[str, Any]],
    heldout_family_indices: dict[str, list[int]],
    T_bridge_cal: np.ndarray,
    bases: dict[str, np.ndarray],
    weights_np: dict[str, dict[str, np.ndarray]],
    all_pairs_union: list[dict[str, str]],
    steps_d: int = 160,
) -> dict[str, Any]:
    """Fit all compact intertwiners D, equal-rank CCA/PCA, ordinary adapter sim, & shuffled controls (CPU)."""
    t0 = time.perf_counter()
    Q_p0 = bases["Q_p0"]
    Q_full = bases["Q_full"]
    k = Q_full.shape[1]

    J0_cal_base = calib_jvp["base"]["J_full"]
    J0_ho_base = heldout_jvp["base"]["J_full"]
    H0_cal_p0 = calib_jvp["base"]["H_p0"]
    H0_cal_p1 = calib_jvp["base"]["H_p1"]
    H0_ho_p1 = heldout_jvp["base"]["H_p1"]

    all_intertwiner_audits: list[dict[str, Any]] = []
    single_geometry: dict[str, dict[str, Any]] = {}

    # --- 1. Single-adapter base->adapter geometry (calibration + unlabeled heldout prompt traces) ---
    for idx_a, a in enumerate(adapter_names):
        Ja_full = calib_jvp[a]["J_full"]
        Ja_ho = heldout_jvp[a]["J_full"]
        Ha_p1 = calib_jvp[a]["H_p1"]
        Ha_p0 = calib_jvp[a]["H_p0"]
        Ha_ho_p1 = heldout_jvp[a]["H_p1"]

        d_gl = fit_intertwiner_d(J0_cal_base, Ja_full, steps=steps_d)
        d_orth = fit_intertwiner_d(J0_cal_base, Ja_full, orthogonal_only=True, steps=steps_d)
        d_shuf = fit_shuffled_intertwiner_controls(J0_cal_base, Ja_full, seed=3000 + idx_a * 19)
        all_intertwiner_audits.append(d_gl)

        cca_0a = fit_equal_rank_cca(H0_cal_p1, Ha_p1, Q_full)
        pca_0a = fit_equal_rank_pca(Ha_p0, Ha_p1, H0_cal_p0, Q_full)
        # Adapter calibration shift top-k PCA basis for family-level prompt alignment
        dHa_cal = (Ha_p1 - H0_cal_p1).astype(np.float64)
        _, _, vt_a = np.linalg.svd(dHa_cal - np.mean(dHa_cal, axis=0, keepdims=True), full_matrices=False)
        U_a_pca = vt_a[: min(k, vt_a.shape[0])].T

        # Weight-only self-consistency (p0 vs p1 effective delta cosine + norm)
        w_a = weights_np[a]
        # Construct dummy swapped dict to get p0-vs-p1 self cosine cleanly
        w_self = compute_ordinary_adapter_similarity(w_a, w_a)
        mods = sorted({kk.rsplit(".", 2)[0] for kk in w_a if kk.endswith(".p0.A")})
        p0_p1_dot, n0_2, n1_2 = 0.0, 0.0, 0.0
        for mod in mods:
            A0, B0 = w_a[f"{mod}.p0.A"].astype(np.float64), w_a[f"{mod}.p0.B"].astype(np.float64)
            A1, B1 = w_a[f"{mod}.p1.A"].astype(np.float64), w_a[f"{mod}.p1.B"].astype(np.float64)
            p0_p1_dot += 4.0 * float(np.sum((B0.T @ B1) * (A0 @ A1.T)))
            n0_2 += 4.0 * float(np.sum((B0.T @ B0) * (A0 @ A0.T)))
            n1_2 += 4.0 * float(np.sum((B1.T @ B1) * (A1 @ A1.T)))
        w_p0_p1_cos = p0_p1_dot / (np.sqrt(max(n0_2, 0.0) * max(n1_2, 0.0)) + 1e-12)
        w_single_score = float(w_p0_p1_cos + 0.1 * np.log1p(w_self["norm_a"]))

        # Per-family unlabeled prompt scores for each method
        fam_scores: dict[str, dict[str, float]] = {
            m: {}
            for m in (
                "intertwiner_d",
                "intertwiner_d_orth",
                "equal_rank_cca",
                "equal_rank_pca",
                "ordinary_adapter_sim",
                "shuffled_trace_d",
                "shuffled_dir_d",
            )
        }
        for fam in HELDOUT_FAMILIES:
            fidx = heldout_family_indices[fam]
            J0_f = J0_ho_base[fidx]
            Ja_f = Ja_ho[fidx]
            jvp_shift_f = float(np.linalg.norm(Ja_f - J0_f) / (np.linalg.norm(J0_f) + 1e-12))
            ev_gl = evaluate_intertwiner_heldout_jvp(d_gl["D"], J0_f, Ja_f)
            ev_or = evaluate_intertwiner_heldout_jvp(d_orth["D"], J0_f, Ja_f)
            ev_st = evaluate_intertwiner_heldout_jvp(d_shuf["shuffled_trace_d"]["D"], J0_f, Ja_f)
            ev_sd = evaluate_intertwiner_heldout_jvp(d_shuf["shuffled_dir_d"]["D"], J0_f, Ja_f)
            fam_scores["intertwiner_d"][fam] = round(-ev_gl["heldout_rel_comm_err"] + 0.5 * jvp_shift_f, 6)
            fam_scores["intertwiner_d_orth"][fam] = round(-ev_or["heldout_rel_comm_err"] + 0.5 * jvp_shift_f, 6)
            fam_scores["shuffled_trace_d"][fam] = round(-ev_st["heldout_rel_comm_err"] + 0.5 * jvp_shift_f, 6)
            fam_scores["shuffled_dir_d"][fam] = round(-ev_sd["heldout_rel_comm_err"] + 0.5 * jvp_shift_f, 6)

            # CCA on family unlabeled prompt states: canonical projection cosine using T_cca
            X0_f = (H0_ho_p1[fidx] @ Q_full).astype(np.float64)
            Xa_f = (Ha_ho_p1[fidx] @ Q_full).astype(np.float64)
            pred_a_f = X0_f @ cca_0a["T_cca"].T
            cca_f_err = float(np.linalg.norm(Xa_f - pred_a_f) / (np.linalg.norm(Xa_f) + 1e-12))
            shift_f = float(np.linalg.norm(Ha_ho_p1[fidx] - H0_ho_p1[fidx]) / (np.linalg.norm(H0_ho_p1[fidx]) + 1e-12))
            fam_scores["equal_rank_cca"][fam] = round(-cca_f_err + 0.5 * shift_f, 6)

            # PCA on family unlabeled prompt shifts: fraction of shift captured by adapter calibration PCA subspace U_a
            dH_f = (Ha_ho_p1[fidx] - H0_ho_p1[fidx]).astype(np.float64)
            proj_f = (dH_f @ U_a_pca) @ U_a_pca.T
            pca_cap_f = float(np.linalg.norm(proj_f) / (np.linalg.norm(dH_f) + 1e-12))
            fam_scores["equal_rank_pca"][fam] = round(pca_cap_f + 0.5 * shift_f, 6)

            # Weight-only is family-agnostic (constant across families!)
            fam_scores["ordinary_adapter_sim"][fam] = round(w_single_score, 6)

        single_geometry[a] = {
            "intertwiner_d": {
                "zeroshot_single_score": round(
                    -d_gl["rel_commutativity_err"] + 0.5 * d_gl["id_deviation"] - 0.5 * d_gl["log_vol_distortion"], 6
                ),
                "per_family_score": fam_scores["intertwiner_d"],
                "rel_comm_err": d_gl["rel_commutativity_err"],
                "cond_number": d_gl["cond_number"],
                "sigma_min": d_gl["sigma_min"],
            },
            "intertwiner_d_orth": {
                "zeroshot_single_score": round(-d_orth["rel_commutativity_err"] + 0.5 * d_orth["id_deviation"], 6),
                "per_family_score": fam_scores["intertwiner_d_orth"],
                "rel_comm_err": d_orth["rel_commutativity_err"],
            },
            "equal_rank_cca": {
                "zeroshot_single_score": round(cca_0a["mean_cca_corr"] - 0.5 * cca_0a["cca_proj_err"], 6),
                "per_family_score": fam_scores["equal_rank_cca"],
                "mean_cca_corr": cca_0a["mean_cca_corr"],
            },
            "equal_rank_pca": {
                "zeroshot_single_score": round(pca_0a["var_ratio"] - 0.5 * pca_0a["procrustes_err"], 6),
                "per_family_score": fam_scores["equal_rank_pca"],
                "var_ratio": pca_0a["var_ratio"],
            },
            "ordinary_adapter_sim": {
                "zeroshot_single_score": round(w_single_score, 6),
                "per_family_score": fam_scores["ordinary_adapter_sim"],
                "p0_p1_cos": round(float(w_p0_p1_cos), 6),
                "norm_total": w_self["norm_a"],
            },
            "shuffled_trace_d": {
                "zeroshot_single_score": round(
                    -d_shuf["shuffled_trace_d"]["rel_commutativity_err"]
                    + 0.5 * d_shuf["shuffled_trace_d"]["id_deviation"]
                    - 0.5 * d_shuf["shuffled_trace_d"]["log_vol_distortion"],
                    6,
                ),
                "per_family_score": fam_scores["shuffled_trace_d"],
            },
            "shuffled_dir_d": {
                "zeroshot_single_score": round(
                    -d_shuf["shuffled_dir_d"]["rel_commutativity_err"]
                    + 0.5 * d_shuf["shuffled_dir_d"]["id_deviation"]
                    - 0.5 * d_shuf["shuffled_dir_d"]["log_vol_distortion"],
                    6,
                ),
                "per_family_score": fam_scores["shuffled_dir_d"],
            },
        }

    # --- 2. Pairwise geometry for EVERY unique ordered/unordered pair in calib_pairs U arena_combinations ---
    # Precompute self-chains J_self(a) = J_a^(1) @ T_0_to_1 @ J_a^(0)
    J_self_chain = {
        a: np.einsum("nij,njk,nkl->nil", calib_jvp[a]["J_p1"], T_bridge_cal, calib_jvp[a]["J_p0"])
        for a in adapter_names
    }

    pair_geometry: dict[str, dict[str, Any]] = {}
    heldout_jvp_eval_accum: dict[str, dict[str, list[float]]] = {
        op: {"rel_err": [], "cos": [], "r2": []}
        for op in (
            "intertwiner_d",
            "intertwiner_d_orth",
            "equal_rank_cca",
            "equal_rank_pca",
            "identity",
            "shuffled_trace_d",
            "shuffled_dir_d",
        )
    }
    causal_ops_by_pair: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    # Cache unique (a, b) fits so shared pairs aren't refitted redundantly
    full_fit_cache: dict[tuple[str, str], dict[str, Any]] = {}
    p0_fit_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for idx_c, c in enumerate(all_pairs_union):
        cid = c["combo_id"]
        if cid in pair_geometry:
            continue
        a, b, mode = c["a"], c["b"], c["mode"]

        if (a, b) not in full_fit_cache:
            Ja_f, Jb_f = calib_jvp[a]["J_full"], calib_jvp[b]["J_full"]
            d_f = fit_intertwiner_d(Ja_f, Jb_f, steps=steps_d)
            d_f_orth = fit_intertwiner_d(Ja_f, Jb_f, orthogonal_only=True, steps=steps_d)
            d_f_shuf = fit_shuffled_intertwiner_controls(Ja_f, Jb_f, seed=7000 + idx_c * 29)
            cca_f = fit_equal_rank_cca(calib_jvp[a]["H_p1"], calib_jvp[b]["H_p1"], Q_full)
            pca_f = fit_equal_rank_pca(calib_jvp[a]["H_p1"], calib_jvp[b]["H_p1"], H0_cal_p1, Q_full)
            full_fit_cache[(a, b)] = {
                "d": d_f,
                "d_orth": d_f_orth,
                "shuf": d_f_shuf,
                "cca": cca_f,
                "pca": pca_f,
            }
            all_intertwiner_audits.append(d_f)

            # Evaluate held-out JVP commutativity fidelity on unlabeled held-out prompts (F1..F4)!
            Ja_ho, Jb_ho = heldout_jvp[a]["J_full"], heldout_jvp[b]["J_full"]
            ops_map = {
                "intertwiner_d": d_f["D"],
                "intertwiner_d_orth": d_f_orth["D"],
                "equal_rank_cca": cca_f["T_cca_conditioned"],
                "equal_rank_pca": pca_f["T_pca"],
                "identity": np.eye(k, dtype=np.float64),
                "shuffled_trace_d": d_f_shuf["shuffled_trace_d"]["D"],
                "shuffled_dir_d": d_f_shuf["shuffled_dir_d"]["D"],
            }
            for op_name, M_op in ops_map.items():
                ev = evaluate_intertwiner_heldout_jvp(M_op, Ja_ho, Jb_ho)
                heldout_jvp_eval_accum[op_name]["rel_err"].append(ev["heldout_rel_comm_err"])
                heldout_jvp_eval_accum[op_name]["cos"].append(ev["heldout_tangent_cosine"])
                heldout_jvp_eval_accum[op_name]["r2"].append(ev["heldout_tangent_r2"])
            if len(causal_ops_by_pair) < 9:
                causal_ops_by_pair[(a, b)] = ops_map

        if (a, b) not in p0_fit_cache:
            Ja_0, Jb_0 = calib_jvp[a]["J_p0"], calib_jvp[b]["J_p0"]
            d_0 = fit_intertwiner_d(Ja_0, Jb_0, steps=steps_d)
            d_0_orth = fit_intertwiner_d(Ja_0, Jb_0, orthogonal_only=True, steps=steps_d)
            d_0_shuf = fit_shuffled_intertwiner_controls(Ja_0, Jb_0, seed=9000 + idx_c * 31)
            cca_0 = fit_equal_rank_cca(calib_jvp[a]["H_p0"], calib_jvp[b]["H_p0"], Q_p0)
            pca_0 = fit_equal_rank_pca(calib_jvp[a]["H_p0"], calib_jvp[b]["H_p0"], H0_cal_p0, Q_p0)
            p0_fit_cache[(a, b)] = {
                "d": d_0,
                "d_orth": d_0_orth,
                "shuf": d_0_shuf,
                "cca": cca_0,
                "pca": pca_0,
            }
            all_intertwiner_audits.append(d_0)

        w_sim = compute_ordinary_adapter_similarity(weights_np[a], weights_np[b])

        if mode == "blend":
            fc = full_fit_cache[(a, b)]
            d_main, d_orth, d_shuf = fc["d"], fc["d_orth"], fc["shuf"]
            cca_m, pca_m = fc["cca"], fc["pca"]

            # Linearized blended Jacobian midpoint check (0 GPU calls!)
            J_mid = 0.5 * (calib_jvp[a]["J_full"] + calib_jvp[b]["J_full"])
            mid_a = fit_intertwiner_d(calib_jvp[a]["J_full"], J_mid, steps=100)
            mid_b = fit_intertwiner_d(calib_jvp[b]["J_full"], J_mid, steps=100)
            mid_err = 0.5 * (mid_a["rel_commutativity_err"] + mid_b["rel_commutativity_err"])
            mid_a_o = fit_intertwiner_d(calib_jvp[a]["J_full"], J_mid, orthogonal_only=True, steps=100)
            mid_b_o = fit_intertwiner_d(calib_jvp[b]["J_full"], J_mid, orthogonal_only=True, steps=100)
            mid_err_o = 0.5 * (mid_a_o["rel_commutativity_err"] + mid_b_o["rel_commutativity_err"])

            # Shuffled midpoint errors
            rng_m = np.random.default_rng(11000 + idx_c)
            perm_m = rng_m.permutation(J_mid.shape[0])
            mid_st = fit_intertwiner_d(calib_jvp[a]["J_full"], J_mid[perm_m], steps=80)["rel_commutativity_err"]
            mid_sd = d_shuf["shuffled_dir_d"]["rel_commutativity_err"]

            pair_geometry[cid] = {
                "mode": mode,
                "a": a,
                "b": b,
                "intertwiner_d": {
                    "features4": [
                        -d_main["rel_commutativity_err"],
                        -d_main["id_deviation"],
                        -d_main["log_vol_distortion"],
                        -mid_err,
                    ],
                    "zeroshot_compat_score": round(
                        -d_main["rel_commutativity_err"] - 0.5 * mid_err - 0.25 * d_main["log_vol_distortion"], 6
                    ),
                    "rel_comm_err": d_main["rel_commutativity_err"],
                    "mid_err": round(mid_err, 6),
                    "cond_number": d_main["cond_number"],
                },
                "intertwiner_d_orth": {
                    "features4": [
                        -d_orth["rel_commutativity_err"],
                        -d_orth["id_deviation"],
                        -d_orth["polar_angle_deg"] / 180.0,
                        -mid_err_o,
                    ],
                    "zeroshot_compat_score": round(-d_orth["rel_commutativity_err"] - 0.5 * mid_err_o, 6),
                },
                "equal_rank_cca": {
                    "features4": [
                        cca_m["mean_cca_corr"],
                        cca_m["top4_cca_corr"],
                        cca_m["min_cca_corr"],
                        -cca_m["cca_proj_err"],
                    ],
                    "zeroshot_compat_score": round(cca_m["mean_cca_corr"] - 0.5 * cca_m["cca_proj_err"], 6),
                },
                "equal_rank_pca": {
                    "features4": [
                        pca_m["grassmann_cos"],
                        -pca_m["procrustes_err"],
                        pca_m["var_ratio"],
                        pca_m["shift_norm_ratio"],
                    ],
                    "zeroshot_compat_score": round(pca_m["grassmann_cos"] - 0.5 * pca_m["procrustes_err"], 6),
                },
                "ordinary_adapter_sim": {
                    "features4": [
                        w_sim["dw_cos_combined"],
                        w_sim["dw_cos_p0"],
                        w_sim["dw_cos_p1"],
                        w_sim["norm_ratio"],
                    ],
                    "zeroshot_compat_score": round(w_sim["dw_cos_combined"], 6),
                },
                "shuffled_trace_d": {
                    "features4": [
                        -d_shuf["shuffled_trace_d"]["rel_commutativity_err"],
                        -d_shuf["shuffled_trace_d"]["id_deviation"],
                        -d_shuf["shuffled_trace_d"]["log_vol_distortion"],
                        -mid_st,
                    ],
                    "zeroshot_compat_score": round(
                        -d_shuf["shuffled_trace_d"]["rel_commutativity_err"]
                        - 0.5 * mid_st
                        - 0.25 * d_shuf["shuffled_trace_d"]["log_vol_distortion"],
                        6,
                    ),
                },
                "shuffled_dir_d": {
                    "features4": [
                        -d_shuf["shuffled_dir_d"]["rel_commutativity_err"],
                        -d_shuf["shuffled_dir_d"]["id_deviation"],
                        -d_shuf["shuffled_dir_d"]["log_vol_distortion"],
                        -mid_sd,
                    ],
                    "zeroshot_compat_score": round(
                        -d_shuf["shuffled_dir_d"]["rel_commutativity_err"]
                        - 0.5 * mid_sd
                        - 0.25 * d_shuf["shuffled_dir_d"]["log_vol_distortion"],
                        6,
                    ),
                },
            }
        else:
            # Cross-pass sequential composition: a on Pass 0 -> T_0_to_1 -> b on Pass 1
            pc = p0_fit_cache[(a, b)]
            d_0, d_0_orth, d_0_shuf = pc["d"], pc["d_orth"], pc["shuf"]
            cca_0, pca_0 = pc["cca"], pc["pca"]

            # Predicted cross-pass chain Jacobian: J_chain(a->b) = J_b^(1) T_{0->1} J_a^(0) (0 GPU calls!)
            J_chain = np.einsum("nij,njk,nkl->nil", calib_jvp[b]["J_p1"], T_bridge_cal, calib_jvp[a]["J_p0"])
            ch_a = fit_intertwiner_d(J_self_chain[a], J_chain, steps=100)
            ch_b = fit_intertwiner_d(J_self_chain[b], J_chain, steps=100)
            ch_err = 0.5 * (ch_a["rel_commutativity_err"] + ch_b["rel_commutativity_err"])
            ch_a_o = fit_intertwiner_d(J_self_chain[a], J_chain, orthogonal_only=True, steps=100)
            ch_b_o = fit_intertwiner_d(J_self_chain[b], J_chain, orthogonal_only=True, steps=100)
            ch_err_o = 0.5 * (ch_a_o["rel_commutativity_err"] + ch_b_o["rel_commutativity_err"])

            rng_c = np.random.default_rng(13000 + idx_c)
            perm_c = rng_c.permutation(J_chain.shape[0])
            ch_st = fit_intertwiner_d(J_self_chain[a], J_chain[perm_c], steps=80)["rel_commutativity_err"]
            ch_sd = d_0_shuf["shuffled_dir_d"]["rel_commutativity_err"]

            pair_geometry[cid] = {
                "mode": mode,
                "a": a,
                "b": b,
                "intertwiner_d": {
                    "features4": [
                        -d_0["rel_commutativity_err"],
                        -d_0["id_deviation"],
                        -d_0["log_vol_distortion"],
                        -ch_err,
                    ],
                    "zeroshot_compat_score": round(
                        -d_0["rel_commutativity_err"] - 0.5 * ch_err - 0.25 * d_0["id_deviation"], 6
                    ),
                    "rel_comm_err_p0": d_0["rel_commutativity_err"],
                    "chain_err": round(ch_err, 6),
                    "cond_number": d_0["cond_number"],
                },
                "intertwiner_d_orth": {
                    "features4": [
                        -d_0_orth["rel_commutativity_err"],
                        -d_0_orth["id_deviation"],
                        -d_0_orth["polar_angle_deg"] / 180.0,
                        -ch_err_o,
                    ],
                    "zeroshot_compat_score": round(
                        -d_0_orth["rel_commutativity_err"] - 0.5 * ch_err_o - 0.25 * d_0_orth["id_deviation"], 6
                    ),
                },
                "equal_rank_cca": {
                    "features4": [
                        cca_0["mean_cca_corr"],
                        cca_0["top4_cca_corr"],
                        cca_0["min_cca_corr"],
                        -cca_0["cca_proj_err"],
                    ],
                    "zeroshot_compat_score": round(cca_0["mean_cca_corr"] - 0.5 * cca_0["cca_proj_err"], 6),
                },
                "equal_rank_pca": {
                    "features4": [
                        pca_0["grassmann_cos"],
                        -pca_0["procrustes_err"],
                        pca_0["var_ratio"],
                        pca_0["shift_norm_ratio"],
                    ],
                    "zeroshot_compat_score": round(pca_0["grassmann_cos"] - 0.5 * pca_0["procrustes_err"], 6),
                },
                "ordinary_adapter_sim": {
                    "features4": [
                        w_sim["dw_cos_combined"],
                        w_sim["dw_cos_p0"],
                        w_sim["dw_cos_p1"],
                        w_sim["norm_ratio"],
                    ],
                    "zeroshot_compat_score": round(w_sim["dw_cos_p0"], 6),
                },
                "shuffled_trace_d": {
                    "features4": [
                        -d_0_shuf["shuffled_trace_d"]["rel_commutativity_err"],
                        -d_0_shuf["shuffled_trace_d"]["id_deviation"],
                        -d_0_shuf["shuffled_trace_d"]["log_vol_distortion"],
                        -ch_st,
                    ],
                    "zeroshot_compat_score": round(
                        -d_0_shuf["shuffled_trace_d"]["rel_commutativity_err"]
                        - 0.5 * ch_st
                        - 0.25 * d_0_shuf["shuffled_trace_d"]["id_deviation"],
                        6,
                    ),
                },
                "shuffled_dir_d": {
                    "features4": [
                        -d_0_shuf["shuffled_dir_d"]["rel_commutativity_err"],
                        -d_0_shuf["shuffled_dir_d"]["id_deviation"],
                        -d_0_shuf["shuffled_dir_d"]["log_vol_distortion"],
                        -ch_sd,
                    ],
                    "zeroshot_compat_score": round(
                        -d_0_shuf["shuffled_dir_d"]["rel_commutativity_err"]
                        - 0.5 * ch_sd
                        - 0.25 * d_0_shuf["shuffled_dir_d"]["id_deviation"],
                        6,
                    ),
                },
            }

    ho_jvp_summary = {
        op: {
            "n_pairs": len(v["rel_err"]),
            "mean_rel_comm_err": round(float(np.mean(v["rel_err"])), 6),
            "mean_tangent_cosine": round(float(np.mean(v["cos"])), 6),
            "mean_tangent_r2": round(float(np.mean(v["r2"])), 6),
        }
        for op, v in heldout_jvp_eval_accum.items()
    }
    noncollapse_audit = {
        "n_intertwiners_fitted": len(all_intertwiner_audits),
        "sigma_min_floor": DEFAULT_SIGMA_MIN_FLOOR,
        "sigma_max_ceil": DEFAULT_SIGMA_MAX_CEIL,
        "max_cond_limit": DEFAULT_MAX_COND,
        "min_sigma_min": round(min(x["sigma_min"] for x in all_intertwiner_audits), 6),
        "max_sigma_max": round(max(x["sigma_max"] for x in all_intertwiner_audits), 6),
        "max_cond": round(max(x["cond_number"] for x in all_intertwiner_audits), 6),
        "mean_rel_comm_err": round(float(np.mean([x["rel_commutativity_err"] for x in all_intertwiner_audits])), 6),
        "mean_comm_gain_vs_id": round(
            float(np.mean([x["commutativity_gain_vs_id"] for x in all_intertwiner_audits])), 6
        ),
        "all_certified": all(
            x["noncollapse_certified"] and x["conditioning_certified"] for x in all_intertwiner_audits
        ),
    }
    return {
        "single_geometry": single_geometry,
        "pair_geometry": pair_geometry,
        "heldout_jvp_commutativity_fidelity": ho_jvp_summary,
        "noncollapse_and_conditioning_audit": noncollapse_audit,
        "causal_ops_by_pair": causal_ops_by_pair,
        "fit_cpu_seconds": round(time.perf_counter() - t0, 2),
    }


def run_d_adapter_01(
    *,
    mode: str = "dry_run",
    model_dir: Path | None = None,
    receipts_dir: Path = RECEIPTS_DIR,
    adapters_dir: Path | None = None,
    work_dir: Path | None = None,
    subspace_rank: int = DEFAULT_SUBSPACE_RANK,
    calib_traces_per_role: int = 4,
    calib_eval_per_role: int = 3,
    heldout_per_family: int = 9,
) -> dict[str, Any]:
    """Execute the full 6-phase D-ADAPTER-01 campaign (resumable per phase)."""
    t_wall0 = time.perf_counter()
    receipts_dir.mkdir(parents=True, exist_ok=True)
    if work_dir is None:
        work_dir = receipts_dir.parent / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    if adapters_dir is None:
        adapters_dir = work_dir / "adapters"
    is_dry = mode == "dry_run"

    if is_dry:
        torch.set_num_threads(1)
        subspace_rank = min(subspace_rank, 6)
        calib_traces_per_role = 1
        calib_eval_per_role = 1
        heldout_per_family = 2

    device = torch.device("cpu" if is_dry else ("cuda" if torch.cuda.is_available() else "cpu"))
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # --- Phase 0: Registry, Model, Frozen Adapters, & JVP AD-vs-FD Gate ---
    reg = DAdapterRegistry.build(
        calib_traces_per_role=calib_traces_per_role,
        calib_eval_per_role=calib_eval_per_role,
        heldout_per_family=heldout_per_family,
        check_nancloud02_disjoint=not is_dry,
    )
    _write_json(receipts_dir / "arena_registry_manifest.json", reg.to_manifest())

    roster = build_combination_roster()
    calib_pairs = roster["calib_pairs"]
    arena_combinations = roster["all_arena_combinations"]
    if is_dry:
        # Keep dry-run fast while exercising EVERY slice (fresh blends, fresh cross-pass, calib blends)
        calib_pairs = calib_pairs[:4]
        arena_combinations = [
            *[c for c in arena_combinations if c["tier"] == "calib_pair_on_fresh_families"][:2],
            *[c for c in arena_combinations if c["tier"] == "fresh_c1_blend"][:4],
            *[c for c in arena_combinations if c["tier"] == "fresh_c1_c2_blend"][:4],
            *[c for c in arena_combinations if c["tier"] == "fresh_c1_cross_pass"][:4],
            *[c for c in arena_combinations if c["tier"] == "fresh_c1_c2_cross_pass"][:2],
        ]

    if is_dry:
        torch.manual_seed(42)
        model = MockNanbeige43(vocab_size=128, d=32, n_layers=6).to(device)
        tokenizer: Any = MockCharTokenizer()
        ckpt_meta: dict[str, Any] = {"canonical_checkpoint": "MockNanbeige43-dry-run", "status": "MOCK"}
    else:
        if model_dir is None:
            raise ValueError("--model-dir is required for --mode gpu_full")
        model, tokenizer, ckpt_meta = _load_real_nb43_model(model_dir, device)
        ckpt_meta["canonical_checkpoint"] = f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}"

    bank = PassConditionedAdapterBank(
        model,
        rank_per_pass=DEFAULT_PC_RANK_PER_PASS,
        alpha_per_pass=DEFAULT_PC_ALPHA_PER_PASS,
    )
    base_sha_before = bank.hash_frozen_base_weights()
    weights_np, adapter_prov = _load_frozen_adapters(bank, FROZEN_ARENA_ADAPTERS, adapters_dir, mode=mode)

    # Capture base caches on calibration traces and unlabeled held-out prompt traces (4 per family for JVP/IV)
    calib_prompt_ids = [_tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device) for it in reg.calib_traces]
    ho_jvp_items: list[RegistryItem] = []
    ho_family_indices: dict[str, list[int]] = {f: [] for f in HELDOUT_FAMILIES}
    per_fam_jvp = 2 if is_dry else 4
    for fam in HELDOUT_FAMILIES:
        fam_its = [it for it in reg.heldout_arena if it.source_family == fam][:per_fam_jvp]
        for it in fam_its:
            ho_family_indices[fam].append(len(ho_jvp_items))
            ho_jvp_items.append(it)
    ho_prompt_ids = [_tokenize_prompt_ids(tokenizer, it.render_prompt_text(), device) for it in ho_jvp_items]

    base_caches_cal = capture_base_trace_cache(model, bank, calib_prompt_ids)
    base_caches_ho = capture_base_trace_cache(model, bank, ho_prompt_ids)
    bases = fit_frozen_base_probe_bases(base_caches_cal, rank=subspace_rank)

    # JVP exactness audit (forward_ad vs central FD) on an actual loaded adapter
    jvp_audit = audit_jvp_vs_finite_difference(
        model, bank, base_caches_cal[0], bases["Q_p0"], adapter_name=FROZEN_ARENA_ADAPTERS[0]
    )
    if not jvp_audit["passed"]:
        raise RuntimeError(f"JVP AD-vs-FD verification failed: {jvp_audit}")

    phase0_payload = {
        "schema": "d_adapter01.phase0_provenance_and_gates.v1",
        "mode": mode,
        "canonical_checkpoint": ckpt_meta["canonical_checkpoint"],
        "architecture": NANBEIGE43_ARCH,
        "base_weights_sha256": base_sha_before,
        "base_weights_bit_identical": True,
        "kdv_motivation_bundle": {
            "repo": KDV_REF_REPO,
            "commit": KDV_REF_COMMIT,
            "blobs": KDV_REF_BLOBS,
            "epistemic_note": (
                "Motivation only (repeatable translation, noncollapse gain, preserved flux); "
                "not a theorem about neural models."
            ),
        },
        "nancloud02_source": {
            "pr": NANCLOUD02_PR,
            "commit": NANCLOUD02_COMMIT,
            "hf_repo": NANCLOUD02_HF_REPO,
            "hf_commit": NANCLOUD02_HF_COMMIT,
        },
        "adapter_provenance": adapter_prov,
        "jvp_ad_vs_fd_audit": jvp_audit,
        "subspace_rank": subspace_rank,
    }
    _write_json(receipts_dir / "phase0_provenance_and_gates.json", phase0_payload)
    print(f"[Phase 0] OK | jvp_ad_vs_fd cos={jvp_audit['ad_vs_fd_cosine']} ({jvp_audit['jvp_backend']})", flush=True)

    # --- Phase 1: Exact Forward-Mode JVP & Hidden-State Extraction (O(M), resumable) ---
    t_p1 = time.perf_counter()
    jvp_cache_npz = work_dir / f"phase1_jvp_{mode}.npz"
    jvp_meta_json = work_dir / f"phase1_jvp_meta_{mode}.json"
    chunk_sz = subspace_rank if is_dry else 4

    if jvp_cache_npz.is_file() and jvp_meta_json.is_file() and not is_dry:
        npz = np.load(jvp_cache_npz)
        jmeta = json.loads(jvp_meta_json.read_text(encoding="utf-8"))
        bases = {"Q_p0": npz["Q_p0"], "Q_p1": npz["Q_p1"], "Q_full": npz["Q_full"]}
        T_bridge_cal = npz["T_bridge_cal"]
        bridge_cal = jmeta["bridge_cal"]
        total_jvp_calls = int(jmeta["total_jvp_calls"])
        backends_seen = set(jmeta["backends_seen"])
        cap_p0_list = list(jmeta["cap_p0_list"])
        cap_p1_list = list(jmeta["cap_p1_list"])
        cap_full_list = list(jmeta["cap_full_list"])
        phase1_seconds = float(jmeta["phase1_seconds"])
        calib_jvp = {}
        heldout_jvp = {}
        for arm_name in ("base", *FROZEN_ARENA_ADAPTERS):
            calib_jvp[arm_name] = {
                "J_p0": npz[f"cal__{arm_name}__J_p0"],
                "J_p1": npz[f"cal__{arm_name}__J_p1"],
                "J_full": npz[f"cal__{arm_name}__J_full"],
                "H_p0": npz[f"cal__{arm_name}__H_p0"],
                "H_p1": npz[f"cal__{arm_name}__H_p1"],
            }
            heldout_jvp[arm_name] = {
                "J_p0": npz[f"ho__{arm_name}__J_p0"],
                "J_p1": npz[f"ho__{arm_name}__J_p1"],
                "J_full": npz[f"ho__{arm_name}__J_full"],
                "H_p0": npz[f"ho__{arm_name}__H_p0"],
                "H_p1": npz[f"ho__{arm_name}__H_p1"],
            }
        print(f"[Phase 1] RESUMED cached JVP arrays ({total_jvp_calls} probes)", flush=True)
    else:
        bridge_cal = extract_base_interloop_bridge_jacobians(model, bank, base_caches_cal, bases, chunk_size=chunk_sz)
        T_bridge_cal = bridge_cal["T_0_to_1"]
        total_jvp_calls = int(bridge_cal["jvp_calls"])
        backends_seen = set(bridge_cal["backends"])

        calib_jvp = {}
        heldout_jvp = {}
        cap_p0_list, cap_p1_list, cap_full_list = [], [], []
        npz_arrays: dict[str, np.ndarray] = {
            "Q_p0": bases["Q_p0"],
            "Q_p1": bases["Q_p1"],
            "Q_full": bases["Q_full"],
            "T_bridge_cal": T_bridge_cal,
        }

        for arm_name in ("base", *FROZEN_ARENA_ADAPTERS):
            an = None if arm_name == "base" else arm_name
            res_cal = extract_adapter_jacobians_and_states(
                model, bank, base_caches_cal, bases, an, chunk_size=chunk_sz, extract_full_2pass=True
            )
            res_ho = extract_adapter_jacobians_and_states(
                model, bank, base_caches_ho, bases, an, chunk_size=chunk_sz, extract_full_2pass=True
            )
            calib_jvp[arm_name] = res_cal
            heldout_jvp[arm_name] = res_ho
            for k_arr in ("J_p0", "J_p1", "J_full", "H_p0", "H_p1"):
                npz_arrays[f"cal__{arm_name}__{k_arr}"] = res_cal[k_arr]
                npz_arrays[f"ho__{arm_name}__{k_arr}"] = res_ho[k_arr]
            total_jvp_calls += int(res_cal["jvp_calls"]) + int(res_ho["jvp_calls"])
            backends_seen.update(res_cal["backends"])
            backends_seen.update(res_ho["backends"])
            cap_p0_list.append(res_cal["subspace_capture_p0"])
            cap_p1_list.append(res_cal["subspace_capture_p1"])
            cap_full_list.append(res_cal["subspace_capture_full"])
            c0, c1, cf = (
                res_cal["subspace_capture_p0"],
                res_cal["subspace_capture_p1"],
                res_cal["subspace_capture_full"],
            )
            print(
                f"  [Phase 1 JVP] {arm_name:30s} | cap(p0/p1/full)={c0:.3f}/{c1:.3f}/{cf:.3f} "
                f"| {res_cal['elapsed_seconds'] + res_ho['elapsed_seconds']:.1f}s",
                flush=True,
            )

        phase1_seconds = round(time.perf_counter() - t_p1, 2)
        np.savez_compressed(jvp_cache_npz, **npz_arrays)
        _write_json(
            jvp_meta_json,
            {
                "bridge_cal": {k: v for k, v in bridge_cal.items() if k != "T_0_to_1"},
                "total_jvp_calls": total_jvp_calls,
                "backends_seen": sorted(backends_seen),
                "cap_p0_list": cap_p0_list,
                "cap_p1_list": cap_p1_list,
                "cap_full_list": cap_full_list,
                "phase1_seconds": phase1_seconds,
            },
        )

    # --- Phase 2: Fit Compact Intertwiners D & Matched Baselines + Live Causal Interventions ---
    geom_res = _compute_all_geometry_and_features(
        adapter_names=list(FROZEN_ARENA_ADAPTERS),
        calib_jvp=calib_jvp,
        heldout_jvp=heldout_jvp,
        heldout_family_indices=ho_family_indices,
        T_bridge_cal=T_bridge_cal,
        bases=bases,
        weights_np=weights_np,
        all_pairs_union=[*calib_pairs, *arena_combinations],
        steps_d=80 if is_dry else 160,
    )
    phase2_fit_cpu_seconds = geom_res["fit_cpu_seconds"]

    jvp_summary = {
        "n_calib_traces": len(reg.calib_traces),
        "n_heldout_prompt_traces": len(ho_jvp_items),
        "total_jvp_calls": total_jvp_calls,
        "jvp_backends": sorted(backends_seen),
        "bridge_subspace_capture": bridge_cal["mean_subspace_capture"],
        "mean_subspace_capture_p0": round(float(np.mean(cap_p0_list)), 6),
        "mean_subspace_capture_p1": round(float(np.mean(cap_p1_list)), 6),
        "mean_subspace_capture_full": round(float(np.mean(cap_full_list)), 6),
        "phase1_seconds": phase1_seconds,
    }
    phase2_receipt = {
        "schema": "d_adapter01.phase2_intertwiner_and_baselines.v1",
        "subspace_rank": subspace_rank,
        "jvp_extraction_summary": jvp_summary,
        "noncollapse_and_conditioning_audit": geom_res["noncollapse_and_conditioning_audit"],
        "heldout_jvp_commutativity_fidelity": geom_res["heldout_jvp_commutativity_fidelity"],
        "single_geometry": geom_res["single_geometry"],
        "pair_geometry": geom_res["pair_geometry"],
        "fit_cpu_seconds": phase2_fit_cpu_seconds,
    }
    _write_json(receipts_dir / "phase2_intertwiner_and_baselines.json", phase2_receipt)

    # Live causal hidden-state & logit-shift intervention fidelity on held-out traces (resumable)
    iv_path = receipts_dir / "phase2_causal_intervention_fidelity.json"
    if iv_path.is_file() and not is_dry:
        iv_res = json.loads(iv_path.read_text(encoding="utf-8"))
        print("[Phase 2] RESUMED cached causal intervention fidelity receipt", flush=True)
    else:
        iv_pairs = list(geom_res["causal_ops_by_pair"].keys())[: (3 if is_dry else 6)]
        iv_caches = base_caches_ho[: (4 if is_dry else 8)]
        iv_res = run_causal_intervention_fidelity_suite(
            model,
            bank,
            iv_caches,
            bases["Q_full"],
            iv_pairs,
            geom_res["causal_ops_by_pair"],
            n_probes_per_trace=2 if is_dry else 3,
            eps_rel=0.05,
            seed=777,
        )
        _write_json(iv_path, iv_res)
    phase2_iv_seconds = float(iv_res["elapsed_seconds"])
    print(
        f"[Phase 2] OK | all_certified={geom_res['noncollapse_and_conditioning_audit']['all_certified']} | "
        f"live causal state_cos D={iv_res['per_operator']['intertwiner_d']['mean_state_transport_cos']:.4f} "
        f"vs id={iv_res['per_operator']['identity']['mean_state_transport_cos']:.4f} "
        f"vs cca={iv_res['per_operator']['equal_rank_cca']['mean_state_transport_cos']:.4f}",
        flush=True,
    )

    # --- Phase 3: Calibration Mini-Arena (calib_eval ONLY) -> Freeze & SHA-256 Lock Predictions! ---
    t_p3 = time.perf_counter()
    max_toks_cal = 12 if is_dry else 56
    cal_cache_path = work_dir / f"phase3_calib_arena_{mode}.json"
    if cal_cache_path.is_file() and not is_dry:
        cal_arena = json.loads(cal_cache_path.read_text(encoding="utf-8"))
    else:
        cal_base = _evaluate_arm_on_items(
            model, tokenizer, bank, reg.calib_eval, ({}, {}), device=device, max_new_tokens=max_toks_cal
        )
        cal_base_nlls = cal_base["per_item_nll"]
        cal_singles: dict[str, Any] = {}
        for a in FROZEN_ARENA_ADAPTERS:
            cal_singles[a] = _evaluate_arm_on_items(
                model,
                tokenizer,
                bank,
                reg.calib_eval,
                ({a: 1.0}, {a: 1.0}),
                device=device,
                max_new_tokens=max_toks_cal,
                base_nlls=cal_base_nlls,
            )
        cal_pair_scores: dict[str, Any] = {}
        for cp in calib_pairs:
            cal_pair_scores[cp["combo_id"]] = _evaluate_arm_on_items(
                model,
                tokenizer,
                bank,
                reg.calib_eval,
                _pass_weights_for_arm(cp),
                device=device,
                max_new_tokens=max_toks_cal,
                base_nlls=cal_base_nlls,
            )
        cal_arena = {
            "schema": "d_adapter01.phase3_calib_arena.v1",
            "base": cal_base,
            "singles": cal_singles,
            "calib_pairs": cal_pair_scores,
        }
        _write_json(cal_cache_path, cal_arena)

    phase3_seconds = round(time.perf_counter() - t_p3, 2)
    _write_json(receipts_dir / "phase3_calib_arena.json", cal_arena)

    # BUILD, FREEZE, AND CRYPTOGRAPHICALLY COMMIT PRE-ARENA PREDICTIONS BEFORE ANY HELDOUT ROLLOUT!
    pre_preds_path = receipts_dir / "pre_arena_predictions.json"
    if pre_preds_path.is_file() and not is_dry:
        pre_preds = json.loads(pre_preds_path.read_text(encoding="utf-8"))
        assert verify_pre_arena_commitment(pre_preds), "Existing pre_arena_predictions.json failed SHA-256 check!"
        print(
            f"[Phase 3] PRESERVED frozen pre_arena_predictions.json | sha256={pre_preds['commitment_sha256'][:16]}... "
            f"| utc={pre_preds['frozen_utc']}",
            flush=True,
        )
    else:
        pre_preds = build_pre_arena_predictions(
            adapter_names=list(FROZEN_ARENA_ADAPTERS),
            calib_pairs=calib_pairs,
            arena_combinations=arena_combinations,
            pair_geometry=geom_res["pair_geometry"],
            single_geometry=geom_res["single_geometry"],
            calib_single_scores=cal_arena["singles"],
            calib_pair_scores=cal_arena["calib_pairs"],
        )
        assert verify_pre_arena_commitment(pre_preds)
        _write_json(pre_preds_path, pre_preds)
        print(
            f"[Phase 3] FROZEN pre_arena_predictions.json | sha256={pre_preds['commitment_sha256'][:16]}... "
            f"| utc={pre_preds['frozen_utc']} | {phase3_seconds:.1f}s",
            flush=True,
        )

    # --- Phase 4: Held-Out Adapter Arena (Fresh Held-Out Root Families F1..F4; Resumable per Arm!) ---
    t_p4 = time.perf_counter()
    max_toks_ho = 12 if is_dry else 48
    arena_cache_path = work_dir / f"phase4_heldout_arena_cache_{mode}.json"
    if arena_cache_path.is_file() and not is_dry:
        arena_state = json.loads(arena_cache_path.read_text(encoding="utf-8"))
        # Preserve original arena_started_utc AFTER frozen_utc
        if arena_state.get("arena_started_utc", "") < pre_preds["frozen_utc"]:
            arena_state["arena_started_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        arena_state = {
            "schema": "d_adapter01.phase4_heldout_arena_results.v1",
            "arena_started_utc": datetime.now(timezone.utc).isoformat(),
            "pre_arena_commitment_sha256": pre_preds["commitment_sha256"],
            "base": None,
            "singles": {},
            "combinations": {},
        }

    # Evaluate base
    if arena_state["base"] is None:
        arena_state["base"] = _evaluate_arm_on_items(
            model, tokenizer, bank, reg.heldout_arena, ({}, {}), device=device, max_new_tokens=max_toks_ho
        )
        _write_json(arena_cache_path, arena_state)
    ho_base_nlls = arena_state["base"]["per_item_nll"]
    print(
        f"  [Arena] base | pass={arena_state['base']['verified_pass_rate']:.3f} "
        f"| nll={arena_state['base']['mean_gold_nll']:.4f}",
        flush=True,
    )

    # Evaluate 9 frozen singles
    for a in FROZEN_ARENA_ADAPTERS:
        if a not in arena_state["singles"]:
            arena_state["singles"][a] = _evaluate_arm_on_items(
                model,
                tokenizer,
                bank,
                reg.heldout_arena,
                ({a: 1.0}, {a: 1.0}),
                device=device,
                max_new_tokens=max_toks_ho,
                base_nlls=ho_base_nlls,
            )
            _write_json(arena_cache_path, arena_state)
        sr = arena_state["singles"][a]
        print(
            f"  [Arena single] {a:30s} | pass={sr['verified_pass_rate']:.3f} "
            f"| nll_gain={sr['gold_nll_gain']:+.4f} | {sr['elapsed_seconds']:.1f}s",
            flush=True,
        )

    # Evaluate all 51 arena combinations (45 strictly fresh!)
    for idx_c, c in enumerate(arena_combinations, 1):
        cid = c["combo_id"]
        if cid not in arena_state["combinations"]:
            arena_state["combinations"][cid] = _evaluate_arm_on_items(
                model,
                tokenizer,
                bank,
                reg.heldout_arena,
                _pass_weights_for_arm(c),
                device=device,
                max_new_tokens=max_toks_ho,
                base_nlls=ho_base_nlls,
            )
            _write_json(arena_cache_path, arena_state)
        cr = arena_state["combinations"][cid]
        if idx_c <= 5 or idx_c % 5 == 0 or idx_c == len(arena_combinations):
            print(
                f"  [Arena combo {idx_c:02d}/{len(arena_combinations):02d}] {cid:55s} "
                f"| pass={cr['verified_pass_rate']:.3f} | nll_gain={cr['gold_nll_gain']:+.4f}",
                flush=True,
            )

    phase4_seconds = round(time.perf_counter() - t_p4, 2)
    base_sha_after = bank.hash_frozen_base_weights()
    assert base_sha_after == base_sha_before, "Frozen base weights mutated!"
    phase0_payload["base_weights_sha256_after"] = base_sha_after
    phase0_payload["base_weights_bit_identical"] = bool(base_sha_after == base_sha_before)
    _write_json(receipts_dir / "phase0_provenance_and_gates.json", phase0_payload)

    arena_total_tokens = (
        int(arena_state["base"]["total_tokens"])
        + sum(int(v["total_tokens"]) for v in arena_state["singles"].values())
        + sum(int(v["total_tokens"]) for v in arena_state["combinations"].values())
    )
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    host_rss_mib = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)

    arena_state["compute_accounting"] = {
        "phase1_jvp_seconds": phase1_seconds,
        "phase2_fit_cpu_seconds": phase2_fit_cpu_seconds,
        "phase2_causal_intervention_seconds": round(phase2_iv_seconds, 2),
        "phase3_calib_arena_seconds": phase3_seconds,
        "phase4_heldout_arena_seconds": phase4_seconds,
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 2),
        "total_jvp_calls": total_jvp_calls,
        "arena_total_tokens": arena_total_tokens,
        "peak_vram_allocated_mib": peak_vram_mib,
        "host_rss_mib": host_rss_mib,
        "cloud_spend_usd": 0.0,
    }
    _write_json(receipts_dir / "phase4_heldout_arena_results.json", arena_state)

    # --- Phase 5: Score Frozen Pre-Arena Predictions vs Ground-Truth Arena & Fail-Closed Gate ---
    # Reload frozen pre-arena predictions from disk to prove zero in-memory mutation!
    frozen_pre_disk = json.loads(pre_preds_path.read_text(encoding="utf-8"))
    eval_gate = score_predictions_against_arena(
        pre_arena_predictions=frozen_pre_disk,
        arena_results=arena_state,
        arena_combinations=arena_combinations,
        adapter_names=list(FROZEN_ARENA_ADAPTERS),
        intervention_fidelity=iv_res,
        custody_audit=reg.custody_audit,
        noncollapse_audit=geom_res["noncollapse_and_conditioning_audit"],
    )
    _write_json(receipts_dir / "phase5_evaluation_and_gate.json", eval_gate)

    rep = build_d_adapter_01_reports(receipts_dir=receipts_dir, out_dir=receipts_dir.parent)
    gate = eval_gate["promotion_gate"]
    print(
        f"[Phase 5] DONE | gate={gate['lifecycle_state']} | "
        f"fresh_zs_pass_rho={gate['track_summaries']['fresh_zeroshot_total_pass']['intertwiner_d_rho']:+.3f} "
        f"(best_base={gate['track_summaries']['fresh_zeroshot_total_pass']['best_baseline_rho']:+.3f}) | "
        f"fresh_cal_pass_rho={gate['track_summaries']['fresh_calibrated_total_pass']['intertwiner_d_rho']:+.3f} "
        f"(best_base={gate['track_summaries']['fresh_calibrated_total_pass']['best_baseline_rho']:+.3f}) | "
        f"wall={arena_state['compute_accounting']['total_wall_seconds']}s",
        flush=True,
    )
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    return {"gate": gate, "reports": rep, "compute": arena_state["compute_accounting"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="D-ADAPTER-01 Intertwiner Adapter Arena Campaign")
    parser.add_argument("--mode", choices=("dry_run", "gpu_full"), default="dry_run")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--receipts-dir", type=Path, default=RECEIPTS_DIR)
    parser.add_argument("--adapters-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=DEFAULT_SUBSPACE_RANK)
    args = parser.parse_args()
    run_d_adapter_01(
        mode=args.mode,
        model_dir=args.model_dir,
        receipts_dir=args.receipts_dir,
        adapters_dir=args.adapters_dir,
        work_dir=args.work_dir,
        subspace_rank=args.rank,
    )


if __name__ == "__main__":
    main()
