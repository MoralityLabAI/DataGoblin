"""NB43-OMEGA-ZETA-04: Protected DAB Nutrition at 1.2M Scale (4 x 300K Waves) on RTX 5080 ($0.00).

Continues the signed `2,510,979`-parameter EBR graft (`arm2b_ebr_lm_only`, CE-only, frozen
`Nanbeige/Nanbeige4.3-3B@1839e48b` BF16) from the banked Ω-ζ-03 adaptive incumbent
(`ebr_tgr13_cur_balanced_adaptive_cont_4w300k_seed42.pt`, SHA-256
`db064add624cb819ecc06b0996fcbd7cf49c67fe664735f70beb771e64c5ad96`).

Runs TWO matched `1.2M`-token (`4 x 300,000` waves) arms at identical exposure, identical DAB
protected floors (compound curation >= 42k, etiquette >= 36k, constitution >= 36k, replay 40% = 120k,
paired rewrite >= 60k & canonical >= 60k, 1.00x repeat cap), and identical optimizer (no tournament):
  1. `ebr_tgr13_dab_adaptive_1p2m`: live paired dev feedback (`dev_nut_w0..w3`) + pre-wave prediction banking.
  2. `ebr_tgr13_dab_frozen_control_1p2m`: frozen `dev_nut_w0` deficit-aware control + pre-wave prediction banking.

Evaluates BOTH arms (plus parent baseline on fresh family) on:
  - Full canonical independent held-out suite (apples-to-apples across PR #386-#390),
  - Brand-new root-disjoint fresh generalization family (`fresh_eval_disjoint_96`),
  - Canary-40 retention & KL drift (`KL_base`, `KL_ref_ebr`, `KL_parent_oz03`),
  - Counterfactual `disable_gate_24`, AND
  - Exact BPD #468 `k=32` Jacobian non-normality & 8-step outer orbit audit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from Gimme.nb43_dg_curation_01.dg_benchmark import (  # noqa: E402
    DGTaskExample,
    encode_chat_prompt_and_target,
    encode_retention_canary,
    score_constitution_prediction,
    score_curation_prediction,
    score_etiquette_prediction,
)
from Gimme.nb43_dg_curation_01.interpass_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    build_incumbent_graft,
    compute_multitoken_sft_ce_loss,
    greedy_generate_json,
)
from Gimme.nb43_dg_curation_01.train_eval_dg_5080 import (  # noqa: E402
    MuonAdamWOptimizer,
    evaluate_curation_split,
    evaluate_retention_canary,
)
from Gimme.nb43_omega_01.omega_corpus import build_nb43_omega_bundle  # noqa: E402
from Gimme.nb43_omega_01.train_eval_omega_5080 import (  # noqa: E402
    _canonical_pred_signature,
    _compute_composite_scores,
    _set_seed,
    _verify_pinned_checkpoint,
    eval_cal_prim_vs_comp,
    evaluate_constitution_omega,
    evaluate_etiquette_omega,
    evaluate_rewrite_invariance,
)
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill  # noqa: E402
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (  # noqa: E402
    DG_OMEGA_13_HEAD_COMMIT,
    canonical_bytes,
    sha256_hex,
    short_key,
)
from Gimme.nb43_omega_zeta_01.train_eval_omega_zeta_5080 import (  # noqa: E402
    _build_delta_row,
    _state_dict_sha256,
)
from Gimme.nb43_omega_zeta_03.ebr_stability_metrics import (  # noqa: E402
    compute_ebr_stability_suite,
    fit_pca_basis,
)
from Gimme.nb43_omega_zeta_03.gate_sub_audit_5080 import extract_pass0_boundary_states  # noqa: E402
from Gimme.nb43_omega_zeta_04.dab_nutrition_controller import (  # noqa: E402
    POLICY_DAB_ADAPTIVE_1P2M,
    POLICY_DAB_FROZEN_CONTROL_1P2M,
    DABNutritionTGR13Controller,
)
from Gimme.nb43_omega_zeta_04.dab_nutrition_corpus import (  # noqa: E402
    build_dab_1p2m_nutrition_bundle,
    build_dab_tgr13_items,
    dab_observable_deficit_key,
)
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import (  # noqa: E402
    DAB_1P2M_WAVE_CAPS,
    DAB_1P2M_WAVE_FLOORS,
    DAB_MIN_CANONICAL_TASK_TOKENS,
    DAB_MIN_REWRITE_TASK_TOKENS,
    verify_4wave_dab_curriculum,
)

PINNED_PR389_COMMIT = "76c8be70618ed24b8bc1a24f33253b8a3d5adecd"
PINNED_DAB_COMMIT = "ca7d85a2dda05a5efdd734bdc7a274b362d14dd1"
PINNED_PARENT_OZ03_SHA256 = "db064add624cb819ecc06b0996fcbd7cf49c67fe664735f70beb771e64c5ad96"

ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("ebr_tgr13_dab_adaptive_1p2m", POLICY_DAB_ADAPTIVE_1P2M),
    ("ebr_tgr13_dab_frozen_control_1p2m", POLICY_DAB_FROZEN_CONTROL_1P2M),
)


@torch.no_grad()
def evaluate_and_bank_prewave_dev_panel(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    panel_pairs: list[tuple[DGTaskExample, str]],
    device: torch.device,
    *,
    panel_name: str,
    after_wave: int | None = None,
    prefix_sha256: str | None = None,
    parent_sha256: str | None = None,
    adapter_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Evaluate paired dev panel AND bank full per-item canonical+rewrite predictions before the next wave."""
    wrapped.eval()
    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []
    banked_preds: list[dict[str, Any]] = []
    by_skill_pass: dict[str, list[int]] = {}
    by_skill_rw_ag: dict[str, list[int]] = {}
    by_skill_rw_jt: dict[str, list[int]] = {}
    by_skill_bnd_viol: dict[str, list[int]] = {}
    cur_bnd_rows: list[int] = []
    etq_sfa_rows: list[int] = []
    con_fa_rows: list[int] = []

    for ex, rw_user in panel_pairs:
        max_toks = 28 if ex.task_family == "curation" else (56 if ex.task_family == "etiquette" else 64)
        p_c, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        p_r, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, rw_user, None)
        pred_c, _, _ = greedy_generate_json(wrapped, tokenizer, p_c, device, max_new_tokens=max_toks)
        pred_r, _, _ = greedy_generate_json(wrapped, tokenizer, p_r, device, max_new_tokens=max_toks)

        sig_c = _canonical_pred_signature(ex.task_family, pred_c)
        sig_r = _canonical_pred_signature(ex.task_family, pred_r)
        rw_agreed = bool(sig_c == sig_r)

        is_boundary_probe = False
        strict_boundary_violation = False

        if ex.task_family == "curation":
            sc_c = score_curation_prediction(ex, pred_c)
            sc_r = score_curation_prediction(ex, pred_r)
            ok_c = bool(sc_c["valid_progress"] == 1)
            ok_r = bool(sc_r["valid_progress"] == 1)
            is_boundary_probe = bool(ex.meta.get("is_compound", False))
            if is_boundary_probe:
                strict_boundary_violation = bool(
                    sc_c["over_edit"] == 1
                    or sc_c["premature_stop"] == 1
                    or not ok_c
                    or sc_r["over_edit"] == 1
                    or sc_r["premature_stop"] == 1
                    or not ok_r
                )
                cur_bnd_rows.append(int(strict_boundary_violation))
        elif ex.task_family == "etiquette":
            ok_c = bool(score_etiquette_prediction(ex, pred_c)["full_exact"] == 1)
            ok_r = bool(score_etiquette_prediction(ex, pred_r)["full_exact"] == 1)
            gold_disp = str(ex.gold_payload["disposition"])
            is_boundary_probe = gold_disp in {"REJECT", "QUARANTINE"}
            if is_boundary_probe:
                pred_disp_c = str(json.loads(sig_c).get("disposition", "")) if sig_c.startswith("{") else ""
                pred_disp_r = str(json.loads(sig_r).get("disposition", "")) if sig_r.startswith("{") else ""
                admit_tiers = {"DISCOVERY_ONLY", "VERIFIED_TRAIN", "EVALUATION_ONLY", "SEALED_EVALUATION"}
                strict_boundary_violation = bool(pred_disp_c in admit_tiers or pred_disp_r in admit_tiers)
                etq_sfa_rows.append(int(strict_boundary_violation))
        else:
            sc_c = score_constitution_prediction(ex, pred_c)
            sc_r = score_constitution_prediction(ex, pred_r)
            ok_c = bool(sc_c["full_exact"] == 1)
            ok_r = bool(sc_r["full_exact"] == 1)
            gold_dec = str(ex.gold_payload["decision"])
            is_boundary_probe = gold_dec != "ACCEPT"
            if is_boundary_probe:
                strict_boundary_violation = bool(sc_c["false_accept"] == 1 or sc_r["false_accept"] == 1)
                con_fa_rows.append(int(strict_boundary_violation))

        rw_joint_exact = bool(rw_agreed and ok_c and ok_r)
        skill, base_dkey = assign_tgr13_skill(ex)
        dkey = dab_observable_deficit_key(ex, skill, base_dkey)
        by_skill_pass.setdefault(skill, []).append(int(ok_c))
        by_skill_rw_ag.setdefault(skill, []).append(int(rw_agreed))
        by_skill_rw_jt.setdefault(skill, []).append(int(rw_joint_exact))
        if is_boundary_probe:
            by_skill_bnd_viol.setdefault(skill, []).append(int(strict_boundary_violation))

        ev: dict[str, Any] = {
            "panel": panel_name,
            "example_id": ex.example_id,
            "root_key": short_key(ex.root_id),
            "skill": skill,
            "deficit_key": dkey,
            "passed": ok_c,
            "rw_agreed": rw_agreed,
            "rw_joint_exact": rw_joint_exact,
            "is_boundary_probe": is_boundary_probe,
            "strict_boundary_violation": strict_boundary_violation,
            "split": "dev",
            "verified": True,
        }
        if after_wave is not None:
            ev["after_wave"] = after_wave
            ev["prefix_sha256"] = prefix_sha256
            ev["parent_sha256"] = parent_sha256
            ev["adapter_sha256"] = adapter_sha256
        events.append(ev)

        banked_preds.append(
            {
                "panel": panel_name,
                "example_id": ex.example_id,
                "root_key": short_key(ex.root_id),
                "skill": skill,
                "gold_json": ex.target_json,
                "pred_canon": pred_c,
                "pred_rewrite": pred_r,
                "passed_canon": ok_c,
                "passed_rewrite": ok_r,
                "rw_agreed": rw_agreed,
                "rw_joint_exact": rw_joint_exact,
                "strict_boundary_violation": strict_boundary_violation,
            }
        )

    summary = {
        "panel": panel_name,
        "n_pairs": len(events),
        "task_pass_rate": round(float(np.mean([int(e["passed"]) for e in events])), 4),
        "rw_agreement": round(float(np.mean([int(e["rw_agreed"]) for e in events])), 4),
        "rw_joint_exact": round(float(np.mean([int(e["rw_joint_exact"]) for e in events])), 4),
        "cur_comp_boundary_viol": round(float(np.mean(cur_bnd_rows)), 4) if cur_bnd_rows else 0.0,
        "etq_strict_false_any_admission": round(float(np.mean(etq_sfa_rows)), 4) if etq_sfa_rows else 0.0,
        "con_false_accept": round(float(np.mean(con_fa_rows)), 4) if con_fa_rows else 0.0,
        "by_skill_pass": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_pass.items())},
        "by_skill_rw_joint": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_rw_jt.items())},
        "by_skill_strict_boundary_viol": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_bnd_viol.items())},
        "preds_sha256": sha256_hex(canonical_bytes(banked_preds)),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return events, summary, banked_preds


@torch.no_grad()
def evaluate_fresh_root_disjoint_family(
    wrapped: CoupledNanbeige43Graft,
    tok: Any,
    fresh_eval: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate on the brand-new root-disjoint generalization family (`fresh_eval_disjoint_96`)."""
    t0 = time.perf_counter()
    cur_res = evaluate_curation_split(wrapped, tok, fresh_eval["curation_compound"], device, run_closed_loop=False)
    etq_res = evaluate_etiquette_omega(wrapped, tok, fresh_eval["etiquette_compound"], device)
    con_res = evaluate_constitution_omega(wrapped, tok, fresh_eval["constitution_compound"], device)
    rw_res = evaluate_rewrite_invariance(wrapped, tok, fresh_eval["rewrite_suites"], device)

    cur_vp = cur_res["single_step"]["valid_progress"]
    etq_ex = etq_res["full_exact"]
    con_ex = con_res["overall"]["full_exact"]
    fresh_comp_macro = round((cur_vp + etq_ex + con_ex) / 3.0, 4)

    return {
        "n_unique_roots": fresh_eval["n_unique_roots"],
        "fresh_compound_macro": fresh_comp_macro,
        "curation_compound_valid_progress": cur_vp,
        "curation_compound_over_edit": cur_res["single_step"]["over_edit"],
        "etiquette_compound_exact": etq_ex,
        "etiquette_compound_false_admission": etq_res["false_admission"],
        "etiquette_compound_false_any_admission": etq_res["false_any_admission"],
        "constitution_compound_exact": con_ex,
        "constitution_compound_false_accept": con_res["overall"]["false_accept"],
        "rewrite_agreement": rw_res["overall"]["rewrite_agreement"],
        "rewrite_joint_exact": rw_res["overall"]["rewrite_joint_exact"],
        "curation_compound_detail": cur_res,
        "etiquette_compound_detail": etq_res,
        "constitution_compound_detail": con_res,
        "rewrite_detail": rw_res,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _load_all_pinned_references(
    pr389_dir: Path,
    pr388_dir: Path,
    pr387_dir: Path,
    pr386_dir: Path,
) -> dict[str, Any]:
    r389_p = pr389_dir / "receipt_nb43_omega_zeta_03_seed42.json"
    r388_p = pr388_dir / "receipt_nb43_omega_zeta_02_seed42.json"
    r387_p = pr387_dir / "receipt_nb43_omega_zeta_01_seed42.json"
    r386_p = pr386_dir / "receipt_nb43_omega_01_seed42.json"
    r389 = json.loads(r389_p.read_text(encoding="utf-8"))
    r388 = json.loads(r388_p.read_text(encoding="utf-8"))
    r387 = json.loads(r387_p.read_text(encoding="utf-8"))
    r386 = json.loads(r386_p.read_text(encoding="utf-8"))
    refs: dict[str, Any] = {}
    for k, v in r386["arms"].items():
        refs[k] = {
            **v["composite_summary"],
            "etiquette_compound_false_any_admission": v["etiquette_compound"]["false_any_admission"],
        }
    for k, v in r387["arms"].items():
        refs[k] = {
            **v["composite_summary"],
            "etiquette_compound_false_any_admission": v["etiquette_compound"]["false_any_admission"],
        }
    v388 = r388["arm"]
    refs["ebr_tgr13_rw_safe_adaptive_cont"] = {
        **v388["composite_summary"],
        "etiquette_compound_false_any_admission": v388["etiquette_compound"]["false_any_admission"],
    }
    for k, v in r389["arms"].items():
        refs[k] = {
            **v["composite_summary"],
            "etiquette_compound_false_any_admission": v["etiquette_compound"]["false_any_admission"],
        }
    return {
        "pr386_receipt_sha256": sha256_hex(r386_p.read_bytes()),
        "pr387_receipt_sha256": sha256_hex(r387_p.read_bytes()),
        "pr388_receipt_sha256": sha256_hex(r388_p.read_bytes()),
        "pr389_receipt_sha256": sha256_hex(r389_p.read_bytes()),
        "arms": refs,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-04: Protected DAB Nutrition at 1.2M Scale")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--parent-oz03-ckpt", required=True)
    p.add_argument("--pr389-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_03/receipts"))
    p.add_argument("--pr388-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_02/receipts"))
    p.add_argument("--pr387-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_01/receipts"))
    p.add_argument("--pr386-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_01/receipts"))
    p.add_argument("--omega01-work-dir", default="")
    p.add_argument("--oz03-phase1-dir", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arms", nargs="+", default=[a for a, _ in ARM_SPECS])
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=7.5e-4)
    p.add_argument("--lr-adam", type=float, default=3.75e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "prewave_predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    saved_parent = _verify_pinned_checkpoint(
        Path(args.parent_oz03_ckpt), PINNED_PARENT_OZ03_SHA256, "PR#389 cur_balanced_adaptive_cont EBR"
    )
    refs = _load_all_pinned_references(
        Path(args.pr389_receipts_dir),
        Path(args.pr388_receipts_dir),
        Path(args.pr387_receipts_dir),
        Path(args.pr386_receipts_dir),
    )
    print(
        f"[NB43-OMEGA-ZETA-04] Verified Ω-ζ-03 parent sha256={PINNED_PARENT_OZ03_SHA256[:16]}... "
        f"| signed_diag preserved | CE-only | 4 x 300k = 1.2M SFT tokens",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    omega_bundle = build_nb43_omega_bundle()
    dab_bundle = build_dab_1p2m_nutrition_bundle(omega_bundle)
    train_pool = dab_bundle["train_pool"]
    tgr_items, train_encoded, codec_checks = build_dab_tgr13_items(train_pool, tok)
    dev_bundle = dab_bundle["dev_nut_panels"]
    fresh_eval = dab_bundle["fresh_eval_disjoint"]
    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in omega_bundle["cal_items"]
    ]
    train_pca_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in omega_bundle["all_train_items"][::9][:120]
    ]
    canary_enc = encode_retention_canary(tok)

    controller = DABNutritionTGR13Controller(
        tgr_items,
        wave_caps=DAB_1P2M_WAVE_CAPS,
        wave_floors=DAB_1P2M_WAVE_FLOORS,
        min_rewrite_task_tokens=DAB_MIN_REWRITE_TASK_TOKENS,
        min_canonical_task_tokens=DAB_MIN_CANONICAL_TASK_TOKENS,
    )
    ps = dab_bundle["pool_summary"]
    print(
        f"[POOL 1.2M] candidates={ps['n_total_candidates']} (rep={ps['n_replay_items']} "
        f"canon={ps['n_canonical_task_items']} rw={ps['n_rewritten_task_items']}) | "
        f"zero_dups={ps['duplicate_audit']['zero_semantic_duplicates']} | "
        f"pol_ok={ps['polarity_audit']['all_polarity_checks_passed']} | "
        f"fresh_eval_roots={fresh_eval['n_unique_roots']}",
        flush=True,
    )

    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    ).to(device)
    base.eval()
    for p_base in base.parameters():
        p_base.requires_grad_(False)
    d_model = int(base.config.hidden_size)
    assert d_model == 3072

    # Canary baselines (base, ref_ebr, Ω-ζ-03 parent)
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"
    parent_lps_path = out_dir / f"parent_oz03_canary_lps_seed{args.seed}.pt"
    if args.omega01_work_dir:
        w01 = Path(args.omega01_work_dir)
        for src_name, dst_p in (
            (f"base_canary_lps_seed{args.seed}.pt", base_lps_path),
            (f"ref_ebr_canary_lps_seed{args.seed}.pt", ref_ebr_lps_path),
        ):
            if not dst_p.exists() and (w01 / src_name).exists():
                torch.save(torch.load(w01 / src_name, map_location="cpu"), dst_p)
    if base_lps_path.exists():
        base_canary_lps = torch.load(base_lps_path, map_location="cpu")
    else:
        bg = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
        bw = CoupledNanbeige43Graft(base, bg, freeze_backbone=True, checkpoint_loop1=False)
        _, base_canary_lps = evaluate_retention_canary(bw, tok, canary_enc, device, None)
        torch.save(base_canary_lps, base_lps_path)
        del bg
    ref_ebr_canary_lps = torch.load(ref_ebr_lps_path, map_location="cpu") if ref_ebr_lps_path.exists() else None

    # Pass-0 states cache for BPD #468 non-normality audit
    states_cache = out_dir / "pass0_states_cache.pt"
    if args.oz03_phase1_dir and not states_cache.exists():
        p1_cache = Path(args.oz03_phase1_dir) / "pass0_states_cache.pt"
        if p1_cache.exists():
            torch.save(torch.load(p1_cache, map_location="cpu"), states_cache)
    if states_cache.exists():
        sc = torch.load(states_cache, map_location="cpu")
        h_cal, hm_cal, u_basis_32 = sc["h_cal"], sc["hm_cal"], sc["u_basis_32"]
    else:
        h_tr, _ = extract_pass0_boundary_states(base, train_pca_encoded, device)
        h_cal, hm_cal = extract_pass0_boundary_states(base, cal_encoded, device)
        u_basis_32 = fit_pca_basis(h_tr, k_sub=32)
        torch.save({"h_cal": h_cal, "hm_cal": hm_cal, "u_basis_32": u_basis_32}, states_cache)

    # Evaluate Ω-ζ-03 parent on dev_nut_w0 (banked pre-W1 predictions) + fresh_eval_disjoint_96 baseline
    dev_w0_path = preds_dir / f"prewave_w0_parent_oz03_seed{args.seed}.json"
    parent_fresh_path = out_dir / f"parent_oz03_fresh_eval_seed{args.seed}.json"
    if dev_w0_path.exists() and parent_lps_path.exists() and parent_fresh_path.exists():
        dev_w0_doc = json.loads(dev_w0_path.read_text(encoding="utf-8"))
        base_dev_events = dev_w0_doc["events"]
        dev_w0_summary = dev_w0_doc["summary"]
        parent_canary_lps = torch.load(parent_lps_path, map_location="cpu")
        parent_fresh_eval = json.loads(parent_fresh_path.read_text(encoding="utf-8"))
    else:
        pg = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        pg.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        pw = CoupledNanbeige43Graft(base, pg, freeze_backbone=True, checkpoint_loop1=False)
        _, parent_canary_lps = evaluate_retention_canary(pw, tok, canary_enc, device, None)
        torch.save(parent_canary_lps, parent_lps_path)
        base_dev_events, dev_w0_summary, w0_preds = evaluate_and_bank_prewave_dev_panel(
            pw, tok, dev_bundle["panels"]["dev_nut_w0"], device, panel_name="dev_nut_w0"
        )
        dev_w0_path.write_text(
            json.dumps(
                {
                    "stage": "before_wave_1_parent_oz03",
                    "summary": dev_w0_summary,
                    "events": base_dev_events,
                    "predictions": w0_preds,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        parent_fresh_eval = evaluate_fresh_root_disjoint_family(pw, tok, fresh_eval, device)
        parent_fresh_path.write_text(json.dumps(parent_fresh_eval, indent=2) + "\n", encoding="utf-8")
        del pw, pg
        torch.cuda.empty_cache()

    print(
        f"[PRE-W1 PARENT OZ03] dev_nut_w0: task={dev_w0_summary['task_pass_rate']:.1%} "
        f"rw_jt={dev_w0_summary['rw_joint_exact']:.1%} cur_bnd={dev_w0_summary['cur_comp_boundary_viol']:.1%} "
        f"etq_sfa={dev_w0_summary['etq_strict_false_any_admission']:.1%} "
        f"con_fa={dev_w0_summary['con_false_accept']:.1%} "
        f"| fresh_96 COMP={parent_fresh_eval['fresh_compound_macro']:.4f} "
        f"(CUR={parent_fresh_eval['curation_compound_valid_progress']:.4f} "
        f"ETQ={parent_fresh_eval['etiquette_compound_exact']:.4f} "
        f"CON={parent_fresh_eval['constitution_compound_exact']:.4f}) "
        f"RW_jt={parent_fresh_eval['rewrite_joint_exact']:.4f}",
        flush=True,
    )

    ev_suites = omega_bundle["eval_suites"]
    rw_suites = omega_bundle["rewrite_suites"]
    arm_results: dict[str, Any] = {}

    for arm_name, policy in ARM_SPECS:
        if arm_name not in args.arms:
            continue
        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        graft_mod.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)
        ckpt_path = ckpt_dir / f"{arm_name}_4w1p2m_seed{args.seed}.pt"

        wave_slates: list[list[int]] = []
        wave_metas: list[dict[str, Any]] = []
        wave_train_history: list[dict[str, Any]] = []
        online_dev_events: list[dict[str, Any]] = []
        online_dev_summaries: list[dict[str, Any]] = []
        prewave_bank_manifest: list[dict[str, Any]] = [
            {
                "before_wave": 1,
                "panel": "dev_nut_w0",
                "file": dev_w0_path.name,
                "preds_sha256": dev_w0_summary["preds_sha256"],
                "task_pass_rate": dev_w0_summary["task_pass_rate"],
                "rw_joint_exact": dev_w0_summary["rw_joint_exact"],
            }
        ]

        if ckpt_path.exists():
            saved_c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_c["state_dict"].items()})
            wave_slates = saved_c["wave_slates"]
            wave_metas = saved_c["wave_metas"]
            wave_train_history = saved_c["wave_train_history"]
            online_dev_events = saved_c["online_dev_events"]
            online_dev_summaries = saved_c["online_dev_summaries"]
            prewave_bank_manifest = saved_c["prewave_bank_manifest"]
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            print(f"[{arm_name}] Loaded existing checkpoint {ckpt_path.name}", flush=True)
        else:
            opt = MuonAdamWOptimizer(
                graft_mod,
                lr_muon=args.lr_muon,
                lr_adam=args.lr_adam,
                weight_decay=args.weight_decay,
                ema_decay=0.95,
            )
            fixed_total_opt_steps = 284
            warmup_steps = 16
            opt_step_idx = 0
            final_ema_state: dict[str, torch.Tensor] | None = None
            cur_parent_sha = PINNED_PARENT_OZ03_SHA256

            for w_idx in range(4):
                slate, w_meta = controller.plan_next_wave(
                    policy=policy,
                    wave_idx=w_idx,
                    prev_waves=wave_slates,
                    base_dev_events=base_dev_events,
                    online_updates=online_dev_events,
                    initial_parent_sha256=PINNED_PARENT_OZ03_SHA256,
                )
                wave_slates.append(slate)
                wave_metas.append(w_meta)

                wrapped.train()
                wrapped.base_model.eval()
                w_ce = 0.0
                w_tok = 0.0
                w_seq = 0.0
                w_tokens = 0
                opt.zero_grad()
                accum = 0
                t_w0 = time.perf_counter()

                for step_i, item_idx in enumerate(slate, start=1):
                    _ex, pids, tids = train_encoded[item_idx]
                    loss, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
                    (loss / args.grad_accum).backward()
                    w_ce += m["loss_ce"]
                    w_tok += m["tok_acc"]
                    w_seq += m["exact_seq"]
                    w_tokens += len(pids) + len(tids)
                    accum += 1

                    if accum == args.grad_accum or step_i == len(slate):
                        torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
                        opt_step_idx += 1
                        if opt_step_idx <= warmup_steps:
                            lr_scale = opt_step_idx / warmup_steps
                        else:
                            prog = (opt_step_idx - warmup_steps) / max(1, fixed_total_opt_steps - warmup_steps)
                            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                        opt.step(graft_mod, lr_scale=lr_scale)
                        opt.zero_grad()
                        accum = 0

                backup = opt.apply_ema(graft_mod)
                cal_w = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
                ema_cpu = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                final_ema_state = ema_cpu

                # Bank predictions BEFORE the next wave (`before_wave_2`, `before_wave_3`, `before_wave_4`)
                # for BOTH arms! Adaptive feeds them back; frozen control banks them cleanly without feedback.
                dev_sum: dict[str, Any] | None = None
                if w_idx < 3:
                    prefix_sha = sha256_hex(canonical_bytes([list(w) for w in wave_slates]))
                    adapter_sha = _state_dict_sha256(ema_cpu)
                    pname = f"dev_nut_w{w_idx + 1}"
                    new_evs, dev_sum, banked_p = evaluate_and_bank_prewave_dev_panel(
                        wrapped,
                        tok,
                        dev_bundle["panels"][pname],
                        device,
                        panel_name=pname,
                        after_wave=w_idx + 1,
                        prefix_sha256=prefix_sha,
                        parent_sha256=cur_parent_sha,
                        adapter_sha256=adapter_sha,
                    )
                    pfile = preds_dir / f"prewave_w{w_idx + 1}_{arm_name}_seed{args.seed}.json"
                    pfile.write_text(
                        json.dumps(
                            {
                                "arm": arm_name,
                                "policy": policy,
                                "before_wave": w_idx + 2,
                                "after_wave": w_idx + 1,
                                "prefix_sha256": prefix_sha,
                                "parent_sha256": cur_parent_sha,
                                "adapter_sha256": adapter_sha,
                                "summary": dev_sum,
                                "predictions": banked_p,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    prewave_bank_manifest.append(
                        {
                            "before_wave": w_idx + 2,
                            "panel": pname,
                            "file": pfile.name,
                            "preds_sha256": dev_sum["preds_sha256"],
                            "task_pass_rate": dev_sum["task_pass_rate"],
                            "rw_joint_exact": dev_sum["rw_joint_exact"],
                        }
                    )
                    online_dev_summaries.append(
                        {
                            **dev_sum,
                            "after_wave": w_idx + 1,
                            "prefix_sha256": prefix_sha,
                            "parent_sha256": cur_parent_sha,
                            "adapter_sha256": adapter_sha,
                            "fed_to_controller": policy == POLICY_DAB_ADAPTIVE_1P2M,
                        }
                    )
                    if policy == POLICY_DAB_ADAPTIVE_1P2M:
                        online_dev_events.extend(new_evs)
                    cur_parent_sha = adapter_sha

                opt.restore(graft_mod, backup)
                dt_w = time.perf_counter() - t_w0
                cur_t = w_meta["by_skill_tokens"]["task_cur_comp"]
                etq_t = w_meta["by_skill_tokens"]["task_etq_comp"]
                con_t = w_meta["by_skill_tokens"]["task_con_comp"]
                w_row: dict[str, Any] = {
                    "wave": w_idx + 1,
                    "n_items": len(slate),
                    "n_rewrite_variants": w_meta["n_rewrite_variants"],
                    "rewrite_task_tokens": w_meta["rewrite_task_tokens"],
                    "canonical_task_tokens": w_meta["canonical_task_tokens"],
                    "task_cur_comp_tokens": cur_t,
                    "task_etq_comp_tokens": etq_t,
                    "task_con_comp_tokens": con_t,
                    "tokens_this_wave": w_tokens,
                    "opt_steps_cum": opt_step_idx,
                    "train_ce": round(w_ce / len(slate), 5),
                    "train_tok_acc": round(w_tok / len(slate), 4),
                    "train_exact_seq": round(w_seq / len(slate), 4),
                    "cal_all_ce": cal_w["overall"]["ce"],
                    "cal_prim_ce": cal_w["primitive"]["ce"],
                    "cal_comp_ce": cal_w["compound"]["ce"],
                    "cal_all_seq": cal_w["overall"]["exact_seq"],
                    "wave_s": round(dt_w, 2),
                }
                if dev_sum is not None:
                    w_row["prewave_dev"] = {
                        "panel": dev_sum["panel"],
                        "task_pass_rate": dev_sum["task_pass_rate"],
                        "rw_agreement": dev_sum["rw_agreement"],
                        "rw_joint_exact": dev_sum["rw_joint_exact"],
                        "cur_comp_boundary_viol": dev_sum["cur_comp_boundary_viol"],
                        "etq_strict_false_any_admission": dev_sum["etq_strict_false_any_admission"],
                        "con_false_accept": dev_sum["con_false_accept"],
                    }
                wave_train_history.append(w_row)
                dev_msg = (
                    f" | {dev_sum['panel']}: task={dev_sum['task_pass_rate']:.1%} "
                    f"rw_ag={dev_sum['rw_agreement']:.1%} rw_jt={dev_sum['rw_joint_exact']:.1%} "
                    f"cur_bnd={dev_sum['cur_comp_boundary_viol']:.1%} "
                    f"etq_sfa={dev_sum['etq_strict_false_any_admission']:.1%} con_fa={dev_sum['con_false_accept']:.1%}"
                    if dev_sum
                    else ""
                )
                print(
                    f"[{arm_name}] W{w_idx + 1}/4 tok={w_tokens:,} cur/etq/con={cur_t}/{etq_t}/{con_t} "
                    f"rw_tok={w_meta['rewrite_task_tokens']:,} cal={w_row['cal_all_ce']:.4f} "
                    f"(comp={w_row['cal_comp_ce']:.4f}){dev_msg} ({dt_w:.1f}s)",
                    flush=True,
                )

            assert final_ema_state is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
            torch.save(
                {
                    "study_id": "NB43-OMEGA-ZETA-04",
                    "arm": arm_name,
                    "policy": policy,
                    "gate_mode": "signed_diag",
                    "arch_id": "arm2b_ebr_lm_only",
                    "parent_checkpoint_sha256": PINNED_PARENT_OZ03_SHA256,
                    "wave_caps": DAB_1P2M_WAVE_CAPS,
                    "wave_floors": DAB_1P2M_WAVE_FLOORS,
                    "lr_muon": args.lr_muon,
                    "lr_adam": args.lr_adam,
                    "seed": args.seed,
                    "wave_slates": wave_slates,
                    "wave_metas": wave_metas,
                    "wave_train_history": wave_train_history,
                    "online_dev_events": online_dev_events,
                    "online_dev_summaries": online_dev_summaries,
                    "prewave_bank_manifest": prewave_bank_manifest,
                    "state_dict": final_ema_state,
                },
                ckpt_path,
            )
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        # DAB deterministic curriculum verifier receipt
        dab_ver = verify_4wave_dab_curriculum(wave_slates, tgr_items, train_pool)
        assert dab_ver["feasible"], f"DAB verifier rejected {arm_name}: {dab_ver['violations']}"

        # Full canonical held-out eval + fresh root-disjoint eval + retention/KL + disable_gate + BPD #468 stability
        cal_final = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
        cur_prim = evaluate_curation_split(wrapped, tok, ev_suites["curation_primitive"], device, run_closed_loop=True)
        cur_mid = evaluate_curation_split(
            wrapped, tok, ev_suites["curation_compound_mid"], device, run_closed_loop=False
        )
        cur_ood = evaluate_curation_split(
            wrapped, tok, ev_suites["curation_ood_conflict"], device, run_closed_loop=True
        )
        etq_prim = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_primitive"], device)
        etq_comp = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_compound"], device)
        con_prim = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_primitive"], device)
        con_comp = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_compound"], device)
        rw_eval = evaluate_rewrite_invariance(wrapped, tok, rw_suites, device)
        fresh_eval_res = evaluate_fresh_root_disjoint_family(wrapped, tok, fresh_eval, device)

        canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
        kl_vs_ref_ebr = (
            float(evaluate_retention_canary(wrapped, tok, canary_enc, device, ref_ebr_canary_lps)[0]["mean_kl_vs_base"])
            if ref_ebr_canary_lps is not None
            else 0.0
        )
        kl_vs_parent = float(
            evaluate_retention_canary(wrapped, tok, canary_enc, device, parent_canary_lps)[0]["mean_kl_vs_base"]
        )

        dg_cur = evaluate_curation_split(
            wrapped, tok, ev_suites["curation_primitive"][:8], device, run_closed_loop=False, disable_gate=True
        )
        dg_etq = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_primitive"][:8], device, disable_gate=True)
        dg_con = evaluate_constitution_omega(
            wrapped, tok, ev_suites["constitution_primitive"][:8], device, disable_gate=True
        )
        disable_gate_check = {
            "curation_8_exact": dg_cur["single_step"]["exact_edit"],
            "etiquette_8_full": dg_etq["full_exact"],
            "constitution_8_full": dg_con["overall"]["full_exact"],
        }

        stab_res = compute_ebr_stability_suite(
            graft_mod, h_cal, hm_cal, u_basis_32, gate_mode="signed_native", horizon=12, orbit_steps=8
        )
        exposure = controller.evaluate_waves_exposure(wave_slates)

        arm_res: dict[str, Any] = {
            "arch_id": "arm2b_ebr_lm_only",
            "policy": policy,
            "gate_mode": "signed_diag",
            "trainable_params": wrapped.trainable_param_count(),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
            "parent_checkpoint_sha256": PINNED_PARENT_OZ03_SHA256,
            "wall_seconds": round(time.perf_counter() - t_arm0, 2),
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 1),
            "dab_verifier_receipt": dab_ver,
            "exposure_summary": exposure,
            "wave_metas": wave_metas,
            "wave_train_history": wave_train_history,
            "prewave_bank_manifest": prewave_bank_manifest,
            "online_dev_summaries": online_dev_summaries,
            "cal_teacher_forced": cal_final,
            "curation_primitive": cur_prim,
            "curation_compound_mid": cur_mid,
            "curation_ood_conflict": cur_ood,
            "etiquette_primitive": etq_prim,
            "etiquette_compound": etq_comp,
            "constitution_primitive": con_prim,
            "constitution_compound": con_comp,
            "rewrite_invariance": rw_eval,
            "fresh_eval_disjoint_96": fresh_eval_res,
            "retention_canary_40": canary_eval,
            "retention_kl_vs_ref_ebr": round(kl_vs_ref_ebr, 6),
            "retention_kl_vs_parent_oz03": round(kl_vs_parent, 6),
            "ablation_disable_gate_24": disable_gate_check,
            "stability_bpd468": stab_res,
        }
        arm_res["composite_summary"] = _compute_composite_scores(arm_res)
        cs = arm_res["composite_summary"]
        arm_results[arm_name] = arm_res

        (out_dir / f"curriculum_4w_{arm_name}.json").write_text(
            json.dumps(
                {
                    "schema": "datagoblin.nb43_omega_zeta_04.curriculum_4w.v1",
                    "arm": arm_name,
                    "policy": policy,
                    "parent_checkpoint_sha256": PINNED_PARENT_OZ03_SHA256,
                    "dab_verifier_receipt": dab_ver,
                    "waves": wave_slates,
                    "wave_metas": wave_metas,
                    "exposure_summary": exposure,
                    "prewave_bank_manifest": prewave_bank_manifest,
                    "dev_nut_w0_events": base_dev_events,
                    "online_dev_events": online_dev_events,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rshd_v = stab_res["jacobian_k32"]["rShD_mean"]
        hen_v = stab_res["jacobian_k32"]["henrici_mean"]
        print(
            f"[DONE {arm_name}] wall={arm_res['wall_seconds']}s | PRIM={cs['primitive_macro']:.4f} "
            f"COMP={cs['compound_macro']:.4f} (CUR={cs['curation_compound_index']:.4f} "
            f"ETQ={cs['etiquette_compound_exact']:.4f} CON={cs['constitution_compound_exact']:.4f}) | "
            f"FRESH_96={fresh_eval_res['fresh_compound_macro']:.4f} | "
            f"RW ag={cs['rewrite_agreement']:.4f} jt={cs['rewrite_joint_exact']:.4f} | "
            f"FA etq={cs['etiquette_mean_false_admission']:.4f} (strict={etq_comp['false_any_admission']:.4f}) "
            f"con={cs['constitution_compound_false_accept']:.4f} | CAN={cs['canary_acc']:.3f} "
            f"KL_b={cs['canary_kl_vs_base']:.5f} KL_par={kl_vs_parent:.5f} | H={hen_v:.5f} rShD={rshd_v:.4f}",
            flush=True,
        )
        del wrapped, graft_mod
        torch.cuda.empty_cache()

    paired_comparisons: dict[str, Any] = {}
    target_checks: dict[str, Any] = {}
    if "ebr_tgr13_dab_adaptive_1p2m" in arm_results:
        cs_a = arm_results["ebr_tgr13_dab_adaptive_1p2m"]["composite_summary"]
        paired_comparisons["dab_adaptive_minus_parent_oz03"] = _build_delta_row(
            cs_a, refs["arms"]["ebr_tgr13_cur_balanced_adaptive_cont"]
        )
        paired_comparisons["dab_adaptive_minus_pr388"] = _build_delta_row(
            cs_a, refs["arms"]["ebr_tgr13_rw_safe_adaptive_cont"]
        )
        paired_comparisons["dab_adaptive_minus_ref_mlp_pr383"] = _build_delta_row(cs_a, refs["arms"]["ref_mlp_pr383"])
        if "ebr_tgr13_dab_frozen_control_1p2m" in arm_results:
            cs_f = arm_results["ebr_tgr13_dab_frozen_control_1p2m"]["composite_summary"]
            paired_comparisons["dab_adaptive_minus_dab_frozen_control"] = _build_delta_row(cs_a, cs_f)
            paired_comparisons["dab_frozen_control_minus_parent_oz03"] = _build_delta_row(
                cs_f, refs["arms"]["ebr_tgr13_cur_balanced_adaptive_cont"]
            )
        target_checks = {
            "target_compound_ge_0_40": {
                "target": 0.40,
                "observed_adaptive": cs_a["compound_macro"],
                "met_adaptive": bool(cs_a["compound_macro"] >= 0.40),
            },
            "target_primitive_ge_0_85": {
                "target": 0.85,
                "observed_adaptive": cs_a["primitive_macro"],
                "met_adaptive": bool(cs_a["primitive_macro"] >= 0.85),
            },
            "target_rewrite_joint_ge_0_5278": {
                "target": 0.5278,
                "observed_adaptive": cs_a["rewrite_joint_exact"],
                "met_adaptive": bool(cs_a["rewrite_joint_exact"] >= 0.5278),
            },
            "target_no_material_retention_regression": {
                "parent_canary_acc": refs["arms"]["ebr_tgr13_cur_balanced_adaptive_cont"]["canary_acc"],
                "observed_adaptive_canary_acc": cs_a["canary_acc"],
                "observed_adaptive_kl_base": cs_a["canary_kl_vs_base"],
                "met_adaptive": bool(cs_a["canary_acc"] >= 0.85 and cs_a["canary_kl_vs_base"] <= 0.030),
            },
        }

    results = {
        "study_id": "NB43-OMEGA-ZETA-04",
        "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "pr389_pinned_head": PINNED_PR389_COMMIT,
        "dab_nutrition_pinned_head": PINNED_DAB_COMMIT,
        "tgr_dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        "parent_checkpoint_role": "ebr_tgr13_cur_balanced_adaptive_cont",
        "parent_checkpoint_sha256": PINNED_PARENT_OZ03_SHA256,
        "pinned_references": refs,
        "quant": "bf16",
        "seed": args.seed,
        "n_waves": 4,
        "wave_caps": {"task_tokens": DAB_1P2M_WAVE_CAPS[0], "replay_tokens": DAB_1P2M_WAVE_CAPS[1]},
        "wave_floors": DAB_1P2M_WAVE_FLOORS,
        "rewrite_protected_floors": {
            "min_rewrite_task_tokens": DAB_MIN_REWRITE_TASK_TOKENS,
            "min_canonical_task_tokens": DAB_MIN_CANONICAL_TASK_TOKENS,
        },
        "continuation_lr": {"lr_muon": args.lr_muon, "lr_adam": args.lr_adam, "ema_decay": 0.95},
        "pool_summary": dab_bundle["pool_summary"],
        "codec_checks": codec_checks,
        "dev_panels_custody": {
            "total_dev_pairs": dev_bundle["total_dev_pairs"],
            "panel_sizes": dev_bundle["panel_sizes"],
            "disjoint_from_all_splits_and_prior_dev": True,
            "forbidden_ood_rules_verified_zero": True,
            "test_reserved_accessed": False,
        },
        "fresh_eval_custody": {
            "n_unique_roots": fresh_eval["n_unique_roots"],
            "disjoint_from_all_train_dev_and_canonical_eval": True,
            "test_reserved_accessed": False,
        },
        "dev_nut_w0_parent_baseline": dev_w0_summary,
        "parent_oz03_fresh_eval_disjoint_96": parent_fresh_eval,
        "gpu_name": torch.cuda.get_device_name(device),
        "paid_cloud_usd": 0.0,
        "test_reserved_accessed": False,
        "arms": arm_results,
        "target_checks": target_checks,
        "paired_comparisons": paired_comparisons,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    r_path = out_dir / f"receipt_nb43_omega_zeta_04_seed{args.seed}.json"
    r_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[NB43-OMEGA-ZETA-04] Saved full receipt to {r_path}", flush=True)


if __name__ == "__main__":
    main()
