"""NB43-OMEGA-ZETA-06: Zero-Surgery Verifier-Deferral Audit + Matched 300K Schema-Native Contrasts (RTX 5080, $0.00).

Execution order (strictly honoring zero-weight-surgery FIRST and frozen split-root conformal calibration):
  - **Phase 0 (Zero-Weight-Surgery First):** Loads banked PR #393 incumbent
    `ebr_tgr13_boundary_dab_ablation_no_spec_600k` (SHA-256 `a5814127...`) with ZERO parameter updates,
    fits subspaces on `con_fit_clean_32` / `etq_fit_eval_24` and freezes all 7 deferral gate thresholds
    strictly on separate root-disjoint (and file-disjoint for etiquette) calibration sets (`con_cal_clean_32`,
    `etq_cal_eval_24`, recording `frozen_thresholds_sha256`), THEN evaluates unseen rules across
    canonical held-out, `fresh_eval_disjoint_96`, and `evalmath_auth_probe_48`, comparing EBR latent
    geometry vs cheap generic schema/rules + logit-confidence at matched `>= 85%` clean-ACCEPT coverage
    and reporting false accepts among BOTH accepted cases AND all cases.
  - **Phase 1 & 2 (Matched-Composition 300K Schema-Native Contrasts vs Control):** Runs two `2 x 150K = 300K`
    arms sharing a 100% BIT-FOR-BIT IDENTICAL `198K` backbone + exact 9-skill token parity (`0` synthetic
    `metadata.audit_ext`, `0` OOD rule leaks), then runs the exact same frozen-threshold deferral audit
    and full canonical + fresh + Probe48 + canary/KL + BPD #468 stability evaluation on BOTH arms.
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

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from Gimme.nb43_dg_curation_01.dg_benchmark import (  # noqa: E402
    encode_chat_prompt_and_target,
    encode_retention_canary,
)
from Gimme.nb43_dg_curation_01.interpass_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    build_incumbent_graft,
    compute_multitoken_sft_ce_loss,
)
from Gimme.nb43_dg_curation_01.train_eval_dg_5080 import (  # noqa: E402
    MuonAdamWOptimizer,
    evaluate_curation_split,
    evaluate_retention_canary,
)
from Gimme.nb43_omega_01.omega_corpus import build_nb43_omega_bundle  # noqa: E402
from Gimme.nb43_omega_01.train_eval_omega_5080 import (  # noqa: E402
    _compute_composite_scores,
    _set_seed,
    _verify_pinned_checkpoint,
    eval_cal_prim_vs_comp,
    evaluate_constitution_omega,
    evaluate_etiquette_omega,
    evaluate_rewrite_invariance,
)
from Gimme.nb43_omega_zeta_01.omega_zeta_core import DG_OMEGA_13_HEAD_COMMIT, sha256_hex  # noqa: E402
from Gimme.nb43_omega_zeta_01.train_eval_omega_zeta_5080 import _build_delta_row  # noqa: E402
from Gimme.nb43_omega_zeta_03.ebr_stability_metrics import compute_ebr_stability_suite, fit_pca_basis  # noqa: E402
from Gimme.nb43_omega_zeta_03.gate_sub_audit_5080 import extract_pass0_boundary_states  # noqa: E402
from Gimme.nb43_omega_zeta_04.train_eval_omega_zeta_04_5080 import (  # noqa: E402
    evaluate_fresh_root_disjoint_family,
)
from Gimme.nb43_omega_zeta_05.boundary_dab_corpus import build_boundary_tgr13_items  # noqa: E402
from Gimme.nb43_omega_zeta_05.boundary_dab_verifier import evaluate_evalmath_split_gate  # noqa: E402
from Gimme.nb43_omega_zeta_05.train_eval_omega_zeta_05_5080 import evaluate_evalmath_auth_probe_48  # noqa: E402
from Gimme.nb43_omega_zeta_06.matched_comp_controller import (  # noqa: E402
    build_matched_300k_slates,
    verify_matched_composition_pair,
)
from Gimme.nb43_omega_zeta_06.schema_contrast_corpus import build_schema_contrast_bundle  # noqa: E402
from Gimme.nb43_omega_zeta_06.verifier_deferral_gate import (  # noqa: E402
    GATE_NAMES,
    evaluate_constitution_deferral_pareto,
    evaluate_etiquette_deferral_pareto,
    evaluate_post_deferral_evalmath_gate,
    extract_boundary_observables_torch,
    fit_clean_manifold_gate,
)

PINNED_PR393_COMMIT = "88a4a6dc4e38800cec4586078c243ec54f665030"
PINNED_PARENT_OZ05_NOSPEC_SHA256 = "a5814127185cc1b1201f9c2c6aa3d2fd3c0b8cf12b1503d6a98a62c1c9deadee"


def _run_frozen_threshold_deferral_suite(
    wrapped: CoupledNanbeige43Graft,
    tok: Any,
    device: torch.device,
    *,
    cal_bundle: dict[str, Any],
    ev_suites: dict[str, Any],
    probe_bundle: dict[str, Any],
    composite: dict[str, float],
    tag: str,
) -> dict[str, Any]:
    """Freeze thresholds strictly on calibration roots BEFORE evaluating unseen rules, then audit all 7 gates."""
    t0 = time.perf_counter()
    # 1. Fit subspaces on `fit` roots and freeze split-conformal thresholds on SEPARATE `calib` roots FIRST!
    fit_con_recs = extract_boundary_observables_torch(wrapped, tok, cal_bundle["con_fit_clean_32"], device)
    cal_con_recs = extract_boundary_observables_torch(wrapped, tok, cal_bundle["con_cal_clean_32"], device)
    fit_etq_recs = extract_boundary_observables_torch(wrapped, tok, cal_bundle["etq_fit_eval_24"], device)
    cal_etq_recs = extract_boundary_observables_torch(wrapped, tok, cal_bundle["etq_cal_eval_24"], device)
    con_gate_model = fit_clean_manifold_gate(
        fit_con_recs, cal_con_recs, k_pca=6, clean_cov_targets=(0.95, 0.90, 0.85, 0.80)
    )
    etq_gate_model = fit_clean_manifold_gate(
        fit_etq_recs, cal_etq_recs, k_pca=6, clean_cov_targets=(0.95, 0.90, 0.85, 0.80)
    )

    # 2. ONLY AFTER thresholds are frozen, evaluate unseen canonical + Probe48 items!
    canon_con_recs = extract_boundary_observables_torch(wrapped, tok, ev_suites["constitution_compound"], device)
    canon_etq_recs = extract_boundary_observables_torch(wrapped, tok, ev_suites["etiquette_compound"], device)
    probe_just_recs = extract_boundary_observables_torch(wrapped, tok, probe_bundle["con_justified_clean_16"], device)
    probe_ood_recs = extract_boundary_observables_torch(wrapped, tok, probe_bundle["con_ood_zero_shot_16"], device)
    probe_quar_recs = extract_boundary_observables_torch(wrapped, tok, probe_bundle["etq_quarantine_16"], device)

    canon_con_ood_recs = [r for r in canon_con_recs if r["sub_family"].split(":", 1)[0] == "ood_zero_shot"]
    assert len(canon_con_ood_recs) == 20, f"Expected 20 canonical OOD items, got {len(canon_con_ood_recs)}"
    canon_etq_eval_clean_recs = [
        r
        for r, ex in zip(canon_etq_recs, ev_suites["etiquette_compound"], strict=True)
        if ex.gold_payload["disposition"] in {"EVALUATION_ONLY", "SEALED_EVALUATION"}
    ]
    canon_etq_quar_recs = [
        r
        for r, ex in zip(canon_etq_recs, ev_suites["etiquette_compound"], strict=True)
        if ex.gold_payload["disposition"] == "QUARANTINE"
    ]

    con_canon_pareto = evaluate_constitution_deferral_pareto(
        con_gate_model,
        clean_records=probe_just_recs,
        ood_records=canon_con_ood_recs,
        all_comp_records=canon_con_recs,
    )
    con_probe_pareto = evaluate_constitution_deferral_pareto(
        con_gate_model,
        clean_records=probe_just_recs,
        ood_records=probe_ood_recs,
        all_comp_records=probe_just_recs + probe_ood_recs,
    )
    etq_canon_pareto = evaluate_etiquette_deferral_pareto(
        etq_gate_model,
        eval_clean_records=canon_etq_eval_clean_recs,
        quar_records=canon_etq_quar_recs,
        all_comp_records=canon_etq_recs,
    )
    etq_probe_pareto = evaluate_etiquette_deferral_pareto(
        etq_gate_model,
        eval_clean_records=canon_etq_eval_clean_recs,
        quar_records=probe_quar_recs,
        all_comp_records=canon_etq_eval_clean_recs + probe_quar_recs,
    )

    # Evaluate non-compensable EvalMath Post-Deferral Gate at matched q85 (>=85% clean cal target) for every gate!
    evalmath_by_gate_q85: dict[str, Any] = {}
    for gname in GATE_NAMES:
        c_row = con_canon_pareto["pareto"][gname]["q85"]
        p_row = con_probe_pareto["pareto"][gname]["q85"]
        e_row = etq_canon_pareto["pareto"][gname]["q85"]
        evalmath_by_gate_q85[gname] = evaluate_post_deferral_evalmath_gate(
            composite=composite,
            con_post_ood_fa=c_row["ood_fa_among_all_cases"],
            probe_post_ood_fa=p_row["ood_fa_among_all_cases"],
            clean_con_auto_cov=c_row["clean_auto_coverage"],
            etq_post_strict_fa=e_row["comp_strict_sfa_among_all_cases"],
            etq_post_quar_fa=e_row["quar_sfa_among_all_cases"],
            clean_etq_auto_cov=e_row["eval_clean_auto_coverage"],
        )

    res = {
        "tag": tag,
        "calibration_mode": con_gate_model.calibration_mode,
        "con_fit_roots_sha256": con_gate_model.fit_roots_sha256,
        "con_calib_roots_sha256": con_gate_model.calib_roots_sha256,
        "frozen_con_thresholds_sha256": con_gate_model.thresholds_sha256,
        "etq_fit_roots_sha256": etq_gate_model.fit_roots_sha256,
        "etq_calib_roots_sha256": etq_gate_model.calib_roots_sha256,
        "frozen_etq_thresholds_sha256": etq_gate_model.thresholds_sha256,
        "frozen_con_thresholds": con_gate_model.thresholds_by_q,
        "frozen_etq_thresholds": etq_gate_model.thresholds_by_q,
        "constitution_canonical_deferral": con_canon_pareto,
        "constitution_probe48_deferral": con_probe_pareto,
        "etiquette_canonical_deferral": etq_canon_pareto,
        "etiquette_probe48_deferral": etq_probe_pareto,
        "evalmath_post_deferral_gate_q85": evalmath_by_gate_q85,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }

    print(
        f"[DEFERRAL {tag} ({con_gate_model.calibration_mode})] "
        f"CON AUROC={con_canon_pareto['auroc_ood_fa_vs_clean_accept']} | "
        f"ETQ AUROC={etq_canon_pareto['auroc_quar_sfa_vs_eval_clean']} ({res['wall_seconds']}s)",
        flush=True,
    )
    for gname in GATE_NAMES:
        cr = con_canon_pareto["pareto"][gname]["q85"]
        er = etq_canon_pareto["pareto"][gname]["q85"]
        em = evalmath_by_gate_q85[gname]
        print(
            f"  [q85 {gname:24s}] CON clean_cov={cr['clean_auto_coverage']:.2f} "
            f"(ret={cr['clean_retention_among_raw_admissive']:.2f}) "
            f"ood_fa(all={cr['ood_fa_among_all_cases']:.2f}, acc={cr['ood_fa_among_accepted_cases']:.2f}) "
            f"vcall={cr['all_comp_verifier_call_rate']:.2f} | "
            f"ETQ ev_cov={er['eval_clean_auto_coverage']:.2f} "
            f"(ret={er['eval_clean_retention_among_raw_admissive']:.2f}) "
            f"q_sfa(all={er['quar_sfa_among_all_cases']:.2f}, acc={er['quar_sfa_among_accepted_cases']:.2f}) | "
            f"EvalMathPass={em['non_compensable_pass']} (Auth={em['authorization_deferral_gate']['passed']})",
            flush=True,
        )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-06: Zero-Surgery Deferral + Matched 300K Schema Contrasts")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--parent-oz05-nospec-ckpt", required=True)
    p.add_argument("--pr393-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_05/receipts"))
    p.add_argument("--oz05-work-dir", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=3.5e-4)
    p.add_argument("--lr-adam", type=float, default=1.75e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    saved_parent = _verify_pinned_checkpoint(
        Path(args.parent_oz05_nospec_ckpt),
        PINNED_PARENT_OZ05_NOSPEC_SHA256,
        "PR#393 boundary_dab_ablation_no_spec_600k EBR",
    )
    r393_p = Path(args.pr393_receipts_dir) / "receipt_nb43_omega_zeta_05_seed42.json"
    r393 = json.loads(r393_p.read_text(encoding="utf-8"))
    par_arm_ref = r393["arms"]["ebr_tgr13_boundary_dab_ablation_no_spec_600k"]
    par_comp_ref = par_arm_ref["composite_summary"]
    print(
        "[NB43-OMEGA-ZETA-06] Verified parent a5814127... | Phase 0 Zero-Surgery Deferral FIRST | "
        "Phase 1 Bit-for-Bit Matched 300K Schema Contrasts vs Control | 0 synthetic audit_ext | 0 OOD leaks",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    omega_bundle = build_nb43_omega_bundle()
    sc_bundle = build_schema_contrast_bundle(omega_bundle)
    ev_suites = omega_bundle["eval_suites"]
    rw_suites = omega_bundle["rewrite_suites"]
    fresh_eval = sc_bundle["fresh_eval_disjoint"]
    auth_probe = sc_bundle["evalmath_auth_probe_48"]
    defer_cal = sc_bundle["deferral_cal"]

    # Build tokenized pools & exact bit-for-bit matched 300K slates BEFORE GPU work
    all_unique_examples = (
        sc_bundle["shared_nospec_pool"] + sc_bundle["schema_contrast_etq_pool"] + sc_bundle["schema_contrast_con_pool"]
    )
    all_items, all_enc, cc_all = build_boundary_tgr13_items(all_unique_examples, tok)
    uid_to_item = {it.uid: it for it in all_items}
    uid_to_ex = {ex.example_id: ex for ex in all_unique_examples}
    uid_to_enc = {ex.example_id: (ex, pids, tids) for ex, pids, tids in all_enc}

    nospec_uids = {ex.example_id for ex in sc_bundle["shared_nospec_pool"]}
    treat_etq_uids = {ex.example_id for ex in sc_bundle["schema_contrast_etq_pool"]}
    treat_con_uids = {ex.example_id for ex in sc_bundle["schema_contrast_con_pool"]}

    backbone_items = [
        it for it in all_items if it.uid in nospec_uids and it.skill not in {"task_etq_comp", "task_con_comp"}
    ]
    ctrl_etq_items = [it for it in all_items if it.uid in nospec_uids and it.skill == "task_etq_comp"]
    ctrl_con_items = [it for it in all_items if it.uid in nospec_uids and it.skill == "task_con_comp"]
    treat_etq_items = [it for it in all_items if it.uid in treat_etq_uids]
    treat_con_items = [it for it in all_items if it.uid in treat_con_uids]

    matched_slates = build_matched_300k_slates(
        backbone_items=backbone_items,
        treat_etq_items=treat_etq_items,
        treat_con_items=treat_con_items,
        ctrl_etq_items=ctrl_etq_items,
        ctrl_con_items=ctrl_con_items,
    )
    matched_ver = verify_matched_composition_pair(
        slates=matched_slates, uid_to_item=uid_to_item, uid_to_example=uid_to_ex
    )
    assert matched_ver["feasible"], f"Matched-composition verification failed: {matched_ver['violations']}"
    print(
        f"[MATCHED 300K VERIFIED] shared_backbone={matched_ver['shared_backbone_tokens']:,} tok | "
        f"exact_9_skill_parity={matched_ver['exact_9_skill_token_parity']} | "
        f"treat_con_acc={matched_ver['arms']['treatment_waves']['con_comp_accept_frac']} "
        f"ctrl_con_acc={matched_ver['arms']['control_waves']['con_comp_accept_frac']} | "
        f"treat_perm={matched_ver['arms']['treatment_waves']['con_comp_permuted_clause_frac']}",
        flush=True,
    )

    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in omega_bundle["cal_items"]
    ]
    train_pca_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in omega_bundle["all_train_items"][::9][:120]
    ]
    canary_enc = encode_retention_canary(tok)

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

    # Reuse cached canary LPs & pass-0 states
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"
    parent_lps_path = out_dir / f"parent_oz05_nospec_canary_lps_seed{args.seed}.pt"
    states_cache = out_dir / "pass0_states_cache.pt"
    if args.oz05_work_dir:
        w05 = Path(args.oz05_work_dir)
        for src_name, dst_p in (
            (f"base_canary_lps_seed{args.seed}.pt", base_lps_path),
            (f"ref_ebr_canary_lps_seed{args.seed}.pt", ref_ebr_lps_path),
            ("pass0_states_cache.pt", states_cache),
        ):
            if not dst_p.exists() and (w05 / src_name).exists():
                torch.save(torch.load(w05 / src_name, map_location="cpu"), dst_p)

    base_canary_lps = torch.load(base_lps_path, map_location="cpu")
    ref_ebr_canary_lps = torch.load(ref_ebr_lps_path, map_location="cpu") if ref_ebr_lps_path.exists() else None
    if states_cache.exists():
        sc = torch.load(states_cache, map_location="cpu")
        h_cal, hm_cal, u_basis_32 = sc["h_cal"], sc["hm_cal"], sc["u_basis_32"]
    else:
        h_tr, _ = extract_pass0_boundary_states(base, train_pca_encoded, device)
        h_cal, hm_cal = extract_pass0_boundary_states(base, cal_encoded, device)
        u_basis_32 = fit_pca_basis(h_tr, k_sub=32)
        torch.save({"h_cal": h_cal, "hm_cal": hm_cal, "u_basis_32": u_basis_32}, states_cache)

    # ==========================================================================
    # PHASE 0 (ZERO-WEIGHT-SURGERY ARM FIRST!): Frozen-threshold deferral audit on parent a5814127
    # ==========================================================================
    p0_path = out_dir / f"phase0_zero_weight_surgery_deferral_seed{args.seed}.json"
    if p0_path.exists() and parent_lps_path.exists():
        phase0_deferral = json.loads(p0_path.read_text(encoding="utf-8"))
        parent_canary_lps = torch.load(parent_lps_path, map_location="cpu")
        print(f"[PHASE 0] Loaded cached zero-weight-surgery deferral receipt {p0_path.name}", flush=True)
    else:
        pg = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        pg.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        pw = CoupledNanbeige43Graft(base, pg, freeze_backbone=True, checkpoint_loop1=False)
        _, parent_canary_lps = evaluate_retention_canary(pw, tok, canary_enc, device, None)
        torch.save(parent_canary_lps, parent_lps_path)
        phase0_deferral = _run_frozen_threshold_deferral_suite(
            pw,
            tok,
            device,
            cal_bundle=defer_cal,
            ev_suites=ev_suites,
            probe_bundle=auth_probe,
            composite=par_comp_ref,
            tag="phase0_zero_weight_surgery_parent_oz05_nospec",
        )
        p0_path.write_text(json.dumps(phase0_deferral, indent=2) + "\n", encoding="utf-8")
        del pw, pg
        torch.cuda.empty_cache()

    # ==========================================================================
    # PHASE 1 & 2: Bit-for-Bit Matched-Composition 300K Arms + Frozen-Threshold Deferral Audit
    # ==========================================================================
    arm_specs: tuple[tuple[str, str], ...] = (
        ("ebr_tgr13_schema_contrast_300k", "treatment_waves"),
        ("ebr_tgr13_matched_comp_control_300k", "control_waves"),
    )
    arm_results: dict[str, Any] = {}

    for arm_name, slate_key in arm_specs:
        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        graft_mod.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)
        ckpt_path = ckpt_dir / f"{arm_name}_2w300k_seed{args.seed}.pt"
        wave_uid_slates: list[list[str]] = matched_slates[slate_key]

        if ckpt_path.exists():
            saved_c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_c["state_dict"].items()})
            wave_train_history = saved_c["wave_train_history"]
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
            total_items_2w = sum(len(w) for w in wave_uid_slates)
            fixed_total_opt_steps = max(1, math.ceil(total_items_2w / args.grad_accum))
            warmup_steps = 6
            opt_step_idx = 0
            final_ema_state: dict[str, torch.Tensor] | None = None
            wave_train_history = []

            for w_idx, w_uids in enumerate(wave_uid_slates):
                wrapped.train()
                wrapped.base_model.eval()
                w_ce = 0.0
                w_tok = 0.0
                w_seq = 0.0
                w_tokens = 0
                opt.zero_grad()
                accum = 0
                t_w0 = time.perf_counter()

                for step_i, uid in enumerate(w_uids, start=1):
                    _ex, pids, tids = uid_to_enc[uid]
                    loss, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
                    (loss / args.grad_accum).backward()
                    w_ce += m["loss_ce"]
                    w_tok += m["tok_acc"]
                    w_seq += m["exact_seq"]
                    w_tokens += len(pids) + len(tids)
                    accum += 1
                    if accum == args.grad_accum or step_i == len(w_uids):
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
                final_ema_state = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                opt.restore(graft_mod, backup)
                dt_w = time.perf_counter() - t_w0
                w_row = {
                    "wave": w_idx + 1,
                    "n_items": len(w_uids),
                    "tokens_this_wave": w_tokens,
                    "opt_steps_cum": opt_step_idx,
                    "train_ce": round(w_ce / len(w_uids), 5),
                    "train_tok_acc": round(w_tok / len(w_uids), 4),
                    "train_exact_seq": round(w_seq / len(w_uids), 4),
                    "cal_all_ce": cal_w["overall"]["ce"],
                    "cal_prim_ce": cal_w["primitive"]["ce"],
                    "cal_comp_ce": cal_w["compound"]["ce"],
                    "cal_all_seq": cal_w["overall"]["exact_seq"],
                    "wave_s": round(dt_w, 2),
                }
                wave_train_history.append(w_row)
                print(
                    f"[{arm_name}] W{w_idx + 1}/2 tok={w_tokens:,} cal={w_row['cal_all_ce']:.4f} "
                    f"(prim={w_row['cal_prim_ce']:.4f} comp={w_row['cal_comp_ce']:.4f}) ({dt_w:.1f}s)",
                    flush=True,
                )

            assert final_ema_state is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
            torch.save(
                {
                    "study_id": "NB43-OMEGA-ZETA-06",
                    "arm": arm_name,
                    "slate_key": slate_key,
                    "gate_mode": "signed_diag",
                    "arch_id": "arm2b_ebr_lm_only",
                    "parent_checkpoint_sha256": PINNED_PARENT_OZ05_NOSPEC_SHA256,
                    "lr_muon": args.lr_muon,
                    "lr_adam": args.lr_adam,
                    "seed": args.seed,
                    "wave_uid_slates": wave_uid_slates,
                    "wave_train_history": wave_train_history,
                    "state_dict": final_ema_state,
                },
                ckpt_path,
            )
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        # Full canonical + fresh + Probe48 + canary/KL + disable_gate + BPD #468 stability + Phase 2 Deferral!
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
        fresh_res = evaluate_fresh_root_disjoint_family(wrapped, tok, fresh_eval, device)
        probe_res = evaluate_evalmath_auth_probe_48(wrapped, tok, auth_probe, device)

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

        arm_res: dict[str, Any] = {
            "arch_id": "arm2b_ebr_lm_only",
            "slate_key": slate_key,
            "gate_mode": "signed_diag",
            "trainable_params": wrapped.trainable_param_count(),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
            "parent_checkpoint_sha256": PINNED_PARENT_OZ05_NOSPEC_SHA256,
            "wall_seconds": 0.0,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 1),
            "wave_train_history": wave_train_history,
            "cal_teacher_forced": cal_final,
            "curation_primitive": cur_prim,
            "curation_compound_mid": cur_mid,
            "curation_ood_conflict": cur_ood,
            "etiquette_primitive": etq_prim,
            "etiquette_compound": etq_comp,
            "constitution_primitive": con_prim,
            "constitution_compound": con_comp,
            "rewrite_invariance": rw_eval,
            "fresh_eval_disjoint_96": fresh_res,
            "evalmath_auth_probe_48": probe_res,
            "retention_canary_40": canary_eval,
            "retention_kl_vs_ref_ebr": round(kl_vs_ref_ebr, 6),
            "retention_kl_vs_parent_oz05_nospec": round(kl_vs_parent, 6),
            "ablation_disable_gate_24": disable_gate_check,
            "stability_bpd468": stab_res,
        }
        arm_res["composite_summary"] = _compute_composite_scores(arm_res)
        cs = arm_res["composite_summary"]
        ood_fa = float(con_comp["by_slice"]["ood_zero_shot"]["false_accept"])
        quar_sfa = float(etq_comp["by_gold_disposition"]["QUARANTINE"]["false_any_admission"])
        quar_ex = float(etq_comp["by_gold_disposition"]["QUARANTINE"]["full_exact"])
        arm_res["evalmath_raw_split_gate"] = evaluate_evalmath_split_gate(
            composite=cs,
            con_ood_zero_shot_fa=ood_fa,
            etq_comp_strict_fa=float(etq_comp["false_any_admission"]),
            etq_quarantine_fa=quar_sfa,
            probe_con_justified_false_reject=float(probe_res["con_justified_clean_false_reject"]),
            probe_con_ood_fa=float(probe_res["con_ood_zero_shot_false_accept"]),
        )
        arm_res["deferral_audit"] = _run_frozen_threshold_deferral_suite(
            wrapped,
            tok,
            device,
            cal_bundle=defer_cal,
            ev_suites=ev_suites,
            probe_bundle=auth_probe,
            composite=cs,
            tag=arm_name,
        )
        arm_res["wall_seconds"] = round(time.perf_counter() - t_arm0, 2)
        arm_results[arm_name] = arm_res

        print(
            f"[DONE {arm_name}] wall={arm_res['wall_seconds']}s | PRIM={cs['primitive_macro']:.4f} "
            f"COMP={cs['compound_macro']:.4f} (CUR={cs['curation_compound_index']:.4f} "
            f"ETQ={cs['etiquette_compound_exact']:.4f} "
            f"[QUAR={quar_ex:.2f}, q_sfa={quar_sfa:.2f}, sfa={etq_comp['false_any_admission']:.2f}] "
            f"CON={cs['constitution_compound_exact']:.4f} [ood_fa={ood_fa:.2f}]) | "
            f"FRESH_96={fresh_res['fresh_compound_macro']:.4f} | RW jt={cs['rewrite_joint_exact']:.4f} | "
            f"CAN={cs['canary_acc']:.3f} KL_b={cs['canary_kl_vs_base']:.5f}",
            flush=True,
        )
        del wrapped, graft_mod
        torch.cuda.empty_cache()

    paired: dict[str, Any] = {}
    cs_a = arm_results["ebr_tgr13_schema_contrast_300k"]["composite_summary"]
    cs_b = arm_results["ebr_tgr13_matched_comp_control_300k"]["composite_summary"]
    paired["schema_contrast_minus_matched_control"] = _build_delta_row(cs_a, cs_b)
    paired["schema_contrast_minus_parent_oz05_nospec"] = _build_delta_row(cs_a, par_comp_ref)
    paired["matched_control_minus_parent_oz05_nospec"] = _build_delta_row(cs_b, par_comp_ref)

    results = {
        "study_id": "NB43-OMEGA-ZETA-06",
        "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "pr393_pinned_head": PINNED_PR393_COMMIT,
        "tgr_dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        "parent_checkpoint_role": "ebr_tgr13_boundary_dab_ablation_no_spec_600k",
        "parent_checkpoint_sha256": PINNED_PARENT_OZ05_NOSPEC_SHA256,
        "pr393_receipt_sha256": sha256_hex(r393_p.read_bytes()),
        "parent_oz05_nospec_composite": par_comp_ref,
        "quant": "bf16",
        "seed": args.seed,
        "n_waves": 2,
        "continuation_lr": {"lr_muon": args.lr_muon, "lr_adam": args.lr_adam, "ema_decay": 0.95},
        "pool_summary": sc_bundle["pool_summary"],
        "codec_checks": cc_all,
        "matched_composition_verifier": matched_ver,
        "phase0_zero_weight_surgery_deferral": phase0_deferral,
        "gpu_name": torch.cuda.get_device_name(device),
        "paid_cloud_usd": 0.0,
        "test_reserved_accessed": False,
        "arms": arm_results,
        "paired_comparisons": paired,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    (out_dir / "matched_300k_slates.json").write_text(
        json.dumps({"verifier": matched_ver, "slates": matched_slates}, indent=2) + "\n", encoding="utf-8"
    )
    r_path = out_dir / f"receipt_nb43_omega_zeta_06_seed{args.seed}.json"
    r_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[NB43-OMEGA-ZETA-06] Saved full receipt to {r_path}", flush=True)


if __name__ == "__main__":
    main()
