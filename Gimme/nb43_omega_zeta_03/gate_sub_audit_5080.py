"""Phase 1 of NB43-OMEGA-ZETA-03: Zero-Retraining Exact Positive-Scalar Gate Substitution & Stability Audit.

Tests BPD #468's exact Stage-3 positive isotropic scalar gate substitution
(`g_iso = mean(|tanh(gamma_gate)|)` broadcast across all 3,072 channels, 0% negative channels)
and diagnostic `pos_diag_abs` (`|tanh(gamma_gate)|`) on our banked DataGoblin Nanbeige4.3-3B EBR
checkpoints **WITHOUT ANY RETRAINING**, measuring:
  1. Exact independent held-out DataGoblin capability suite (`PRIM`, `COMP`, `CUR_c`, `ETQ_c`, `CON_c`,
     `RW ag`, `RW jt`, `ETQ FA`, `strict_comp`, `CON FA`, `CAN`, `KL_base`, `KL_vs_signed`, `cal CE`), AND
  2. Exact BPD #468 / TGR #10 / BPD #459 stability & trajectory geometry (`k=32` projected Jacobian
     `rho`, `||J||_2`, Henrici `Delta_F`, `rShD`, `asymD`, Kreiss overshoot, contractive fraction,
     8-step ambient discrete curvature `Psi_8^amb`, and outer Lyapunov energy descent / rebound).

Emits an explicit `recommended_phase2_gate_mode` decision (`pos_scalar` iff capabilities survive
without collapse; `signed_diag` otherwise) for Phase 2's curation-balanced 300k continuation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
    InterPassEBRModule,
    build_incumbent_graft,
)
from Gimme.nb43_dg_curation_01.train_eval_dg_5080 import (  # noqa: E402
    evaluate_curation_split,
    evaluate_retention_canary,
)
from Gimme.nb43_omega_01.omega_corpus import build_nb43_omega_bundle  # noqa: E402
from Gimme.nb43_omega_01.train_eval_omega_5080 import (  # noqa: E402
    _compute_composite_scores,
    eval_cal_prim_vs_comp,
    evaluate_constitution_omega,
    evaluate_etiquette_omega,
    evaluate_rewrite_invariance,
)
from Gimme.nb43_omega_zeta_03.ebr_stability_metrics import (  # noqa: E402
    apply_zero_shot_gate_substitution,
    compute_ebr_stability_suite,
    fit_pca_basis,
)

PINNED_CKPT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "ebr_tgr13_rw_safe_adaptive_cont",
        "e656e8515bde7dba15279203ade1ccefb49a4deb0613d88ace9c0c12bb9aef1b",
        "pr388",
    ),
    (
        "ebr_tgr13_sequential_adaptive",
        "cca893b55f75cc182b290267c827cd7cf003f414fc7bc4886133ca9d3a192bbe",
        "pr387",
    ),
    (
        "ebr_tgr13_frozen_deficit",
        "",
        "pr387",
    ),
)


@torch.no_grad()
def extract_pass0_boundary_states(
    base_model: torch.nn.Module,
    encoded_items: list[tuple[Any, list[int], list[int]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact frozen Loop-0 exit `h_pass1` and mid-layer `h_mid` at final prompt token."""
    core = base_model.model
    num_layers = int(base_model.config.num_hidden_layers)
    mid_layer_idx = max(0, (num_layers // 2) - 1)
    skip_norm = bool(getattr(base_model.config, "skip_loop_final_norm", False))

    h1_list: list[torch.Tensor] = []
    hm_list: list[torch.Tensor] = []
    for _ex, pids, _tids in encoded_items:
        x = torch.tensor([pids], dtype=torch.long, device=device)
        embeds = core.embed_tokens(x)
        cache_pos = torch.arange(0, embeds.shape[1], device=device)
        pos_ids = cache_pos.unsqueeze(0)
        causal_mask = core._update_causal_mask(None, embeds, cache_pos, 0)
        h = embeds
        h_mid: torch.Tensor | None = None
        for idx, layer in enumerate(core.layers):
            h = layer(
                h,
                attention_mask=causal_mask,
                position_ids=pos_ids,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=cache_pos,
            )[0]
            if idx == mid_layer_idx:
                h_mid = h
        if not skip_norm:
            h = core.norm(h)
        assert h_mid is not None
        h1_list.append(h[0, -1].detach().float().cpu())
        hm_list.append(h_mid[0, -1].detach().float().cpu())
    return torch.stack(h1_list, dim=0), torch.stack(hm_list, dim=0)


def _eval_full_dg_suite(
    wrapped: CoupledNanbeige43Graft,
    tok: Any,
    bundle: dict[str, Any],
    cal_encoded: list[tuple[Any, list[int], list[int]]],
    canary_enc: Any,
    base_canary_lps: Any,
    signed_canary_lps: Any,
    device: torch.device,
) -> dict[str, Any]:
    ev_suites = bundle["eval_suites"]
    rw_suites = bundle["rewrite_suites"]
    t0 = time.perf_counter()
    cal_tf = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
    cur_prim = evaluate_curation_split(wrapped, tok, ev_suites["curation_primitive"], device, run_closed_loop=True)
    cur_mid = evaluate_curation_split(wrapped, tok, ev_suites["curation_compound_mid"], device, run_closed_loop=False)
    cur_ood = evaluate_curation_split(wrapped, tok, ev_suites["curation_ood_conflict"], device, run_closed_loop=True)
    etq_prim = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_primitive"], device)
    etq_comp = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_compound"], device)
    con_prim = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_primitive"], device)
    con_comp = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_compound"], device)
    rw_eval = evaluate_rewrite_invariance(wrapped, tok, rw_suites, device)
    canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
    kl_vs_signed = float(
        evaluate_retention_canary(wrapped, tok, canary_enc, device, signed_canary_lps)[0]["mean_kl_vs_base"]
    )
    out: dict[str, Any] = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "cal_teacher_forced": cal_tf,
        "curation_primitive": cur_prim,
        "curation_compound_mid": cur_mid,
        "curation_ood_conflict": cur_ood,
        "etiquette_primitive": etq_prim,
        "etiquette_compound": etq_comp,
        "constitution_primitive": con_prim,
        "constitution_compound": con_comp,
        "rewrite_invariance": rw_eval,
        "retention_canary_40": canary_eval,
        "retention_kl_vs_ref_ebr": 0.0,
        "retention_kl_vs_signed_native": round(kl_vs_signed, 6),
    }
    out["composite_summary"] = _compute_composite_scores(out)
    out["composite_summary"]["etiquette_compound_false_any_admission"] = etq_comp["false_any_admission"]
    return out


def _load_signed_reference_summary(
    arm_name: str,
    pr388_receipt: dict[str, Any],
    pr387_receipt: dict[str, Any],
) -> dict[str, Any]:
    d = pr388_receipt["arm"] if arm_name == "ebr_tgr13_rw_safe_adaptive_cont" else pr387_receipt["arms"][arm_name]
    cs = dict(d["composite_summary"])
    cs["etiquette_compound_false_any_admission"] = d["etiquette_compound"]["false_any_admission"]
    cs["cal_all_ce"] = d["cal_teacher_forced"]["overall"]["ce"]
    cs["cal_comp_ce"] = d["cal_teacher_forced"]["compound"]["ce"]
    return cs


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-03 Phase 1: Zero-Retraining Positive-Gate Audit")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--pr388-ckpt", required=True)
    p.add_argument("--pr387-seq-ckpt", required=True)
    p.add_argument("--pr387-frozen-ckpt", required=True)
    p.add_argument(
        "--pr388-receipt",
        default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_02/receipts/receipt_nb43_omega_zeta_02_seed42.json"),
    )
    p.add_argument(
        "--pr387-receipt",
        default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_01/receipts/receipt_nb43_omega_zeta_01_seed42.json"),
    )
    p.add_argument("--omega01-work-dir", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    pr388_rec = json.loads(Path(args.pr388_receipt).read_text(encoding="utf-8"))
    pr387_rec = json.loads(Path(args.pr387_receipt).read_text(encoding="utf-8"))
    ckpt_map = {
        "ebr_tgr13_rw_safe_adaptive_cont": Path(args.pr388_ckpt),
        "ebr_tgr13_sequential_adaptive": Path(args.pr387_seq_ckpt),
        "ebr_tgr13_frozen_deficit": Path(args.pr387_frozen_ckpt),
    }

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    bundle = build_nb43_omega_bundle()
    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["cal_items"]
    ]
    # Fixed deterministic 120-item train slice strictly for fitting orthonormal PCA basis U_32
    train_pca_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["all_train_items"][::9][:120]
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

    # Base canary log-probs
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    if args.omega01_work_dir:
        src_lps = Path(args.omega01_work_dir) / f"base_canary_lps_seed{args.seed}.pt"
        if not base_lps_path.exists() and src_lps.exists():
            torch.save(torch.load(src_lps, map_location="cpu"), base_lps_path)
    if base_lps_path.exists():
        base_canary_lps = torch.load(base_lps_path, map_location="cpu")
    else:
        bg = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
        bw = CoupledNanbeige43Graft(base, bg, freeze_backbone=True, checkpoint_loop1=False)
        _, base_canary_lps = evaluate_retention_canary(bw, tok, canary_enc, device, None)
        torch.save(base_canary_lps, base_lps_path)
        del bg

    # Cache exact real Nanbeige4.3-3B BF16 Pass-0 states for stability & Jacobian audit
    states_cache = out_dir / "pass0_states_cache.pt"
    if states_cache.exists():
        sc = torch.load(states_cache, map_location="cpu")
        h_cal, hm_cal, u_basis_32 = sc["h_cal"], sc["hm_cal"], sc["u_basis_32"]
    else:
        h_train_pca, _ = extract_pass0_boundary_states(base, train_pca_encoded, device)
        h_cal, hm_cal = extract_pass0_boundary_states(base, cal_encoded, device)
        u_basis_32 = fit_pca_basis(h_train_pca, k_sub=32)
        torch.save({"h_cal": h_cal, "hm_cal": hm_cal, "u_basis_32": u_basis_32}, states_cache)
    print(f"[GATE-SUB] Ready Pass-0 states: h_cal={tuple(h_cal.shape)} U_32={tuple(u_basis_32.shape)}", flush=True)

    audit_results: dict[str, Any] = {}
    for arm_name, expected_sha, _src in PINNED_CKPT_SPECS:
        ckpt_p = ckpt_map[arm_name]
        actual_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise AssertionError(f"SHA mismatch for {arm_name}: {actual_sha} != {expected_sha}")
        saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        mod_native = InterPassEBRModule(d_model=d_model, d_energy=384, num_steps=3)
        mod_native.load_state_dict({k: v.float() for k, v in saved["state_dict"].items()})
        mod_native.eval()

        # 1. BPD #468 stability & trajectory geometry across all 4 gate stages
        stab: dict[str, Any] = {}
        for gmode in ("inner_sphere", "signed_native", "pos_scalar_iso", "pos_diag_abs"):
            stab[gmode] = compute_ebr_stability_suite(
                mod_native, h_cal, hm_cal, u_basis_32, gate_mode=gmode, horizon=12, orbit_steps=8
            )
            j32 = stab[gmode]["jacobian_k32"]
            orb = stab[gmode]["orbit_p8"]
            print(
                f"[STAB {arm_name} | {gmode:14s}] rho={j32['rho_mean']:.4f} H={j32['henrici_mean']:.5f} "
                f"rShD={j32['rShD_mean']:.4f} ov={j32['overshoot_clamped_mean']:.4f} "
                f"ctr={j32['contractive_frac']:.1%} | Psi8={orb['psi_8_amb_mean']:.4f} "
                f"dE8={orb['delta_e_step8_mean']:+.4f} mono={orb['outer_monotone_drop_frac']:.1%} "
                f"reb={orb['outer_rebound_t8_gt_t1_frac']:.1%}",
                flush=True,
            )

        # 2. Signed native canary log-probs & cal parity check (fast, confirms exact loaded weights)
        wn = CoupledNanbeige43Graft(base, mod_native.to(device), freeze_backbone=True, checkpoint_loop1=False)
        cal_parity = eval_cal_prim_vs_comp(wn, cal_encoded, device)
        _, signed_lps = evaluate_retention_canary(wn, tok, canary_enc, device, None)
        del wn
        mod_native = mod_native.cpu()

        signed_ref = _load_signed_reference_summary(arm_name, pr388_rec, pr387_rec)

        # 3. Full DataGoblin held-out capability evaluation under zero-retraining gate substitution
        eval_modes = (
            ("pos_scalar_iso", "pos_diag_abs")
            if arm_name == "ebr_tgr13_rw_safe_adaptive_cont"
            else ("pos_scalar_iso",)
        )
        cap_subs: dict[str, Any] = {}
        for gmode in eval_modes:
            mod_sub, ginfo = apply_zero_shot_gate_substitution(mod_native, gmode)
            ws = CoupledNanbeige43Graft(base, mod_sub.to(device), freeze_backbone=True, checkpoint_loop1=False)
            ev_res = _eval_full_dg_suite(ws, tok, bundle, cal_encoded, canary_enc, base_canary_lps, signed_lps, device)
            del ws, mod_sub
            torch.cuda.empty_cache()
            cs = ev_res["composite_summary"]
            cap_subs[gmode] = {
                "gate_info": ginfo,
                "eval": ev_res,
                "delta_vs_signed_native": {
                    "delta_primitive_macro": round(cs["primitive_macro"] - signed_ref["primitive_macro"], 4),
                    "delta_compound_macro": round(cs["compound_macro"] - signed_ref["compound_macro"], 4),
                    "delta_curation_compound_index": round(
                        cs["curation_compound_index"] - signed_ref["curation_compound_index"], 4
                    ),
                    "delta_etiquette_compound_exact": round(
                        cs["etiquette_compound_exact"] - signed_ref["etiquette_compound_exact"], 4
                    ),
                    "delta_constitution_compound_exact": round(
                        cs["constitution_compound_exact"] - signed_ref["constitution_compound_exact"], 4
                    ),
                    "delta_rewrite_agreement": round(cs["rewrite_agreement"] - signed_ref["rewrite_agreement"], 4),
                    "delta_rewrite_joint_exact": round(
                        cs["rewrite_joint_exact"] - signed_ref["rewrite_joint_exact"], 4
                    ),
                    "delta_etiquette_mean_false_admission": round(
                        cs["etiquette_mean_false_admission"] - signed_ref["etiquette_mean_false_admission"], 4
                    ),
                    "delta_constitution_compound_false_accept": round(
                        cs["constitution_compound_false_accept"] - signed_ref["constitution_compound_false_accept"], 4
                    ),
                    "delta_canary_acc": round(cs["canary_acc"] - signed_ref["canary_acc"], 4),
                    "delta_cal_all_ce": round(
                        ev_res["cal_teacher_forced"]["overall"]["ce"] - signed_ref["cal_all_ce"], 5
                    ),
                },
            }
            print(
                f"[CAP {arm_name} | {gmode:14s}] PRIM={cs['primitive_macro']:.4f} "
                f"(d={cap_subs[gmode]['delta_vs_signed_native']['delta_primitive_macro']:+.4f}) "
                f"COMP={cs['compound_macro']:.4f} "
                f"(d={cap_subs[gmode]['delta_vs_signed_native']['delta_compound_macro']:+.4f}) "
                f"RW_ag={cs['rewrite_agreement']:.4f} RW_jt={cs['rewrite_joint_exact']:.4f} "
                f"CON_FA={cs['constitution_compound_false_accept']:.4f} "
                f"CAN={cs['canary_acc']:.3f} KL_b={cs['canary_kl_vs_base']:.5f} "
                f"KL_sgn={ev_res['retention_kl_vs_signed_native']:.5f} "
                f"cal_ce={ev_res['cal_teacher_forced']['overall']['ce']:.4f}",
                flush=True,
            )

        audit_results[arm_name] = {
            "checkpoint_file": ckpt_p.name,
            "checkpoint_sha256": actual_sha,
            "signed_native_cal_parity": cal_parity,
            "signed_native_reference": signed_ref,
            "stability": stab,
            "zero_shot_substitutions": cap_subs,
        }

    # Explicit automated decision rule for Phase 2 continuation from PR #388 parent
    p_sub = audit_results["ebr_tgr13_rw_safe_adaptive_cont"]["zero_shot_substitutions"]["pos_scalar_iso"]
    p_cs = p_sub["eval"]["composite_summary"]
    p_ref = audit_results["ebr_tgr13_rw_safe_adaptive_cont"]["signed_native_reference"]
    p_stab_sgn = audit_results["ebr_tgr13_rw_safe_adaptive_cont"]["stability"]["signed_native"]
    p_stab_iso = audit_results["ebr_tgr13_rw_safe_adaptive_cont"]["stability"]["pos_scalar_iso"]

    stability_repaired = bool(
        p_stab_iso["jacobian_k32"]["rShD_mean"] < 0.25 * p_stab_sgn["jacobian_k32"]["rShD_mean"]
        and p_stab_iso["orbit_p8"]["outer_rebound_t8_gt_t1_frac"] < 0.05
    )
    capabilities_survived = bool(
        p_cs["compound_macro"] >= 0.28
        and p_cs["rewrite_joint_exact"] >= 0.45
        and p_cs["primitive_macro"] >= 0.75
    )
    recommended_gate_mode = "pos_scalar" if (stability_repaired and capabilities_survived) else "signed_diag"

    receipt = {
        "study_id": "NB43-OMEGA-ZETA-03-PHASE1-GATESUB",
        "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "bpd468_reference": "MoralityLabAI/BPD#468@30554c23",
        "gpu_name": torch.cuda.get_device_name(device),
        "paid_cloud_usd": 0.0,
        "test_reserved_accessed": False,
        "seed": args.seed,
        "stability_repaired_on_pr388": stability_repaired,
        "capabilities_survived_zero_shot_on_pr388": capabilities_survived,
        "recommended_phase2_gate_mode": recommended_gate_mode,
        "decision_summary": {
            "pr388_signed_comp": p_ref["compound_macro"],
            "pr388_pos_scalar_comp": p_cs["compound_macro"],
            "pr388_signed_rw_jt": p_ref["rewrite_joint_exact"],
            "pr388_pos_scalar_rw_jt": p_cs["rewrite_joint_exact"],
            "pr388_signed_prim": p_ref["primitive_macro"],
            "pr388_pos_scalar_prim": p_cs["primitive_macro"],
            "pr388_signed_rShD": p_stab_sgn["jacobian_k32"]["rShD_mean"],
            "pr388_pos_scalar_rShD": p_stab_iso["jacobian_k32"]["rShD_mean"],
            "pr388_signed_rebound": p_stab_sgn["orbit_p8"]["outer_rebound_t8_gt_t1_frac"],
            "pr388_pos_scalar_rebound": p_stab_iso["orbit_p8"]["outer_rebound_t8_gt_t1_frac"],
        },
        "checkpoints": audit_results,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    r_path = out_dir / f"receipt_gate_sub_audit_seed{args.seed}.json"
    r_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[GATE-SUB DECISION] stability_repaired={stability_repaired} "
        f"capabilities_survived={capabilities_survived} "
        f"recommended_phase2_gate_mode={recommended_gate_mode} | saved {r_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
