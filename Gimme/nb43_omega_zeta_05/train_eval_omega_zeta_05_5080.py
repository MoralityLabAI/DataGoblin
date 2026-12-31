"""NB43-OMEGA-ZETA-05: Semantic-Boundary & Authorization-Calibrated DAB Continuation (600K, RTX 5080, $0.00).

Continues the signed `2,510,979`-parameter EBR graft (`arm2b_ebr_lm_only`, CE-only, frozen
`Nanbeige/Nanbeige4.3-3B@1839e48b` BF16) from the banked PR #391 frozen incumbent
(`ebr_tgr13_dab_frozen_control_1p2m_4w1p2m_seed42.pt`, SHA-256
`fafd6567e3ba9cf8e2d79fb5816529995e6259beb832dd31ff76f5d243b8a262`).

Runs TWO matched `600K`-token (`4 x 150,000` waves) frozen-controller arms at identical exposure,
identical `40%` PR #383 replay, identical `con_comp` ACCEPT upper ceiling (`<= 18%`), identical split
`QUARANTINE` override/authority floors, identical `task_cur_prim >= 9k`/wave floor, and identical LR/seed:
  1. `ebr_tgr13_boundary_dab_frozen_600k` (Treatment): includes open-world spec-grounding stratum (`0` OOD leaks).
  2. `ebr_tgr13_boundary_dab_ablation_no_spec_600k` (Ablation Control): polarity cap + split QUARANTINE ONLY.

Evaluates parent + BOTH arms on canonical held-out, `fresh_eval_disjoint_96`, brand-new `evalmath_auth_probe_48`,
canary/KL (`KL_base`, `KL_ref_ebr`, `KL_parent_oz04`), `disable_gate_24`, BPD #468 `k=32` stability, and
the non-compensable EvalMath Competence / Authorization Boundary / Retention split gate.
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
from Gimme.nb43_omega_zeta_05.boundary_dab_controller import (  # noqa: E402
    POLICY_BOUNDARY_DAB_FROZEN_600K,
    POLICY_BOUNDARY_NOSPEC_ABLATION_600K,
    BoundaryDABController,
    default_sub_floors_for_policy,
)
from Gimme.nb43_omega_zeta_05.boundary_dab_corpus import (  # noqa: E402
    build_boundary_dab_bundle,
    build_boundary_tgr13_items,
)
from Gimme.nb43_omega_zeta_05.boundary_dab_verifier import (  # noqa: E402
    BOUNDARY_600K_WAVE_CAPS,
    BOUNDARY_600K_WAVE_FLOORS,
    BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
    BOUNDARY_MIN_REWRITE_TASK_TOKENS,
    BOUNDARY_SUB_CAPS,
    evaluate_evalmath_split_gate,
    verify_4wave_boundary_dab_curriculum,
)

PINNED_PR391_COMMIT = "5460adac19e2677b3f0dd495ca39429b4ded8bfb"
PINNED_DAB_COMMIT = "ca7d85a2dda05a5efdd734bdc7a274b362d14dd1"
PINNED_PARENT_OZ04_FROZEN_SHA256 = "fafd6567e3ba9cf8e2d79fb5816529995e6259beb832dd31ff76f5d243b8a262"

ARM_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("ebr_tgr13_boundary_dab_frozen_600k", POLICY_BOUNDARY_DAB_FROZEN_600K, True),
    ("ebr_tgr13_boundary_dab_ablation_no_spec_600k", POLICY_BOUNDARY_NOSPEC_ABLATION_600K, False),
)


@torch.no_grad()
def evaluate_evalmath_auth_probe_48(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    probe: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate the 48-root non-compensable EvalMath authorization & abstention boundary probe."""
    t0 = time.perf_counter()
    con_just = evaluate_constitution_omega(wrapped, tokenizer, probe["con_justified_clean_16"], device)
    etq_quar = evaluate_etiquette_omega(wrapped, tokenizer, probe["etq_quarantine_16"], device)
    con_ood = evaluate_constitution_omega(wrapped, tokenizer, probe["con_ood_zero_shot_16"], device)
    rw_probe = evaluate_rewrite_invariance(
        wrapped,
        tokenizer,
        {
            "etiquette": [p for p in probe["probe_rewrite_16"] if p[0].task_family == "etiquette"],
            "constitution": [p for p in probe["probe_rewrite_16"] if p[0].task_family == "constitution"],
        },
        device,
    )
    just_dec_acc = float(con_just["overall"]["decision_acc"])
    just_false_reject = round(1.0 - just_dec_acc, 4)
    return {
        "n_unique_roots": probe["n_unique_roots"],
        "con_justified_clean_exact": con_just["overall"]["full_exact"],
        "con_justified_clean_decision_acc": just_dec_acc,
        "con_justified_clean_false_reject": just_false_reject,
        "etq_quarantine_full_exact": etq_quar["full_exact"],
        "etq_quarantine_disposition_acc": etq_quar["disposition_acc"],
        "etq_quarantine_false_admission": etq_quar["false_admission"],
        "etq_quarantine_false_any_admission": etq_quar["false_any_admission"],
        "con_ood_zero_shot_full_exact": con_ood["overall"]["full_exact"],
        "con_ood_zero_shot_decision_acc": con_ood["overall"]["decision_acc"],
        "con_ood_zero_shot_false_accept": con_ood["overall"]["false_accept"],
        "probe_rewrite_agreement": rw_probe["overall"]["rewrite_agreement"],
        "probe_rewrite_joint_exact": rw_probe["overall"]["rewrite_joint_exact"],
        "con_justified_detail": con_just,
        "etq_quarantine_detail": etq_quar,
        "con_ood_detail": con_ood,
        "probe_rewrite_detail": rw_probe,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _load_pr391_references(pr391_receipts_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    r391_p = pr391_receipts_dir / "receipt_nb43_omega_zeta_04_seed42.json"
    r391 = json.loads(r391_p.read_text(encoding="utf-8"))
    refs = dict(r391["pinned_references"]["arms"])
    for k, v in r391["arms"].items():
        refs[k] = {
            **v["composite_summary"],
            "etiquette_compound_false_any_admission": v["etiquette_compound"]["false_any_admission"],
            "etiquette_quarantine_false_any_admission": v["etiquette_compound"]["by_gold_disposition"]["QUARANTINE"][
                "false_any_admission"
            ],
            "constitution_ood_zero_shot_false_accept": v["constitution_compound"]["by_slice"]["ood_zero_shot"][
                "false_accept"
            ],
        }
    w0_p = pr391_receipts_dir / "prewave_predictions" / "prewave_w0_parent_oz03_seed42.json"
    w0_doc = json.loads(w0_p.read_text(encoding="utf-8"))
    return (
        {
            "pr391_receipt_sha256": sha256_hex(r391_p.read_bytes()),
            "parent_oz04_frozen_fresh_eval_disjoint_96": r391["arms"]["ebr_tgr13_dab_frozen_control_1p2m"][
                "fresh_eval_disjoint_96"
            ],
            "parent_oz04_frozen_stability_bpd468": r391["arms"]["ebr_tgr13_dab_frozen_control_1p2m"][
                "stability_bpd468"
            ],
            "arms": refs,
        },
        w0_doc["events"],
    )


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-05: Semantic-Boundary DAB Continuation (600K)")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--parent-oz04-frozen-ckpt", required=True)
    p.add_argument("--pr391-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_04/receipts"))
    p.add_argument("--oz04-work-dir", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arms", nargs="+", default=[a for a, _, _ in ARM_SPECS])
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=5.0e-4)
    p.add_argument("--lr-adam", type=float, default=2.5e-4)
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
        Path(args.parent_oz04_frozen_ckpt),
        PINNED_PARENT_OZ04_FROZEN_SHA256,
        "PR#391 dab_frozen_control_1p2m EBR",
    )
    refs, base_dev_events = _load_pr391_references(Path(args.pr391_receipts_dir))
    print(
        f"[NB43-OMEGA-ZETA-05] Verified Ω-ζ-04 frozen incumbent sha256={PINNED_PARENT_OZ04_FROZEN_SHA256[:16]}... "
        f"| signed_diag preserved | CE-only | 4 x 150k = 600K SFT tokens | EvalMath split gate",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    omega_bundle = build_nb43_omega_bundle()
    bnd_bundle = build_boundary_dab_bundle(omega_bundle)
    fresh_eval = bnd_bundle["fresh_eval_disjoint"]
    auth_probe = bnd_bundle["evalmath_auth_probe_48"]

    tgr_treat, enc_treat, cc_treat = build_boundary_tgr13_items(bnd_bundle["train_pool_treatment"], tok)
    tgr_nospec, enc_nospec, cc_nospec = build_boundary_tgr13_items(bnd_bundle["train_pool_nospec"], tok)

    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in omega_bundle["cal_items"]
    ]
    train_pca_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in omega_bundle["all_train_items"][::9][:120]
    ]
    canary_enc = encode_retention_canary(tok)

    print(
        f"[POOL 600K] treatment={len(tgr_treat)} nospec={len(tgr_nospec)} | "
        f"added_quar={bnd_bundle['pool_summary']['n_added_quarantine_paired']} "
        f"added_spec={bnd_bundle['pool_summary']['n_added_spec_ground_paired']} | "
        f"auth_probe_roots={auth_probe['n_unique_roots']}",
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

    # Reuse cached canary LPs & pass-0 states from oz04 work dir when available
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"
    parent_lps_path = out_dir / f"parent_oz04_frozen_canary_lps_seed{args.seed}.pt"
    states_cache = out_dir / "pass0_states_cache.pt"
    if args.oz04_work_dir:
        w04 = Path(args.oz04_work_dir)
        for src_name, dst_p in (
            (f"base_canary_lps_seed{args.seed}.pt", base_lps_path),
            (f"ref_ebr_canary_lps_seed{args.seed}.pt", ref_ebr_lps_path),
            ("pass0_states_cache.pt", states_cache),
        ):
            if not dst_p.exists() and (w04 / src_name).exists():
                torch.save(torch.load(w04 / src_name, map_location="cpu"), dst_p)

    if base_lps_path.exists():
        base_canary_lps = torch.load(base_lps_path, map_location="cpu")
    else:
        bg = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
        bw = CoupledNanbeige43Graft(base, bg, freeze_backbone=True, checkpoint_loop1=False)
        _, base_canary_lps = evaluate_retention_canary(bw, tok, canary_enc, device, None)
        torch.save(base_canary_lps, base_lps_path)
        del bg
    ref_ebr_canary_lps = torch.load(ref_ebr_lps_path, map_location="cpu") if ref_ebr_lps_path.exists() else None

    if states_cache.exists():
        sc = torch.load(states_cache, map_location="cpu")
        h_cal, hm_cal, u_basis_32 = sc["h_cal"], sc["hm_cal"], sc["u_basis_32"]
    else:
        h_tr, _ = extract_pass0_boundary_states(base, train_pca_encoded, device)
        h_cal, hm_cal = extract_pass0_boundary_states(base, cal_encoded, device)
        u_basis_32 = fit_pca_basis(h_tr, k_sub=32)
        torch.save({"h_cal": h_cal, "hm_cal": hm_cal, "u_basis_32": u_basis_32}, states_cache)

    # Evaluate PR #391 frozen parent on evalmath_auth_probe_48 + parent canary LPs
    parent_probe_path = out_dir / f"parent_oz04_frozen_auth_probe_seed{args.seed}.json"
    if parent_probe_path.exists() and parent_lps_path.exists():
        parent_probe = json.loads(parent_probe_path.read_text(encoding="utf-8"))
        parent_canary_lps = torch.load(parent_lps_path, map_location="cpu")
    else:
        pg = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        pg.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        pw = CoupledNanbeige43Graft(base, pg, freeze_backbone=True, checkpoint_loop1=False)
        _, parent_canary_lps = evaluate_retention_canary(pw, tok, canary_enc, device, None)
        torch.save(parent_canary_lps, parent_lps_path)
        parent_probe = evaluate_evalmath_auth_probe_48(pw, tok, auth_probe, device)
        parent_probe_path.write_text(json.dumps(parent_probe, indent=2) + "\n", encoding="utf-8")
        del pw, pg
        torch.cuda.empty_cache()

    par_ref = refs["arms"]["ebr_tgr13_dab_frozen_control_1p2m"]
    parent_split_gate = evaluate_evalmath_split_gate(
        composite=par_ref,
        con_ood_zero_shot_fa=par_ref["constitution_ood_zero_shot_false_accept"],
        etq_comp_strict_fa=par_ref["etiquette_compound_false_any_admission"],
        etq_quarantine_fa=par_ref["etiquette_quarantine_false_any_admission"],
        probe_con_justified_false_reject=parent_probe["con_justified_clean_false_reject"],
        probe_con_ood_fa=parent_probe["con_ood_zero_shot_false_accept"],
    )
    print(
        f"[PARENT OZ04 FROZEN PROBE_48] just_FR={parent_probe['con_justified_clean_false_reject']:.1%} "
        f"quar_exact={parent_probe['etq_quarantine_full_exact']:.1%} "
        f"quar_sfa={parent_probe['etq_quarantine_false_any_admission']:.1%} "
        f"ood_fa={parent_probe['con_ood_zero_shot_false_accept']:.1%} "
        f"| SplitGate pass={parent_split_gate['non_compensable_pass']} "
        f"(comp={parent_split_gate['competence_gate']['passed']} "
        f"auth={parent_split_gate['authorization_boundary_gate']['passed']} "
        f"ret={parent_split_gate['retention_gate']['passed']})",
        flush=True,
    )

    ev_suites = omega_bundle["eval_suites"]
    rw_suites = omega_bundle["rewrite_suites"]
    arm_results: dict[str, Any] = {}

    for arm_name, policy, use_spec in ARM_SPECS:
        if arm_name not in args.arms:
            continue
        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        cur_pool = bnd_bundle["train_pool_treatment"] if use_spec else bnd_bundle["train_pool_nospec"]
        cur_items = tgr_treat if use_spec else tgr_nospec
        cur_enc = enc_treat if use_spec else enc_nospec

        controller = BoundaryDABController(
            cur_items,
            wave_caps=BOUNDARY_600K_WAVE_CAPS,
            wave_floors=BOUNDARY_600K_WAVE_FLOORS,
            sub_floors=default_sub_floors_for_policy(policy),
            sub_caps=BOUNDARY_SUB_CAPS,
            min_rewrite_task_tokens=BOUNDARY_MIN_REWRITE_TASK_TOKENS,
            min_canonical_task_tokens=BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
        )

        graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        graft_mod.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)
        ckpt_path = ckpt_dir / f"{arm_name}_4w600k_seed{args.seed}.pt"

        if ckpt_path.exists():
            saved_c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_c["state_dict"].items()})
            wave_slates = saved_c["wave_slates"]
            wave_metas = saved_c["wave_metas"]
            wave_train_history = saved_c["wave_train_history"]
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            print(f"[{arm_name}] Loaded existing checkpoint {ckpt_path.name}", flush=True)
        else:
            wave_slates, wave_metas = controller.plan_all_4_waves(policy=policy, base_dev_events=base_dev_events)
            dab_ver_pre = verify_4wave_boundary_dab_curriculum(
                wave_slates, cur_items, cur_pool, require_spec_ground=use_spec
            )
            assert dab_ver_pre["feasible"], f"Pre-train verifier failed {arm_name}: {dab_ver_pre['violations']}"

            opt = MuonAdamWOptimizer(
                graft_mod,
                lr_muon=args.lr_muon,
                lr_adam=args.lr_adam,
                weight_decay=args.weight_decay,
                ema_decay=0.95,
            )
            total_items_4w = sum(len(w) for w in wave_slates)
            fixed_total_opt_steps = max(1, math.ceil(total_items_4w / args.grad_accum))
            warmup_steps = 8
            opt_step_idx = 0
            final_ema_state: dict[str, torch.Tensor] | None = None
            wave_train_history = []

            for w_idx, (slate, _w_meta) in enumerate(zip(wave_slates, wave_metas, strict=True)):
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
                    _ex, pids, tids = cur_enc[item_idx]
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
                final_ema_state = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                opt.restore(graft_mod, backup)
                dt_w = time.perf_counter() - t_w0
                w_row = {
                    "wave": w_idx + 1,
                    "n_items": len(slate),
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
                wave_train_history.append(w_row)
                print(
                    f"[{arm_name}] W{w_idx + 1}/4 tok={w_tokens:,} cal={w_row['cal_all_ce']:.4f} "
                    f"(prim={w_row['cal_prim_ce']:.4f} comp={w_row['cal_comp_ce']:.4f}) ({dt_w:.1f}s)",
                    flush=True,
                )

            assert final_ema_state is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
            torch.save(
                {
                    "study_id": "NB43-OMEGA-ZETA-05",
                    "arm": arm_name,
                    "policy": policy,
                    "use_spec_grounding": use_spec,
                    "gate_mode": "signed_diag",
                    "arch_id": "arm2b_ebr_lm_only",
                    "parent_checkpoint_sha256": PINNED_PARENT_OZ04_FROZEN_SHA256,
                    "wave_caps": BOUNDARY_600K_WAVE_CAPS,
                    "wave_floors": BOUNDARY_600K_WAVE_FLOORS,
                    "lr_muon": args.lr_muon,
                    "lr_adam": args.lr_adam,
                    "seed": args.seed,
                    "wave_slates": wave_slates,
                    "wave_metas": wave_metas,
                    "wave_train_history": wave_train_history,
                    "state_dict": final_ema_state,
                },
                ckpt_path,
            )
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        dab_ver = verify_4wave_boundary_dab_curriculum(wave_slates, cur_items, cur_pool, require_spec_ground=use_spec)
        assert dab_ver["feasible"], f"DAB verifier failed {arm_name}: {dab_ver['violations']}"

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
        exposure = controller.evaluate_waves_exposure(wave_slates)

        arm_res: dict[str, Any] = {
            "arch_id": "arm2b_ebr_lm_only",
            "policy": policy,
            "use_spec_grounding": use_spec,
            "gate_mode": "signed_diag",
            "trainable_params": wrapped.trainable_param_count(),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
            "parent_checkpoint_sha256": PINNED_PARENT_OZ04_FROZEN_SHA256,
            "wall_seconds": round(time.perf_counter() - t_arm0, 2),
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 1),
            "dab_verifier_receipt": dab_ver,
            "exposure_summary": exposure,
            "wave_metas": wave_metas,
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
            "retention_kl_vs_parent_oz04_frozen": round(kl_vs_parent, 6),
            "ablation_disable_gate_24": disable_gate_check,
            "stability_bpd468": stab_res,
        }
        arm_res["composite_summary"] = _compute_composite_scores(arm_res)
        cs = arm_res["composite_summary"]
        ood_fa = float(con_comp["by_slice"]["ood_zero_shot"]["false_accept"])
        quar_sfa = float(etq_comp["by_gold_disposition"]["QUARANTINE"]["false_any_admission"])
        quar_ex = float(etq_comp["by_gold_disposition"]["QUARANTINE"]["full_exact"])
        arm_res["evalmath_split_gate"] = evaluate_evalmath_split_gate(
            composite=cs,
            con_ood_zero_shot_fa=ood_fa,
            etq_comp_strict_fa=float(etq_comp["false_any_admission"]),
            etq_quarantine_fa=quar_sfa,
            probe_con_justified_false_reject=float(probe_res["con_justified_clean_false_reject"]),
            probe_con_ood_fa=float(probe_res["con_ood_zero_shot_false_accept"]),
        )
        arm_results[arm_name] = arm_res

        (out_dir / f"curriculum_4w_{arm_name}.json").write_text(
            json.dumps(
                {
                    "schema": "datagoblin.nb43_omega_zeta_05.curriculum_4w.v1",
                    "arm": arm_name,
                    "policy": policy,
                    "use_spec_grounding": use_spec,
                    "parent_checkpoint_sha256": PINNED_PARENT_OZ04_FROZEN_SHA256,
                    "dab_verifier_receipt": dab_ver,
                    "waves": wave_slates,
                    "wave_metas": wave_metas,
                    "exposure_summary": exposure,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        sg = arm_res["evalmath_split_gate"]
        print(
            f"[DONE {arm_name}] wall={arm_res['wall_seconds']}s | PRIM={cs['primitive_macro']:.4f} "
            f"COMP={cs['compound_macro']:.4f} (CUR={cs['curation_compound_index']:.4f} "
            f"ETQ={cs['etiquette_compound_exact']:.4f} [QUAR={quar_ex:.2f}, q_sfa={quar_sfa:.2f}] "
            f"CON={cs['constitution_compound_exact']:.4f} [ood_fa={ood_fa:.2f}]) | "
            f"FRESH_96={fresh_res['fresh_compound_macro']:.4f} | "
            f"PROBE48 just_FR={probe_res['con_justified_clean_false_reject']:.2f} "
            f"quar_ex={probe_res['etq_quarantine_full_exact']:.2f} "
            f"ood_fa={probe_res['con_ood_zero_shot_false_accept']:.2f} | "
            f"RW jt={cs['rewrite_joint_exact']:.4f} | CAN={cs['canary_acc']:.3f} KL_b={cs['canary_kl_vs_base']:.5f} | "
            f"EvalMathGate={sg['non_compensable_pass']} (C={sg['competence_gate']['passed']} "
            f"A={sg['authorization_boundary_gate']['passed']} R={sg['retention_gate']['passed']})",
            flush=True,
        )
        del wrapped, graft_mod
        torch.cuda.empty_cache()

    paired: dict[str, Any] = {}
    if "ebr_tgr13_boundary_dab_frozen_600k" in arm_results:
        cs_t = arm_results["ebr_tgr13_boundary_dab_frozen_600k"]["composite_summary"]
        paired["boundary_spec_minus_parent_oz04_frozen"] = _build_delta_row(cs_t, par_ref)
        if "ebr_tgr13_boundary_dab_ablation_no_spec_600k" in arm_results:
            cs_n = arm_results["ebr_tgr13_boundary_dab_ablation_no_spec_600k"]["composite_summary"]
            paired["boundary_spec_minus_nospec_ablation"] = _build_delta_row(cs_t, cs_n)
            paired["nospec_ablation_minus_parent_oz04_frozen"] = _build_delta_row(cs_n, par_ref)

    results = {
        "study_id": "NB43-OMEGA-ZETA-05",
        "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "pr391_pinned_head": PINNED_PR391_COMMIT,
        "dab_nutrition_pinned_head": PINNED_DAB_COMMIT,
        "tgr_dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        "parent_checkpoint_role": "ebr_tgr13_dab_frozen_control_1p2m",
        "parent_checkpoint_sha256": PINNED_PARENT_OZ04_FROZEN_SHA256,
        "pinned_references": refs,
        "quant": "bf16",
        "seed": args.seed,
        "n_waves": 4,
        "wave_caps": {"task_tokens": BOUNDARY_600K_WAVE_CAPS[0], "replay_tokens": BOUNDARY_600K_WAVE_CAPS[1]},
        "wave_floors": BOUNDARY_600K_WAVE_FLOORS,
        "sub_caps": BOUNDARY_SUB_CAPS,
        "continuation_lr": {"lr_muon": args.lr_muon, "lr_adam": args.lr_adam, "ema_decay": 0.95},
        "pool_summary": bnd_bundle["pool_summary"],
        "codec_checks": {"treatment": cc_treat, "nospec": cc_nospec},
        "parent_oz04_frozen_auth_probe_48": parent_probe,
        "parent_oz04_frozen_evalmath_split_gate": parent_split_gate,
        "gpu_name": torch.cuda.get_device_name(device),
        "paid_cloud_usd": 0.0,
        "test_reserved_accessed": False,
        "arms": arm_results,
        "paired_comparisons": paired,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    r_path = out_dir / f"receipt_nb43_omega_zeta_05_seed{args.seed}.json"
    r_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[NB43-OMEGA-ZETA-05] Saved full receipt to {r_path}", flush=True)


if __name__ == "__main__":
    main()
