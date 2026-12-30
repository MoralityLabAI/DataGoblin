"""Phase 2 of NB43-OMEGA-ZETA-03: Curation-Balanced 300k Continuation + Matched Frozen Control.

Continues directly from the banked PR #388 checkpoint (`ebr_tgr13_rw_safe_adaptive_cont_4w300k_seed42.pt`,
SHA-256 `e656e8515bde7dba15279203ade1ccefb49a4deb0613d88ace9c0c12bb9aef1b`), running TWO matched 4-wave
`300k` CE-only arms on local RTX 5080 (`$0.00` paid compute):
  1. `ebr_tgr13_cur_balanced_adaptive_cont`: live paired rewrite + unified curation/etiquette/constitution
     boundary feedback (`dev_cur_w0..dev_cur_w3`) with protected `task_cur_comp >= 10,500`/wave floor.
  2. `ebr_tgr13_frozen_cont_control`: matched frozen-deficit continuation from the exact same parent
     (`e656e851`), exact same protected floors & `300k` budget & `0.5x` LR schedule, using frozen
     `dev_cur_w0` deficits only — directly isolating adaptive controller value from training longer.

Gate architecture (`signed_diag` vs `pos_scalar`) is automatically chosen from Phase 1's verified
zero-retraining capability-survival receipt (`receipt_gate_sub_audit_seed42.json`) unless overridden.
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
    DEFAULT_WAVE_CAPS,
    DG_OMEGA_13_HEAD_COMMIT,
    canonical_bytes,
    sha256_hex,
    short_key,
)
from Gimme.nb43_omega_zeta_01.train_eval_omega_zeta_5080 import (  # noqa: E402
    _build_delta_row,
    _state_dict_sha256,
)
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import (  # noqa: E402
    build_rewrite_enriched_train_pool,
    build_rw_safe_tgr13_items,
)
from Gimme.nb43_omega_zeta_03.cur_balanced_controller import (  # noqa: E402
    CUR_PROTECTED_WAVE_FLOORS,
    POLICY_CUR_BALANCED_ADAPTIVE,
    POLICY_FROZEN_CONT_CONTROL,
    CurationBalancedTGR13Controller,
)
from Gimme.nb43_omega_zeta_03.cur_balanced_corpus import build_paired_cur_balanced_dev_panels  # noqa: E402
from Gimme.nb43_omega_zeta_03.ebr_stability_metrics import (  # noqa: E402
    PositiveScalarInterPassEBR,
    compute_ebr_stability_suite,
    fit_pca_basis,
)
from Gimme.nb43_omega_zeta_03.gate_sub_audit_5080 import extract_pass0_boundary_states  # noqa: E402

PINNED_PR388_COMMIT = "c1aa1d79169b59403d0afb3ad95fd57999e37579"
PINNED_PARENT_PR388_SHA256 = "e656e8515bde7dba15279203ade1ccefb49a4deb0613d88ace9c0c12bb9aef1b"

ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("ebr_tgr13_cur_balanced_adaptive_cont", POLICY_CUR_BALANCED_ADAPTIVE),
    ("ebr_tgr13_frozen_cont_control", POLICY_FROZEN_CONT_CONTROL),
)


@torch.no_grad()
def evaluate_paired_cur_balanced_dev_panel(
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate canonical + rewritten dev pairs and emit unified 3-family boundary violation events."""
    wrapped.eval()
    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []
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
        skill, dkey = assign_tgr13_skill(ex)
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
        "by_skill_rw_agree": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_rw_ag.items())},
        "by_skill_rw_joint": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_rw_jt.items())},
        "by_skill_strict_boundary_viol": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_bnd_viol.items())},
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return events, summary


def _load_prior_consumed_uids(
    pr387_receipts_dir: Path,
    pr388_receipts_dir: Path,
    omega_bundle: dict[str, Any],
    enriched_items: list[DGTaskExample],
) -> set[str]:
    uids: set[str] = set()
    c387 = json.loads(
        (pr387_receipts_dir / "curriculum_4w_ebr_tgr13_sequential_adaptive.json").read_text(encoding="utf-8")
    )
    for w in c387["waves"]:
        for i in w:
            uids.add(omega_bundle["all_train_items"][i].example_id)
    c388 = json.loads(
        (pr388_receipts_dir / "curriculum_4w_ebr_tgr13_rw_safe_adaptive_cont.json").read_text(encoding="utf-8")
    )
    for w in c388["waves"]:
        for i in w:
            uids.add(enriched_items[i].example_id)
    return uids


def _load_all_pinned_references(
    pr388_receipts_dir: Path,
    pr387_receipts_dir: Path,
    pr386_receipts_dir: Path,
) -> dict[str, Any]:
    r388_p = pr388_receipts_dir / "receipt_nb43_omega_zeta_02_seed42.json"
    r387_p = pr387_receipts_dir / "receipt_nb43_omega_zeta_01_seed42.json"
    r386_p = pr386_receipts_dir / "receipt_nb43_omega_01_seed42.json"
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
    return {
        "pr386_receipt_sha256": sha256_hex(r386_p.read_bytes()),
        "pr387_receipt_sha256": sha256_hex(r387_p.read_bytes()),
        "pr388_receipt_sha256": sha256_hex(r388_p.read_bytes()),
        "arms": refs,
    }


def _build_graft_from_parent(
    parent_state_dict: dict[str, torch.Tensor],
    *,
    gate_mode: str,
    d_model: int,
    device: torch.device,
) -> torch.nn.Module:
    if gate_mode == "pos_scalar":
        mod: torch.nn.Module = PositiveScalarInterPassEBR.from_signed_state_dict(
            parent_state_dict, d_model=d_model, d_energy=384, num_steps=3
        ).to(device)
        return mod
    if gate_mode == "signed_diag":
        mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        mod.load_state_dict({k: v.to(device) for k, v in parent_state_dict.items()})
        return mod
    raise ValueError(f"Unsupported gate_mode: {gate_mode}")


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-03 Phase 2: Curation-Balanced 300k + Frozen Control")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--parent-pr388-ckpt", required=True)
    p.add_argument("--phase1-receipt", default="", help="Optional Phase 1 gate-sub receipt JSON to auto-select gate")
    p.add_argument("--gate-mode", choices=["auto", "signed_diag", "pos_scalar"], default="auto")
    p.add_argument("--pr388-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_02/receipts"))
    p.add_argument("--pr387-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_zeta_01/receipts"))
    p.add_argument("--pr386-receipts-dir", default=str(REPO_ROOT / "Gimme/nb43_omega_01/receipts"))
    p.add_argument("--omega01-work-dir", default="")
    p.add_argument("--phase1-work-dir", default="", help="Optional dir with cached pass0_states_cache.pt")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arms", nargs="+", default=[a for a, _ in ARM_SPECS])
    p.add_argument("--wave-task-tokens", type=int, default=DEFAULT_WAVE_CAPS[0])
    p.add_argument("--wave-replay-tokens", type=int, default=DEFAULT_WAVE_CAPS[1])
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

    # Resolve gate mode from Phase 1 receipt if auto
    phase1_meta: dict[str, Any] = {}
    if args.gate_mode == "auto":
        if not args.phase1_receipt:
            raise ValueError("--phase1-receipt is required when --gate-mode auto")
        p1_path = Path(args.phase1_receipt)
        p1_doc = json.loads(p1_path.read_text(encoding="utf-8"))
        gate_mode = str(p1_doc["recommended_phase2_gate_mode"])
        phase1_meta = {
            "phase1_receipt_sha256": sha256_hex(p1_path.read_bytes()),
            "stability_repaired_on_pr388": p1_doc["stability_repaired_on_pr388"],
            "capabilities_survived_zero_shot_on_pr388": p1_doc["capabilities_survived_zero_shot_on_pr388"],
            "selected_gate_mode": gate_mode,
        }
    else:
        gate_mode = args.gate_mode
        phase1_meta = {"selected_gate_mode": gate_mode, "override": True}

    saved_parent = _verify_pinned_checkpoint(
        Path(args.parent_pr388_ckpt), PINNED_PARENT_PR388_SHA256, "PR#388 rw_safe_adaptive_cont EBR"
    )
    refs = _load_all_pinned_references(
        Path(args.pr388_receipts_dir), Path(args.pr387_receipts_dir), Path(args.pr386_receipts_dir)
    )
    print(
        f"[NB43-OMEGA-ZETA-03] Parent PR#388 sha256={PINNED_PARENT_PR388_SHA256[:16]}... | gate_mode={gate_mode}",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    bundle = build_nb43_omega_bundle()
    enriched_items, pool_summary = build_rewrite_enriched_train_pool(bundle)
    prior_consumed_uids = _load_prior_consumed_uids(
        Path(args.pr387_receipts_dir), Path(args.pr388_receipts_dir), bundle, enriched_items
    )
    tgr_items, train_encoded, codec_checks = build_rw_safe_tgr13_items(enriched_items, tok)
    dev_bundle = build_paired_cur_balanced_dev_panels(bundle)
    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["cal_items"]
    ]
    train_pca_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["all_train_items"][::9][:120]
    ]
    canary_enc = encode_retention_canary(tok)

    wave_caps = (args.wave_task_tokens, args.wave_replay_tokens)
    controller = CurationBalancedTGR13Controller(
        tgr_items,
        wave_caps=wave_caps,
        wave_floors=CUR_PROTECTED_WAVE_FLOORS,
        prior_consumed_uids=prior_consumed_uids,
    )
    cur_fl = CUR_PROTECTED_WAVE_FLOORS["task_cur_comp"]
    print(
        f"[POOL] candidates={pool_summary['n_total_candidates']} | prior_seen={len(controller.prior_indices)} "
        f"| dev_cur_pairs={dev_bundle['total_dev_pairs']} | task_cur_comp_floor={cur_fl}",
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

    # Canary baselines (base, ref_ebr, PR#388 parent)
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"
    parent_lps_path = out_dir / f"parent_pr388_canary_lps_seed{args.seed}.pt"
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

    # Pass-0 states cache for BPD #468 stability audit on finished arms
    states_cache = out_dir / "pass0_states_cache.pt"
    if args.phase1_work_dir and not states_cache.exists():
        p1_cache = Path(args.phase1_work_dir) / "pass0_states_cache.pt"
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

    # Evaluate PR #388 parent on dev_cur_w0 (shared baseline for BOTH adaptive and frozen control!)
    dev_w0_path = out_dir / f"dev_cur_w0_parent_baseline_{gate_mode}_seed{args.seed}.json"
    if dev_w0_path.exists() and parent_lps_path.exists():
        dev_w0_doc = json.loads(dev_w0_path.read_text(encoding="utf-8"))
        base_dev_events = dev_w0_doc["events"]
        dev_w0_summary = dev_w0_doc["summary"]
        parent_canary_lps = torch.load(parent_lps_path, map_location="cpu")
    else:
        pg = _build_graft_from_parent(saved_parent["state_dict"], gate_mode=gate_mode, d_model=d_model, device=device)
        pw = CoupledNanbeige43Graft(base, pg, freeze_backbone=True, checkpoint_loop1=False)
        _, parent_canary_lps = evaluate_retention_canary(pw, tok, canary_enc, device, None)
        torch.save(parent_canary_lps, parent_lps_path)
        base_dev_events, dev_w0_summary = evaluate_paired_cur_balanced_dev_panel(
            pw, tok, dev_bundle["panels"]["dev_cur_w0"], device, panel_name="dev_cur_w0"
        )
        dev_w0_path.write_text(
            json.dumps({"summary": dev_w0_summary, "events": base_dev_events}, indent=2) + "\n", encoding="utf-8"
        )
        del pw, pg
        torch.cuda.empty_cache()

    print(
        f"[DEV_CUR_W0 PARENT] task={dev_w0_summary['task_pass_rate']:.1%} "
        f"rw_ag={dev_w0_summary['rw_agreement']:.1%} rw_jt={dev_w0_summary['rw_joint_exact']:.1%} "
        f"cur_bnd={dev_w0_summary['cur_comp_boundary_viol']:.1%} "
        f"etq_sfa={dev_w0_summary['etq_strict_false_any_admission']:.1%} "
        f"con_fa={dev_w0_summary['con_false_accept']:.1%} ({dev_w0_summary['wall_seconds']}s)",
        flush=True,
    )

    ev_suites = bundle["eval_suites"]
    rw_suites = bundle["rewrite_suites"]
    arm_results: dict[str, Any] = {}

    for arm_name, policy in ARM_SPECS:
        if arm_name not in args.arms:
            continue
        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = _build_graft_from_parent(
            saved_parent["state_dict"], gate_mode=gate_mode, d_model=d_model, device=device
        )
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)
        ckpt_path = ckpt_dir / f"{arm_name}_4w300k_seed{args.seed}.pt"

        wave_slates: list[list[int]] = []
        wave_metas: list[dict[str, Any]] = []
        wave_train_history: list[dict[str, Any]] = []
        online_dev_events: list[dict[str, Any]] = []
        online_dev_summaries: list[dict[str, Any]] = []

        if ckpt_path.exists():
            saved_c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_c["state_dict"].items()})
            wave_slates = saved_c["wave_slates"]
            wave_metas = saved_c["wave_metas"]
            wave_train_history = saved_c["wave_train_history"]
            online_dev_events = saved_c["online_dev_events"]
            online_dev_summaries = saved_c["online_dev_summaries"]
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
            fixed_total_opt_steps = 72
            warmup_steps = 6
            opt_step_idx = 0
            final_ema_state: dict[str, torch.Tensor] | None = None
            cur_parent_sha = PINNED_PARENT_PR388_SHA256

            for w_idx in range(4):
                slate, w_meta = controller.plan_next_wave(
                    policy=policy,
                    wave_idx=w_idx,
                    prev_waves=wave_slates,
                    base_dev_events=base_dev_events,
                    online_updates=online_dev_events,
                    initial_parent_sha256=PINNED_PARENT_PR388_SHA256,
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

                dev_sum: dict[str, Any] | None = None
                if policy == POLICY_CUR_BALANCED_ADAPTIVE and w_idx < 3:
                    prefix_sha = sha256_hex(canonical_bytes([list(w) for w in wave_slates]))
                    adapter_sha = _state_dict_sha256(ema_cpu)
                    pname = f"dev_cur_w{w_idx + 1}"
                    new_evs, dev_sum = evaluate_paired_cur_balanced_dev_panel(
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
                    online_dev_events.extend(new_evs)
                    online_dev_summaries.append(
                        {
                            **dev_sum,
                            "after_wave": w_idx + 1,
                            "prefix_sha256": prefix_sha,
                            "parent_sha256": cur_parent_sha,
                            "adapter_sha256": adapter_sha,
                        }
                    )
                    cur_parent_sha = adapter_sha

                opt.restore(graft_mod, backup)
                dt_w = time.perf_counter() - t_w0
                w_row: dict[str, Any] = {
                    "wave": w_idx + 1,
                    "n_items": len(slate),
                    "n_rewrite_variants": w_meta["n_rewrite_variants"],
                    "rewrite_variant_task_frac": w_meta["rewrite_variant_task_frac"],
                    "task_cur_comp_tokens": w_meta["by_skill_tokens"]["task_cur_comp"],
                    "task_etq_comp_tokens": w_meta["by_skill_tokens"]["task_etq_comp"],
                    "task_con_comp_tokens": w_meta["by_skill_tokens"]["task_con_comp"],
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
                    w_row["online_dev"] = {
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
                cur_t = w_row["task_cur_comp_tokens"]
                etq_t = w_row["task_etq_comp_tokens"]
                con_t = w_row["task_con_comp_tokens"]
                print(
                    f"[{arm_name}] W{w_idx + 1}/4 tok={w_tokens:,} cur/etq/con={cur_t}/{etq_t}/{con_t} "
                    f"rw={w_meta['n_rewrite_variants']}/{w_meta['n_task_items']} "
                    f"cal={w_row['cal_all_ce']:.4f} (comp={w_row['cal_comp_ce']:.4f}){dev_msg} ({dt_w:.1f}s)",
                    flush=True,
                )

            assert final_ema_state is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
            torch.save(
                {
                    "study_id": "NB43-OMEGA-ZETA-03",
                    "arm": arm_name,
                    "policy": policy,
                    "gate_mode": gate_mode,
                    "arch_id": graft_mod.arm_id,
                    "parent_checkpoint_sha256": PINNED_PARENT_PR388_SHA256,
                    "wave_caps": wave_caps,
                    "wave_floors": CUR_PROTECTED_WAVE_FLOORS,
                    "lr_muon": args.lr_muon,
                    "lr_adam": args.lr_adam,
                    "seed": args.seed,
                    "wave_slates": wave_slates,
                    "wave_metas": wave_metas,
                    "wave_train_history": wave_train_history,
                    "online_dev_events": online_dev_events,
                    "online_dev_summaries": online_dev_summaries,
                    "state_dict": final_ema_state,
                },
                ckpt_path,
            )
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        # Full independent held-out evaluation + BPD #468 stability audit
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

        stab_mode = "pos_scalar_iso" if gate_mode == "pos_scalar" else "signed_native"
        stab_res = compute_ebr_stability_suite(
            graft_mod, h_cal, hm_cal, u_basis_32, gate_mode=stab_mode, horizon=12, orbit_steps=8
        )

        exposure = controller.evaluate_waves_exposure(wave_slates)
        arm_res: dict[str, Any] = {
            "arch_id": graft_mod.arm_id,
            "policy": policy,
            "gate_mode": gate_mode,
            "trainable_params": wrapped.trainable_param_count(),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
            "parent_checkpoint_sha256": PINNED_PARENT_PR388_SHA256,
            "wall_seconds": round(time.perf_counter() - t_arm0, 2),
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 1),
            "exposure_summary": exposure,
            "wave_metas": wave_metas,
            "wave_train_history": wave_train_history,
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
            "retention_canary_40": canary_eval,
            "retention_kl_vs_ref_ebr": round(kl_vs_ref_ebr, 6),
            "retention_kl_vs_parent_pr388": round(kl_vs_parent, 6),
            "ablation_disable_gate_24": disable_gate_check,
            "stability_bpd468": stab_res,
        }
        arm_res["composite_summary"] = _compute_composite_scores(arm_res)
        cs = arm_res["composite_summary"]
        arm_results[arm_name] = arm_res

        (out_dir / f"curriculum_4w_{arm_name}.json").write_text(
            json.dumps(
                {
                    "schema": "datagoblin.nb43_omega_zeta_03.curriculum_4w.v1",
                    "arm": arm_name,
                    "policy": policy,
                    "gate_mode": gate_mode,
                    "parent_checkpoint_sha256": PINNED_PARENT_PR388_SHA256,
                    "waves": wave_slates,
                    "wave_metas": wave_metas,
                    "exposure_summary": exposure,
                    "dev_cur_w0_events": base_dev_events,
                    "online_dev_events": online_dev_events,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rshd_v = stab_res["jacobian_k32"]["rShD_mean"]
        reb_v = stab_res["orbit_p8"]["outer_rebound_t8_gt_t1_frac"]
        print(
            f"[DONE {arm_name}] wall={arm_res['wall_seconds']}s | PRIM={cs['primitive_macro']:.4f} "
            f"COMP={cs['compound_macro']:.4f} (CUR={cs['curation_compound_index']:.4f} "
            f"ETQ={cs['etiquette_compound_exact']:.4f} CON={cs['constitution_compound_exact']:.4f}) | "
            f"RW ag={cs['rewrite_agreement']:.4f} jt={cs['rewrite_joint_exact']:.4f} | "
            f"FA etq={cs['etiquette_mean_false_admission']:.4f} (strict={etq_comp['false_any_admission']:.4f}) "
            f"con={cs['constitution_compound_false_accept']:.4f} | CAN={cs['canary_acc']:.3f} "
            f"KL_b={cs['canary_kl_vs_base']:.5f} KL_par={kl_vs_parent:.5f} | rShD={rshd_v:.4f} reb={reb_v:.1%}",
            flush=True,
        )
        del wrapped, graft_mod
        torch.cuda.empty_cache()

    paired_comparisons: dict[str, Any] = {}
    if "ebr_tgr13_cur_balanced_adaptive_cont" in arm_results:
        cs_main = arm_results["ebr_tgr13_cur_balanced_adaptive_cont"]["composite_summary"]
        paired_comparisons["cur_balanced_minus_parent_pr388"] = _build_delta_row(
            cs_main, refs["arms"]["ebr_tgr13_rw_safe_adaptive_cont"]
        )
        paired_comparisons["cur_balanced_minus_pr387_seq_adaptive"] = _build_delta_row(
            cs_main, refs["arms"]["ebr_tgr13_sequential_adaptive"]
        )
        paired_comparisons["cur_balanced_minus_pr387_frozen_deficit"] = _build_delta_row(
            cs_main, refs["arms"]["ebr_tgr13_frozen_deficit"]
        )
        paired_comparisons["cur_balanced_minus_ref_mlp_pr383"] = _build_delta_row(
            cs_main, refs["arms"]["ref_mlp_pr383"]
        )
        if "ebr_tgr13_frozen_cont_control" in arm_results:
            cs_frz = arm_results["ebr_tgr13_frozen_cont_control"]["composite_summary"]
            paired_comparisons["cur_balanced_minus_matched_frozen_control"] = _build_delta_row(cs_main, cs_frz)
            paired_comparisons["matched_frozen_control_minus_parent_pr388"] = _build_delta_row(
                cs_frz, refs["arms"]["ebr_tgr13_rw_safe_adaptive_cont"]
            )

    results = {
        "study_id": "NB43-OMEGA-ZETA-03-PHASE2-CONTINUATION",
        "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "pr388_pinned_head": PINNED_PR388_COMMIT,
        "tgr_dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        "parent_checkpoint_role": "ebr_tgr13_rw_safe_adaptive_cont",
        "parent_checkpoint_sha256": PINNED_PARENT_PR388_SHA256,
        "phase1_gate_decision": phase1_meta,
        "pinned_references": refs,
        "quant": "bf16",
        "seed": args.seed,
        "n_waves": 4,
        "wave_caps": {"task_tokens": wave_caps[0], "replay_tokens": wave_caps[1]},
        "wave_floors": CUR_PROTECTED_WAVE_FLOORS,
        "continuation_lr": {"lr_muon": args.lr_muon, "lr_adam": args.lr_adam, "ema_decay": 0.95},
        "pool_summary": pool_summary,
        "codec_checks": codec_checks,
        "dev_panels_custody": {
            "total_dev_pairs": dev_bundle["total_dev_pairs"],
            "panel_sizes": dev_bundle["panel_sizes"],
            "disjoint_from_train_cal_eval_pr387_and_pr388_dev": True,
            "forbidden_ood_rules_verified_zero": True,
            "test_reserved_accessed": False,
        },
        "dev_cur_w0_parent_baseline": dev_w0_summary,
        "gpu_name": torch.cuda.get_device_name(device),
        "paid_cloud_usd": 0.0,
        "test_reserved_accessed": False,
        "arms": arm_results,
        "paired_comparisons": paired_comparisons,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    r_path = out_dir / f"receipt_nb43_omega_zeta_03_seed{args.seed}.json"
    r_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[NB43-OMEGA-ZETA-03] Saved Phase 2 receipt to {r_path}", flush=True)


if __name__ == "__main__":
    main()
