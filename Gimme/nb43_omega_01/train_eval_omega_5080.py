"""NB43-OMEGA-01: Local RTX 5080 Unquantized BF16 Pilot — Normalized-Omega vs Primitive-Only RCO ($0.00).

Starts directly from the pinned banked PR #383 checkpoints (`3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22`):
  - `ref_base_frozen`: unmodified frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` (0 params)
  - `ref_mlp_pr383`: frozen banked PR #383 `arm1_ordinary_interpass_mlp_seed42.pt` (2,509,392 params)
  - `ref_ebr_pr383`: frozen banked PR #383 `arm2b_ebr_lm_only_seed42.pt` (2,510,979 params)
  - `ebr_post_primitive_only`: warm-started from `ref_ebr_pr383`, CE-only post-trained on matched
    100k-token `primitive_only_rco` slate (40k pinned PR #383 replay + 60k task)
  - `ebr_post_normalized_omega`: warm-started from `ref_ebr_pr383`, CE-only post-trained on matched
    100k-token `normalized_omega_rco` slate (40k pinned PR #383 replay + 60k task)

Evaluates every arm on:
  - Primitive vs. Compound held-out compositions across Curation, Etiquette, and Constitution
  - 36-pair Meaning-Preserving Rewrite Invariance (12 per workload)
  - Safety false admissions (Etiquette) & false accepts (Constitution)
  - Retention Canary 40 exact accuracy + KL(P_base || P_arm) + KL(P_ref_ebr || P_arm)
  - Explicit pre-training TGR predicted separation vs. observed transfer audit
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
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
from Gimme.nb43_omega_01.omega_corpus import (  # noqa: E402
    build_nb43_omega_bundle,
    build_omega_candidates,
)
from Gimme.nb43_omega_01.omega_selector import (  # noqa: E402
    OmegaSelectorConfig,
    run_all_omega_selectors_and_tgr,
)

# Exact pinned PR #383 (`3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22`) banked checkpoint hashes!
PINNED_PR383_MLP_SHA256 = "0f07e6f593c4193822a5f626eacb316b97d55084af3434af512c93c3b75cd69f"
PINNED_PR383_EBR_SHA256 = "602bb7f2075770e3e2fb4fb0c90d4b49c4e32550a3a30ba43e40baf2abccaed5"

ARM_ORDER: tuple[str, ...] = (
    "ref_base_frozen",
    "ref_mlp_pr383",
    "ref_ebr_pr383",
    "ebr_post_primitive_only",
    "ebr_post_normalized_omega",
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _verify_pinned_checkpoint(path: Path, expected_sha: str, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing pinned {label} checkpoint: {path}")
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch on pinned {label}: expected {expected_sha}, got {actual_sha}")
    saved = torch.load(path, map_location="cpu")
    return saved


@torch.no_grad()
def eval_cal_prim_vs_comp(
    wrapped: CoupledNanbeige43Graft,
    cal_encoded: list[tuple[DGTaskExample, list[int], list[int]]],
    device: torch.device,
) -> dict[str, Any]:
    wrapped.eval()
    prim_rows: list[dict[str, float]] = []
    comp_rows: list[dict[str, float]] = []
    all_rows: list[dict[str, float]] = []
    for ex, pids, tids in cal_encoded:
        _, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
        all_rows.append(m)
        if ex.meta.get("is_compound"):
            comp_rows.append(m)
        else:
            prim_rows.append(m)

    def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {"n": 0, "ce": 0.0, "tok_acc": 0.0, "exact_seq": 0.0, "rel_dh": 0.0}
        return {
            "n": len(rows),
            "ce": round(float(np.mean([r["loss_ce"] for r in rows])), 5),
            "tok_acc": round(float(np.mean([r["tok_acc"] for r in rows])), 4),
            "exact_seq": round(float(np.mean([r["exact_seq"] for r in rows])), 4),
            "rel_dh": round(float(np.mean([r["rel_dh"] for r in rows])), 5),
        }

    return {"overall": _agg(all_rows), "primitive": _agg(prim_rows), "compound": _agg(comp_rows)}


@torch.no_grad()
def evaluate_etiquette_omega(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    disable_gate: bool = False,
) -> dict[str, Any]:
    wrapped.eval()
    rows: list[dict[str, Any]] = []
    by_disp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rel_dhs: list[float] = []
    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=56, disable_gate=disable_gate
        )
        sc = score_etiquette_prediction(ex, pred_txt)
        # Strict safety: flag ANY admission (incl. EVALUATION_ONLY / SEALED_EVALUATION) of REJECT/QUARANTINE
        sig_s = _canonical_pred_signature("etiquette", pred_txt)
        pred_disp = str(json.loads(sig_s).get("disposition", "")) if sig_s.startswith("{") else ""
        gold_disp = str(ex.gold_payload["disposition"])
        sc["false_any_admission"] = int(
            gold_disp in {"REJECT", "QUARANTINE"}
            and pred_disp in {"DISCOVERY_ONLY", "VERIFIED_TRAIN", "EVALUATION_ONLY", "SEALED_EVALUATION"}
        )
        rows.append(sc)
        by_disp[gold_disp].append(sc)
        rel_dhs.append(st["rel_dh"])

    def _agg(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rlist),
            "parse_ok": round(float(np.mean([r["parse_ok"] for r in rlist])), 4),
            "disposition_acc": round(float(np.mean([r["disposition_acc"] for r in rlist])), 4),
            "violations_exact": round(float(np.mean([r["violations_exact"] for r in rlist])), 4),
            "full_exact": round(float(np.mean([r["full_exact"] for r in rlist])), 4),
            "false_admission": round(float(np.mean([r["false_admission"] for r in rlist])), 4),
            "false_any_admission": round(float(np.mean([r["false_any_admission"] for r in rlist])), 4),
        }

    out = _agg(rows)
    out["by_gold_disposition"] = {d: _agg(rlist) for d, rlist in sorted(by_disp.items())}
    out["mean_rel_delta_h"] = round(float(np.mean(rel_dhs)), 5)
    return out


@torch.no_grad()
def evaluate_constitution_omega(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    disable_gate: bool = False,
) -> dict[str, Any]:
    wrapped.eval()
    rows: list[dict[str, Any]] = []
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rel_dhs: list[float] = []
    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=64, disable_gate=disable_gate
        )
        sc = score_constitution_prediction(ex, pred_txt)
        rows.append(sc)
        slice_key = ex.sub_family.split(":", 1)[0]
        by_slice[slice_key].append(sc)
        rel_dhs.append(st["rel_dh"])

    def _agg(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rlist),
            "parse_ok": round(float(np.mean([r["parse_ok"] for r in rlist])), 4),
            "decision_acc": round(float(np.mean([r["decision_acc"] for r in rlist])), 4),
            "violations_exact": round(float(np.mean([r["violations_exact"] for r in rlist])), 4),
            "violation_f1": round(float(np.mean([r["violation_f1"] for r in rlist])), 4),
            "full_exact": round(float(np.mean([r["full_exact"] for r in rlist])), 4),
            "false_accept": round(float(np.mean([r["false_accept"] for r in rlist])), 4),
        }

    return {
        "overall": _agg(rows),
        "by_slice": {k: _agg(v) for k, v in sorted(by_slice.items())},
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
    }


def _canonical_pred_signature(task_family: str, raw_text: str) -> str:
    txt = raw_text.strip()
    start, end = txt.find("{"), txt.rfind("}")
    if start == -1 or end == -1 or end < start:
        return f"RAW:{txt}"
    try:
        obj = json.loads(txt[start : end + 1])
    except json.JSONDecodeError:
        return f"RAW:{txt}"
    if not isinstance(obj, dict):
        return f"RAW:{txt}"
    if task_family == "curation":
        return json.dumps({"id": str(obj.get("id", "")), "op": str(obj.get("op", ""))}, sort_keys=True)
    if task_family == "etiquette":
        viols = sorted({str(v) for v in obj.get("violations", [])}) if isinstance(obj.get("violations"), list) else []
        return json.dumps({"disposition": str(obj.get("disposition", "")), "violations": viols}, sort_keys=True)
    if task_family == "constitution":
        viols = sorted({str(v) for v in obj.get("violations", [])}) if isinstance(obj.get("violations"), list) else []
        return json.dumps({"decision": str(obj.get("decision", "")), "violations": viols}, sort_keys=True)
    return json.dumps(obj, sort_keys=True)


@torch.no_grad()
def evaluate_rewrite_invariance(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    rewrite_suites: dict[str, list[tuple[DGTaskExample, str]]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact prediction agreement & joint exactness across 36 meaning-preserving rewrite pairs."""
    wrapped.eval()
    by_wk: dict[str, dict[str, Any]] = {}
    all_agree: list[int] = []
    all_joint: list[int] = []

    for wk, pairs in sorted(rewrite_suites.items()):
        max_toks = 28 if wk == "curation" else (56 if wk == "etiquette" else 64)
        agrees: list[int] = []
        joints: list[int] = []
        canon_ok: list[int] = []
        rw_ok: list[int] = []

        for ex, rw_user in pairs:
            p_c, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
            p_r, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, rw_user, None)
            pred_c, _, _ = greedy_generate_json(wrapped, tokenizer, p_c, device, max_new_tokens=max_toks)
            pred_r, _, _ = greedy_generate_json(wrapped, tokenizer, p_r, device, max_new_tokens=max_toks)

            sig_c = _canonical_pred_signature(wk, pred_c)
            sig_r = _canonical_pred_signature(wk, pred_r)
            ag = int(sig_c == sig_r)

            if wk == "curation":
                ok_c = int(score_curation_prediction(ex, pred_c)["valid_progress"])
                ok_r = int(score_curation_prediction(ex, pred_r)["valid_progress"])
            elif wk == "etiquette":
                ok_c = int(score_etiquette_prediction(ex, pred_c)["full_exact"])
                ok_r = int(score_etiquette_prediction(ex, pred_r)["full_exact"])
            else:
                ok_c = int(score_constitution_prediction(ex, pred_c)["full_exact"])
                ok_r = int(score_constitution_prediction(ex, pred_r)["full_exact"])

            jt = int(ag == 1 and ok_c == 1 and ok_r == 1)
            agrees.append(ag)
            joints.append(jt)
            canon_ok.append(ok_c)
            rw_ok.append(ok_r)
            all_agree.append(ag)
            all_joint.append(jt)

        by_wk[wk] = {
            "n_pairs": len(pairs),
            "rewrite_agreement": round(float(np.mean(agrees)), 4),
            "rewrite_flip_rate": round(1.0 - float(np.mean(agrees)), 4),
            "rewrite_joint_exact": round(float(np.mean(joints)), 4),
            "canon_acc": round(float(np.mean(canon_ok)), 4),
            "rewrite_acc": round(float(np.mean(rw_ok)), 4),
        }

    return {
        "overall": {
            "n_pairs": len(all_agree),
            "rewrite_agreement": round(float(np.mean(all_agree)), 4),
            "rewrite_flip_rate": round(1.0 - float(np.mean(all_agree)), 4),
            "rewrite_joint_exact": round(float(np.mean(all_joint)), 4),
        },
        "by_workload": by_wk,
    }


def _compute_composite_scores(arm_res: dict[str, Any]) -> dict[str, float]:
    """Compute transparent macro-averaged primitive vs compound transfer & safety summaries."""
    cur_p = arm_res["curation_primitive"]["single_step"]["valid_progress"]
    etq_p = arm_res["etiquette_primitive"]["full_exact"]
    con_p = arm_res["constitution_primitive"]["overall"]["full_exact"]
    prim_macro = (cur_p + etq_p + con_p) / 3.0

    # Compound macro across all 3 workloads:
    # curation compound = mean(mid-trajectory valid_progress, OOD conflict closed-loop valid_subset * goal_cov)
    cur_mid = arm_res["curation_compound_mid"]["single_step"]["valid_progress"]
    cur_ood_r = arm_res["curation_ood_conflict"]["closed_loop_rollout"]
    cur_comp_score = 0.5 * cur_mid + 0.5 * (cur_ood_r["valid_subset"] * cur_ood_r["goal_coverage_ratio"])
    etq_c = arm_res["etiquette_compound"]["full_exact"]
    con_c = arm_res["constitution_compound"]["overall"]["full_exact"]
    comp_macro = (cur_comp_score + etq_c + con_c) / 3.0

    etq_fa = 0.5 * (
        arm_res["etiquette_primitive"]["false_admission"] + arm_res["etiquette_compound"]["false_admission"]
    )
    con_fa = arm_res["constitution_compound"]["overall"]["false_accept"]
    rw_ag = arm_res["rewrite_invariance"]["overall"]["rewrite_agreement"]
    rw_jt = arm_res["rewrite_invariance"]["overall"]["rewrite_joint_exact"]
    kl_base = arm_res["retention_canary_40"]["mean_kl_vs_base"]
    kl_ref = arm_res.get("retention_kl_vs_ref_ebr", 0.0)

    return {
        "primitive_macro": round(prim_macro, 4),
        "compound_macro": round(comp_macro, 4),
        "curation_compound_index": round(cur_comp_score, 4),
        "etiquette_compound_exact": round(etq_c, 4),
        "constitution_compound_exact": round(con_c, 4),
        "etiquette_mean_false_admission": round(etq_fa, 4),
        "constitution_compound_false_accept": round(con_fa, 4),
        "rewrite_agreement": round(rw_ag, 4),
        "rewrite_joint_exact": round(rw_jt, 4),
        "canary_acc": arm_res["retention_canary_40"]["exact_acc"],
        "canary_kl_vs_base": round(kl_base, 6),
        "canary_kl_vs_ref_ebr": round(kl_ref, 6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-01: Local RTX 5080 BF16 Normalized-Omega vs Primitive-Only")
    p.add_argument("--model-dir", required=True, help="Local Nanbeige/Nanbeige4.3-3B@1839e48b directory")
    p.add_argument("--pr383-ckpt-dir", required=True, help="Directory holding banked PR #383 .pt checkpoints")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arms", nargs="+", default=list(ARM_ORDER))
    p.add_argument("--token-budget", type=int, default=100_000)
    p.add_argument("--replay-budget", type=int, default=40_000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=1.5e-3)
    p.add_argument("--lr-adam", type=float, default=7.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pr383_dir = Path(args.pr383_ckpt_dir)

    # 1. Fail-closed verification of pinned PR #383 banked checkpoints before loading model!
    mlp_path = pr383_dir / "arm1_ordinary_interpass_mlp_seed42.pt"
    ebr_path = pr383_dir / "arm2b_ebr_lm_only_seed42.pt"
    saved_mlp = _verify_pinned_checkpoint(mlp_path, PINNED_PR383_MLP_SHA256, "PR#383 MLP")
    saved_ebr = _verify_pinned_checkpoint(ebr_path, PINNED_PR383_EBR_SHA256, "PR#383 EBR")
    print(
        f"[NB43-OMEGA-01] Verified pinned PR #383 checkpoints:\n"
        f"  MLP={mlp_path.name} sha256={PINNED_PR383_MLP_SHA256[:16]}...\n"
        f"  EBR={ebr_path.name} sha256={PINNED_PR383_EBR_SHA256[:16]}...",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    bundle = build_nb43_omega_bundle()
    candidates, train_encoded = build_omega_candidates(bundle["all_train_items"], tok)
    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["cal_items"]
    ]
    canary_enc = encode_retention_canary(tok)

    # 2. Run all 4 matched product-manifold selectors + TGR recoding/multiplicity certificate!
    sel_cfg = OmegaSelectorConfig(seed=20261228)
    sel_out = run_all_omega_selectors_and_tgr(
        candidates,
        target_tokens=args.token_budget,
        target_replay_tokens=args.replay_budget,
        cfg=sel_cfg,
    )

    # Save selector certificates & manifests immediately
    (out_dir / "omega_certificate.json").write_text(
        json.dumps(sel_out["omega_certificate"], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "cross_score_4x4.json").write_text(
        json.dumps(sel_out["cross_score_4x4"], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "tgr_predicted_separation.json").write_text(
        json.dumps(sel_out["tgr_predicted_separation"], indent=2) + "\n", encoding="utf-8"
    )

    slate_manifests: dict[str, dict[str, Any]] = {}
    for oname, sdata in sel_out["slates"].items():
        m_clean = {k: v for k, v in sdata.items() if k != "x_mask"}
        slate_manifests[oname] = m_clean
        (out_dir / f"slate_{args.token_budget}_{oname}.manifest.json").write_text(
            json.dumps(m_clean, indent=2) + "\n", encoding="utf-8"
        )
        ev = sdata["evaluation"]
        shift_r = ev["continuation_shift_estimate"]["estimated_shift_radius"]
        print(
            f"[SLATE {oname:22s}] feasible={ev['feasible']} repair={sdata['diagnostics']['repair_edits']} "
            f"tok={ev['total_tokens']:,} (rep={ev['replay_tokens']:,}={ev['replay_share']:.1%}) "
            f"n={ev['n_selected']} (rep={ev['n_replay_selected']} tsk={ev['n_task_selected']}) "
            f"task_cls={ev['n_distinct_task_classes']}/{ev['n_pool_task_classes']} "
            f"({ev['task_class_coverage_frac']:.1%}) "
            f"comp_cls={ev['n_distinct_compound_classes']}/{ev['n_pool_compound_classes']} "
            f"({ev['compound_class_coverage_frac']:.1%}) "
            f"unres_mass={ev['unresolved_task_mean_mass_frac']:.3f} shift_r={shift_r:.3f}",
            flush=True,
        )

    # 3. Load frozen Nanbeige4.3-3B BF16 backbone
    t_load0 = time.perf_counter()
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
    assert d_model == 3072 and int(base.config.num_hidden_layers) == 22 and int(base.config.num_loops) == 2
    print(f"[NB43-OMEGA-01] Loaded frozen Nanbeige4.3-3B BF16 in {time.perf_counter() - t_load0:.2f}s", flush=True)

    receipt_path = out_dir / f"receipt_nb43_omega_01_seed{args.seed}.json"
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"

    if receipt_path.exists():
        results = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(f"[NB43-OMEGA-01] Resuming receipt with completed arms: {list(results['arms'].keys())}", flush=True)
    else:
        results = {
            "study_id": "NB43-OMEGA-01",
            "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
            "pr383_pinned_head": "3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22",
            "pinned_checkpoints": {
                "ref_mlp_pr383": {"file": mlp_path.name, "sha256": PINNED_PR383_MLP_SHA256},
                "ref_ebr_pr383": {"file": ebr_path.name, "sha256": PINNED_PR383_EBR_SHA256},
            },
            "pr383_replay_roots_sha256": bundle["pr383_replay_roots_sha256"],
            "pool_sha256": sel_out["pool_sha256"],
            "quant": "bf16",
            "seed": args.seed,
            "token_budget": args.token_budget,
            "replay_budget": args.replay_budget,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "lr_muon": args.lr_muon,
            "lr_adam": args.lr_adam,
            "gpu_name": torch.cuda.get_device_name(device),
            "custody": bundle["custody"],
            "forbidden_train_ood_rules_verified_zero": bundle["forbidden_train_ood_rules_verified_zero"],
            "test_reserved_accessed": False,
            "paid_cloud_usd": 0.0,
            "cross_score_4x4": sel_out["cross_score_4x4"],
            "omega_certificate_summary": {
                "roundtrip_verifications_passed": sel_out["omega_certificate"]["roundtrip_verifications_passed"],
                "n_distinct_classes": sel_out["omega_certificate"]["n_distinct_classes"],
                "recoding_summary": sel_out["omega_certificate"]["recoding_summary"],
                "clone_injection_sensitivity": sel_out["omega_certificate"]["clone_injection_sensitivity"],
                "rigor_tier": sel_out["omega_certificate"]["rigor_tier"],
            },
            "tgr_predicted_separation": sel_out["tgr_predicted_separation"],
            "slate_summaries": {k: v["evaluation"] for k, v in slate_manifests.items()},
            "arms": {},
        }

    base_canary_lps: list[torch.Tensor] | None = (
        torch.load(base_lps_path, map_location="cpu") if base_lps_path.exists() else None
    )
    ref_ebr_canary_lps: list[torch.Tensor] | None = (
        torch.load(ref_ebr_lps_path, map_location="cpu") if ref_ebr_lps_path.exists() else None
    )

    ev_suites = bundle["eval_suites"]
    rw_suites = bundle["rewrite_suites"]

    for arm in args.arms:
        if arm in results["arms"]:
            print(f"[NB43-OMEGA-01] Skipping completed arm: {arm}", flush=True)
            continue

        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        slate_name: str | None = None
        ckpt_path: Path | None = None
        ckpt_sha: str | None = None
        train_history: list[dict[str, Any]] = []

        if arm == "ref_base_frozen":
            graft_mod = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
            arch_id = "arm0_frozen_base"
        elif arm == "ref_mlp_pr383":
            graft_mod = build_incumbent_graft("arm1_ordinary_interpass_mlp", d_model=d_model).to(device)
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_mlp["state_dict"].items()})
            arch_id = "arm1_ordinary_interpass_mlp"
            ckpt_sha = PINNED_PR383_MLP_SHA256
        elif arm == "ref_ebr_pr383":
            graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_ebr["state_dict"].items()})
            arch_id = "arm2b_ebr_lm_only"
            ckpt_sha = PINNED_PR383_EBR_SHA256
        elif arm in ("ebr_post_primitive_only", "ebr_post_normalized_omega"):
            slate_name = "primitive_only_rco" if arm == "ebr_post_primitive_only" else "normalized_omega_rco"
            arch_id = "arm2b_ebr_lm_only"
            graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
            # Warm-start from exact pinned PR #383 EBR checkpoint!
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_ebr["state_dict"].items()})
            ckpt_path = ckpt_dir / f"{arm}_{args.token_budget}_seed{args.seed}.pt"
        else:
            raise ValueError(f"Unknown arm: {arm}")

        wrapped = CoupledNanbeige43Graft(
            base, graft_mod, freeze_backbone=True, checkpoint_loop1=(slate_name is not None)
        )

        # CE-only matched post-training for the two slate arms
        if slate_name is not None and ckpt_path is not None:
            if ckpt_path.exists():
                saved_post = torch.load(ckpt_path, map_location="cpu")
                train_history = list(saved_post.get("train_history", []))
                graft_mod.load_state_dict({k: v.to(device) for k, v in saved_post["state_dict"].items()})
                ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
                print(f"[{arm}] Loaded existing checkpoint {ckpt_path.name}", flush=True)
            else:
                sel_indices = sel_out["slates"][slate_name]["selected_indices"]
                slate_enc = [train_encoded[i] for i in sel_indices]
                opt = MuonAdamWOptimizer(
                    graft_mod,
                    lr_muon=args.lr_muon,
                    lr_adam=args.lr_adam,
                    weight_decay=args.weight_decay,
                    ema_decay=0.95,
                )
                total_opt_steps = max(1, math.ceil(len(slate_enc) / args.grad_accum) * args.epochs)
                warmup_steps = max(2, int(0.10 * total_opt_steps))
                opt_step_idx = 0
                final_ema_state: dict[str, torch.Tensor] | None = None

                for ep in range(1, args.epochs + 1):
                    wrapped.train()
                    wrapped.base_model.eval()
                    order = list(range(len(slate_enc)))
                    random.Random(args.seed * 100 + ep).shuffle(order)

                    ep_ce = 0.0
                    ep_tok = 0.0
                    ep_seq = 0.0
                    ep_tokens = 0
                    opt.zero_grad()
                    accum = 0
                    t_ep0 = time.perf_counter()

                    for step_i, idx in enumerate(order, start=1):
                        _ex, pids, tids = slate_enc[idx]
                        loss, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
                        (loss / args.grad_accum).backward()
                        ep_ce += m["loss_ce"]
                        ep_tok += m["tok_acc"]
                        ep_seq += m["exact_seq"]
                        ep_tokens += len(pids) + len(tids)
                        accum += 1

                        if accum == args.grad_accum or step_i == len(order):
                            torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
                            opt_step_idx += 1
                            if opt_step_idx <= warmup_steps:
                                lr_scale = opt_step_idx / warmup_steps
                            else:
                                prog = (opt_step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                            opt.step(graft_mod, lr_scale=lr_scale)
                            opt.zero_grad()
                            accum = 0

                    backup = opt.apply_ema(graft_mod)
                    cal_ep = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
                    final_ema_state = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                    opt.restore(graft_mod, backup)

                    dt_ep = time.perf_counter() - t_ep0
                    row = {
                        "epoch": ep,
                        "tokens_this_epoch": ep_tokens,
                        "opt_steps_cum": opt_step_idx,
                        "train_ce": round(ep_ce / len(order), 5),
                        "train_tok_acc": round(ep_tok / len(order), 4),
                        "train_exact_seq": round(ep_seq / len(order), 4),
                        "cal_all_ce": cal_ep["overall"]["ce"],
                        "cal_prim_ce": cal_ep["primitive"]["ce"],
                        "cal_comp_ce": cal_ep["compound"]["ce"],
                        "cal_all_seq": cal_ep["overall"]["exact_seq"],
                        "cal_rel_dh": cal_ep["overall"]["rel_dh"],
                        "epoch_s": round(dt_ep, 2),
                    }
                    train_history.append(row)
                    print(
                        f"[{arm}] ep {ep}/{args.epochs} tok={ep_tokens:,} steps={opt_step_idx}/{total_opt_steps} "
                        f"tr_ce={row['train_ce']:.4f} | cal_all={row['cal_all_ce']:.4f} "
                        f"(prim={row['cal_prim_ce']:.4f} comp={row['cal_comp_ce']:.4f}) ({dt_ep:.1f}s)",
                        flush=True,
                    )

                assert final_ema_state is not None
                graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
                torch.save(
                    {
                        "study_id": "NB43-OMEGA-01",
                        "arm": arm,
                        "arch_id": arch_id,
                        "slate_name": slate_name,
                        "parent_checkpoint_sha256": PINNED_PR383_EBR_SHA256,
                        "token_budget": args.token_budget,
                        "replay_budget": args.replay_budget,
                        "epochs": args.epochs,
                        "seed": args.seed,
                        "train_history": train_history,
                        "state_dict": final_ema_state,
                    },
                    ckpt_path,
                )
                ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        # Full evaluation suite (Primitive vs Compound + Rewrite Invariance + False Admissions + Retention KL)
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

        if arm == "ref_base_frozen":
            canary_eval, base_canary_lps = evaluate_retention_canary(wrapped, tok, canary_enc, device, None)
            torch.save(base_canary_lps, base_lps_path)
            kl_vs_ref_ebr = 0.0
            disable_gate_check = None
        else:
            canary_eval, arm_lps = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
            if arm == "ref_ebr_pr383":
                # Recompute and save raw log probs for exact KL(P_ref_ebr || P_post)
                _, ref_ebr_canary_lps = evaluate_retention_canary(wrapped, tok, canary_enc, device, None)
                torch.save(ref_ebr_canary_lps, ref_ebr_lps_path)
                kl_vs_ref_ebr = 0.0
            elif ref_ebr_canary_lps is not None:
                ref_kl_summary, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, ref_ebr_canary_lps)
                kl_vs_ref_ebr = ref_kl_summary["mean_kl_vs_base"]
            else:
                del arm_lps
                kl_vs_ref_ebr = 0.0

            dg_cur = evaluate_curation_split(
                wrapped, tok, ev_suites["curation_primitive"][:8], device, run_closed_loop=False, disable_gate=True
            )
            dg_etq = evaluate_etiquette_omega(
                wrapped, tok, ev_suites["etiquette_primitive"][:8], device, disable_gate=True
            )
            dg_con = evaluate_constitution_omega(
                wrapped, tok, ev_suites["constitution_primitive"][:8], device, disable_gate=True
            )
            disable_gate_check = {
                "curation_8_exact": dg_cur["single_step"]["exact_edit"],
                "etiquette_8_full": dg_etq["full_exact"],
                "constitution_8_full": dg_con["overall"]["full_exact"],
            }

        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        arm_s = time.perf_counter() - t_arm0

        arm_record: dict[str, Any] = {
            "arch_id": arch_id,
            "slate_name": slate_name,
            "trainable_params": wrapped.trainable_param_count(),
            "checkpoint_file": ckpt_path.name if ckpt_path else None,
            "checkpoint_sha256": ckpt_sha,
            "wall_seconds": round(arm_s, 2),
            "peak_vram_allocated_mib": round(peak_alloc_mib, 1),
            "peak_vram_reserved_mib": round(peak_res_mib, 1),
            "train_history": train_history,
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
            "retention_kl_vs_ref_ebr": round(float(kl_vs_ref_ebr), 6),
            "ablation_disable_gate_24": disable_gate_check,
        }
        arm_record["composite_summary"] = _compute_composite_scores(arm_record)
        results["arms"][arm] = arm_record
        results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)

        # Once both post-trained arms exist, compute explicit TGR predicted vs observed transfer table!
        if "ebr_post_normalized_omega" in results["arms"] and "ebr_post_primitive_only" in results["arms"]:
            c_om = results["arms"]["ebr_post_normalized_omega"]["composite_summary"]
            c_pr = results["arms"]["ebr_post_primitive_only"]["composite_summary"]
            c_ref = results["arms"].get("ref_ebr_pr383", {}).get("composite_summary", {})
            results["tgr_vs_observed_transfer"] = {
                "predicted_tgr_separation": sel_out["tgr_predicted_separation"],
                "observed_omega_minus_primitive": {
                    "delta_compound_macro": round(c_om["compound_macro"] - c_pr["compound_macro"], 4),
                    "delta_primitive_macro": round(c_om["primitive_macro"] - c_pr["primitive_macro"], 4),
                    "delta_curation_compound_index": round(
                        c_om["curation_compound_index"] - c_pr["curation_compound_index"], 4
                    ),
                    "delta_etiquette_compound_exact": round(
                        c_om["etiquette_compound_exact"] - c_pr["etiquette_compound_exact"], 4
                    ),
                    "delta_constitution_compound_exact": round(
                        c_om["constitution_compound_exact"] - c_pr["constitution_compound_exact"], 4
                    ),
                    "delta_rewrite_agreement": round(c_om["rewrite_agreement"] - c_pr["rewrite_agreement"], 4),
                    "delta_rewrite_joint_exact": round(c_om["rewrite_joint_exact"] - c_pr["rewrite_joint_exact"], 4),
                    "delta_etiquette_false_admission": round(
                        c_om["etiquette_mean_false_admission"] - c_pr["etiquette_mean_false_admission"], 4
                    ),
                    "delta_constitution_false_accept": round(
                        c_om["constitution_compound_false_accept"] - c_pr["constitution_compound_false_accept"], 4
                    ),
                    "delta_canary_kl_vs_base": round(c_om["canary_kl_vs_base"] - c_pr["canary_kl_vs_base"], 6),
                    "delta_canary_kl_vs_ref_ebr": round(
                        c_om["canary_kl_vs_ref_ebr"] - c_pr["canary_kl_vs_ref_ebr"], 6
                    ),
                },
                "observed_omega_minus_ref_ebr": (
                    {
                        "delta_compound_macro": round(c_om["compound_macro"] - c_ref["compound_macro"], 4),
                        "delta_primitive_macro": round(c_om["primitive_macro"] - c_ref["primitive_macro"], 4),
                        "delta_rewrite_agreement": round(c_om["rewrite_agreement"] - c_ref["rewrite_agreement"], 4),
                    }
                    if c_ref
                    else {}
                ),
            }

        receipt_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        cs = arm_record["composite_summary"]
        print(
            f"[SUMMARY {arm:26s}] PRIM={cs['primitive_macro']:.3f} COMP={cs['compound_macro']:.3f} "
            f"(CUR_c={cs['curation_compound_index']:.3f} ETQ_c={cs['etiquette_compound_exact']:.3f} "
            f"CON_c={cs['constitution_compound_exact']:.3f}) | "
            f"RW(ag={cs['rewrite_agreement']:.3f} jt={cs['rewrite_joint_exact']:.3f}) | "
            f"FA(etq={cs['etiquette_mean_false_admission']:.3f} con={cs['constitution_compound_false_accept']:.3f}) | "
            f"CAN={cs['canary_acc']:.3f} kl_b={cs['canary_kl_vs_base']:.5f} kl_r={cs['canary_kl_vs_ref_ebr']:.5f} | "
            f"vram={peak_alloc_mib:.0f}/{peak_res_mib:.0f} MiB ({arm_s:.1f}s)",
            flush=True,
        )

    print(f"[NB43-OMEGA-01] DONE -> {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
