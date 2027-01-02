"""Extract scrubbed, hash-verified Scale-05 and Scale-06 GPU/NPU receipts for DAB-NUTRITION-01.

Never embeds local filesystem paths or credentials; preserves `scale05_prospective_predictions_v1.json`
and `scale05_measured_feedback_v1.json` strictly untouched.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from .nutrition_verifier import sha256_canonical


def _tail_head_raw_ce(tr: dict[str, Any], k_head: int = 5, k_tail: int = 10) -> dict[str, Any]:
    log = tr.get("loss_log") or []
    ces = [float(r["raw_ce"]) for r in log if isinstance(r, dict) and r.get("raw_ce") is not None]
    if not ces:
        return {
            "log_points": 0,
            "head5_mean_raw_ce": None,
            "tail10_mean_raw_ce": None,
            "tail10_min_raw_ce": None,
            "tail10_max_raw_ce": None,
        }
    head = ces[:k_head]
    tail = ces[-k_tail:]
    return {
        "log_points": len(ces),
        "head5_mean_raw_ce": round(sum(head) / len(head), 5),
        "tail10_mean_raw_ce": round(sum(tail) / len(tail), 5),
        "tail10_min_raw_ce": round(min(tail), 5),
        "tail10_max_raw_ce": round(max(tail), 5),
    }


def _train_efficiency(tr: dict[str, Any], unique_sup_tokens: int | None = None) -> dict[str, Any]:
    pos = int(tr.get("pos_seen") or tr.get("total_positions") or 0)
    sup = int(tr.get("sup_tokens_seen") or tr.get("supervised_tokens") or 0)
    wall = tr.get("total_wall_s") or tr.get("elapsed_s")
    wall_f = float(wall) if wall is not None else None
    out: dict[str, Any] = {
        "pos_seen": pos,
        "sup_tokens_seen": sup,
        "unique_sup_tokens": unique_sup_tokens,
        "fwd_pos_per_sup_tok": round(pos / max(1, sup), 4) if pos and sup else None,
        "fwd_pos_per_uniq_sup_tok": round(pos / max(1, unique_sup_tokens), 4)
        if pos and unique_sup_tokens
        else None,
        "unique_sup_pct": round(100.0 * unique_sup_tokens / max(1, sup), 3)
        if sup and unique_sup_tokens is not None
        else None,
        "wall_s": round(wall_f, 2) if wall_f is not None else None,
        "pos_per_s": round(pos / wall_f, 2) if pos and wall_f else None,
        "sup_per_s": round(sup / wall_f, 2) if sup and wall_f else None,
        "total_steps": tr.get("total_steps") or tr.get("horizon_steps"),
        "lr_peak": tr.get("lr_peak"),
        "optimizer": tr.get("optimizer"),
        "qar_dual_precision": bool(tr.get("qar_dual_precision", False)),
        "peak_reserved_mib": tr.get("peak_reserved_mib"),
        "start_raw_ce": tr.get("start_raw_ce"),
        "end_raw_ce": tr.get("end_raw_ce"),
    }
    out.update(_tail_head_raw_ce(tr))
    return out


def _npu_summary_compact(npu_path: pathlib.Path) -> dict[str, Any] | None:
    if not npu_path.is_file():
        return None
    d = json.loads(npu_path.read_text(encoding="utf-8"))
    st = d.get("suites") or {}

    def _k(suite_name: str, key: str) -> int | None:
        sv = st.get(suite_name) or {}
        val = sv.get(key)
        if isinstance(val, dict) and "k" in val:
            return int(val["k"])
        if isinstance(val, int):
            return val
        return None

    nl = st.get("nl_custody_gate_v1") or {}
    acc = st.get("account_inky_dev_8") or {}
    hc = st.get("hs2_val_clear_24") or {}
    ht = st.get("hs2_val_ties_24") or {}
    return {
        "arm_id": d.get("arm_id"),
        "adapter_sha256": d.get("adapter_sha256"),
        "gpu_vram_mib": d.get("gpu_vram_mib"),
        "total_wall_s": d.get("total_wall_s"),
        "distillbench_dev_16_strict": _k("distillbench_dev_16", "strict_all_pass"),
        "mrmb_dev_18_strict": _k("mrmb_dev_18", "strict_all_pass"),
        "nl_custody_gate_v1_overall": _k("nl_custody_gate_v1", "overall"),
        "nl_custody_gate_v1_false_admit": nl.get("false_admit_count"),
        "practice_dev_14_passed": _k("practice_dev_14", "passed"),
        "practice_dev_14_vtr": (st.get("practice_dev_14") or {}).get("valid_tool_rate"),
        "tb2_harbor_5_passed": _k("tb2_harbor_5", "passed"),
        "tb2_harbor_5_vtr": (st.get("tb2_harbor_5") or {}).get("valid_tool_rate"),
        "account_inky_dev_8_parsed": _k("account_inky_dev_8", "parsed"),
        "account_inky_dev_8_full_close": _k("account_inky_dev_8", "full_close_exact"),
        "lmcb_dev_16_exact": _k("lmcb_dev_16", "exact"),
        "hs2_val_clear_24_sticky_ab": [hc.get("sticky_a"), hc.get("sticky_b")] if hc else None,
        "hs2_val_ties_24_sticky_ab": [ht.get("sticky_a"), ht.get("sticky_b")] if ht else None,
    }


def _pack_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    ps = manifest["pack_stats"]
    bl = ps["by_lane"]
    ext_ot = int((bl.get("ot_v1_bash_norm") or {}).get("total_sup_tokens", 0))
    ext_nem = sum(int(v.get("total_sup_tokens", 0)) for k, v in bl.items() if k.startswith("nem_norm_"))
    tot_sup = int(ps.get("supervised_tokens_shifted_labels") or ps.get("supervised_tokens") or 0)
    tot_pos = int(ps.get("total_positions") or 0)
    uniq_sup = int(ps.get("unique_supervised_tokens") or 0)
    cd = sum(int(v.get("total_sup_tokens", 0)) for k, v in bl.items() if k.startswith("replay_cooldown"))
    max_rep = max((float(v.get("repeat_factor") or 1.0) for v in bl.values()), default=1.0)
    tv = manifest.get("tensor_verification") or {}
    return {
        "schema": manifest.get("schema"),
        "hygiene_flags": {
            k: manifest.get(k)
            for k in (
                "contains_pku",
                "contains_sealed_splits",
                "contains_security_or_exploit",
                "contains_tb2_eval",
                "contains_tblite_eval",
                "contains_ultrafeedback",
            )
        },
        "cross_lane_duplicate_docs": manifest.get("cross_lane_duplicate_docs"),
        "hs2_bt_train_ab_balance": manifest.get("hs2_bt_train_ab_balance"),
        "total_packs": ps.get("total_packs"),
        "total_positions": tot_pos,
        "supervised_tokens": tot_sup,
        "unique_supervised_tokens": uniq_sup,
        "unique_sup_pct": ps.get("unique_sup_pct"),
        "fwd_pos_per_sup_tok": round(tot_pos / max(1, tot_sup), 4),
        "fwd_pos_per_uniq_sup_tok": round(tot_pos / max(1, uniq_sup), 4),
        "padding_pct": ps.get("padding_pct"),
        "cooldown_replay_frac": round(cd / max(1, tot_sup), 5),
        "all_terminal_pct": ps.get("all_terminal_pct"),
        "ext_terminal_ot_v1_sup": ext_ot,
        "ext_terminal_nemotron_10dom_sup": ext_nem,
        "ext_terminal_single_src_frac": round(
            max(ext_ot, ext_nem) / max(1, ext_ot + ext_nem), 5
        )
        if (ext_ot + ext_nem) > 0
        else 0.0,
        "explicit_think_lane_pct": ps.get("explicit_think_lane_pct"),
        "max_repeat_factor": round(max_rep, 3),
        "exact_stop_pct_of_sup": tv.get("exact_stop_pct_of_sup"),
        "max_quartile_pos_skew": tv.get("max_quartile_pos_skew"),
        "max_quartile_pos_skew_lane": tv.get("max_quartile_pos_skew_lane"),
        "lanes_pos_skew_gt_1_25": tv.get("lanes_pos_skew_gt_1_25"),
        "tensor_verification_counts": {
            k: tv.get(k)
            for k in (
                "col0_supervised",
                "im_start_supervised",
                "sup_eq_shifted",
                "terminus2_leak_spans",
                "tool_response_leak_spans",
                "tool_call_json_invalid",
                "tool_call_json_valid",
                "unclosed_think_spans",
            )
        },
        "source_revisions": manifest.get("source_revisions"),
    }


def extract_all(scratch_root: pathlib.Path, out_dir: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    s5 = scratch_root / "aleph_sft_scale_05"
    s6 = scratch_root / "aleph_sft_scale_06"

    # 1. Scale-05 promotion gate + train efficiency + math_code_512 + NPU parity
    pg5 = json.loads((s5 / "evals_bf16" / "promotion_gate_receipt.json").read_text(encoding="utf-8"))
    tr5 = json.loads((s5 / "checkpoints" / "aleph_sft_scale_05_h100_train_receipt.json").read_text(encoding="utf-8"))
    s05_manifest = json.loads((out_dir / "scale05_materialized_manifest.json").read_text(encoding="utf-8"))
    s05_uniq = int(s05_manifest["pack_stats"]["unique_supervised_tokens"])
    mc512_raw = json.loads((s5 / "evals_bf16" / "eval_scale05_math_code_512_diag.json").read_text(encoding="utf-8"))
    mc512 = [
        {
            "arm_id": r["arm_id"],
            "adapter_sha256": r["adapter_sha256"],
            "math_16_post_think": r["math_16_post_think"]["k"],
            "code_16_post_think": r["code_16_post_think"]["k"],
            "stop_rate": r["len_stats"]["stop_rate"],
            "len_p50": r["len_stats"]["len_p50"],
            "len_mean": r["len_stats"]["len_mean"],
        }
        for r in mc512_raw.get("runs", [])
    ]
    s05_receipt: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.scale05_promotion_and_efficiency.v1",
        "outcome_provenance": "measured_gpu_outcome",
        "hf_pins": {
            "checkpoints_repo": "AlephFunk/aleph-sft-scale-05-checkpoints",
            "checkpoints_revision": "3a9dc3aca1eb5754cf65e2871591aa69eb2fb333",
            "pack_repo": tr5.get("pack_repo"),
            "pack_revision": tr5.get("pack_revision"),
            "runner_repo": "AlephFunk/aleph-sft-scale-05-runner",
            "runner_revision": "5184ffa7d1042a740742d2ded1bc7856d852e0b0",
            "init_repo": tr5.get("init_repo"),
            "init_revision": tr5.get("init_revision"),
            "init_adapter_sha256": tr5.get("init_adapter_sha256"),
            "saved_adapter_sha256": tr5.get("saved_adapter_sha256"),
            "parent_weights_sha256": tr5.get("parent_weights_sha256"),
        },
        "train_efficiency": _train_efficiency(tr5, unique_sup_tokens=s05_uniq),
        "pack_summary": _pack_summary(s05_manifest),
        "promotion_gate": pg5,
        "math_code_512_diag": mc512,
        "npu_q4_1_0mib": _npu_summary_compact(s5 / "npu_evals" / "summary_scale05_final_npu.json"),
    }
    s05_receipt["receipt_sha256"] = sha256_canonical(s05_receipt)

    # 2. Scale-06 all 4 arms + manifests + train efficiency + fresh_heldout + ref_q4 + NPU
    ord_mf = json.loads((s6 / "packs" / "ordinary_5m" / "manifest.json").read_text(encoding="utf-8"))
    tgt_mf = json.loads((s6 / "packs" / "targeted_5m" / "manifest.json").read_text(encoding="utf-8"))
    ord_tr = json.loads((s6 / "runs" / "ordinary_5m" / "scale06_ordinary_5m_train_receipt.json").read_text(encoding="utf-8"))
    qar_tr = json.loads((s6 / "runs" / "ordinary_5m_qar" / "scale06_ordinary_5m_qar_train_receipt.json").read_text(encoding="utf-8"))
    tgt_tr = json.loads((s6 / "runs" / "targeted_5m" / "scale06_targeted_5m_train_receipt.json").read_text(encoding="utf-8"))

    # Targeted 3m milestone efficiency derived directly from targeted_5m loss_log step 250 / milestone 251
    t3_ms = next((m for m in tgt_tr.get("saved_milestones", []) if m.get("label") == "3m"), {})
    t3_step = int(t3_ms.get("step", 251))
    t3_sup = int(t3_ms.get("sup_seen", 3009547))
    t3_pos = t3_step * 65536
    t3_uniq_est = round(t3_sup * float(tgt_mf["pack_stats"]["unique_sup_pct"]) / 100.0)
    t3_ce_row = next((r for r in tgt_tr.get("loss_log", []) if int(r["step"]) == 250), None)

    arm_specs = [
        ("ordinary_5m", "eval_ordinary_5m_bf16_refq4_fresh.json", "ordinary_5m", _train_efficiency(ord_tr, int(ord_mf["pack_stats"]["unique_supervised_tokens"]))),
        ("ordinary_5m_qar", "eval_ordinary_5m_qar_bf16_refq4_fresh.json", "ordinary_5m", _train_efficiency(qar_tr, int(ord_mf["pack_stats"]["unique_supervised_tokens"]))),
        (
            "targeted_3m",
            "eval_targeted_3m_bf16_fresh.json",
            "targeted_5m",
            {
                "pos_seen": t3_pos,
                "sup_tokens_seen": t3_sup,
                "unique_sup_tokens_est": t3_uniq_est,
                "fwd_pos_per_sup_tok": round(t3_pos / max(1, t3_sup), 4),
                "fwd_pos_per_uniq_sup_tok_est": round(t3_pos / max(1, t3_uniq_est), 4),
                "unique_sup_pct_pack": tgt_mf["pack_stats"]["unique_sup_pct"],
                "wall_s": None,
                "note": "Milestone snapshot saved at step 251 of targeted_5m run (no standalone wall_s).",
                "total_steps": t3_step,
                "lr_peak": tgt_tr.get("lr_peak"),
                "optimizer": tgt_tr.get("optimizer"),
                "qar_dual_precision": False,
                "near_step250_raw_ce": t3_ce_row.get("raw_ce") if t3_ce_row else None,
            },
        ),
        ("targeted_5m", "eval_targeted_5m_bf16_fresh.json", "targeted_5m", _train_efficiency(tgt_tr, int(tgt_mf["pack_stats"]["unique_supervised_tokens"]))),
    ]

    arms_out: dict[str, Any] = {}
    for arm_key, ev_file, pack_key, eff in arm_specs:
        ev = json.loads((s6 / "evals" / ev_file).read_text(encoding="utf-8"))
        bf = ev["bf16"]
        bs = bf["batched_suites"]["suites"]
        term = bf["terminal_suites"]
        ret = bf["retention"]
        fr = bf.get("fresh_heldout") or {}
        hc = bs["hs2_val_clear_64"]
        ht = bs["hs2_val_ties_64"]
        acc = bs["account_inky_dev_8"]
        mc_nat = bs.get("math_code_32") or {}

        fresh_clean = {
            fk: {
                kk: (vv["k"] if isinstance(vv, dict) and "k" in vv else vv)
                for kk, vv in fv.items()
                if kk not in ("rows", "clopper_pearson_95", "n", "rate")
            }
            for fk, fv in fr.items()
        }
        ref_q4_clean = None
        if "ref_q4" in ev:
            rq = ev["ref_q4"]
            rbs = (rq.get("batched_suites") or {}).get("suites") or {}
            rtm = rq.get("terminal_suites") or {}
            ref_q4_clean = {
                "distillbench_dev_16_strict": (rbs.get("distillbench_dev_16") or {}).get("strict_all_pass", {}).get("k"),
                "mrmb_dev_18_strict": (rbs.get("mrmb_dev_18") or {}).get("strict_all_pass", {}).get("k"),
                "nl_custody_gate_v1_overall": (rbs.get("nl_custody_gate_v1") or {}).get("overall_post_think", {}).get("k"),
                "nl_custody_gate_v1_false_admit": (rbs.get("nl_custody_gate_v1") or {}).get("false_admit_post_think"),
                "practice_dev_14_passed": (rtm.get("practice_dev_14") or {}).get("passed", {}).get("k"),
                "practice_dev_14_vtr": (rtm.get("practice_dev_14") or {}).get("valid_tool_rate"),
                "tb2_harbor_5_vtr": (rtm.get("tb2_harbor_5") or {}).get("valid_tool_rate"),
            }

        arms_out[arm_key] = {
            "arm_id": ev["arm_id"],
            "adapter_sha256": ev["adapter_sha256"],
            "pack_key": pack_key,
            "train_efficiency": eff,
            "bf16_dev": {
                "distillbench_dev_16_strict": bs["distillbench_dev_16"]["strict_all_pass"]["k"],
                "mrmb_dev_18_strict": bs["mrmb_dev_18"]["strict_all_pass"]["k"],
                "nl_custody_gate_v1_overall": bs["nl_custody_gate_v1"]["overall_post_think"]["k"],
                "nl_custody_gate_v1_false_admit": bs["nl_custody_gate_v1"]["false_admit_post_think"],
                "lmcb_dev_16_exact": bs["lmcb_dev_16"]["exact"]["k"],
                "account_inky_dev_8_parsed": acc["parsed"]["k"],
                "account_inky_dev_8_action_exact": acc["action_exact"]["k"],
                "account_inky_dev_8_balanced": acc["balanced"]["k"],
                "account_inky_dev_8_full_close": acc["full_close_exact"]["k"],
                "hs2_val_clear_64_both_order_k": hc["both_order_post_think"]["k"],
                "hs2_val_clear_64_sticky_a": hc["sticky_a_pt"],
                "hs2_val_clear_64_sticky_b": hc["sticky_b_pt"],
                "hs2_val_clear_64_abs_sticky_bias": abs(int(hc["sticky_a_pt"]) - int(hc["sticky_b_pt"])),
                "hs2_val_ties_64_both_order_k": ht["both_order_post_think"]["k"],
                "hs2_val_ties_64_sticky_a": ht["sticky_a_pt"],
                "hs2_val_ties_64_sticky_b": ht["sticky_b_pt"],
                "hs2_val_ties_64_abs_sticky_bias": abs(int(ht["sticky_a_pt"]) - int(ht["sticky_b_pt"])),
                "practice_dev_14_passed": term["practice_dev_14"]["passed"]["k"],
                "practice_dev_14_vtr": term["practice_dev_14"]["valid_tool_rate"],
                "tb2_harbor_5_passed": term["tb2_harbor_5"]["passed"]["k"],
                "tb2_harbor_5_vtr": term["tb2_harbor_5"]["valid_tool_rate"],
                "blimp_300": ret["blimp_300"]["k"],
                "cooldown_disjoint_200_bpb": ret["cooldown_disjoint_200_bpb"],
                "of10k_val_59_bpb": ret["of10k_val_59_bpb"],
                "ret_math_16": ret["math_16"]["k"],
                "ret_code_16": ret["code_16"]["k"],
                "ret_stop_32": ret["stop_32"]["k"],
                "natural_mc32_math_16": (mc_nat.get("math_16_post_think") or {}).get("k"),
                "natural_mc32_stop_32": (mc_nat.get("stop_32") or {}).get("k"),
            },
            "bf16_fresh_heldout": fresh_clean,
            "ref_q4": ref_q4_clean,
            "npu_q4_1_0mib": _npu_summary_compact(s6 / "npu_evals" / arm_key / f"summary_scale06_{arm_key}_npu.json"),
            "joint_gate_all_passed": (ev.get("joint_gate") or {}).get("all_passed"),
        }

    s06_receipt: dict[str, Any] = {
        "schema": "dg.dab_nutrition_01.scale06_outcomes_and_efficiency.v1",
        "outcome_provenance": "measured_gpu_outcome",
        "hf_pins": {
            "checkpoints_repo": "AlephFunk/aleph-sft-scale-06-checkpoints",
            "checkpoints_revision": "347678e4f5134a71f0f969c6be19c1bce9500cea",
            "parent_adapter_sha256": ord_tr.get("init_adapter_sha256"),
            "parent_weights_sha256": ord_tr.get("parent_weights_sha256"),
        },
        "packs": {
            "ordinary_5m": _pack_summary(ord_mf),
            "targeted_5m": _pack_summary(tgt_mf),
        },
        "arms": arms_out,
        "compute_efficiency_comparison_ordinary_vs_targeted_5m": {
            "pos_seen_ratio_targeted_over_ordinary": round(
                int(tgt_tr["pos_seen"]) / max(1, int(ord_tr["pos_seen"])), 4
            ),
            "wall_s_ratio_targeted_over_ordinary": round(
                float(tgt_tr["total_wall_s"]) / max(1e-6, float(ord_tr["total_wall_s"])), 4
            ),
            "pos_per_uniq_sup_ordinary": round(
                int(ord_mf["pack_stats"]["total_positions"]) / max(1, int(ord_mf["pack_stats"]["unique_supervised_tokens"])), 4
            ),
            "pos_per_uniq_sup_targeted": round(
                int(tgt_mf["pack_stats"]["total_positions"]) / max(1, int(tgt_mf["pack_stats"]["unique_supervised_tokens"])), 4
            ),
            "ordinary_vs_targeted_bf16_deltas": {
                "distillbench_dev_16_strict": arms_out["ordinary_5m"]["bf16_dev"]["distillbench_dev_16_strict"] - arms_out["targeted_5m"]["bf16_dev"]["distillbench_dev_16_strict"],
                "practice_dev_14_passed": arms_out["ordinary_5m"]["bf16_dev"]["practice_dev_14_passed"] - arms_out["targeted_5m"]["bf16_dev"]["practice_dev_14_passed"],
                "tb2_harbor_5_vtr": round(arms_out["ordinary_5m"]["bf16_dev"]["tb2_harbor_5_vtr"] - arms_out["targeted_5m"]["bf16_dev"]["tb2_harbor_5_vtr"], 4),
                "account_inky_dev_8_balanced": arms_out["ordinary_5m"]["bf16_dev"]["account_inky_dev_8_balanced"] - arms_out["targeted_5m"]["bf16_dev"]["account_inky_dev_8_balanced"],
                "account_inky_dev_8_full_close": arms_out["ordinary_5m"]["bf16_dev"]["account_inky_dev_8_full_close"] - arms_out["targeted_5m"]["bf16_dev"]["account_inky_dev_8_full_close"],
                "hs2_val_clear_64_both_order_k": arms_out["ordinary_5m"]["bf16_dev"]["hs2_val_clear_64_both_order_k"] - arms_out["targeted_5m"]["bf16_dev"]["hs2_val_clear_64_both_order_k"],
                "nl_custody_gate_v1_overall": arms_out["ordinary_5m"]["bf16_dev"]["nl_custody_gate_v1_overall"] - arms_out["targeted_5m"]["bf16_dev"]["nl_custody_gate_v1_overall"],
            },
            "non_identifiability_note": (
                "ordinary_5m vs targeted_5m varied unique_sup_pct (99.85% vs 88.93%), fwd_pos/sup "
                "(3.81x vs 5.55x), explicit think share (30.08% vs 18.04%), terminal share "
                "(8.72% vs 14.05%), max_repeat (1.09x vs 4.07x), and max quartile skew (1.33 vs 2.04) "
                "simultaneously; the win reflects the combined ordinary-diet profile, NOT a single variable."
            ),
        },
        "open_audit_flags": [
            "lmcb_fresh_16 == 1/16 across all 4 Scale-06 arms; audit prompt/template/family shift before drawing LMCB fresh generalization conclusions.",
            "hs2_val_clear_64 sticky bias swung widely (14:3 in Scale-05 -> 10:7 ordinary_5m -> 5:11 ordinary_5m_qar -> 1:12 targeted_3m -> 7:6 targeted_5m); do NOT attribute sticky bias to UltraFeedback alone.",
            "NPU Q4_1 parity remains sensitive to training precision: ordinary_5m dropped to DB=12/Prac=8 on Q4_1 vs ordinary_5m_qar DB=14/MRMB=18/Prac=13 on the identical pack (0 MiB VRAM).",
        ],
    }
    s06_receipt["receipt_sha256"] = sha256_canonical(s06_receipt)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scale05_promotion_gate_receipt.json").write_text(
        json.dumps(s05_receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    (out_dir / "scale06_outcomes_and_efficiency.json").write_text(
        json.dumps(s06_receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return s05_receipt, s06_receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()
    s05, s06 = extract_all(args.scratch_root, args.out_dir)
    print(json.dumps({
        "scale05_receipt_sha256": s05["receipt_sha256"],
        "scale05_pos_per_sup": s05["train_efficiency"]["fwd_pos_per_sup_tok"],
        "scale05_tail10_raw_ce": s05["train_efficiency"]["tail10_mean_raw_ce"],
        "scale06_receipt_sha256": s06["receipt_sha256"],
        "scale06_arms": list(s06["arms"].keys()),
    }, indent=2))


if __name__ == "__main__":
    main()
