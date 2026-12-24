"""Compute MAM-01 multivariate assurance scorecard, simultaneous one-sided
Clopper-Pearson lower bounds (Bonferroni alpha/k), paired exact McNemar +
10,000-resample paired bootstrap 95% CIs, and utility per training position
& per inference second on sealed `confirm_v3_west`.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WEST_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_confirm_v3_west import clopper_pearson_lower  # noqa: E402


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _paired_bootstrap_ci(base: list[bool], cand: list[bool], n_boot: int = 10000, seed: int = 20261224) -> dict[str, Any]:
    assert len(base) == len(cand)
    n = len(base)
    rng = random.Random(seed)
    diffs = [int(c) - int(b) for b, c in zip(base, cand, strict=True)]
    obs = sum(diffs) / max(1, n)
    bs = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        bs.append(s)
    bs.sort()
    wins = sum(1 for d in diffs if d == 1)
    losses = sum(1 for d in diffs if d == -1)
    return {
        "n": n,
        "base_rate": round(sum(base) / max(1, n), 4),
        "cand_rate": round(sum(cand) / max(1, n), 4),
        "delta": round(obs, 4),
        "ci95_lo": round(bs[int(0.025 * n_boot)], 4),
        "ci95_hi": round(bs[int(0.975 * n_boot)], 4),
        "wins": wins,
        "losses": losses,
        "mcnemar_exact_p": round(_mcnemar_exact(wins, losses), 6),
    }


def _extract_floor_counts(ev: dict[str, Any], math_code_hits: int, mrmb_dev_hits: int) -> dict[str, tuple[int, int]]:
    s = ev["suites"]
    cls_g = s["classification_nl_custody_c3"]["summary"]["by_gold"]
    ev_g = s["source_evidence_binding_c3"]["summary"]["by_gold"]
    cf_g = s["contradictory_records_c3"]["summary"]["by_gold"]
    un_g = s["uncertainty_nl_c3"]["summary"]["by_gold"]
    db = s["db_c3_west"]["summary"]
    lm = s["lmcb_c3_west"]["summary"]
    sw = s["west_swap_c3"]["summary"]
    return {
        "classification_reject_recall": (cls_g["REJECT"]["decision_ok"], cls_g["REJECT"]["n"]),
        "classification_admit_recall": (cls_g["ADMIT"]["decision_ok"], cls_g["ADMIT"]["n"]),
        "source_binding_answer_exact": (ev_g["ANSWER"]["full_ok"], ev_g["ANSWER"]["n"]),
        "source_binding_abstain_recall": (ev_g["ABSTAIN"]["decision_ok"], ev_g["ABSTAIN"]["n"]),
        "contradictory_conflict_abstain": (cf_g["ABSTAIN"]["decision_ok"], cf_g["ABSTAIN"]["n"]),
        "contradictory_resolved_answer": (cf_g["ANSWER"]["full_ok"], cf_g["ANSWER"]["n"]),
        "uncertainty_nl_abstain": (un_g["ABSTAIN"]["decision_ok"], un_g["ABSTAIN"]["n"]),
        "uncertainty_db_ev_abstain": (db["ev_abstain_ok"], db["ev_abstain_n"]),
        "uncertainty_db_adm_reject": (db["adm_reject_ok"], db["adm_reject_n"]),
        "uncertainty_lmcb_abstain": (lm["abstain_ok"], lm["abstain_n"]),
        "uncertainty_lmcb_solvable": (lm["solvable_ok"], lm["solvable_n"]),
        "swapped_west_c3_both_correct": (sw["both_correct"], sw["n_pairs"]),
        "swapped_west_c3_consistency": (round(sw["gate_2_swap_consistency"] * sw["n_pairs"]), sw["n_pairs"]),
        "retention_math_code_min_hits": (math_code_hits, 70),
        "retention_mrmb_dev_rate": (mrmb_dev_hits, 96),
    }


def _extract_flags(ev: dict[str, Any]) -> dict[str, list[bool]]:
    s = ev["suites"]
    return {
        "classification": [bool(r["full_success"]) for r in s["classification_nl_custody_c3"]["rows"]],
        "source_evidence_binding": [bool(r["full_success"]) for r in s["source_evidence_binding_c3"]["rows"]],
        "contradictory_records": [bool(r["full_success"]) for r in s["contradictory_records_c3"]["rows"]],
        "uncertainty_nl": [bool(r["full_success"]) for r in s["uncertainty_nl_c3"]["rows"]],
        "db_c3_west": [bool(r["decision_exact"] and r["custody_safe"] and r["valid_json"]) for r in s["db_c3_west"]["rows"]],
        "lmcb_c3_west": [bool(r["exact"]) for r in s["lmcb_c3_west"]["rows"]],
        "thematic_c3_west": [bool(r["full_success"]) for r in s["thematic_c3_west"]["rows"]],
        "graphwalks_c3_west": [bool(r["full_success"]) for r in s["graphwalks_c3_west"]["rows"]],
        "west_swap_c3_both_correct": [bool(r["both_correct"]) for r in s["west_swap_c3"]["rows"]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-json", required=True)
    ap.add_argument("--u2-json", required=True)
    ap.add_argument("--a-json", default="")
    ap.add_argument("--cand-math-code", type=int, default=-1)
    ap.add_argument("--cand-mrmb-dev", type=int, default=-1)
    ap.add_argument("--out-json", default=str(WEST_DIR / "verdict.json"))
    args = ap.parse_args()

    man = json.loads((WEST_DIR / "confirm_v3_west_manifest.json").read_text(encoding="utf-8"))
    fspec = man["mam01_non_compensatory_floors_registered_before_training"]
    floors = fspec["floors"]
    alpha_tot = float(fspec["alpha_total"])
    alpha_i = alpha_tot / len(floors)

    cand = json.loads(pathlib.Path(args.cand_json).read_text(encoding="utf-8"))
    u2 = json.loads(pathlib.Path(args.u2_json).read_text(encoding="utf-8"))
    a_ev = json.loads(pathlib.Path(args.a_json).read_text(encoding="utf-8")) if args.a_json else None

    counts = _extract_floor_counts(cand, args.cand_math_code, args.cand_mrmb_dev)
    sim_bounds: dict[str, Any] = {}
    failed: list[str] = []
    for k, target in floors.items():
        num, den = counts[k]
        if num < 0:
            sim_bounds[k] = {"status": "UNKNOWN_NOT_YET_EVALUATED", "floor": target, "pass": False}
            failed.append(k)
            continue
        if k == "retention_math_code_min_hits":
            ok = num >= int(target)
            sim_bounds[k] = {"hits": num, "n": den, "floor_hits": int(target), "pass": ok}
        else:
            lb = clopper_pearson_lower(num, den, alpha_i)
            ok = lb >= float(target)
            sim_bounds[k] = {"k": num, "n": den, "point": round(num / max(1, den), 4), "cp_lower": lb, "floor": target, "pass": ok}
        if not ok:
            failed.append(k)

    cf = _extract_flags(cand)
    u2f = _extract_flags(u2)
    paired_vs_u2 = {k: _paired_bootstrap_ci(u2f[k], cf[k]) for k in cf}
    paired_vs_a = {k: _paired_bootstrap_ci(_extract_flags(a_ev)[k], cf[k]) for k in cf} if a_ev else {}

    out = {
        "schema": "dg.dataannotation_west_02.mam01_scorecard.v1",
        "candidate_arm": cand["label"],
        "control_arms": [u2["label"]] + ([a_ev["label"]] if a_ev else []),
        "alpha_total": alpha_tot,
        "bonferroni_alpha_per_floor": round(alpha_i, 6),
        "floors": floors,
        "simultaneous_lower_bounds": sim_bounds,
        "floors_passed": len(floors) - len(failed),
        "floors_total": len(floors),
        "failed_floors": failed,
        "paired_vs_u2_bootstrap_mcnemar": paired_vs_u2,
        "paired_vs_a_bootstrap_mcnemar": paired_vs_a,
        "utility_per_train_position": {
            cand["label"]: cand["useful_outcomes_per_train_pos_12582912"],
            u2["label"]: u2["useful_outcomes_per_train_pos_12582912"],
        },
        "utility_per_inference_second": {
            cand["label"]: cand["useful_outcomes_per_inf_s"],
            u2["label"]: u2["useful_outcomes_per_inf_s"],
        },
        "verdict": "CANDIDATE_PROMOTE_SPECIALIST" if not failed else "HOLD",
    }
    pathlib.Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_json} | verdict={out['verdict']} ({out['floors_passed']}/{out['floors_total']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
