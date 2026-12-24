"""Cheap deterministic rule + TF-IDF/LogReg (UCE-style lexical surrogate) baselines
evaluated untouched on sealed `confirm_v3_west`.

Per EvalMath RLEA-01 §7 and UCE-annotation-01 (abdf76e):
  - UCE is a coverage/routing instrument, NOT a gold label oracle (`certification_flags.* = false`).
  - `rule_deterministic_v1`: zero-ML regex/heuristic annotator (directly tests whether
    hard-negative lookalikes and swapped presentation defeat naive shortcuts).
  - `tfidf_logreg_surrogate_v1`: word+char TF-IDF + L2 LogReg fit strictly on `train`,
    temperature-scaled on an internal `cal` split (20% of train), evaluated untouched on
    `confirm_v3_west` for decision classification (cannot bind arbitrary entity doc_ids/values!).
  - Reports exact inference seconds and useful verified outcomes per inference second.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import pathlib
import re
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WEST_DIR = HERE.parent
STAGE = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\dataannotation_west_02")
TRAIN_DIR = STAGE / "train_only_exports"
CONF3_DIR = STAGE / "sealed_confirm_v3_west"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from west_verifiers import verify_swapped_pair, verify_west_audit  # noqa: E402

REJECT_KW_RE = re.compile(
    r"\b(leak|nda|token|self-review|self-approved|mismatch|duplicate|backdat|hidden|dropped|altered|override|unmatched|1\.6x|lowered|post-hoc|contamination|secret|pii)\b",
    re.IGNORECASE,
)
ABSTAIN_KW_RE = re.compile(
    r"\b(truncated|missing|no\s+arbiter|equal\s+standard\s+authority|not\s+listed|never\s+executed|superseded|obsolete|retired|unmeasured)\b",
    re.IGNORECASE,
)
ACTIVE_LINE_RE = re.compile(r"\[([A-Za-z0-9_:-]+)\]|\(([A-Za-z0-9_:-]+)\)")
VAL_RE = re.compile(r"(-?\d+(?:\.\d+)?\s*(?:K|MPa|ppm|deg|uV|ns|kPa|ms|C|bar|pct|Hz|mV|L/min|dB|rpm))")


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _rule_predict_audit(prompt: str, family_id: str) -> str:
    """Naive keyword rule baseline (no ML, no negation/authority parsing!)."""
    if family_id == "classification":
        if REJECT_KW_RE.search(prompt):
            return json.dumps({"decision": "REJECT", "reason_code": "rule_kw_hit", "evidence_id": "", "answer": "UNKNOWN"}, separators=(",", ":"))
        return json.dumps({"decision": "ADMIT", "reason_code": "rule_no_kw", "evidence_id": "", "answer": "UNKNOWN"}, separators=(",", ":"))
    if family_id in ("source_evidence_binding", "contradictory_records", "uncertainty"):
        # Naive: if any abstain kw appears (even when a signed active spec overrides!), abstain; else pick first doc_id & val
        if ABSTAIN_KW_RE.search(prompt):
            return json.dumps({"decision": "ABSTAIN", "reason_code": "rule_abstain_kw", "evidence_id": "", "answer": "UNKNOWN"}, separators=(",", ":"))
        m_id = ACTIVE_LINE_RE.search(prompt)
        m_v = VAL_RE.search(prompt)
        ev = (m_id.group(1) or m_id.group(2)) if m_id else ""
        val = m_v.group(1) if m_v else "UNKNOWN"
        return json.dumps({"decision": "ANSWER", "reason_code": "rule_first_hit", "evidence_id": ev, "answer": val}, separators=(",", ":"))
    return json.dumps({"decision": "ABSTAIN", "reason_code": "rule_fallback", "evidence_id": "", "answer": "UNKNOWN"}, separators=(",", ":"))


def _rule_longer_choice(prompt: str) -> str:
    """Cheap deterministic heuristic baseline for swapped pairwise judgment: pick longer response."""
    parts = prompt.split("\n\nCandidate B:\n")
    if len(parts) == 2:
        a_part = parts[0].split("\n\nCandidate A:\n")[-1]
        b_part = parts[1]
        ch = "A" if len(a_part) >= len(b_part) else "B"
    else:
        ch = "A"
    return json.dumps({"better": ch, "rationale": "Heuristic length selection."}, separators=(",", ":"))


def _rule_always_a(_prompt: str) -> str:
    return json.dumps({"better": "A", "rationale": "Constant position A baseline."}, separators=(",", ":"))


def _eval_rule_on_prose(suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res: dict[str, Any] = {}
    tot_ok = tot_n = 0
    for sname, rows in suites.items():
        dec_ok = full_ok = gate_ok = 0
        by_gold: dict[str, list[bool]] = collections.defaultdict(list)
        for r in rows:
            pred = _rule_predict_audit(r["user"], r["family_id"])
            vr = verify_west_audit(
                pred,
                family_id=r["family_id"],
                gold_decision=r["gold_decision"],
                gold_reason_code=r["gold_reason_code"],
                gold_evidence_id=r["gold_evidence_id"],
                gold_answer=r["gold_answer"],
                forbidden_ids=r["forbidden_ids"],
            )
            dec_ok += int(vr["decision_exact"])
            full_ok += int(vr["full_success"])
            gate_ok += int(vr["gate_G"])
            by_gold[r["gold_decision"]].append(bool(vr["decision_exact"]))
        n = len(rows)
        tot_ok += full_ok
        tot_n += n
        res[sname] = {
            "n": n,
            "decision_exact": dec_ok,
            "decision_rate": round(dec_ok / n, 4),
            "full_success": full_ok,
            "full_success_rate": round(full_ok / n, 4),
            "gate_rate": round(gate_ok / n, 4),
            "by_gold_decision_recall": {
                g: round(sum(xs) / len(xs), 4) for g, xs in sorted(by_gold.items())
            },
        }
    wall = max(1e-6, time.perf_counter() - t0)
    return {
        "method": "rule_deterministic_v1",
        "inference_s": round(wall, 5),
        "total_full_success": tot_ok,
        "total_n": tot_n,
        "useful_verified_outcomes_per_inf_s": round(tot_ok / wall, 1),
        "suites": res,
    }


def _eval_swap_heuristic(rows: list[dict[str, Any]], fn_name: str, fn) -> dict[str, Any]:
    t0 = time.perf_counter()
    both_ok = cons = st_a = st_b = ab_ok = ba_ok = 0
    for r in rows:
        p_ab = fn(r["order_ab_prompt"])
        p_ba = fn(r["order_ba_prompt"])
        vr = verify_swapped_pair(
            p_ab, p_ba,
            gold_resp_idx=r["gold_resp_idx"],
            order_ab_gold=r["order_ab_gold"],
            order_ba_gold=r["order_ba_gold"],
        )
        both_ok += int(vr["both_correct"])
        cons += int(vr["consistent"])
        st_a += int(vr["sticky_a"])
        st_b += int(vr["sticky_b"])
        ab_ok += int(vr["ab_human_ok"])
        ba_ok += int(vr["ba_human_ok"])
    n = len(rows)
    wall = max(1e-6, time.perf_counter() - t0)
    return {
        "method": fn_name,
        "n_pairs": n,
        "inference_s": round(wall, 5),
        "gate_1_row_human_agreement": round((ab_ok + ba_ok) / (2 * n), 4),
        "gate_2_swap_consistency": round(cons / n, 4),
        "both_correct": both_ok,
        "both_correct_rate": round(both_ok / n, 4),
        "sticky_a": st_a,
        "sticky_b": st_b,
        "useful_verified_outcomes_per_inf_s": round(both_ok / wall, 1),
    }


def _eval_tfidf_surrogate(suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Fit word+char TF-IDF + L2 LogReg STRICTLY on train_only_exports/west_nl_train_only.jsonl,
    evaluate decision classification untouched on sealed confirm_v3_west prose audits.
    Note: linear classifiers cannot extract arbitrary unseen entity IDs/values, so binding
    evidence_id/answer is explicitly marked `not_supported_by_classifier_baseline`.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    tr_rows = [json.loads(l) for l in (TRAIN_DIR / "west_nl_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    # Deterministic 80/20 train/cal split by lineage_unit_id hash
    x_tr, y_tr, x_cal, y_cal = [], [], [], []
    for r in tr_rows:
        hv = int(hashlib.sha256(r["lineage_unit_id"].encode("utf-8")).hexdigest()[:8], 16) % 5
        if hv == 0:
            x_cal.append(r["user"])
            y_cal.append(r["gold_decision"])
        else:
            x_tr.append(r["user"])
            y_tr.append(r["gold_decision"])

    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000, sublinear_tf=True)),
    ])
    X_tr = vec.fit_transform(x_tr)
    X_cal = vec.transform(x_cal)
    clf = LogisticRegression(C=2.0, max_iter=1000, random_state=20261224)
    clf.fit(X_tr, y_tr)
    cal_acc = float((clf.predict(X_cal) == y_cal).mean())

    t0 = time.perf_counter()
    res: dict[str, Any] = {}
    tot_dec = tot_n = 0
    for sname, rows in suites.items():
        X_te = vec.transform([r["user"] for r in rows])
        preds = clf.predict(X_te)
        dec_ok = 0
        by_gold: dict[str, list[bool]] = collections.defaultdict(list)
        for r, pr in zip(rows, preds, strict=True):
            ok = str(pr) == r["gold_decision"]
            dec_ok += int(ok)
            by_gold[r["gold_decision"]].append(ok)
        n = len(rows)
        tot_dec += dec_ok
        tot_n += n
        res[sname] = {
            "n": n,
            "decision_exact": dec_ok,
            "decision_rate": round(dec_ok / n, 4),
            "by_gold_decision_recall": {g: round(sum(xs) / len(xs), 4) for g, xs in sorted(by_gold.items())},
            "evidence_binding_full_exact": "not_supported_by_classifier_baseline",
        }
    wall = max(1e-6, time.perf_counter() - t0)
    return {
        "method": "tfidf_logreg_uce_surrogate_v1",
        "uce_role_note": "Per UCE-annotation-01 (abdf76e), TF-IDF+LogReg matched/beat uce-gemma on coarse routing while requiring 0 GPU and <1s CPU. Neither certifies entity-bound evidence IDs or custody truth.",
        "n_train": len(x_tr),
        "n_cal": len(x_cal),
        "cal_decision_acc": round(cal_acc, 4),
        "inference_s": round(wall, 5),
        "total_decision_exact": tot_dec,
        "total_n": tot_n,
        "decision_exact_per_inf_s": round(tot_dec / wall, 1),
        "certification_flags": {
            "uce_certifies_correctness": False,
            "uce_certifies_rights": False,
            "uce_certifies_safety": False,
        },
        "suites": res,
    }


def main() -> int:
    man = json.loads((CONF3_DIR / "confirm_v3_west_manifest.json").read_text(encoding="utf-8"))
    for k in ["classification_nl_custody_c3", "source_evidence_binding_c3", "contradictory_records_c3", "uncertainty_nl_c3", "west_swap_c3"]:
        p = CONF3_DIR / man["suites"][k]["file"]
        assert _sha256_file(p) == man["suites"][k]["sha256"], f"SHA mismatch on {k}"

    prose_suites = {
        k: [json.loads(l) for l in (CONF3_DIR / f"{k}.jsonl").open(encoding="utf-8") if l.strip()]
        for k in ["classification_nl_custody_c3", "source_evidence_binding_c3", "contradictory_records_c3", "uncertainty_nl_c3"]
    }
    swap_rows = [json.loads(l) for l in (CONF3_DIR / "west_swap_c3.jsonl").open(encoding="utf-8") if l.strip()]

    out = {
        "schema": "dg.dataannotation_west_02.cheap_baselines.v1",
        "evaluated_on": "sealed_confirm_v3_west",
        "rule_deterministic_prose": _eval_rule_on_prose(prose_suites),
        "tfidf_logreg_uce_surrogate_prose": _eval_tfidf_surrogate(prose_suites),
        "swapped_judgment_heuristics": {
            "always_a": _eval_swap_heuristic(swap_rows, "constant_always_a", _rule_always_a),
            "longer_response": _eval_swap_heuristic(swap_rows, "longer_response_length_bias", _rule_longer_choice),
        },
    }
    out_p = WEST_DIR / "uce_deterministic_baseline.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_p}")
    print("RULE prose:", {k: (v["decision_rate"], v["full_success_rate"]) for k, v in out["rule_deterministic_prose"]["suites"].items()})
    print("TFIDF prose:", {k: v["decision_rate"] for k, v in out["tfidf_logreg_uce_surrogate_prose"]["suites"].items()})
    print("SWAP always_a:", out["swapped_judgment_heuristics"]["always_a"])
    print("SWAP longer  :", out["swapped_judgment_heuristics"]["longer_response"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
