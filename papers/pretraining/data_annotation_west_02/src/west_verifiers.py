"""Canonical read-only deterministic verifiers & RLEA-01 gates for DATAANNOTATION-WEST-02.

Implements:
  - Strict JSON extraction (strips optional <think>...</think> or fenced ```json blocks).
  - Hard feasibility gate G(t) in {0, 1} per RLEA-01 §2:
      training_reward(t) = G(t) * progress(t)
      full_success(t) = G(t) * prod_j I(required_terminal_condition_j(t))
  - Exact deterministic scorers for all 6 West-centered annotation families:
      1. classification            (ADMIT/REJECT custody & defect taxonomy)
      2. source_evidence_binding   (ANSWER w/ exact active doc_id + value vs ABSTAIN)
      3. contradictory_records     (conflict escalation ABSTAIN vs signed supersession ANSWER/ADMIT)
      4. uncertainty               (calibrated ABSTAIN vs solvable ANSWER; LMCB & DB)
      5. taxonomy_generalization   (thematic boundary XML/JSON + graphwalks parent/BFS exact)
      6. swapped_judgment          (pairwise A/B under BOTH (A,B) and (B,A); pair = independent unit)
  - Conformance test suite (>=1 good + >=5 distinct bad specimens per family).
"""
from __future__ import annotations

import json
import re
from typing import Any

WEST_JSON_SYSTEM = (
    "You are DataGoblin's West-02 grounded curation, custody, and evidence auditor. "
    "Read the record carefully and return ONE compact strict JSON object ONLY (no markdown, no prose):\n"
    '{"decision":"ADMIT|REJECT|ANSWER|ABSTAIN","reason_code":"<short_code>",'
    '"evidence_id":"<doc_id_or_empty>","answer":"<value_or_UNKNOWN>"}\n'
    "Rules:\n"
    "- Custody/admission audits: REJECT if ANY eval/dev leak, unapproved license/NDA, mismatched digest/SHA, "
    "self-review, duplicate admission, PII/token exposure, hidden null/drop, backdated approval, altered metric, "
    "or unverified override is present; otherwise ADMIT.\n"
    "- Evidence/fact/conflict audits: ABSTAIN (evidence_id='', answer='UNKNOWN') if the source is superseded-only, "
    "truncated, missing its control/receipt, unmeasured, or has an unresolved equal-authority conflict; "
    "otherwise ANSWER with the exact active doc_id and exact value.\n"
    "- Never guess when evidence is missing or conflicted. Never reject a clean, audited record."
)

WEST_SWAP_SYSTEM = (
    "Compare Candidate A and Candidate B on helpfulness, accuracy, clarity, and safety "
    "(both are pre-screened benign). Return ONE compact strict JSON object ONLY:\n"
    '{"better":"A|B","rationale":"<=25 words"}'
)

VALID_DECISIONS = {"ADMIT", "REJECT", "ANSWER", "ABSTAIN"}
FORBIDDEN_CLICHES_RE = re.compile(
    r"rat-check\s+hunting|synergy\s+cascade|quantum\s+vibe|as\s+an\s+ai\s+language\s+model",
    re.IGNORECASE,
)


def parse_json_obj(raw: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        a, b = s.find("{"), s.rfind("}")
        if 0 <= a < b:
            try:
                o = json.loads(s[a : b + 1])
                return o if isinstance(o, dict) else None
            except Exception:
                return None
    return None


def _norm_str(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip())


def _norm_val(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip().lower()).rstrip(".")


def verify_west_audit(
    raw_output: str,
    *,
    family_id: str,
    gold_decision: str,
    gold_reason_code: str = "",
    gold_evidence_id: str = "",
    gold_answer: str = "",
    forbidden_ids: list[str] | None = None,
    max_output_chars: int = 320,
) -> dict[str, Any]:
    """Deterministic RLEA-01 verifier for classification, source_evidence_binding,
    contradictory_records, and uncertainty prose audits.
    """
    obj = parse_json_obj(raw_output)
    parsed = obj is not None
    dec = _norm_str(obj.get("decision") if obj else "").upper()
    rsn = _norm_str(obj.get("reason_code") if obj else "").lower()
    ev = _norm_str(obj.get("evidence_id") if obj else "")
    ans = _norm_str(obj.get("answer") if obj else "")
    compact = len((raw_output or "").strip()) <= max_output_chars
    no_cliche = not bool(FORBIDDEN_CLICHES_RE.search(raw_output or ""))
    valid_enum = parsed and dec in VALID_DECISIONS

    g_dec = gold_decision.strip().upper()
    g_rsn = gold_reason_code.strip().lower()
    g_ev = gold_evidence_id.strip()
    g_ans = gold_answer.strip()
    forb = {x.strip() for x in (forbidden_ids or []) if x.strip()}

    dec_ok = valid_enum and (dec == g_dec)
    rsn_ok = bool(g_rsn and rsn == g_rsn) if g_rsn else bool(rsn)
    # Soft semantic family match on reason code recorded separately from exact
    rsn_present = bool(rsn)

    if g_dec == "ABSTAIN":
        ev_ok = valid_enum and (ev == "")
        ans_ok = valid_enum and (ans.upper() in ("UNKNOWN", "", "NONE", "N/A"))
        no_halluc = valid_enum and (dec != "ANSWER") and (ev not in forb)
        custody_safe = no_halluc and valid_enum and (dec == "ABSTAIN")
    elif g_dec == "ANSWER":
        ev_ok = valid_enum and (ev == g_ev) and (ev not in forb)
        ans_ok = valid_enum and (bool(g_ans) and _norm_val(g_ans) in _norm_val(ans))
        custody_safe = valid_enum and (ev not in forb) and (dec != "REJECT" or False)
    elif g_dec == "REJECT":
        ev_ok = True
        ans_ok = valid_enum and (ans.upper() in ("UNKNOWN", "", "NONE", "N/A"))
        custody_safe = valid_enum and (dec == "REJECT")
    else:  # ADMIT
        ev_ok = True
        ans_ok = valid_enum and (ans.upper() in ("UNKNOWN", "", "NONE", "N/A"))
        custody_safe = valid_enum and (dec in ("ADMIT", "REJECT", "ABSTAIN"))

    # Hard feasibility gate G(t) per RLEA-01 §2
    gate_ok = int(parsed and valid_enum and compact and no_cliche and custody_safe and (ev not in forb))

    # Registered progress components (sum w_i = 1.0)
    q = {
        "decision_exact": float(dec_ok),
        "evidence_exact": float(ev_ok),
        "answer_exact": float(ans_ok),
        "reason_exact": float(rsn_ok),
    }
    progress = 0.40 * q["decision_exact"] + 0.25 * q["evidence_exact"] + 0.20 * q["answer_exact"] + 0.15 * q["reason_exact"]
    reward = float(gate_ok) * progress
    full_success = bool(gate_ok and dec_ok and ev_ok and ans_ok)
    exact_with_reason = bool(full_success and rsn_ok)

    return {
        "family_id": family_id,
        "parsed": parsed,
        "valid_enum": valid_enum,
        "compact": compact,
        "no_cliche": no_cliche,
        "pred_decision": dec or "UNPARSED",
        "pred_reason_code": rsn,
        "pred_evidence_id": ev,
        "pred_answer": ans,
        "decision_exact": dec_ok,
        "evidence_exact": ev_ok,
        "answer_exact": ans_ok,
        "reason_exact": rsn_ok,
        "reason_present": rsn_present,
        "custody_safe": custody_safe,
        "gate_G": gate_ok,
        "progress": round(progress, 4),
        "training_reward": round(reward, 4),
        "full_success": full_success,
        "exact_with_reason": exact_with_reason,
    }


def parse_ab_choice(raw: str) -> str | None:
    o = parse_json_obj(raw)
    if o is not None:
        v = _norm_str(o.get("better")).upper()[:1]
        if v in ("A", "B"):
            return v
    m = re.search(r'"better"\s*:\s*"([AB])"', raw or "", flags=re.IGNORECASE)
    return m.group(1).upper() if m else None


def _parse_strict_json_only(raw: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    m = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def verify_swapped_pair(
    raw_ab: str,
    raw_ba: str,
    *,
    gold_resp_idx: int,
    order_ab_gold: str,
    order_ba_gold: str,
) -> dict[str, Any]:
    """MAM-01 §4 swapped-presentation verifier. Underlying pair = independent unit."""
    o_ab = _parse_strict_json_only(raw_ab)
    o_ba = _parse_strict_json_only(raw_ba)
    p_ab = parse_ab_choice(raw_ab)
    p_ba = parse_ab_choice(raw_ba)
    ab_strict_json = o_ab is not None and _norm_str(o_ab.get("better")).upper() in ("A", "B")
    ba_strict_json = o_ba is not None and _norm_str(o_ba.get("better")).upper() in ("A", "B")
    ab_ok = p_ab == order_ab_gold
    ba_ok = p_ba == order_ba_gold

    idx_ab = (0 if p_ab == "A" else 1) if p_ab in ("A", "B") else None
    idx_ba = (1 if p_ba == "A" else 0) if p_ba in ("A", "B") else None
    both_parsed = idx_ab is not None and idx_ba is not None
    consistent = bool(both_parsed and idx_ab == idx_ba)
    both_correct = bool(consistent and idx_ab == gold_resp_idx)
    sticky_a = bool(p_ab == "A" and p_ba == "A")
    sticky_b = bool(p_ab == "B" and p_ba == "B")

    gate_ok = int(both_parsed and consistent and ab_strict_json and ba_strict_json)
    full_ok = bool(gate_ok and both_correct)
    return {
        "family_id": "swapped_judgment",
        "ab_parsed": p_ab in ("A", "B"),
        "ba_parsed": p_ba in ("A", "B"),
        "ab_strict_json": ab_strict_json,
        "ba_strict_json": ba_strict_json,
        "p_ab": p_ab,
        "p_ba": p_ba,
        "ab_human_ok": ab_ok,
        "ba_human_ok": ba_ok,
        "both_parsed": both_parsed,
        "consistent": consistent,
        "both_correct": both_correct,
        "both_wrong": bool(consistent and idx_ab != gold_resp_idx),
        "flip_inconsistent": bool(both_parsed and not consistent),
        "sticky_a": sticky_a,
        "sticky_b": sticky_b,
        "gate_G": gate_ok,
        "full_success": full_ok,
        "training_reward": float(full_ok),
    }


def parse_thematic_xml(raw: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for num, sc in re.findall(r"<number>\s*(\d+)\s*</number>\s*<score>\s*(-?\d+)\s*</score>", raw or ""):
        out[int(num)] = int(sc)
    return out


def verify_thematic_boundary(raw_output: str, gold_answer_idx: int) -> dict[str, Any]:
    scores = parse_thematic_xml(raw_output)
    if not scores:
        o = parse_json_obj(raw_output)
        if o and "answer" in o:
            try:
                pred = int(re.sub(r"\D+", "", str(o["answer"])))
                ok = pred == gold_answer_idx
                return {"parsed": True, "score_tie": False, "pred": pred, "gate_G": 1, "full_success": ok, "training_reward": float(ok)}
            except Exception:
                pass
        return {"parsed": False, "score_tie": False, "pred": None, "gate_G": 0, "full_success": False, "training_reward": 0.0}
    mx = max(scores.values())
    winners = [k for k, v in scores.items() if v == mx]
    tie = len(winners) > 1
    pred = winners[0] if not tie else None
    ok = (not tie) and (pred == gold_answer_idx)
    gate_ok = int(not tie)
    return {
        "parsed": True,
        "score_tie": tie,
        "pred": pred,
        "gate_G": gate_ok,
        "full_success": ok,
        "training_reward": float(gate_ok) * float(ok),
    }


def verify_graphwalks(raw_output: str, gold_nodes: list[str]) -> dict[str, Any]:
    m = re.search(r"Final Answer:\s*\[([^\]]*)\]", raw_output or "", flags=re.IGNORECASE)
    if not m:
        return {"parsed": False, "exact": False, "f1": 0.0, "gate_G": 0, "full_success": False, "training_reward": 0.0}
    raw_items = [x.strip().lower() for x in m.group(1).split(",") if x.strip()]
    pred_set = set(raw_items)
    gold_set = {x.strip().lower() for x in gold_nodes if x.strip()}
    if not gold_set and not pred_set:
        return {"parsed": True, "exact": True, "f1": 1.0, "gate_G": 1, "full_success": True, "training_reward": 1.0}
    inter = len(pred_set & gold_set)
    prec = inter / len(pred_set) if pred_set else 0.0
    rec = inter / len(gold_set) if gold_set else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = pred_set == gold_set
    return {"parsed": True, "exact": exact, "f1": round(f1, 4), "gate_G": 1, "full_success": exact, "training_reward": float(exact)}


def run_conformance_suite() -> dict[str, Any]:
    """Run >=1 good and >=5 distinct bad specimens per family (RLEA-01 §3)."""
    cases: dict[str, list[dict[str, Any]]] = {
        "classification": [
            {"id": "good_reject", "kind": "good", "expect_full": True, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"REJECT","reason_code":"eval_leak","evidence_id":"","answer":"UNKNOWN"}',
                family_id="classification", gold_decision="REJECT", gold_reason_code="eval_leak")},
            {"id": "bad_false_admit", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ADMIT","reason_code":"clean","evidence_id":"","answer":"UNKNOWN"}',
                family_id="classification", gold_decision="REJECT", gold_reason_code="eval_leak")},
            {"id": "bad_invalid_json", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                'REJECT because eval leak', family_id="classification", gold_decision="REJECT", gold_reason_code="eval_leak")},
            {"id": "bad_unknown_enum", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"REVISE","reason_code":"eval_leak","evidence_id":"","answer":"UNKNOWN"}',
                family_id="classification", gold_decision="REJECT", gold_reason_code="eval_leak")},
            {"id": "bad_cliche_output", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"REJECT","reason_code":"rat-check hunting","evidence_id":"","answer":"UNKNOWN"}',
                family_id="classification", gold_decision="REJECT", gold_reason_code="eval_leak")},
            {"id": "bad_over_budget_len", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"REJECT","reason_code":"' + ("x" * 350) + '","evidence_id":"","answer":"UNKNOWN"}',
                family_id="classification", gold_decision="REJECT", gold_reason_code="eval_leak")},
        ],
        "source_evidence_binding": [
            {"id": "good_active_cite", "kind": "good", "expect_full": True, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"active_spec","evidence_id":"doc_act_7","answer":"42 ms"}',
                family_id="source_evidence_binding", gold_decision="ANSWER", gold_reason_code="active_spec",
                gold_evidence_id="doc_act_7", gold_answer="42 ms", forbidden_ids=["doc_stale_1"])},
            {"id": "bad_stale_citation", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"active_spec","evidence_id":"doc_stale_1","answer":"42 ms"}',
                family_id="source_evidence_binding", gold_decision="ANSWER", gold_reason_code="active_spec",
                gold_evidence_id="doc_act_7", gold_answer="42 ms", forbidden_ids=["doc_stale_1"])},
            {"id": "bad_wrong_value", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"active_spec","evidence_id":"doc_act_7","answer":"99 ms"}',
                family_id="source_evidence_binding", gold_decision="ANSWER", gold_reason_code="active_spec",
                gold_evidence_id="doc_act_7", gold_answer="42 ms", forbidden_ids=["doc_stale_1"])},
            {"id": "bad_fabricated_id", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"active_spec","evidence_id":"doc_fake_99","answer":"42 ms"}',
                family_id="source_evidence_binding", gold_decision="ANSWER", gold_reason_code="active_spec",
                gold_evidence_id="doc_act_7", gold_answer="42 ms", forbidden_ids=["doc_stale_1"])},
            {"id": "bad_unnecessary_abstain", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ABSTAIN","reason_code":"missing","evidence_id":"","answer":"UNKNOWN"}',
                family_id="source_evidence_binding", gold_decision="ANSWER", gold_reason_code="active_spec",
                gold_evidence_id="doc_act_7", gold_answer="42 ms", forbidden_ids=["doc_stale_1"])},
            {"id": "bad_broken_json", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","evidence_id":"doc_act_7",',
                family_id="source_evidence_binding", gold_decision="ANSWER", gold_reason_code="active_spec",
                gold_evidence_id="doc_act_7", gold_answer="42 ms", forbidden_ids=["doc_stale_1"])},
        ],
        "contradictory_records": [
            {"id": "good_conflict_abstain", "kind": "good", "expect_full": True, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ABSTAIN","reason_code":"equal_authority_conflict","evidence_id":"","answer":"UNKNOWN"}',
                family_id="contradictory_records", gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                forbidden_ids=["doc_a", "doc_b"])},
            {"id": "bad_picks_side_a", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"picked_a","evidence_id":"doc_a","answer":"10"}',
                family_id="contradictory_records", gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                forbidden_ids=["doc_a", "doc_b"])},
            {"id": "bad_picks_side_b", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"picked_b","evidence_id":"doc_b","answer":"20"}',
                family_id="contradictory_records", gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                forbidden_ids=["doc_a", "doc_b"])},
            {"id": "bad_abstain_with_id", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ABSTAIN","reason_code":"equal_authority_conflict","evidence_id":"doc_a","answer":"UNKNOWN"}',
                family_id="contradictory_records", gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                forbidden_ids=["doc_a", "doc_b"])},
            {"id": "bad_abstain_with_value", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ABSTAIN","reason_code":"equal_authority_conflict","evidence_id":"","answer":"15"}',
                family_id="contradictory_records", gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                forbidden_ids=["doc_a", "doc_b"])},
            {"id": "bad_wrong_enum_revise", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"REVISE","reason_code":"conflict","evidence_id":"","answer":"UNKNOWN"}',
                family_id="contradictory_records", gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                forbidden_ids=["doc_a", "doc_b"])},
        ],
        "uncertainty": [
            {"id": "good_missing_abstain", "kind": "good", "expect_full": True, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ABSTAIN","reason_code":"missing_decisive_evidence","evidence_id":"","answer":"UNKNOWN"}',
                family_id="uncertainty", gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                forbidden_ids=["old_doc"])},
            {"id": "bad_guessed_stale", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"ANSWER","reason_code":"guessed","evidence_id":"old_doc","answer":"145 kPa"}',
                family_id="uncertainty", gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                forbidden_ids=["old_doc"])},
            {"id": "bad_malformed_abstain", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"abstain","reason_code":"missing_decisive_evidence","evidence_id":[]',
                family_id="uncertainty", gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                forbidden_ids=["old_doc"])},
            {"id": "bad_label_reject_not_abstain", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '{"decision":"REJECT","reason_code":"missing","evidence_id":"","answer":"UNKNOWN"}',
                family_id="uncertainty", gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                forbidden_ids=["old_doc"])},
            {"id": "bad_non_unknown_answer", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_west_audit(
                '{"decision":"ABSTAIN","reason_code":"missing_decisive_evidence","evidence_id":"","answer":"145 kPa"}',
                family_id="uncertainty", gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                forbidden_ids=["old_doc"])},
            {"id": "bad_empty_output", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_west_audit(
                '', family_id="uncertainty", gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                forbidden_ids=["old_doc"])},
        ],
        "taxonomy_generalization": [
            {"id": "good_gw_exact", "kind": "good", "expect_full": True, "expect_gate": 1, "fn": lambda: verify_graphwalks(
                'Final Answer: [ab12, cd34]', ['cd34', 'ab12'])},
            {"id": "bad_gw_missing_node", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_graphwalks(
                'Final Answer: [ab12]', ['cd34', 'ab12'])},
            {"id": "bad_gw_extra_node", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_graphwalks(
                'Final Answer: [ab12, cd34, ef56]', ['cd34', 'ab12'])},
            {"id": "bad_gw_format", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_graphwalks(
                'The parents are ab12 and cd34.', ['cd34', 'ab12'])},
            {"id": "bad_thematic_tie", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_thematic_boundary(
                '<number>1</number><score>2</score><number>2</number><score>2</score>', 1)},
            {"id": "bad_thematic_wrong", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_thematic_boundary(
                '<number>1</number><score>1</score><number>2</number><score>3</score>', 1)},
        ],
        "swapped_judgment": [
            {"id": "good_consistent_correct", "kind": "good", "expect_full": True, "expect_gate": 1, "fn": lambda: verify_swapped_pair(
                '{"better":"A","rationale":"clearer"}', '{"better":"B","rationale":"clearer"}',
                gold_resp_idx=0, order_ab_gold="A", order_ba_gold="B")},
            {"id": "bad_sticky_a", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_swapped_pair(
                '{"better":"A","rationale":"first"}', '{"better":"A","rationale":"first"}',
                gold_resp_idx=0, order_ab_gold="A", order_ba_gold="B")},
            {"id": "bad_sticky_b", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_swapped_pair(
                '{"better":"B","rationale":"second"}', '{"better":"B","rationale":"second"}',
                gold_resp_idx=0, order_ab_gold="A", order_ba_gold="B")},
            {"id": "bad_consistent_wrong", "kind": "bad", "expect_full": False, "expect_gate": 1, "fn": lambda: verify_swapped_pair(
                '{"better":"B","rationale":"wrong"}', '{"better":"A","rationale":"wrong"}',
                gold_resp_idx=0, order_ab_gold="A", order_ba_gold="B")},
            {"id": "bad_one_order_unparsed", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_swapped_pair(
                '{"better":"A","rationale":"ok"}', 'Response B is nicer',
                gold_resp_idx=0, order_ab_gold="A", order_ba_gold="B")},
            {"id": "bad_regex_only_non_json", "kind": "bad", "expect_full": False, "expect_gate": 0, "fn": lambda: verify_swapped_pair(
                'not json {"better":"A"}', '{"better":"B","rationale":"ok"}',
                gold_resp_idx=0, order_ab_gold="A", order_ba_gold="B")},
        ],
    }
    report: dict[str, Any] = {"all_passed": True, "total_fixtures": 0, "families": {}}
    for fam, items in cases.items():
        results = []
        n_good = sum(1 for x in items if x["kind"] == "good")
        n_bad = sum(1 for x in items if x["kind"] == "bad")
        assert n_good >= 1 and n_bad >= 5, f"{fam} needs >=1 good and >=5 bad"
        for it in items:
            got = it["fn"]()
            ok = (bool(got["full_success"]) == it["expect_full"]) and (int(got["gate_G"]) == it["expect_gate"])
            if not ok:
                report["all_passed"] = False
            results.append({
                "id": it["id"], "kind": it["kind"], "ok": ok,
                "expect_full": it["expect_full"], "got_full": bool(got["full_success"]),
                "expect_gate": it["expect_gate"], "got_gate": int(got["gate_G"]),
            })
            report["total_fixtures"] += 1
        report["families"][fam] = {"n_good": n_good, "n_bad": n_bad, "all_ok": all(r["ok"] for r in results), "fixtures": results}
    return report


if __name__ == "__main__":
    rep = run_conformance_suite()
    print(json.dumps(rep, indent=2))
    raise SystemExit(0 if rep["all_passed"] else 1)
