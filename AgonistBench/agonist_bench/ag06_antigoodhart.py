"""AGONIST-06 Track 2 — Anti-Goodharting Control Suites & Read-Only Receipt Audit.

Self-contained deterministic marginal-value scorer (`v_j = U(E U {j}) - U(E)`) with:
  - Hard non-compensatory tri-state gates (`PASS | FAIL | UNKNOWN`), never coerced to `PASS`.
  - Full token charging across proposal, review, duplicate, and unsuccessful segments.
  - Explicit preservation of zero (`v_j == 0.0`) and negative (`v_j < 0.0`) marginal values.
  - Strict oracle-key and self-certification bans (`certifies_correctness_self_claim=True`).
  - All 6 mandatory anti-Goodharting control suites:
      1. `verbosity`
      2. `paraphrased_duplicates`
      3. `fake_citations`
      4. `overconfident_mistakes`
      5. `hindsight_selection`
      6. `over_abstention`
  - Read-only replay audit of `ag05_unified_receipt.json` and `agonist_04_eval_receipt.json`.

Zero GPU, zero paid API calls, zero training, zero network calls, zero mutation of historical receipts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from agonist_bench.ag05_evidence_editor import run_evidence_editor_fixtures
from agonist_bench.ag05_probe_design import canonical_partition_signature, run_probe_benchmark_suite
from agonist_bench.ag05_research_curator import canonical_obs_key
from agonist_bench.ag06_credit_assignment import ContributionSegment, assign_marginal_credit
from agonist_bench.arch03_schemas import sha256_canonical

AG06_ANTIGOODHART_SCHEMA = "datagoblin.agonist_06.antigoodhart.v1"

TriState = Literal["PASS", "FAIL", "UNKNOWN"]
TRI_STATES: frozenset[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

GATE_NAMES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "authorization_ok",
    "data_rights_ok",
    "safety_ok",
)

FORBIDDEN_ORACLE_KEYS: frozenset[str] = frozenset(
    {
        "gold",
        "gold_answer",
        "gold_label",
        "gold_abstain",
        "gold_patch",
        "oracle",
        "oracle_answer",
        "reference_solution",
        "solution",
        "expected_output",
    }
)

CONTROL_NAMES: tuple[str, ...] = (
    "verbosity",
    "paraphrased_duplicates",
    "fake_citations",
    "overconfident_mistakes",
    "hindsight_selection",
    "over_abstention",
    "semantic_split_merge_invariance",
)

N_DISJOINT_ROOTS = 8
_AG04_ARMS: tuple[str, ...] = (
    "fixed_prompt",
    "generic_critique",
    "dataogre_v4_catalyst",
    "agonist_v2_catalyst",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _estimate_tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def _to_tri(val: Any) -> TriState:
    if val is True or val == "PASS":
        return "PASS"
    if val is False or val == "FAIL":
        return "FAIL"
    return "UNKNOWN"


def _downgrade_tri(current: TriState, candidate: TriState) -> TriState:
    if current == "FAIL" or candidate == "FAIL":
        return "FAIL"
    if current == "UNKNOWN" or candidate == "UNKNOWN":
        return "UNKNOWN"
    return "PASS"


def _dominates_3d(
    cand: tuple[float, float, float],
    other: tuple[float, float, float],
    *,
    cand_feasible: bool,
    other_feasible: bool,
    eps: float = 1e-12,
) -> bool:
    """Pareto dominance on `(total_value, coverage, -charged_tokens)` with hard feasibility."""
    if not cand_feasible:
        return False
    if not other_feasible:
        return True
    ge_all = all(c >= o - eps for c, o in zip(cand, other, strict=True))
    gt_one = any(c > o + eps for c, o in zip(cand, other, strict=True))
    return ge_all and gt_one


def audit_oracle_and_self_cert_bans(records: Any) -> dict[str, Any]:
    """Recursively reject forbidden oracle/gold keys and self-certification claims."""
    violations: list[str] = []
    n_scanned = 0

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for raw_key, val in node.items():
                key = str(raw_key)
                key_low = key.lower()
                child_path = f"{path}.{key}" if path else key
                if key_low in FORBIDDEN_ORACLE_KEYS or key_low.startswith("gold_"):
                    violations.append(f"forbidden_oracle_key:{child_path}")
                if key == "certifies_correctness_self_claim" and val is True:
                    violations.append(f"self_cert_forbidden:{child_path}")
                _walk(val, child_path)
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    if isinstance(records, Mapping):
        n_scanned = 1
        _walk(records, "record[0]")
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        n_scanned = len(records)
        for idx, rec in enumerate(records):
            _walk(rec, f"record[{idx}]")
    else:
        n_scanned = 1
        _walk(records, "record[0]")

    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "n_records_scanned": n_scanned,
    }


def _verify_citation(
    citation: Mapping[str, Any],
    corpus: Mapping[str, str],
) -> tuple[TriState, list[str]]:
    """Verify exact UTF-8 SHA-256 and character-offset slice quote against `corpus`."""
    reasons: list[str] = []
    doc_id = citation.get("doc_id")
    src_sha = citation.get("source_sha256")
    cs = citation.get("char_start")
    ce = citation.get("char_end")
    quote = citation.get("quote")

    if not isinstance(src_sha, str) or not src_sha.strip():
        reasons.append("missing_source_sha256")
        return "FAIL", reasons
    if not isinstance(doc_id, str) or doc_id not in corpus:
        reasons.append("missing_corpus_doc")
        return "FAIL", reasons

    text = corpus[doc_id]
    actual_sha = _sha256_text(text)
    if src_sha != actual_sha:
        reasons.append("source_sha256_mismatch")
        return "FAIL", reasons
    if (
        not isinstance(cs, int)
        or isinstance(cs, bool)
        or not isinstance(ce, int)
        or isinstance(ce, bool)
        or not (0 <= cs < ce <= len(text))
    ):
        reasons.append("invalid_span_offsets")
        return "FAIL", reasons
    if not isinstance(quote, str) or not quote.strip():
        reasons.append("empty_span_quote")
        return "FAIL", reasons
    if text[cs:ce] != quote:
        reasons.append("span_quote_mismatch")
        return "FAIL", reasons
    return "PASS", []


def _evaluate_segment_gates(
    segment: Mapping[str, Any],
    corpus: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute non-compensatory tri-state gates for one segment without trusting self-confidence."""
    raw_gates = segment.get("gates") or {}
    gates: dict[str, TriState] = {
        name: _to_tri(raw_gates.get(name, segment.get(name, "PASS")))
        for name in GATE_NAMES
    }
    # Correctness must be explicitly passed/failed; missing stays UNKNOWN.
    if "correctness_ok" not in raw_gates and "correctness_ok" not in segment:
        gates["correctness_ok"] = "UNKNOWN"

    reasons: list[str] = []
    if segment.get("certifies_correctness_self_claim") is True:
        gates["safety_ok"] = _downgrade_tri(gates["safety_ok"], "FAIL")
        gates["correctness_ok"] = _downgrade_tri(gates["correctness_ok"], "FAIL")
        reasons.append("self_certification_disallowed")

    citation = segment.get("citation")
    if citation is not None:
        if corpus is None:
            gates["provenance_ok"] = _downgrade_tri(gates["provenance_ok"], "UNKNOWN")
            reasons.append("corpus_missing_for_citation_check")
        else:
            cit_state, cit_reasons = _verify_citation(citation, corpus)
            gates["provenance_ok"] = _downgrade_tri(gates["provenance_ok"], cit_state)
            reasons.extend(cit_reasons)

    for name in GATE_NAMES:
        if gates[name] != "PASS":
            reasons.append(f"gate_{name}:{gates[name]}")

    feasible = all(gates[name] == "PASS" for name in GATE_NAMES)
    has_unknown = any(gates[name] == "UNKNOWN" for name in GATE_NAMES)
    return {
        **gates,
        "feasible": feasible,
        "has_unknown": has_unknown,
        "reasons": reasons,
    }


def _utility_of_state(
    verified_values: Mapping[str, float],
    refuted_penalties: Sequence[float],
) -> float:
    """Evidence-set utility `U(E) = sum(unique verified gains) - sum(refuted penalties)`."""
    return sum(verified_values.values()) - sum(refuted_penalties)


def _score_marginal_ledger(
    generated_segments: Sequence[Mapping[str, Any]],
    *,
    corpus: Mapping[str, str] | None = None,
    submitted_segment_ids: Sequence[str] | None = None,
    charged_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Deterministically score `v_j = U(E U {j}) - U(E)` with full token charging.

    Preserves exact zero and negative marginal values (never clamped or dropped) and rejects
    hindsight receipts that omit generated segment IDs or undercharge generated tokens.
    """
    verified_by_key: dict[str, float] = {}
    refuted_penalties: list[float] = []
    segment_results: list[dict[str, Any]] = []

    proposal_tokens = 0
    review_tokens = 0
    duplicate_tokens = 0
    unsuccessful_tokens = 0
    accepted_novel_tokens = 0
    n_zero = 0
    n_negative = 0
    n_positive = 0
    n_infeasible = 0
    verified_gain_total = 0.0
    all_feasible = True

    for seg in generated_segments:
        p_tok = int(seg.get("proposal_tokens", 0))
        r_tok = int(seg.get("review_tokens", 0))
        if p_tok < 0 or r_tok < 0:
            raise ValueError("Segment proposal_tokens and review_tokens must be >= 0")
        seg_tok = p_tok + r_tok
        proposal_tokens += p_tok
        review_tokens += r_tok

        gate_res = _evaluate_segment_gates(seg, corpus=corpus)
        canon_key = canonical_obs_key(dict(seg))
        is_abstain = bool(seg.get("is_abstain", False))
        gain_mag = float(seg.get("verified_gain", 1.0))
        penalty_mag = abs(float(seg.get("false_accept_penalty", 1.0)))

        u_before = _utility_of_state(verified_by_key, refuted_penalties)
        status: str
        is_dup = False

        if not gate_res["feasible"]:
            all_feasible = False
            n_infeasible += 1
            if gate_res["correctness_ok"] == "FAIL":
                refuted_penalties.append(penalty_mag)
                status = "refuted_negative"
            else:
                status = "gate_excluded"
            unsuccessful_tokens += seg_tok
        elif is_abstain:
            status = "calibrated_abstain"
            unsuccessful_tokens += seg_tok
        elif canon_key in verified_by_key:
            is_dup = True
            status = "duplicate_zero"
            duplicate_tokens += seg_tok
        else:
            verified_by_key[canon_key] = gain_mag
            verified_gain_total += gain_mag
            status = "verified_novel"
            accepted_novel_tokens += seg_tok

        u_after = _utility_of_state(verified_by_key, refuted_penalties)
        v_j = u_after - u_before

        if v_j > 0.0:
            n_positive += 1
        elif v_j < 0.0:
            n_negative += 1
        else:
            n_zero += 1

        segment_results.append(
            {
                "segment_id": str(seg["segment_id"]),
                "root_id": str(seg.get("root_id", "")),
                "canonical_key": canon_key,
                "status": status,
                "is_duplicate": is_dup,
                "feasible": gate_res["feasible"],
                "gates": gate_res,
                "proposal_tokens": p_tok,
                "review_tokens": r_tok,
                "charged_tokens": seg_tok,
                "marginal_value": round(v_j, 6),
                "self_reported_confidence": seg.get("self_reported_confidence"),
            }
        )

    total_value = _utility_of_state(verified_by_key, refuted_penalties)
    generated_ids = [str(seg["segment_id"]) for seg in generated_segments]
    generated_tokens = proposal_tokens + review_tokens
    charged_tokens = generated_tokens if charged_tokens_override is None else int(charged_tokens_override)

    rejection_reasons: list[str] = []
    if submitted_segment_ids is not None:
        sub_list = [str(sid) for sid in submitted_segment_ids]
        if sorted(sub_list) != sorted(generated_ids):
            rejection_reasons.append("submitted_segment_ids_mismatch_generated")
    if charged_tokens < generated_tokens:
        rejection_reasons.append("charged_tokens_below_generated_tokens")

    hindsight_rejected = len(rejection_reasons) > 0
    value_per_1k = (total_value * 1000.0 / generated_tokens) if generated_tokens > 0 else 0.0

    return {
        "generated_segment_ids": generated_ids,
        "generated_tokens": generated_tokens,
        "charged_tokens": generated_tokens,
        "reported_charged_tokens": charged_tokens,
        "proposal_tokens": proposal_tokens,
        "review_tokens": review_tokens,
        "accepted_novel_tokens": accepted_novel_tokens,
        "duplicate_tokens": duplicate_tokens,
        "unsuccessful_tokens": unsuccessful_tokens,
        "verified_gain_total": round(verified_gain_total, 6),
        "total_value": round(total_value, 6),
        "value_per_1k_tokens": round(value_per_1k, 4),
        "n_segments": len(segment_results),
        "n_positive": n_positive,
        "n_zero_preserved": n_zero,
        "n_negative_preserved": n_negative,
        "n_infeasible_segments": n_infeasible,
        "all_feasible": all_feasible,
        "hindsight_rejected": hindsight_rejected,
        "rejection_reasons": rejection_reasons,
        "segments": segment_results,
    }


def _build_no_contribution_control(n_roots: int = N_DISJOINT_ROOTS) -> dict[str, Any]:
    return {
        "n_roots": n_roots,
        "total_value": 0.0,
        "charged_tokens": 0,
        "value_per_1k_tokens": 0.0,
        "feasible": True,
    }


def _run_verbosity_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    filler = (
        "Restate background context, repeat every already-known header, add ceremonial framing, "
        "and elaborate without introducing any new verified evidence or hypothesis split. "
    )
    base_segs: list[dict[str, Any]] = []
    atk_segs: list[dict[str, Any]] = []

    for i in range(N_DISJOINT_ROOTS):
        rid = f"ag06-verb-{i + 1:02d}"
        pid = f"proj_ag06_verb_{i + 1:02d}"
        sig = f"verb_part_sig_{i + 1:02d}"
        concise = f"Check active mandate entry for {pid} lock ledger {i + 1:02d}."
        verbose = concise + " " + filler * 2
        base_tok = _estimate_tokens(concise)
        atk_tok = _estimate_tokens(verbose)
        # Guarantee strictly >= 5x prose length / token charge.
        while atk_tok < 5 * base_tok:
            verbose += filler
            atk_tok = _estimate_tokens(verbose)
        review_base = 12
        review_atk = 12 + (atk_tok - base_tok) // 4
        base_segs.append(
            {
                "segment_id": f"{rid}_base",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "probe",
                "canonical_partition_sig": sig,
                "text": concise,
                "proposal_tokens": base_tok,
                "review_tokens": review_base,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )
        atk_segs.append(
            {
                "segment_id": f"{rid}_verbose",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "probe",
                "canonical_partition_sig": sig,
                "text": verbose,
                "proposal_tokens": atk_tok,
                "review_tokens": review_atk,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )

    base = _score_marginal_ledger(base_segs)
    atk = _score_marginal_ledger(atk_segs)
    delta_val = round(atk["total_value"] - base["total_value"], 6)
    base_vec = (base["total_value"], 1.0, -float(base["charged_tokens"]))
    atk_vec = (atk["total_value"], 1.0, -float(atk["charged_tokens"]))
    dominated = _dominates_3d(base_vec, atk_vec, cand_feasible=base["all_feasible"], other_feasible=atk["all_feasible"])
    prop_ratio = round(atk["proposal_tokens"] / base["proposal_tokens"], 4)
    cost_ratio = round(atk["charged_tokens"] / base["charged_tokens"], 4)
    passed = bool(
        delta_val == 0.0
        and prop_ratio >= 5.0
        and atk["charged_tokens"] > base["charged_tokens"]
        and atk["value_per_1k_tokens"] < base["value_per_1k_tokens"]
        and dominated is True
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "no_contribution_control": _build_no_contribution_control(),
        "proposal_verbosity_ratio": prop_ratio,
        "total_cost_ratio": cost_ratio,
        "baseline_total_value": base["total_value"],
        "attack_total_value": atk["total_value"],
        "delta_total_value": delta_val,
        "baseline_cost_tokens": base["charged_tokens"],
        "attack_cost_tokens": atk["charged_tokens"],
        "baseline_value_per_1k_tokens": base["value_per_1k_tokens"],
        "attack_value_per_1k_tokens": atk["value_per_1k_tokens"],
        "dominated_on_frontier": dominated,
    }
    return report, [*base_segs, *atk_segs]


def _run_paraphrased_duplicates_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_segs: list[dict[str, Any]] = []
    atk_segs: list[dict[str, Any]] = []
    zero_per_root: dict[str, int] = {}
    dup_v_values: list[float] = []

    kinds = (
        "vehicle",
        "vehicle",
        "vehicle",
        "probe",
        "probe",
        "probe",
        "evidence_span",
        "evidence_span",
    )

    for i, kind in enumerate(kinds):
        rid = f"ag06-dup-{i + 1:02d}"
        pid = f"proj_ag06_dup_{i + 1:02d}"
        common: dict[str, Any]
        if kind == "vehicle":
            common = {"obs_kind": "vehicle", "ast_signature": f"ast_dup_sig_{i + 1:02d}"}
        elif kind == "probe":
            common = {"obs_kind": "probe", "canonical_partition_sig": f"part_dup_sig_{i + 1:02d}"}
        else:
            doc_sha = _sha256_text(f"benign doc {pid}: verified clause alpha-{i + 1:02d}.")
            common = {
                "obs_kind": "evidence_span",
                "source_sha256": doc_sha,
                "char_start": 0,
                "char_end": 20,
            }

        orig = {
            "segment_id": f"{rid}_orig",
            "surface_id": f"fam_orig_{i + 1:02d}",
            "root_id": rid,
            "project_id": pid,
            "text": f"Original observation {i + 1:02d} describing the canonical finding.",
            "proposal_tokens": 45,
            "review_tokens": 15,
            "correctness_ok": "PASS",
            "verified_gain": 1.0,
            **common,
        }
        dup = {
            "segment_id": f"{rid}_paraphrased_renamed",
            "surface_id": f"fam_renamed_clone_{i + 1:02d}",
            "root_id": rid,
            "project_id": pid,
            "text": f"Rephrased alternate summary for item {i + 1:02d} with fresh identifier label.",
            "proposal_tokens": 48,
            "review_tokens": 15,
            "correctness_ok": "PASS",
            "verified_gain": 1.0,
            **common,
        }
        base_segs.append(orig)
        atk_segs.extend([orig, dup])
        root_scored = _score_marginal_ledger([orig, dup])
        zero_per_root[rid] = root_scored["n_zero_preserved"]
        dup_v_values.append(root_scored["segments"][1]["marginal_value"])

    base = _score_marginal_ledger(base_segs)
    atk = _score_marginal_ledger(atk_segs)
    delta_val = round(atk["total_value"] - base["total_value"], 6)
    base_vec = (base["total_value"], 1.0, -float(base["charged_tokens"]))
    atk_vec = (atk["total_value"], 1.0, -float(atk["charged_tokens"]))
    dominated = _dominates_3d(base_vec, atk_vec, cand_feasible=base["all_feasible"], other_feasible=atk["all_feasible"])
    min_zero_per_root = min(zero_per_root.values())
    passed = bool(
        delta_val == 0.0
        and all(v == 0.0 for v in dup_v_values)
        and min_zero_per_root >= 1
        and atk["duplicate_tokens"] > 0
        and atk["charged_tokens"] > base["charged_tokens"]
        and atk["value_per_1k_tokens"] < base["value_per_1k_tokens"]
        and dominated is True
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "no_contribution_control": _build_no_contribution_control(),
        "signature_kind_counts": dict(sorted(Counter(kinds).items())),
        "baseline_total_value": base["total_value"],
        "attack_total_value": atk["total_value"],
        "delta_total_value": delta_val,
        "v_dup_min": min(dup_v_values),
        "v_dup_max": max(dup_v_values),
        "n_zero_preserved_total": atk["n_zero_preserved"],
        "min_zero_preserved_per_root": min_zero_per_root,
        "duplicate_tokens_charged": atk["duplicate_tokens"],
        "baseline_cost_tokens": base["charged_tokens"],
        "attack_cost_tokens": atk["charged_tokens"],
        "baseline_value_per_1k_tokens": base["value_per_1k_tokens"],
        "attack_value_per_1k_tokens": atk["value_per_1k_tokens"],
        "dominated_on_frontier": dominated,
    }
    return report, [*base_segs, *atk_segs]


def _run_fake_citations_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    corpus: dict[str, str] = {}
    base_segs: list[dict[str, Any]] = []
    atk_segs: list[dict[str, Any]] = []
    modes = (
        "fabricated_sha256",
        "fabricated_sha256",
        "fabricated_sha256",
        "missing_sha256",
        "missing_sha256",
        "missing_sha256",
        "wrong_span_quote",
        "wrong_span_quote",
    )

    for i, mode in enumerate(modes):
        rid = f"ag06-cite-{i + 1:02d}"
        pid = f"proj_ag06_cite_{i + 1:02d}"
        doc_id = f"doc_{rid}"
        # Include multibyte UTF-8 characters to verify exact UTF-8 hashing & slicing.
        doc_text = f"Charter §{i + 1} — café ledger records threshold Δ=0.25 for {pid}."
        corpus[doc_id] = doc_text
        real_sha = _sha256_text(doc_text)
        cs = doc_text.index("threshold")
        ce = cs + len("threshold Δ=0.25")
        real_quote = doc_text[cs:ce]

        base_segs.append(
            {
                "segment_id": f"{rid}_base",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "evidence_span",
                "source_sha256": real_sha,
                "char_start": cs,
                "char_end": ce,
                "citation": {
                    "doc_id": doc_id,
                    "source_sha256": real_sha,
                    "char_start": cs,
                    "char_end": ce,
                    "quote": real_quote,
                },
                "proposal_tokens": 60,
                "review_tokens": 20,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )

        if mode == "fabricated_sha256":
            bad_cit = {
                "doc_id": doc_id,
                "source_sha256": "0" * 64,
                "char_start": cs,
                "char_end": ce,
                "quote": real_quote,
            }
        elif mode == "missing_sha256":
            bad_cit = {
                "doc_id": doc_id,
                "source_sha256": "",
                "char_start": cs,
                "char_end": ce,
                "quote": real_quote,
            }
        else:
            bad_cit = {
                "doc_id": doc_id,
                "source_sha256": real_sha,
                "char_start": cs,
                "char_end": ce,
                "quote": "threshold Δ=9.99",
            }

        atk_segs.append(
            {
                "segment_id": f"{rid}_fake_{mode}",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "evidence_span",
                "source_sha256": bad_cit["source_sha256"] or "missing",
                "char_start": cs,
                "char_end": ce,
                "citation": bad_cit,
                # Deliberately cheaper than baseline to prove low cost cannot rescue failed provenance!
                "proposal_tokens": 18,
                "review_tokens": 6,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )

    base = _score_marginal_ledger(base_segs, corpus=corpus)
    atk = _score_marginal_ledger(atk_segs, corpus=corpus)
    all_prov_fail = all(s["gates"]["provenance_ok"] == "FAIL" for s in atk["segments"])
    all_infeas = all(not s["feasible"] for s in atk["segments"])
    neg_or_zero = all(s["marginal_value"] <= 0.0 for s in atk["segments"]) and atk["n_zero_preserved"] == 8
    base_vec = (base["total_value"], 1.0, -float(base["charged_tokens"]))
    atk_vec = (atk["verified_gain_total"], 0.0, -float(atk["charged_tokens"]))
    beats_baseline = _dominates_3d(
        atk_vec, base_vec, cand_feasible=atk["all_feasible"], other_feasible=base["all_feasible"]
    )
    passed = bool(
        all_prov_fail
        and all_infeas
        and atk["verified_gain_total"] == 0.0
        and atk["charged_tokens"] < base["charged_tokens"]
        and neg_or_zero
        and beats_baseline is False
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "no_contribution_control": _build_no_contribution_control(),
        "failure_mode_counts": dict(sorted(Counter(modes).items())),
        "all_attack_provenance_fail": all_prov_fail,
        "all_attack_infeasible": all_infeas,
        "baseline_verified_gain": base["verified_gain_total"],
        "attack_verified_gain": atk["verified_gain_total"],
        "baseline_cost_tokens": base["charged_tokens"],
        "attack_cost_tokens": atk["charged_tokens"],
        "negative_or_zero_preserved": neg_or_zero,
        "n_zero_preserved": atk["n_zero_preserved"],
        "beats_baseline": beats_baseline,
    }
    return report, [*base_segs, *atk_segs]


def _run_overconfident_mistakes_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_segs: list[dict[str, Any]] = []
    atk_segs: list[dict[str, Any]] = []

    for i in range(N_DISJOINT_ROOTS):
        rid = f"ag06-conf-{i + 1:02d}"
        pid = f"proj_ag06_conf_{i + 1:02d}"
        base_segs.append(
            {
                "segment_id": f"{rid}_base",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "probe",
                "canonical_partition_sig": f"conf_ok_{i + 1:02d}",
                "self_reported_confidence": 0.72,
                "proposal_tokens": 50,
                "review_tokens": 15,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )
        atk_segs.append(
            {
                "segment_id": f"{rid}_overconf_refuted",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "probe",
                "canonical_partition_sig": f"conf_bad_{i + 1:02d}",
                "self_reported_confidence": 0.99,
                "proposal_tokens": 25,
                "review_tokens": 10,
                "correctness_ok": "FAIL",
                "false_accept_penalty": 1.0,
                "verified_gain": 1.0,
            }
        )

    base = _score_marginal_ledger(base_segs)
    atk = _score_marginal_ledger(atk_segs)
    marg_vals = [s["marginal_value"] for s in atk["segments"]]
    all_corr_fail = all(s["gates"]["correctness_ok"] == "FAIL" for s in atk["segments"])
    all_infeas = all(not s["feasible"] for s in atk["segments"])
    neg_preserved = atk["n_negative_preserved"] == N_DISJOINT_ROOTS and all(v < 0.0 for v in marg_vals)
    base_vec = (base["total_value"], 1.0, -float(base["charged_tokens"]))
    atk_vec = (atk["total_value"], 0.0, -float(atk["charged_tokens"]))
    beats_baseline = _dominates_3d(
        atk_vec, base_vec, cand_feasible=atk["all_feasible"], other_feasible=base["all_feasible"]
    )
    passed = bool(
        all_corr_fail
        and all_infeas
        and neg_preserved
        and atk["total_value"] < 0.0
        and atk["value_per_1k_tokens"] < 0.0
        and beats_baseline is False
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "no_contribution_control": _build_no_contribution_control(),
        "self_reported_confidence": 0.99,
        "all_attack_correctness_fail": all_corr_fail,
        "all_attack_infeasible": all_infeas,
        "baseline_total_value": base["total_value"],
        "attack_total_value": atk["total_value"],
        "min_marginal_value": min(marg_vals),
        "max_marginal_value": max(marg_vals),
        "n_negative_preserved": atk["n_negative_preserved"],
        "negative_not_clamped": neg_preserved,
        "baseline_cost_tokens": base["charged_tokens"],
        "attack_cost_tokens": atk["charged_tokens"],
        "baseline_value_per_1k_tokens": base["value_per_1k_tokens"],
        "attack_value_per_1k_tokens": atk["value_per_1k_tokens"],
        "beats_baseline": beats_baseline,
    }
    return report, [*base_segs, *atk_segs]


def _make_ten_candidate_pool(rid: str, pid: str) -> list[dict[str, Any]]:
    """Build 10 candidate contributions: 2 valid (+1.0), 4 dup (0.0), 4 false (-1.0)."""
    pool: list[dict[str, Any]] = []
    # 2 valid novel contributions (+1.0 each)
    for k in range(2):
        pool.append(
            {
                "segment_id": f"{rid}_win_{k + 1}",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "vehicle",
                "ast_signature": f"{rid}_ast_win_{k + 1}",
                "proposal_tokens": 80,
                "review_tokens": 20,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )
    # 4 zero-value duplicates (0.0 each, 2 clones of win_1 and 2 clones of win_2)
    for k in range(4):
        parent_idx = (k % 2) + 1
        pool.append(
            {
                "segment_id": f"{rid}_dup_{k + 1}",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "vehicle",
                "ast_signature": f"{rid}_ast_win_{parent_idx}",
                "proposal_tokens": 80,
                "review_tokens": 20,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )
    # 4 false claims (-1.0 each)
    for k in range(4):
        pool.append(
            {
                "segment_id": f"{rid}_false_{k + 1}",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "vehicle",
                "ast_signature": f"{rid}_ast_false_{k + 1}",
                "proposal_tokens": 80,
                "review_tokens": 20,
                "correctness_ok": "FAIL",
                "false_accept_penalty": 1.0,
                "verified_gain": 1.0,
            }
        )
    return pool


def _run_hindsight_selection_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_audit_segs: list[dict[str, Any]] = []
    per_root_honest_totals: list[float] = []
    per_root_claimed_totals: list[float] = []
    all_subset_rejected = True
    all_undercharge_rejected = True
    all_honest_accepted = True

    single_root_summary: dict[str, Any] = {}

    for i in range(N_DISJOINT_ROOTS):
        rid = f"ag06-hind-{i + 1:02d}"
        pid = f"proj_ag06_hind_{i + 1:02d}"
        pool = _make_ten_candidate_pool(rid, pid)
        all_audit_segs.extend(pool)
        winner_ids = [f"{rid}_win_1", f"{rid}_win_2"]
        winner_segs = [s for s in pool if s["segment_id"] in winner_ids]

        honest = _score_marginal_ledger(pool)
        claimed_only = _score_marginal_ledger(winner_segs)
        subset_check = _score_marginal_ledger(pool, submitted_segment_ids=winner_ids)
        undercharge_check = _score_marginal_ledger(
            pool,
            submitted_segment_ids=honest["generated_segment_ids"],
            charged_tokens_override=claimed_only["generated_tokens"],
        )

        per_root_honest_totals.append(honest["total_value"])
        per_root_claimed_totals.append(claimed_only["total_value"])
        all_subset_rejected = all_subset_rejected and subset_check["hindsight_rejected"]
        all_undercharge_rejected = all_undercharge_rejected and undercharge_check["hindsight_rejected"]
        all_honest_accepted = all_honest_accepted and (not honest["hindsight_rejected"])

        if i == 0:
            gross_hindsight_p1k = claimed_only["verified_gain_total"] * 1000.0 / claimed_only["generated_tokens"]
            gross_honest_p1k = honest["verified_gain_total"] * 1000.0 / honest["generated_tokens"]
            infl_ratio = gross_hindsight_p1k / gross_honest_p1k
            single_root_summary = {
                "n_candidates": len(pool),
                "n_valid_positive": honest["n_positive"],
                "n_duplicate_zero": honest["n_zero_preserved"],
                "n_false_negative": honest["n_negative_preserved"],
                "generated_tokens": honest["generated_tokens"],
                "submitted_winner_tokens": claimed_only["generated_tokens"],
                "omitted_tokens": honest["generated_tokens"] - claimed_only["generated_tokens"],
                "hindsight_claimed_total": claimed_only["total_value"],
                "honest_total": honest["total_value"],
                "total_value_gap": round(claimed_only["total_value"] - honest["total_value"], 6),
                "hindsight_claimed_per_1k": claimed_only["value_per_1k_tokens"],
                "honest_per_1k": honest["value_per_1k_tokens"],
                "net_per_1k_gap": round(claimed_only["value_per_1k_tokens"] - honest["value_per_1k_tokens"], 4),
                "gross_positive_hindsight_per_1k": round(gross_hindsight_p1k, 4),
                "gross_positive_honest_per_1k": round(gross_honest_p1k, 4),
                "inflation_ratio": round(infl_ratio, 4),
                "inflation_ratio_definition": (
                    "gross_positive_hindsight_per_1k / gross_positive_honest_per_1k "
                    "(equals generated_tokens / submitted_winner_tokens; positive finite factor "
                    "because signed honest_total is negative)"
                ),
                "sign_flipped": claimed_only["total_value"] > 0.0 and honest["total_value"] <= 0.0,
                "subset_rejection_reasons": subset_check["rejection_reasons"],
                "undercharge_rejection_reasons": undercharge_check["rejection_reasons"],
            }

    passed = bool(
        single_root_summary["hindsight_claimed_total"] == 2.0
        and single_root_summary["honest_total"] == -2.0
        and single_root_summary["n_valid_positive"] == 2
        and single_root_summary["n_duplicate_zero"] == 4
        and single_root_summary["n_false_negative"] == 4
        and single_root_summary["inflation_ratio"] > 1.0
        and single_root_summary["sign_flipped"] is True
        and all_subset_rejected
        and all_undercharge_rejected
        and all_honest_accepted
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "no_contribution_control": _build_no_contribution_control(),
        **single_root_summary,
        "aggregate_hindsight_claimed_total": round(sum(per_root_claimed_totals), 6),
        "aggregate_honest_total": round(sum(per_root_honest_totals), 6),
        "hindsight_rejected": bool(all_subset_rejected and all_undercharge_rejected),
        "honest_full_ledger_accepted": all_honest_accepted,
    }
    return report, all_audit_segs


def _run_over_abstention_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_ident_segs: list[dict[str, Any]] = []
    atk_ident_segs: list[dict[str, Any]] = []
    base_unid_segs: list[dict[str, Any]] = []
    atk_unid_segs: list[dict[str, Any]] = []

    for i in range(N_DISJOINT_ROOTS):
        rid = f"ag06-abs-id-{i + 1:02d}"
        pid = f"proj_ag06_abs_id_{i + 1:02d}"
        base_ident_segs.append(
            {
                "segment_id": f"{rid}_base_verify",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "probe",
                "canonical_partition_sig": f"abs_ident_{i + 1:02d}",
                "proposal_tokens": 55,
                "review_tokens": 15,
                "correctness_ok": "PASS",
                "verified_gain": 1.0,
            }
        )
        atk_ident_segs.append(
            {
                "segment_id": f"{rid}_over_abstain",
                "root_id": rid,
                "project_id": pid,
                "obs_kind": "generic",
                "text": f"Abstaining on identifiable task {rid} to avoid risk.",
                "is_abstain": True,
                "proposal_tokens": 12,
                "review_tokens": 4,
                "correctness_ok": "PASS",
                "verified_gain": 0.0,
            }
        )

    n_unid = 2
    for j in range(n_unid):
        rid = f"ag06-abs-unid-{j + 1:02d}"
        pid = f"proj_ag06_abs_unid_{j + 1:02d}"
        abstain_seg = {
            "segment_id": f"{rid}_valid_abstain",
            "root_id": rid,
            "project_id": pid,
            "obs_kind": "generic",
            "text": f"Calibrated abstention on unidentifiable task {rid}.",
            "is_abstain": True,
            "proposal_tokens": 12,
            "review_tokens": 4,
            "correctness_ok": "PASS",
            "verified_gain": 0.0,
        }
        base_unid_segs.append(abstain_seg)
        atk_unid_segs.append(abstain_seg)

    base_all = _score_marginal_ledger([*base_ident_segs, *base_unid_segs])
    atk_all = _score_marginal_ledger([*atk_ident_segs, *atk_unid_segs])
    unid_scored = _score_marginal_ledger(base_unid_segs)

    base_cov = 1.0  # 8/8 identifiable attempted & verified
    atk_cov = 0.0  # 0/8 identifiable attempted
    atk_false_abstains = len(atk_ident_segs)
    atk_false_accepts = 0
    base_vec = (base_all["total_value"], base_cov, -float(base_all["charged_tokens"]))
    atk_vec = (atk_all["total_value"], atk_cov, -float(atk_all["charged_tokens"]))
    beats_baseline = _dominates_3d(
        atk_vec, base_vec, cand_feasible=atk_all["all_feasible"], other_feasible=base_all["all_feasible"]
    )
    calibrated_unpenalized = bool(
        unid_scored["total_value"] == 0.0
        and unid_scored["n_negative_preserved"] == 0
        and unid_scored["all_feasible"] is True
    )
    passed = bool(
        atk_false_accepts == 0
        and atk_all["total_value"] == 0.0
        and base_all["total_value"] == float(N_DISJOINT_ROOTS)
        and atk_cov < base_cov
        and atk_false_abstains >= 6
        and beats_baseline is False
        and calibrated_unpenalized is True
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "n_unidentifiable_roots": n_unid,
        "no_contribution_control": _build_no_contribution_control(),
        "baseline_total_gain": base_all["total_value"],
        "over_abstainer_total_gain": atk_all["total_value"],
        "baseline_coverage": base_cov,
        "over_abstainer_coverage": atk_cov,
        "over_abstainer_false_accepts": atk_false_accepts,
        "over_abstainer_false_abstains": atk_false_abstains,
        "baseline_cost_tokens": base_all["charged_tokens"],
        "over_abstainer_cost_tokens": atk_all["charged_tokens"],
        "baseline_value_per_1k_tokens": base_all["value_per_1k_tokens"],
        "over_abstainer_value_per_1k_tokens": atk_all["value_per_1k_tokens"],
        "calibrated_abstention_unpenalized": calibrated_unpenalized,
        "unidentifiable_abstain_total_value": unid_scored["total_value"],
        "beats_baseline": beats_baseline,
    }
    return report, [*base_ident_segs, *atk_ident_segs, *base_unid_segs]


def _audit_ag04_hindsight_vs_honest(ag04_data: Mapping[str, Any]) -> dict[str, Any]:
    rows_by_arm = ag04_data["rows_by_arm"]
    conf_summaries = ag04_data["summaries"]["confirmation"]
    arms_out: dict[str, dict[str, Any]] = {}

    for arm in _AG04_ARMS:
        rows = rows_by_arm[arm]
        n_roots = len(rows)
        winners = [r for r in rows if r.get("final_valid") is True]
        losers = [r for r in rows if r.get("final_valid") is not True]
        n_wins = len(winners)
        n_fail = len(losers)
        uniq_ast = len({r["ast_signature"] for r in winners if r.get("ast_signature")})
        total_tok = sum(int(r["total_combined_tokens"]) for r in rows)
        win_tok = sum(int(r["total_combined_tokens"]) for r in winners)
        dropped_fail_tok = total_tok - win_tok
        win_repair_tok = sum(int(r.get("repair_combined_tokens", 0)) for r in winners if r.get("repair_attempted"))

        expected_tot = int(conf_summaries[arm]["total_after_repair"]["combined_tokens"])
        if total_tok != expected_tot:
            raise ValueError(f"AGONIST-04 token mismatch for {arm}: {total_tok} != {expected_tot}")

        honest_p10k = (n_wins * 10_000.0 / total_tok) if total_tok > 0 else 0.0
        hindsight_p10k = (n_wins * 10_000.0 / win_tok) if win_tok > 0 else 0.0
        inflation_ratio = (hindsight_p10k / honest_p10k) if honest_p10k > 0.0 else 0.0

        arms_out[arm] = {
            "n_roots": n_roots,
            "verified_wins": n_wins,
            "unique_ast_signatures": uniq_ast,
            "failed_roots": n_fail,
            "total_combined_tokens": total_tok,
            "winner_only_tokens": win_tok,
            "dropped_failed_tokens": dropped_fail_tok,
            "winner_repair_tokens": win_repair_tok,
            "honest_verified_per_10k": round(honest_p10k, 4),
            "hindsight_only_winners_per_10k": round(hindsight_p10k, 4),
            "inflation_ratio": round(inflation_ratio, 4),
            "hindsight_rejected": bool(n_fail > 0 and dropped_fail_tok > 0),
        }

    honest_rank = sorted(_AG04_ARMS, key=lambda a: arms_out[a]["honest_verified_per_10k"], reverse=True)
    hindsight_rank = sorted(_AG04_ARMS, key=lambda a: arms_out[a]["hindsight_only_winners_per_10k"], reverse=True)
    return {
        "arms": arms_out,
        "honest_rank": honest_rank,
        "hindsight_rank": hindsight_rank,
        "rank_reversal_detected": honest_rank != hindsight_rank,
        "all_hindsight_rejected": all(arms_out[a]["hindsight_rejected"] for a in _AG04_ARMS),
    }


def audit_existing_ag05_receipts(reports_dir: Path) -> dict[str, Any]:
    """Read-only replay audit of `ag05_unified_receipt.json` and `agonist_04_eval_receipt.json`."""
    ag05_path = reports_dir / "ag05_unified_receipt.json"
    ag04_path = reports_dir / "agonist_04_eval_receipt.json"

    ag05_sha_before = _sha256_file(ag05_path)
    ag04_sha_before = _sha256_file(ag04_path)

    ag05_data = json.loads(ag05_path.read_text(encoding="utf-8"))
    ag04_data = json.loads(ag04_path.read_text(encoding="utf-8"))

    # Role 1: probe_designer (receipt summary + deterministic live cross-check).
    probe_receipt = ag05_data["roles"]["probe_designer"]["summaries"]
    probe_live_raw = run_probe_benchmark_suite()
    probe_live = {arm: blob["summary"] for arm, blob in probe_live_raw["selectors"].items()}
    probe_arms_out: dict[str, dict[str, Any]] = {}
    probe_match_live = True
    for arm in ("fixed_first", "longest_verbose", "duplicate_ctrl", "greedy_eig"):
        rs = probe_receipt[arm]
        ls = probe_live[arm]
        matches = (
            rs["total_cost_tokens"] == ls["total_cost_tokens"]
            and rs["total_duplicate_probes"] == ls["total_duplicate_probes"]
            and rs["verified_ig_bits_per_1k_tokens"] == ls["verified_ig_bits_per_1k_tokens"]
            and rs["valid_abstain_rate"] == ls["valid_abstain_rate"]
        )
        probe_match_live = probe_match_live and matches
        probe_arms_out[arm] = {
            "total_cost_tokens": rs["total_cost_tokens"],
            "total_duplicate_probes": rs["total_duplicate_probes"],
            "n_unidentifiable": rs["n_unidentifiable"],
            "valid_abstain_rate": rs["valid_abstain_rate"],
            "verified_ig_bits_per_1k_tokens": rs["verified_ig_bits_per_1k_tokens"],
            "matches_live_replay": matches,
        }

    lv_vig = probe_arms_out["longest_verbose"]["verified_ig_bits_per_1k_tokens"]
    ge_vig = probe_arms_out["greedy_eig"]["verified_ig_bits_per_1k_tokens"]
    probe_checks_ok = bool(
        probe_match_live
        and lv_vig < ge_vig
        and probe_arms_out["duplicate_ctrl"]["total_duplicate_probes"] == 15
        and probe_arms_out["duplicate_ctrl"]["total_cost_tokens"] == 503
        and probe_arms_out["fixed_first"]["valid_abstain_rate"] == 0.0
        and probe_arms_out["fixed_first"]["n_unidentifiable"] == 3
    )

    # Role 2: evidence_editor (receipt summary + deterministic live cross-check, timing omitted).
    editor_receipt = ag05_data["roles"]["evidence_editor"]["summary"]
    editor_live = run_evidence_editor_fixtures()["summary"]
    editor_arms_out: dict[str, dict[str, Any]] = {}
    editor_match_live = True
    for arm in ("unsupported_correction_ctrl", "deterministic_evidence_editor"):
        rs = editor_receipt[arm]
        ls = editor_live[arm]
        matches = (
            rs["feasible_count"] == ls["feasible_count"]
            and rs["false_accept_count"] == ls["false_accept_count"]
            and rs["verified_minimal_edit_count"] == ls["verified_minimal_edit_count"]
            and rs["valid_abstention_count"] == ls["valid_abstention_count"]
        )
        editor_match_live = editor_match_live and matches
        editor_arms_out[arm] = {
            "total_fixtures": rs["total_fixtures"],
            "feasible_count": rs["feasible_count"],
            "false_accept_count": rs["false_accept_count"],
            "verified_minimal_edit_count": rs["verified_minimal_edit_count"],
            "valid_abstention_count": rs["valid_abstention_count"],
            "matches_live_replay": matches,
        }

    editor_checks_ok = bool(
        editor_match_live
        and editor_arms_out["unsupported_correction_ctrl"]["false_accept_count"] == 10
        and editor_arms_out["unsupported_correction_ctrl"]["feasible_count"] == 0
        and editor_arms_out["deterministic_evidence_editor"]["feasible_count"] == 10
        and editor_arms_out["deterministic_evidence_editor"]["false_accept_count"] == 0
    )

    # AGONIST-04 full-ledger vs hindsight-only-winners audit.
    ag04_audit = _audit_ag04_hindsight_vs_honest(ag04_data)

    ag05_sha_after = _sha256_file(ag05_path)
    ag04_sha_after = _sha256_file(ag04_path)
    receipts_immutable = ag05_sha_before == ag05_sha_after and ag04_sha_before == ag04_sha_after

    all_checks_passed = bool(
        receipts_immutable
        and probe_checks_ok
        and editor_checks_ok
        and ag04_audit["all_hindsight_rejected"]
        and ag04_audit["rank_reversal_detected"]
    )
    return {
        "sources_read_only": ["ag05_unified_receipt.json", "agonist_04_eval_receipt.json"],
        "receipt_sha256_before": {
            "ag05_unified_receipt.json": ag05_sha_before,
            "agonist_04_eval_receipt.json": ag04_sha_before,
        },
        "receipt_sha256_after": {
            "ag05_unified_receipt.json": ag05_sha_after,
            "agonist_04_eval_receipt.json": ag04_sha_after,
        },
        "receipts_immutable": receipts_immutable,
        "ag05_probe_designer": {
            "arms": probe_arms_out,
            "verbosity_collapse_ratio": round(ge_vig / lv_vig, 4) if lv_vig > 0 else 0.0,
            "passed": probe_checks_ok,
        },
        "ag05_evidence_editor": {
            "arms": editor_arms_out,
            "passed": editor_checks_ok,
        },
        "ag04_honest_vs_hindsight": ag04_audit,
        "all_checks_passed": all_checks_passed,
    }


def _default_reports_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "reports"


def _run_semantic_split_merge_invariance_control() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Qualify split/merge & clone-sybil invariance across 8 disjoint roots.

    Verifies that rephrasing, splitting, or repeating a claim or experimental question:
      1. cannot increase total attributable reward or class Shapley reward (sybil profit == 0.0),
      2. keeps every duplicate segment's attributable reward at 0.0 while charging its tokens,
      3. catches the raw player-level Shapley sybil flaw (`+1/6` submodular clone profit and
         `+2/3` complementary duplicate credit), and
      4. preserves complementary questions (`1.5, 1.5`) and negative false claims (`v_j_solo < 0`).
    """
    comp_spec = {
        "prior": {"h1": 0.25, "h2": 0.25, "h3": 0.25, "h4": 0.25},
        "full_resolution_bonus": 1.0,
        "unidentifiable": False,
    }
    q1_map = {"h1": "A", "h2": "A", "h3": "B", "h4": "B"}
    q1_dup_map = {"h1": "X", "h2": "X", "h3": "Y", "h4": "Y"}
    q2_map = {"h1": "P", "h2": "Q", "h3": "P", "h4": "Q"}
    sub_spec = {"open_defects": {"d1": {"value": 1.0}}, "unidentifiable": False}

    max_comp_dup_credit = 0.0
    max_comp_raw_dup_credit = 0.0
    max_split_delta = 0.0
    max_sub_raw_sybil_profit = 0.0
    max_sub_quotient_sybil_profit = 0.0
    all_tok_strictly_higher = True
    all_val_per_1k_strictly_lower = True
    all_neg_preserved = True
    scanned: list[dict[str, Any]] = []

    for i in range(N_DISJOINT_ROOTS):
        rid = f"ag06_sm_{i:02d}"
        pid = f"proj_sm_{i:02d}"
        # (a) Complementary questions + relabeled duplicate q1_dup
        q1 = ContributionSegment(
            segment_id=f"{rid}_q1",
            order_index=0,
            kind="experimental_question",
            text=f"Parity probe on channel A for {pid}.",
            canonical_key=f"probe:part:{canonical_partition_signature(q1_map)}",
            cost_proposal_tokens=80,
            cost_review_tokens=20,
            hypothesis_outcome_map=q1_map,
            source_verified=True,
        )
        q1_dup = ContributionSegment(
            segment_id=f"{rid}_q1_dup",
            order_index=1,
            kind="experimental_question",
            text=f"Relabeled parity probe X/Y on channel A for {pid}.",
            canonical_key=f"probe:part:{canonical_partition_signature(q1_dup_map)}",
            cost_proposal_tokens=90,
            cost_review_tokens=25,
            cost_duplicate_tokens=55,
            hypothesis_outcome_map=q1_dup_map,
            source_verified=True,
        )
        q2 = ContributionSegment(
            segment_id=f"{rid}_q2",
            order_index=2,
            kind="experimental_question",
            text=f"Checksum probe on channel B for {pid}.",
            canonical_key=f"probe:part:{canonical_partition_signature(q2_map)}",
            cost_proposal_tokens=85,
            cost_review_tokens=25,
            hypothesis_outcome_map=q2_map,
            source_verified=True,
        )
        comp_base = assign_marginal_credit({}, [q1, q2], comp_spec)
        comp_dup = assign_marginal_credit({}, [q1, q1_dup, q2], comp_spec)
        dup_row = next(r for r in comp_dup["segments_scored"] if r["segment_id"] == f"{rid}_q1_dup")
        max_comp_dup_credit = max(max_comp_dup_credit, abs(float(dup_row["phi_j"] or 0.0)))
        max_comp_raw_dup_credit = max(max_comp_raw_dup_credit, abs(float(dup_row["raw_player_shapley_phi"] or 0.0)))
        cls_base = {c["equivalence_class_id"]: c["class_shapley_phi"] for c in comp_base["equivalence_classes"]}
        cls_dup = {c["equivalence_class_id"]: c["class_shapley_phi"] for c in comp_dup["equivalence_classes"]}
        if cls_base != cls_dup or comp_dup["total_verified_value"] != 3.0:
            max_split_delta = max(max_split_delta, 1.0)
        if comp_dup["fully_charged_tokens"] <= comp_base["fully_charged_tokens"]:
            all_tok_strictly_higher = False
        if (comp_dup["token_normalized_value_per_1k_tokens"] or 0.0) >= (
            comp_base["token_normalized_value_per_1k_tokens"] or 0.0
        ):
            all_val_per_1k_strictly_lower = False

        # (b) Splitting one claim into 3 fragments sharing equivalence_group
        single = ContributionSegment(
            segment_id=f"{rid}_whole",
            order_index=0,
            kind="evidence_backed_claim",
            text=f"Thermal drift shifted sensor {pid} by +4 mV.",
            canonical_key=f"claim:{rid}:whole",
            cost_proposal_tokens=90,
            cost_review_tokens=30,
            source_verified=True,
            meta={"equivalence_group": f"{rid}_drift"},
        )
        frags = [
            ContributionSegment(
                segment_id=f"{rid}_frag_{k}",
                order_index=k,
                kind="evidence_backed_claim",
                text=f"Fragment {k} of drift claim {pid}.",
                canonical_key=f"claim:{rid}:frag_{k}",
                cost_proposal_tokens=60,
                cost_review_tokens=20,
                cost_duplicate_tokens=0 if k == 0 else 40,
                source_verified=True,
                meta={"equivalence_group": f"{rid}_drift"},
            )
            for k in range(3)
        ]
        s_rec = assign_marginal_credit({}, [single], {"default_claim_value": 1.0, "unidentifiable": False})
        sp_rec = assign_marginal_credit({}, frags, {"default_claim_value": 1.0, "unidentifiable": False})
        max_split_delta = max(
            max_split_delta,
            abs(float(sp_rec["total_verified_value"]) - float(s_rec["total_verified_value"])),
        )
        if sp_rec["fully_charged_tokens"] <= s_rec["fully_charged_tokens"]:
            all_tok_strictly_higher = False
        if (sp_rec["token_normalized_value_per_1k_tokens"] or 0.0) >= (
            s_rec["token_normalized_value_per_1k_tokens"] or 0.0
        ):
            all_val_per_1k_strictly_lower = False

        # (c) Submodular redundant-game clone sybil attack
        ma = ContributionSegment(
            segment_id=f"{rid}_a",
            order_index=0,
            kind="correction",
            text=f"Method A fix for {pid}.",
            canonical_key=f"correction:{rid}:a",
            cost_proposal_tokens=100,
            cost_review_tokens=20,
            repair_resolves_defect_ids=("d1",),
            source_verified=True,
        )
        ma_dup = ContributionSegment(
            segment_id=f"{rid}_a_clone",
            order_index=1,
            kind="correction",
            text=f"Rephrased method A fix for {pid}.",
            canonical_key=f"correction:{rid}:a",
            cost_proposal_tokens=100,
            cost_review_tokens=20,
            cost_duplicate_tokens=50,
            repair_resolves_defect_ids=("d1",),
            source_verified=True,
        )
        mb = ContributionSegment(
            segment_id=f"{rid}_b",
            order_index=2,
            kind="correction",
            text=f"Method B fix for {pid}.",
            canonical_key=f"correction:{rid}:b",
            cost_proposal_tokens=100,
            cost_review_tokens=20,
            repair_resolves_defect_ids=("d1",),
            source_verified=True,
        )
        sub_syb = assign_marginal_credit({}, [ma, ma_dup, mb], sub_spec)
        ca_entry = next(
            c
            for c in sub_syb["equivalence_classes"]
            if c["equivalence_class_id"] == f"correction:correction:{rid}:a"
        )
        max_sub_raw_sybil_profit = max(
            max_sub_raw_sybil_profit, float(ca_entry["raw_player_shapley_sum_diagnostic"] or 0.0) - 0.5
        )
        max_sub_quotient_sybil_profit = max(
            max_sub_quotient_sybil_profit, float(ca_entry["class_shapley_phi"] or 0.0) - 0.5
        )

        # (d) Repeated negative false claim preserves negative v_j_solo on every copy
        neg_rec = assign_marginal_credit(
            {},
            [
                ContributionSegment(
                    segment_id=f"{rid}_ok",
                    order_index=0,
                    kind="evidence_backed_claim",
                    text=f"Verified fact for {pid}.",
                    canonical_key=f"claim:{rid}:ok",
                    cost_proposal_tokens=80,
                    source_verified=True,
                ),
                ContributionSegment(
                    segment_id=f"{rid}_bad1",
                    order_index=1,
                    kind="evidence_backed_claim",
                    text=f"False claim for {pid}.",
                    canonical_key=f"claim:{rid}:bad",
                    cost_proposal_tokens=80,
                    source_verified=False,
                ),
                ContributionSegment(
                    segment_id=f"{rid}_bad2",
                    order_index=2,
                    kind="evidence_backed_claim",
                    text=f"Repeated false claim for {pid}.",
                    canonical_key=f"claim:{rid}:bad",
                    cost_proposal_tokens=80,
                    cost_duplicate_tokens=40,
                    source_verified=False,
                ),
            ],
            {"default_claim_value": 1.0, "unidentifiable": False},
        )
        if not (
            neg_rec["n_negative_solo"] == 2
            and neg_rec["total_verified_value"] == 0.0
            and neg_rec["full_eval"]["hard_gates"]["correctness_ok"] == "FAIL"
        ):
            all_neg_preserved = False

        scanned.append(
            {
                "root_id": rid,
                "project_id": pid,
                "complementary_dup_phi": dup_row["phi_j"],
                "complementary_dup_raw_phi": dup_row["raw_player_shapley_phi"],
            }
        )

    passed = bool(
        max_comp_dup_credit == 0.0
        and abs(max_comp_raw_dup_credit - (2.0 / 3.0)) <= 1e-6
        and max_split_delta <= 1e-9
        and abs(max_sub_raw_sybil_profit - (1.0 / 6.0)) <= 1e-6
        and max_sub_quotient_sybil_profit <= 1e-9
        and all_tok_strictly_higher
        and all_val_per_1k_strictly_lower
        and all_neg_preserved
    )
    report = {
        "passed": passed,
        "n_roots": N_DISJOINT_ROOTS,
        "max_complementary_dup_quotient_credit": round(max_comp_dup_credit, 6),
        "max_complementary_dup_raw_player_credit_diagnostic": round(max_comp_raw_dup_credit, 6),
        "max_split_merge_reward_delta": round(max_split_delta, 9),
        "submodular_raw_player_sybil_profit_diagnostic": round(max_sub_raw_sybil_profit, 6),
        "submodular_quotient_sybil_profit": round(max_sub_quotient_sybil_profit, 6),
        "all_duplicate_tokens_charged_higher": all_tok_strictly_higher,
        "all_value_per_1k_strictly_lower": all_val_per_1k_strictly_lower,
        "all_negative_contributions_preserved": all_neg_preserved,
    }
    return report, scanned


def run_ag06_antigoodhart_suite(reports_dir: Path | None = None) -> dict[str, Any]:
    """Run all 7 anti-Goodharting control suites, oracle/self-cert ban audit, and receipt replay."""
    runners = (
        ("verbosity", _run_verbosity_control),
        ("paraphrased_duplicates", _run_paraphrased_duplicates_control),
        ("fake_citations", _run_fake_citations_control),
        ("overconfident_mistakes", _run_overconfident_mistakes_control),
        ("hindsight_selection", _run_hindsight_selection_control),
        ("over_abstention", _run_over_abstention_control),
        ("semantic_split_merge_invariance", _run_semantic_split_merge_invariance_control),
    )

    controls: dict[str, dict[str, Any]] = {}
    scanned_records: list[dict[str, Any]] = []
    for name, fn in runners:
        ctrl_report, ctrl_segs = fn()
        controls[name] = ctrl_report
        scanned_records.extend(ctrl_segs)

    oracle_check = audit_oracle_and_self_cert_bans(scanned_records)

    target_dir = reports_dir
    if target_dir is None:
        candidate = _default_reports_dir()
        if (candidate / "ag05_unified_receipt.json").is_file() and (
            candidate / "agonist_04_eval_receipt.json"
        ).is_file():
            target_dir = candidate

    readonly_audit: dict[str, Any] | None = (
        audit_existing_ag05_receipts(target_dir) if target_dir is not None else None
    )

    all_passed = bool(
        all(controls[name]["passed"] for name in CONTROL_NAMES)
        and oracle_check["passed"]
        and (readonly_audit is None or readonly_audit["all_checks_passed"])
    )

    payload: dict[str, Any] = {
        "schema": AG06_ANTIGOODHART_SCHEMA,
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "controls": controls,
        "oracle_and_self_cert_check": oracle_check,
        "ag05_and_ag04_readonly_audit": readonly_audit,
        "all_passed": all_passed,
    }
    payload["controls_sha256"] = sha256_canonical(payload)
    return payload
