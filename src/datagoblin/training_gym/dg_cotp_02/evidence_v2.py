"""Claim-level evidence accounting for DG-COTP-03.

An observation may support a narrow claim only. This module checks joins and
scope declarations; it does not prove semantic entailment of arbitrary prose.
The independent reviewer must explicitly attest that mapping.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

SHA = re.compile(r"[0-9a-f]{64}")
STATUSES = {"supported", "refuted", "unresolved"}
EVIDENCE_TYPES = {"lean_kernel", "exact_finite", "symbolic", "empirical", "literature"}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess_claims(claims: list[dict], receipts: list[dict], artifact_root: Path) -> dict:
    """Fail closed on absent, stale, wrong-scope, or self-attested evidence.

    Receipts are supplied by an independent review workflow. This does not
    authenticate reviewers cryptographically or decide semantic entailment.
    """
    root = artifact_root.resolve()
    by_id = {}
    for receipt in receipts:
        rid = receipt["receipt_id"]
        if rid in by_id:
            raise ValueError("duplicate receipt")
        by_id[rid] = receipt
    seen = set()
    rows = []
    for claim in claims:
        cid = claim["claim_id"]
        if cid in seen:
            raise ValueError("duplicate claim")
        seen.add(cid)
        statement = claim["statement"]
        scope = claim["scope"]
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("empty statement")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("empty scope")
        claim_hash = digest({"statement": statement, "scope": scope})
        decisions = set()
        rejected = []
        for rid in claim.get("receipt_ids", []):
            r = by_id.get(rid)
            if r is None:
                rejected.append("missing:" + rid)
                continue
            kind = r.get("evidence_type")
            verdict = r.get("verdict")
            if (
                r.get("claim_sha256") != claim_hash
                or kind not in EVIDENCE_TYPES
                or verdict not in {"supported", "refuted"}
                or r.get("independent_review") is not True
                or not r.get("reviewer")
                or r.get("scope_match") is not True
                or not r.get("reviewer_note")
            ):
                rejected.append("invalid_join:" + rid)
                continue
            if verdict == "supported" and kind in {"exact_finite", "empirical"} and claim.get("universal") is True:
                rejected.append("finite_or_empirical_cannot_certify_universal:" + rid)
                continue
            artifact = (root / r.get("artifact_path", "")).resolve()
            sha = r.get("artifact_sha256", "")
            if (
                not artifact.is_relative_to(root)
                or not artifact.is_file()
                or not isinstance(sha, str)
                or SHA.fullmatch(sha) is None
                or file_digest(artifact) != sha
            ):
                rejected.append("artifact_mismatch:" + rid)
                continue
            decisions.add(verdict)
        status = next(iter(decisions)) if len(decisions) == 1 else "unresolved"
        rows.append({"claim_id": cid, "claim_sha256": claim_hash, "status": status,
                     "rejected_receipts": rejected, "conflicting_evidence": len(decisions) > 1})
    counts = {status: sum(r["status"] == status for r in rows) for status in sorted(STATUSES)}
    n = len(rows)
    resolved = counts["supported"] + counts["refuted"]
    return {"schema": "dg.cotp03.claim_audit.v1", "counts": counts, "claims": rows,
            "resolution_coverage": resolved / n if n else None,
            "supported_fraction_all_claims": counts["supported"] / n if n else None,
            "supported_fraction_resolved": counts["supported"] / resolved if resolved else None,
            "scope": "review-attested claim joins; completeness and reviewer trust are external"}


def audit_legacy(report_root: Path) -> dict:
    """Inspect archived manifests without promoting legacy observation counts to claims."""
    def load(rel):
        return json.loads((report_root / rel).read_text(encoding="utf-8"))

    summary = load("verified_results_and_lean/verified_observations_summary.json")
    evalmath = load("evalmath_audit_receipts.json")
    index = load("prints/INDEX.json")
    lean = []
    for path in sorted((report_root / "verified_results_and_lean").glob("*.lean")):
        rid = path.name.split("_")[0]
        text = path.read_text(encoding="utf-8")
        rec = load(f"prints/{rid}_verification_receipt.json")
        malformed = [h for h in rec.get("observation_hashes", [])
                     if not isinstance(h, str) or SHA.fullmatch(h) is None]
        lean.append({"root_id": rid, "source_sha256": file_digest(path),
                     "legacy_placeholder_hashes": malformed,
                     "candidate_label_present": bool(re.search(
                         r"(?i)unverified candidate|candidate only|not kernel[- ]verified|not kernel[- ]checked",
                         text)),
                     "status": "pending_exact_source_and_theorem_reaudit"})
    roots = {row["root_id"] for row in index}
    initial_rows = [r for r in summary if not str(r.get("observation_sha256", "")).startswith("lean-")]
    return {"schema": "dg.cotp03.legacy_audit.v1",
            "archived_prints": len(roots),
            "initial_exact_string_matches": sum(r.get("prediction_exact_match") is True for r in initial_rows),
            "initial_observations": len(initial_rows),
            "evalmath_receipts_declared": evalmath.get("receipt_count"),
            "evalmath_receipts_actual": len(evalmath["receipts"]),
            "legacy_lean_artifacts": lean,
            "claim_level_precision": None,
            "novel_verified_discoveries": None,
            "evidence": "archive inspection only; no proof replay"}
