"""Post-evidence research-taste candidates from independently anchored EvalMath reports.

A digest is not proof of authority. Only the host's train registry may construct
the registration object; never accept a registry from proposer output.
No lifecycle promotion, scalar reward, or access to evaluation splits.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

SCHEMA = "EvalMath/claim-verdicts/v1"
LANES = {
    "finite_teaching_set": {
        "CONSTRUCTIVE_WITNESS_VERIFIED": "preserve_and_reuse",
        "CONSTRUCTIVE_WITNESS_FAILED": "repair_witness",
    },
    "engineering_replay": {
        "ENGINEERING_SUCCESS": "preserve_and_reuse",
        "REPLAY_MISMATCH": "repair_replay",
    },
    "directional_pilot": {
        "HYPOTHESIS_UNSUPPORTED": "retire_or_redesign_contrast",
        "PILOT_ONLY": "improve_instrument_or_stop",
        "READY_FOR_CONFIRMATION": "independent_confirmation_review",
    },
    "unresolved": {
        "REPORTED_UNVERIFIED": "retrieve_and_replay",
        "UNTESTED": "design_test",
    },
}
CLAIM_KEYS = {"id", "kind", "statement", "scope", "verdict", "next_action", "evidence"}


@dataclass(frozen=True)
class TrainRegistration:
    """Supplied out of band by the corpus custodian, never read from the report."""

    report_sha256: str
    source_commit: str
    experiment_id: str
    lineage: str
    rights_basis: str
    split: str


def _text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def candidate_from_report(raw: bytes, registration: TrainRegistration) -> dict[str, Any]:
    """Return one grouped, post-evidence candidate for review, never a verified training row."""
    if registration.split != "train":
        raise ValueError("only explicitly registered train receipts are eligible")
    if not all(_text(v) for v in (registration.experiment_id, registration.lineage, registration.rights_basis)):
        raise ValueError("registration requires experiment, lineage and rights basis")
    if not re.fullmatch(r"[a-f0-9]{40}", registration.source_commit):
        raise ValueError("pinned source commit required")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != registration.report_sha256:
        raise ValueError("receipt bytes differ from independent registration")
    report = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("unsupported claim report")
    if report.get("experiment_id") != registration.experiment_id or report.get("authorization") != "NONE":
        raise ValueError("wrong experiment or unauthorized report")
    sources = report.get("source_sha256")
    if not isinstance(sources, dict) or not sources or not all(
        _text(k) and isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v) for k, v in sources.items()
    ):
        raise ValueError("source-hashed verifier receipt required")
    claims = report.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("nonempty claim array required")
    seen: set[str] = set()
    inputs, targets = [], []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != CLAIM_KEYS:
            raise ValueError("invalid claim fields")
        if not all(_text(claim[k]) for k in CLAIM_KEYS - {"evidence"}):
            raise ValueError("claim fields require text")
        cid, kind, verdict = claim["id"], claim["kind"], claim["verdict"]
        if cid in seen or LANES.get(kind, {}).get(verdict) != claim["next_action"]:
            raise ValueError("duplicate claim or verdict/action inconsistent with evidence lane")
        seen.add(cid)
        evidence = claim["evidence"]
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("claim-local evidence required")
        if kind == "directional_pilot":
            if evidence.get("equivalence_established") is not False or evidence.get("population_refuted") is not False:
                raise ValueError("directional pilot cannot certify equivalence or refutation")
            gate = evidence.get("preflight_decision")
            expected = "READY_FOR_CONFIRMATION" if verdict == "READY_FOR_CONFIRMATION" else "REDESIGN_OR_PILOT_ONLY"
            if gate != expected:
                raise ValueError("verdict conflicts with statistical preflight")
        inputs.append({k: claim[k] for k in ("id", "kind", "statement", "scope", "evidence")})
        targets.append({"id": cid, "verdict": verdict, "next_action": claim["next_action"]})
    packet = {"task": "Assign a scoped verdict and next action per claim after seeing evidence.", "claims": inputs}
    answer = {"claims": targets, "authorization": "NONE"}
    return {
        "schema_version": "clv01.research_taste_candidate.v1",
        "kind": "post_evidence_claim_review",
        "split": "train",
        "lineage": registration.lineage,
        "rights_basis": registration.rights_basis,
        "source_commit": registration.source_commit,
        "report_sha256": digest,
        "source_sha256": sources,
        "messages": [
            {"role": "user", "content": json.dumps(packet, sort_keys=True, allow_nan=False)},
            {"role": "assistant", "content": json.dumps(answer, sort_keys=True, allow_nan=False)},
        ],
        "auto_promote": False,
        "review_required": True,
        "policy_reward": None,
    }
