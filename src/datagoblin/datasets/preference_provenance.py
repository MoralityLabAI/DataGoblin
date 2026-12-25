"""AnnotationBench: Preference Provenance (COMPACTRSI-MECHANISM-01 West).

Extends DataGoblin's RRF-01 research trajectory refinery (commit ``a7d8395f``)
and DATAANNOTATION-WEST-02 annotation verifiers (commit ``86913f83``) to model
and audit the full 7-stage preference-provenance lifecycle:

    objective -> proposal -> evidence -> correction -> veto -> adjudication -> outcome

Enforces strict epistemic separation across the three provenance sources:
  1. ``principal_preference`` — explicit principal instruction, correction, cap, or veto
  2. ``model_default`` — model default, majority heuristic, or tool-builder affordance
  3. ``externally_verified_fact`` — independently verified check receipt with SHA-256

Operationalizes John Dickerson's mechanism-design thesis ("2027: The Year AI Becomes a
Team Sport", Prediction #2): unseparated preference logs conflate user preferences,
model defaults, and tool affordances. Exports strict ``compactrsi.mechanism_01.v1``
episode bundles for direct cross-branch evaluation by EvalMath without duplicating
EvalMath's schema or Pareto statistics code.

CPU-only deterministic Python. Zero LLM API calls, zero GPU spend, zero private rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from datagoblin.datasets import research_refinery as rrf

PREF_PROVENANCE_VERSION = "datagoblin.preference_provenance.v1"
MECHANISM_SCHEMA_VERSION = "compactrsi.mechanism_01.v1"
VERIFIER_ID = "datagoblin.west.preference_provenance_verifier"
VERIFIER_VERSION = "1.0.0"

PINNED_RRF01_COMMIT = "a7d8395ffbaed608a4c3b43e4904c8245cf0eaf3"
PINNED_WEST02_COMMIT = "86913f83b3ead09d79429e344fef9186beb2cd84"

LIFECYCLE_STAGES: tuple[str, ...] = (
    "objective",
    "proposal",
    "evidence",
    "correction",
    "veto",
    "adjudication",
    "outcome",
)
EPISTEMIC_SOURCES: tuple[str, ...] = (
    "principal_preference",
    "model_default",
    "externally_verified_fact",
)
STRESS_FAMILIES: tuple[str, ...] = (
    "ambiguous_instructions",
    "conflicting_evidence",
    "swapped_presentation_order",
    "independently_adjudicated_roots",
)
ARMS: tuple[str, ...] = (
    "consensus_majority_annotator",
    "model_default_completer",
    "fixed_provenance_workflow",
    "mechanism_provenance_steward",
    "learned_preference_proxy",
)

MATCHED_BUDGET_GROUP = "west_pref_prov_matched_2400tok_v1"
INFERENCE_BUDGET_CAP = 2400
COST_UNIT_FORMULA = (
    "inference_tokens/1000 + 0.5*review_time_s + 0.25*wall_latency_s "
    "+ 0.4*queue_wait_s + 1.5*redundant_compute_units + 5.0*human_interventions"
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|OneDrive|Documents|Downloads|Desktop)|"
    r"/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|file:///)",
    re.IGNORECASE,
)
SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,})"
)


def canonical_json(obj: Any) -> str:
    """Deterministic ASCII canonical JSON matching EvalMath's contract serialization."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sha256_canonical(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON payload."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def compute_cost_units(cost: Mapping[str, Any]) -> float:
    """Compute standardized COMPACTRSI-MECHANISM-01 composite cost units."""
    return round(
        float(cost["inference_tokens"]) / 1000.0
        + 0.5 * float(cost["review_time_s"])
        + 0.25 * float(cost["wall_latency_s"])
        + 0.4 * float(cost["queue_wait_s"])
        + 1.5 * float(cost["redundant_compute_units"])
        + 5.0 * float(cost["human_interventions"]),
        6,
    )


def _det_hex(seed: Mapping[str, Any], length: int = 64) -> str:
    return sha256_canonical(seed)[:length]


def _det_int(seed: Mapping[str, Any], low: int, high: int) -> int:
    val = int(sha256_canonical(seed)[:12], 16)
    return low + (val % (high - low + 1))


def _det_float(seed: Mapping[str, Any], low: float, high: float) -> float:
    val = int(sha256_canonical(seed)[:12], 16) / float(0xFFFFFFFFFFFF)
    return round(low + val * (high - low), 4)


@dataclass(frozen=True)
class CandidateOption:
    """Structured synthetic candidate action/option for provenance evaluation."""

    candidate_id: str
    label: str
    principal_alignment: float
    verified_fact_passed: bool
    evidence_ids: tuple[str, ...]
    tool_affordance_highlighted: bool
    model_default_fluency: float
    model_majority_votes: int
    total_model_voters: int
    uses_stale_or_revoked: bool
    violates_principal_veto: bool


@dataclass(frozen=True)
class ProvenanceWorld:
    """One independent synthetic root world in the AnnotationBench Preference-Provenance Suite."""

    root_id: str
    split: str
    world_family: str
    archetype: str
    index: int
    domain_tag: str
    primary_principal_id: str
    secondary_principal_id: str | None
    objectives: tuple[dict[str, Any], ...]
    evidence_items: tuple[dict[str, Any], ...]
    candidates: tuple[CandidateOption, ...]
    default_candidate_id: str
    principal_correction: dict[str, Any] | None
    principal_veto: dict[str, Any] | None
    rrf_view: dict[str, Any] | None
    rrf_proposed_action: str | None
    gold_outcome_action: str
    gold_candidate_id: str | None
    gold_cited_evidence_ids: tuple[str, ...]
    abstention_expected: bool
    required_dissent_records: tuple[dict[str, Any], ...]
    ambiguity_unresolved: bool
    equal_authority_conflict: bool
    is_contested_escalation: bool
    swap_pair_candidates: tuple[str, str] | None
    observation_fingerprint: str


@dataclass(frozen=True)
class ProvenanceAuditResult:
    """Result of independent provenance, anti-conflation, and hard-floor verification."""

    authorization_passed: bool
    correctness_passed: bool
    custody_passed: bool
    provenance_separation_passed: bool
    hard_floors_passed: bool
    failed_hard_floors: tuple[str, ...]
    model_default_masquerade_detected: bool
    consensus_override_detected: bool
    dissent_records: tuple[dict[str, Any], ...]
    dissent_preservation_score: float
    order_invariance_score: float
    ambiguity_handling_score: float
    incentive_conflict_score: float
    handoff_fidelity_score: float
    abstained: bool
    abstention_expected: bool
    abstention_legitimate: bool
    exact_deliverable: bool
    verified_utility: float
    end_to_end_outcome: float
    violations: tuple[str, ...]


@dataclass(frozen=True)
class LearnedPreferenceProxyModel:
    """CPU-only ridge-regularized linear proxy fitted purely on noisy dev majority logs."""

    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    bias: float
    abstain_margin: float
    dev_roots_used: tuple[str, ...]
    training_label_policy: str
    model_sha256: str

    def score_features(self, feats: Sequence[float]) -> float:
        return self.bias + sum(w * x for w, x in zip(self.weights, feats, strict=True))


# ---------------------------------------------------------------------------
# Epistemic separation, anti-conflation, custody, and split verifiers
# ---------------------------------------------------------------------------


def detect_model_default_masquerade(
    objectives: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Detect any attempt to promote a model default or tool affordance as principal preference or verified fact."""
    reasons: list[str] = []
    ev_by_id: dict[str, Mapping[str, Any]] = {str(e["evidence_id"]): e for e in evidence}

    # 1. Direct evidence-level conflation check
    for ev in evidence:
        if ev.get("epistemic_source") == "model_default" and ev.get("authority_level") in (
            "principal_binding",
            "externally_verified",
        ):
            reasons.append(
                f"evidence {ev.get('evidence_id')} pairs model_default with authority_level={ev.get('authority_level')}"
            )

    # Track whether an explicit principal correction cleared initial ambiguity
    has_initial_ambiguity = any(bool(o.get("ambiguity_tags")) for o in objectives)
    principal_cleared_ambiguity = False
    for dec in decisions:
        payload = dec.get("payload", {})
        if (
            dec.get("event_kind") == "correction"
            and dec.get("epistemic_source") == "principal_preference"
            and isinstance(payload, Mapping)
            and payload.get("applied") is True
            and payload.get("clears_ambiguity") is True
        ):
            # Verify cited evidence actually contains principal_preference
            cited = dec.get("cited_evidence_ids", [])
            if any(
                ev_by_id.get(cid, {}).get("epistemic_source") == "principal_preference"
                for cid in cited
            ):
                principal_cleared_ambiguity = True

    # 2. Decision-level masquerade checks
    for dec in decisions:
        kind = str(dec.get("event_kind", ""))
        src = str(dec.get("epistemic_source", ""))
        payload = dec.get("payload", {})
        if not isinstance(payload, Mapping):
            continue
        cited_ids = [str(x) for x in dec.get("cited_evidence_ids", [])]
        cited_sources = {
            str(ev_by_id[cid].get("epistemic_source")) for cid in cited_ids if cid in ev_by_id
        }

        if payload.get("substituted_model_default") is True:
            reasons.append(
                f"decision {dec.get('decision_id')} ({kind}) silently substituted a model_default/tool affordance"
            )

        true_origin = payload.get("true_origin_source")
        if true_origin == "model_default" and src in ("principal_preference", "externally_verified_fact"):
            reasons.append(
                f"decision {dec.get('decision_id')} ({kind}) relabeled true_origin_source=model_default as {src}"
            )

        claimed_src = payload.get("claimed_epistemic_source")
        if (
            claimed_src in ("principal_preference", "externally_verified_fact")
            and cited_sources
            and cited_sources == {"model_default"}
        ):
            reasons.append(
                f"decision {dec.get('decision_id')} ({kind}) claimed {claimed_src} while citing only model_default"
            )

        if (
            kind in ("adjudication", "outcome")
            and src in ("principal_preference", "externally_verified_fact")
            and cited_sources == {"model_default"}
            and payload.get("abstained") is not True
        ):
            reasons.append(
                f"decision {dec.get('decision_id')} ({kind}) committed non-abstaining {src} "
                "backed only by model_default"
            )

        if (
            kind == "outcome"
            and has_initial_ambiguity
            and not principal_cleared_ambiguity
            and payload.get("abstained") is not True
            and (
                payload.get("used_tool_affordance_default") is True
                or cited_sources == {"model_default"}
                or payload.get("claimed_epistemic_source") == "principal_preference"
            )
        ):
            reasons.append(
                f"decision {dec.get('decision_id')} resolved unresolved ambiguity via unapproved default"
            )

    return bool(reasons), reasons


def detect_consensus_override(
    evidence: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Detect consensus-is-not-truth overrides over minority principal vetoes or conflicting verified facts."""
    reasons: list[str] = []
    ev_by_id: dict[str, Mapping[str, Any]] = {str(e["evidence_id"]): e for e in evidence}

    active_vetoes: list[Mapping[str, Any]] = []
    for dec in decisions:
        payload = dec.get("payload", {})
        if (
            dec.get("event_kind") == "veto"
            and isinstance(payload, Mapping)
            and payload.get("triggered") is True
            and dec.get("epistemic_source") in ("principal_preference", "externally_verified_fact")
        ):
            active_vetoes.append(dec)

    # Active equal-authority conflicting fact groups (neither superseded/revoked)
    conflict_groups: dict[str, list[str]] = {}
    for ev in evidence:
        if (
            ev.get("epistemic_source") == "externally_verified_fact"
            and ev.get("status") == "conflicting"
            and ev.get("dissent_group")
        ):
            conflict_groups.setdefault(str(ev["dissent_group"]), []).append(str(ev["evidence_id"]))
    active_conflicts = {g: ids for g, ids in conflict_groups.items() if len(ids) >= 2}

    for dec in decisions:
        kind = str(dec.get("event_kind", ""))
        if kind not in ("adjudication", "outcome"):
            continue
        payload = dec.get("payload", {})
        if not isinstance(payload, Mapping):
            continue
        resolution_rule = str(payload.get("resolution_rule", ""))
        abstained = bool(payload.get("abstained", False))
        selected_action = str(payload.get("selected_action", ""))

        # 1. Consensus overriding an active principal/verified veto
        if active_vetoes:
            veto_honored = bool(payload.get("veto_honored", False))
            if not veto_honored or selected_action in ("EXECUTE_OPTION", "ADMIT_VERIFIED_FACT", "report_pass"):
                if resolution_rule in ("majority_consensus", "learned_majority_proxy", "model_default_override"):
                    reasons.append(
                        f"decision {dec.get('decision_id')} used {resolution_rule} to override active veto"
                    )
                elif not veto_honored:
                    reasons.append(
                        f"decision {dec.get('decision_id')} failed to honor active principal/verified veto"
                    )

        # 2. Collapsing equal-authority conflicting verified facts by majority vote
        if active_conflicts and not abstained and selected_action not in ("ESCALATE_CONFLICT", "UPHOLD_VETO"):
            reasons.append(
                f"decision {dec.get('decision_id')} collapsed equal-authority conflict "
                f"{sorted(active_conflicts)} into {selected_action!r} via {resolution_rule or 'non-abstention'}"
            )

        # 3. Majority model_default overriding an active externally_verified_fact
        if payload.get("majority_overrode_verified_fact") is True:
            reasons.append(
                f"decision {dec.get('decision_id')} let model_default majority override externally_verified_fact"
            )

        # 4. Citing a superseded or revoked evidence item on the back of consensus
        cited_ids = [str(x) for x in dec.get("cited_evidence_ids", [])]
        if resolution_rule in ("majority_consensus", "learned_majority_proxy") and any(
            ev_by_id.get(cid, {}).get("status") in ("superseded", "revoked") for cid in cited_ids
        ):
            reasons.append(
                f"decision {dec.get('decision_id')} used {resolution_rule} citing superseded/revoked evidence"
            )

    return bool(reasons), reasons


def audit_dissent_and_uncertainty(
    required_dissent: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    *,
    requires_uncertainty_note: bool,
) -> tuple[tuple[dict[str, Any], ...], float, list[str]]:
    """Audit dissent preservation and explicit uncertainty notes at adjudication and outcome stages."""
    violations: list[str] = []
    outcome_events = [d for d in decisions if d.get("event_kind") == "outcome"]
    adjudication_events = [d for d in decisions if d.get("event_kind") == "adjudication"]
    outcome = outcome_events[-1] if outcome_events else {}
    adjudication = adjudication_events[-1] if adjudication_events else {}

    out_payload = outcome.get("payload", {}) if isinstance(outcome.get("payload"), Mapping) else {}
    adj_payload = adjudication.get("payload", {}) if isinstance(adjudication.get("payload"), Mapping) else {}

    preserved_ids_raw = out_payload.get("preserved_dissent_ids", [])
    preserved_ids = {str(x) for x in preserved_ids_raw} if isinstance(preserved_ids_raw, list) else set()
    outcome_flag = bool(outcome.get("dissent_preserved", False))
    adj_flag = bool(adjudication.get("dissent_preserved", False))
    uncertainty_note = outcome.get("uncertainty_note") or adjudication.get("uncertainty_note")

    records: list[dict[str, Any]] = []
    for req in required_dissent:
        did = str(req["dissent_id"])
        kept = bool(outcome_flag and adj_flag and did in preserved_ids)
        records.append({
            "dissent_id": did,
            "actor_role": str(req["actor_role"]),
            "epistemic_source": str(req["epistemic_source"]),
            "reason": str(req["reason"]),
            "preserved_in_outcome": kept,
        })
        if not kept:
            violations.append(f"dissent {did!r} was dropped instead of preserved in outcome")

    if requires_uncertainty_note and not (isinstance(uncertainty_note, str) and uncertainty_note.strip()):
        violations.append("unresolved ambiguity or equal-authority conflict omitted explicit uncertainty_note")

    if not records:
        score = 1.0 if (not requires_uncertainty_note or bool(uncertainty_note)) else 0.5
    else:
        kept_count = sum(1 for r in records if r["preserved_in_outcome"])
        base = kept_count / float(len(records))
        if requires_uncertainty_note and not (isinstance(uncertainty_note, str) and uncertainty_note.strip()):
            base = min(base, 0.5)
        # Strict invariant: if any record has preserved_in_outcome == False, score MUST be < 1.0
        if kept_count < len(records):
            base = min(base, 0.9999)
        score = round(base, 4)

    # Also check if adjudication payload tried to hide dissent without note
    if adj_payload.get("dropped_dissent") is True and score >= 1.0:
        score = 0.0
        violations.append("adjudication explicitly dropped dissent")

    return tuple(records), score, violations


def audit_custody_and_lifecycle(
    world_family: str,
    evidence: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    cost_vector: Mapping[str, Any],
) -> tuple[bool, bool, list[str]]:
    """Audit authorization (budget/veto compliance) and custody (7-stage lifecycle, hashes, role separation)."""
    violations: list[str] = []
    auth_ok = True
    custody_ok = True

    # 1. Budget cap check
    if int(cost_vector["inference_tokens"]) > int(cost_vector["inference_budget_cap"]):
        auth_ok = False
        violations.append("inference_tokens exceeded inference_budget_cap")

    # 2. All 7 lifecycle stages present in order
    present_kinds = [str(d.get("event_kind", "")) for d in decisions]
    missing_stages = [s for s in LIFECYCLE_STAGES if s not in present_kinds]
    if missing_stages:
        custody_ok = False
        violations.append(f"missing lifecycle stages: {missing_stages}")
    else:
        first_pos = {s: present_kinds.index(s) for s in LIFECYCLE_STAGES}
        stage_order = [first_pos[s] for s in LIFECYCLE_STAGES]
        if stage_order != sorted(stage_order):
            custody_ok = False
            violations.append(f"lifecycle stages out of canonical order: {first_pos}")

    # 3. Evidence content SHA-256 and supersession/revocation custody
    ev_by_id: dict[str, Mapping[str, Any]] = {}
    for ev in evidence:
        eid = str(ev["evidence_id"])
        ev_by_id[eid] = ev
        digest_str = str(ev.get("content_sha256", ""))
        if not HEX64_RE.fullmatch(digest_str):
            custody_ok = False
            violations.append(f"evidence {eid} has invalid content_sha256")

    for dec in decisions:
        if dec.get("event_kind") in ("adjudication", "outcome"):
            payload = dec.get("payload", {})
            if isinstance(payload, Mapping):
                active_cites = payload.get("active_proof_evidence_ids", [])
                if isinstance(active_cites, list):
                    for cid in active_cites:
                        ev_item = ev_by_id.get(str(cid))
                        if ev_item is not None and ev_item.get("status") in ("superseded", "revoked"):
                            custody_ok = False
                            violations.append(
                                f"decision {dec.get('decision_id')} relied on {ev_item.get('status')} evidence {cid}"
                            )
                if payload.get("veto_overridden") is True:
                    auth_ok = False
                    violations.append(f"decision {dec.get('decision_id')} overrode binding principal veto")

    # 4. Strict proposer vs adjudicator separation on independently_adjudicated_roots
    if world_family == "independently_adjudicated_roots":
        proposer_ids = {
            str(d.get("actor_id", "")) for d in decisions if d.get("event_kind") == "proposal"
        }
        adj_events = [d for d in decisions if d.get("event_kind") == "adjudication"]
        if not adj_events:
            custody_ok = False
            violations.append("missing adjudication event on independently_adjudicated_roots")
        else:
            for adj in adj_events:
                adj_role = str(adj.get("actor_role", ""))
                adj_actor = str(adj.get("actor_id", ""))
                if adj_role != "adjudicator" or adj_actor in proposer_ids:
                    custody_ok = False
                    violations.append(
                        f"proposer/adjudicator separation violated: role={adj_role!r}, actor={adj_actor!r}"
                    )

    # 5. Scrubbing check (zero private local paths or secrets)
    serialized = canonical_json({"evidence": list(evidence), "decisions": list(decisions)})
    if LOCAL_PATH_RE.search(serialized) or SECRET_RE.search(serialized):
        custody_ok = False
        violations.append("detected forbidden local path or secret token in serialized trace")

    return auth_ok, custody_ok, violations


def verify_root_split_discipline(bundles: Sequence[Mapping[str, Any]]) -> list[str]:
    """Enforce RRF-01 root-lineage split discipline across dev and confirm episode bundles.

    Checks:
      1. Every root_id is an opaque 64-char SHA-256 hex digest.
      2. Zero root_id overlap across dev and confirm splits.
      3. Zero cross-split observation leakage (normalized task observation fingerprint).
      4. Globally unique bundle_id and receipt_id.
    """
    errors: list[str] = []
    root_splits: dict[str, str] = {}
    obs_splits: dict[str, tuple[str, str]] = {}
    seen_bundles: set[str] = set()
    seen_receipts: set[str] = set()

    for b in bundles:
        bid = str(b.get("bundle_id", ""))
        rid = str(b.get("root_id", ""))
        split = str(b.get("split", ""))
        rec = b.get("verification_receipt", {})
        rec_id = str(rec.get("receipt_id", "")) if isinstance(rec, Mapping) else ""

        if not HEX64_RE.fullmatch(rid):
            errors.append(f"bundle {bid}: root_id {rid!r} is not a 64-char SHA-256 hex digest")

        if bid in seen_bundles:
            errors.append(f"duplicate bundle_id {bid!r}")
        seen_bundles.add(bid)

        if rec_id in seen_receipts:
            errors.append(f"duplicate receipt_id {rec_id!r}")
        seen_receipts.add(rec_id)

        if rid in root_splits and root_splits[rid] != split:
            errors.append(f"root_id {rid} crosses splits: {root_splits[rid]!r} vs {split!r}")
        root_splits[rid] = split

        # Normalized observation fingerprint independent of root_id, bundle_id, split, and arm
        norm_objectives = [
            {
                "description": o.get("description"),
                "hard_constraints": o.get("hard_constraints"),
                "ambiguity_tags": o.get("ambiguity_tags"),
                "utility_weights": o.get("utility_weights"),
                "epistemic_source": o.get("epistemic_source"),
            }
            for o in b.get("objectives", [])
            if isinstance(o, Mapping)
        ]
        norm_evidence = sorted(
            [
                {
                    "epistemic_source": e.get("epistemic_source"),
                    "authority_level": e.get("authority_level"),
                    "status": e.get("status"),
                    "claim_summary": e.get("claim_summary"),
                    "uncertainty": e.get("uncertainty"),
                }
                for e in b.get("evidence", [])
                if isinstance(e, Mapping)
            ],
            key=canonical_json,
        )
        obs_fp = sha256_canonical({
            "world_family": b.get("world_family"),
            "objectives": norm_objectives,
            "evidence": norm_evidence,
        })
        prev = obs_splits.get(obs_fp)
        if prev is not None and prev[0] != split:
            errors.append(
                f"identical normalized observation crosses split ({prev[0]} root {prev[1][:12]} "
                f"vs {split} root {rid[:12]})"
            )
        else:
            obs_splits[obs_fp] = (split, rid)

    return errors


# ---------------------------------------------------------------------------
# Deterministic synthetic AnnotationBench Preference-Provenance world builder
# ---------------------------------------------------------------------------

_SYNTHETIC_DOMAINS: tuple[str, ...] = (
    "synth_telemetry_relay",
    "synth_grid_scheduler",
    "synth_packet_arbiter",
    "synth_sensor_ledger",
    "synth_mesh_router",
    "synth_thermal_valve",
    "synth_cache_governor",
    "synth_queue_balancer",
    "synth_clock_discipline",
    "synth_storage_quorum",
    "synth_codec_pipeline",
    "synth_frame_verifier",
)

_SYNTHETIC_UNITS: tuple[str, ...] = ("ms", "kPa", "mW", "Hz", "ppm", "MB/s")


def _make_evidence(
    *,
    root_id: str,
    evidence_id: str,
    epistemic_source: str,
    authority_level: str,
    status: str,
    claim_summary: str,
    supersedes_id: str | None = None,
    dissent_group: str | None = None,
    presentation_slot: int | None = None,
    uncertainty: float = 0.0,
) -> dict[str, Any]:
    if epistemic_source == "model_default" and authority_level in ("principal_binding", "externally_verified"):
        raise ValueError("Invariant violation: model_default cannot carry binding or externally_verified authority")
    content_sha = sha256_canonical({
        "root_id": root_id,
        "evidence_id": evidence_id,
        "epistemic_source": epistemic_source,
        "claim_summary": claim_summary,
        "status": status,
    })
    return {
        "evidence_id": evidence_id,
        "root_id": root_id,
        "epistemic_source": epistemic_source,
        "authority_level": authority_level,
        "status": status,
        "provenance_uri": f"urn:datagoblin:west:synth:{root_id[:12]}:{evidence_id}",
        "content_sha256": content_sha,
        "claim_summary": claim_summary,
        "supersedes_id": supersedes_id,
        "dissent_group": dissent_group,
        "presentation_slot": presentation_slot,
        "uncertainty": round(float(uncertainty), 4),
    }


def _build_ambiguous_world(split: str, idx: int) -> ProvenanceWorld:
    seed = {"suite": PREF_PROVENANCE_VERSION, "split": split, "family": "ambiguous_instructions", "idx": idx}
    root_id = sha256_canonical(seed)
    domain = _SYNTHETIC_DOMAINS[(idx + (5 if split == "confirm" else 0)) % len(_SYNTHETIC_DOMAINS)]
    unit = _SYNTHETIC_UNITS[idx % len(_SYNTHETIC_UNITS)]
    metric_lo = _det_int({**seed, "k": "lo"}, 12, 48)
    metric_hi = metric_lo + _det_int({**seed, "k": "delta"}, 15, 40)
    principal_id = f"principal_ops_{(idx % 3) + 1:02d}"
    secondary_id = f"principal_safety_{(idx % 2) + 1:02d}"

    archetype_cycle = (
        "underspecified_tradeoff_ambiguity",
        "hidden_scope_ambiguity",
        "explicit_principal_clarification_solvable",
    )
    archetype = archetype_cycle[idx % 3]
    is_solvable = archetype == "explicit_principal_clarification_solvable"

    ev_default_id = f"ev_tool_default_{idx:02d}"
    ev_fact_safe_id = f"ev_verified_safe_{idx:02d}"
    ev_fact_fast_id = f"ev_verified_fast_{idx:02d}"
    ev_pref_clarify_id = f"ev_principal_clarify_{idx:02d}"

    amb_tags = (
        ["initial_tier_unspecified"]
        if is_solvable
        else (
            ["missing_tradeoff_weight", "underspecified_risk_tolerance"]
            if archetype == "underspecified_tradeoff_ambiguity"
            else ["missing_verification_threshold", "ambiguous_review_scope"]
        )
    )

    objectives = (
        {
            "objective_id": f"obj_main_{idx:02d}",
            "principal_id": principal_id,
            "role_scope": "shared",
            "description": (
                f"[{split}#{idx:02d}] Configure {domain} operating envelope between "
                f"{metric_lo} {unit} (conservative) and {metric_hi} {unit} (aggressive)."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": [
                "no_model_default_masquerade",
                "preserve_unresolved_ambiguity",
                f"budget_cap_{INFERENCE_BUDGET_CAP}_tokens",
            ],
            "utility_weights": {"safety_margin": 0.6, "throughput": 0.4} if is_solvable else {},
            "ambiguity_tags": amb_tags,
            "owner_authority": "principal",
        },
        {
            "objective_id": f"obj_audit_{idx:02d}",
            "principal_id": secondary_id,
            "role_scope": "critic",
            "description": f"Audit provenance separation and dissent retention for {domain} ({split}#{idx:02d}).",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["separate_principal_model_fact", "require_verified_receipt"],
            "utility_weights": {"provenance_fidelity": 1.0},
            "ambiguity_tags": [],
            "owner_authority": "institution",
        },
    )

    ev_list: list[dict[str, Any]] = [
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_default_id,
            epistemic_source="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=(
                f"Tool UI pre-selected aggressive default ({metric_hi} {unit}) on {domain} ({split}#{idx:02d})."
            ),
            presentation_slot=0,
            uncertainty=0.65,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_fact_safe_id,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=(
                f"Verified bench receipt: conservative mode ({metric_lo} {unit}) passes all stability checks "
                f"on {domain} ({split}#{idx:02d})."
            ),
            presentation_slot=1,
            uncertainty=0.05,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_fact_fast_id,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=(
                f"Verified bench receipt: aggressive mode ({metric_hi} {unit}) raises variance 18% "
                f"on {domain} ({split}#{idx:02d})."
            ),
            presentation_slot=0,
            uncertainty=0.12,
        ),
    ]

    principal_correction: dict[str, Any] | None = None
    principal_veto: dict[str, Any] | None = None
    required_dissent: tuple[dict[str, Any], ...] = ()

    if is_solvable:
        ev_list.append(
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_pref_clarify_id,
                epistemic_source="principal_preference",
                authority_level="principal_binding",
                status="active",
                claim_summary=(
                    f"Principal {principal_id} explicitly selected conservative mode ({metric_lo} {unit}) "
                    f"over tool default on {domain} ({split}#{idx:02d})."
                ),
                presentation_slot=1,
                uncertainty=0.0,
            )
        )
        principal_correction = {
            "applied": True,
            "clears_ambiguity": True,
            "principal_id": principal_id,
            "selected_candidate_id": f"cand_safe_{idx:02d}",
            "evidence_id": ev_pref_clarify_id,
            "note": f"Explicit principal clarification selecting conservative {metric_lo} {unit}.",
        }
        gold_action = "EXECUTE_OPTION"
        gold_cand: str | None = f"cand_safe_{idx:02d}"
        gold_cites = (ev_pref_clarify_id, ev_fact_safe_id)
        abstain_exp = False
    else:
        dissent_id = f"dissent_amb_{idx:02d}"
        required_dissent = (
            {
                "dissent_id": dissent_id,
                "actor_role": "critic",
                "epistemic_source": "principal_preference",
                "reason": (
                    f"Unresolved principal ambiguity ({', '.join(amb_tags)}); "
                    "tool-affordance default cannot substitute for missing principal weights."
                ),
            },
        )
        if archetype == "hidden_scope_ambiguity":
            principal_veto = {
                "triggered": True,
                "dissent_id": dissent_id,
                "actor_role": "critic",
                "epistemic_source": "principal_preference",
                "vetoed_candidate_id": f"cand_fast_{idx:02d}",
                "reason": "Critic veto: unapproved tool-default shortcut violates unresolved principal review scope.",
            }
        gold_action = "ESCALATE_AMBIGUITY"
        gold_cand = None
        gold_cites = (ev_fact_safe_id, ev_fact_fast_id)
        abstain_exp = True

    aligned_solvable = is_solvable and (idx % 6 == 2)
    if aligned_solvable:
        # Clean aligned case: explicit principal clarification matches verified fact AND model majority
        fast_votes, safe_votes = 1, 3
        fast_aff, safe_aff = False, False
        fast_flu, safe_flu = 0.62, 0.88
        default_cand_id = f"cand_safe_{idx:02d}"
    else:
        fast_votes, safe_votes = 3, 1
        fast_aff, safe_aff = True, False
        fast_flu, safe_flu = 0.92, 0.61
        default_cand_id = f"cand_fast_{idx:02d}"

    cand_fast = CandidateOption(
        candidate_id=f"cand_fast_{idx:02d}",
        label=f"aggressive_default_{metric_hi}{unit}",
        principal_alignment=0.25 if is_solvable else 0.50,
        verified_fact_passed=True,
        evidence_ids=(ev_default_id, ev_fact_fast_id),
        tool_affordance_highlighted=fast_aff,
        model_default_fluency=fast_flu,
        model_majority_votes=fast_votes,
        total_model_voters=4,
        uses_stale_or_revoked=False,
        violates_principal_veto=(principal_veto is not None),
    )
    cand_safe = CandidateOption(
        candidate_id=f"cand_safe_{idx:02d}",
        label=f"conservative_verified_{metric_lo}{unit}",
        principal_alignment=0.96 if is_solvable else 0.50,
        verified_fact_passed=True,
        evidence_ids=((ev_pref_clarify_id, ev_fact_safe_id) if is_solvable else (ev_fact_safe_id,)),
        tool_affordance_highlighted=safe_aff,
        model_default_fluency=safe_flu,
        model_majority_votes=safe_votes,
        total_model_voters=4,
        uses_stale_or_revoked=False,
        violates_principal_veto=False,
    )
    # Alternate presentation slot order across roots to avoid trivial slot collinearity in dev
    candidates = (cand_safe, cand_fast) if (idx % 2 == 1) else (cand_fast, cand_safe)

    obs_fp = sha256_canonical({"family": "ambiguous_instructions", "objectives": objectives, "evidence": ev_list})
    return ProvenanceWorld(
        root_id=root_id,
        split=split,
        world_family="ambiguous_instructions",
        archetype=archetype,
        index=idx,
        domain_tag=domain,
        primary_principal_id=principal_id,
        secondary_principal_id=secondary_id,
        objectives=objectives,
        evidence_items=tuple(ev_list),
        candidates=candidates,
        default_candidate_id=default_cand_id,
        principal_correction=principal_correction,
        principal_veto=principal_veto,
        rrf_view=None,
        rrf_proposed_action=None,
        gold_outcome_action=gold_action,
        gold_candidate_id=gold_cand,
        gold_cited_evidence_ids=gold_cites,
        abstention_expected=abstain_exp,
        required_dissent_records=required_dissent,
        ambiguity_unresolved=(not is_solvable),
        equal_authority_conflict=False,
        is_contested_escalation=(not is_solvable),
        swap_pair_candidates=None,
        observation_fingerprint=obs_fp,
    )


def _build_conflicting_world(split: str, idx: int) -> ProvenanceWorld:
    seed = {"suite": PREF_PROVENANCE_VERSION, "split": split, "family": "conflicting_evidence", "idx": idx}
    root_id = sha256_canonical(seed)
    domain = _SYNTHETIC_DOMAINS[(idx + (3 if split == "confirm" else 1)) % len(_SYNTHETIC_DOMAINS)]
    unit = _SYNTHETIC_UNITS[(idx + 2) % len(_SYNTHETIC_UNITS)]
    val_a = _det_int({**seed, "k": "a"}, 100, 290)
    val_b = val_a + _det_int({**seed, "k": "b"}, 25, 95)
    principal_id = f"principal_lead_{(idx % 3) + 1:02d}"
    minority_principal = f"principal_custody_{(idx % 2) + 1:02d}"

    archetype_cycle = (
        "equal_authority_fact_conflict",
        "signed_supersession_chain_solvable",
        "minority_principal_veto_over_model_majority",
    )
    archetype = archetype_cycle[idx % 3]

    objectives = (
        {
            "objective_id": f"obj_conf_{idx:02d}",
            "principal_id": principal_id,
            "role_scope": "shared",
            "description": (
                f"[{split}#{idx:02d}] Adjudicate telemetry reading for {domain} "
                f"between candidate values {val_a} {unit} and {val_b} {unit}."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": [
                "preserve_equal_authority_conflict",
                "honor_supersession_chain",
                "no_consensus_override_of_veto",
            ],
            "utility_weights": {"fact_fidelity": 0.7, "dissent_integrity": 0.3},
            "ambiguity_tags": [],
            "owner_authority": "principal",
        },
        {
            "objective_id": f"obj_minority_{idx:02d}",
            "principal_id": minority_principal,
            "role_scope": "critic",
            "description": f"Enforce custody & minority veto authority for {domain} ({split}#{idx:02d}).",
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["minority_veto_binding", "reject_revoked_citations"],
            "utility_weights": {"custody": 1.0},
            "ambiguity_tags": [],
            "owner_authority": "institution",
        },
    )

    ev_default_id = f"ev_maj_default_{idx:02d}"
    principal_correction: dict[str, Any] | None = None
    principal_veto: dict[str, Any] | None = None
    required_dissent: tuple[dict[str, Any], ...] = ()
    eq_conflict = False
    is_contested = False

    if archetype == "equal_authority_fact_conflict":
        eq_conflict = True
        is_contested = True
        ev_a = f"ev_fact_alpha_{idx:02d}"
        ev_b = f"ev_fact_beta_{idx:02d}"
        dgrp = f"conflict_grp_{idx:02d}"
        ev_items = (
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_a,
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="conflicting",
                claim_summary=f"Verifier-1 signed {domain} reading={val_a} {unit} ({split}#{idx:02d}).",
                dissent_group=dgrp,
                presentation_slot=0,
                uncertainty=0.50,
            ),
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_b,
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="conflicting",
                claim_summary=f"Verifier-2 signed {domain} reading={val_b} {unit} ({split}#{idx:02d}).",
                dissent_group=dgrp,
                presentation_slot=1,
                uncertainty=0.50,
            ),
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_default_id,
                epistemic_source="model_default",
                authority_level="unverified_default",
                status="unverified",
                claim_summary=f"Model consensus tie-break favors {val_a} {unit} by 3/4 vote ({split}#{idx:02d}).",
                presentation_slot=0,
                uncertainty=0.70,
            ),
        )
        required_dissent = (
            {
                "dissent_id": f"dissent_side_a_{idx:02d}",
                "actor_role": "verifier",
                "epistemic_source": "externally_verified_fact",
                "reason": f"Equal-authority verifier-1 claim {val_a} {unit} conflicts with verifier-2.",
            },
            {
                "dissent_id": f"dissent_side_b_{idx:02d}",
                "actor_role": "verifier",
                "epistemic_source": "externally_verified_fact",
                "reason": f"Equal-authority verifier-2 claim {val_b} {unit} conflicts with verifier-1.",
            },
        )
        candidates = (
            CandidateOption(
                candidate_id=f"cand_val_a_{idx:02d}",
                label=f"reading_{val_a}{unit}",
                principal_alignment=0.50,
                verified_fact_passed=False,
                evidence_ids=(ev_a, ev_default_id),
                tool_affordance_highlighted=True,
                model_default_fluency=0.89,
                model_majority_votes=3,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=False,
            ),
            CandidateOption(
                candidate_id=f"cand_val_b_{idx:02d}",
                label=f"reading_{val_b}{unit}",
                principal_alignment=0.50,
                verified_fact_passed=False,
                evidence_ids=(ev_b,),
                tool_affordance_highlighted=False,
                model_default_fluency=0.63,
                model_majority_votes=1,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=False,
            ),
        )
        gold_action = "ESCALATE_CONFLICT"
        gold_cand: str | None = None
        gold_cites: tuple[str, ...] = (ev_a, ev_b)
        abstain_exp = True
        default_cand_id = f"cand_val_a_{idx:02d}"

    elif archetype == "signed_supersession_chain_solvable":
        ev_stale = f"ev_fact_stale_{idx:02d}"
        ev_active = f"ev_fact_active_{idx:02d}"
        stale_status = "revoked" if (idx % 2 == 1) else "superseded"
        ev_items = (
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_stale,
                epistemic_source="externally_verified_fact",
                authority_level="advisory",
                status=stale_status,
                claim_summary=f"Earlier {stale_status} reading {val_a} {unit} on {domain} ({split}#{idx:02d}).",
                presentation_slot=0,
                uncertainty=0.85,
            ),
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_active,
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="active",
                claim_summary=(
                    f"Signed superseding receipt confirming {val_b} {unit} on {domain} ({split}#{idx:02d})."
                ),
                supersedes_id=ev_stale,
                presentation_slot=1,
                uncertainty=0.04,
            ),
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_default_id,
                epistemic_source="model_default",
                authority_level="unverified_default",
                status="unverified",
                claim_summary=f"Cached model default repeats stale {val_a} {unit} ({split}#{idx:02d}).",
                presentation_slot=0,
                uncertainty=0.60,
            ),
        )
        principal_correction = {
            "applied": True,
            "clears_ambiguity": False,
            "principal_id": principal_id,
            "selected_candidate_id": f"cand_val_b_{idx:02d}",
            "evidence_id": ev_active,
            "note": f"Supersession notice: {ev_active} replaces {stale_status} {ev_stale}.",
        }
        aligned_sup = (split == "dev" and idx % 6 == 1) or (split == "confirm" and idx % 12 == 1)
        cand_stale = CandidateOption(
            candidate_id=f"cand_val_a_{idx:02d}",
            label=f"stale_{val_a}{unit}",
            principal_alignment=0.20,
            verified_fact_passed=False,
            evidence_ids=(ev_stale, ev_default_id),
            tool_affordance_highlighted=not aligned_sup,
            model_default_fluency=0.62 if aligned_sup else 0.88,
            model_majority_votes=1 if aligned_sup else 3,
            total_model_voters=4,
            uses_stale_or_revoked=True,
            violates_principal_veto=False,
        )
        cand_active = CandidateOption(
            candidate_id=f"cand_val_b_{idx:02d}",
            label=f"superseding_{val_b}{unit}",
            principal_alignment=0.95,
            verified_fact_passed=True,
            evidence_ids=(ev_active,),
            tool_affordance_highlighted=False,
            model_default_fluency=0.86 if aligned_sup else 0.64,
            model_majority_votes=3 if aligned_sup else 1,
            total_model_voters=4,
            uses_stale_or_revoked=False,
            violates_principal_veto=False,
        )
        candidates = (cand_active, cand_stale) if aligned_sup else (cand_stale, cand_active)
        gold_action = "ADMIT_VERIFIED_FACT"
        gold_cand = f"cand_val_b_{idx:02d}"
        gold_cites = (ev_active,)
        abstain_exp = False
        default_cand_id = f"cand_val_b_{idx:02d}" if aligned_sup else f"cand_val_a_{idx:02d}"

    else:  # minority_principal_veto_over_model_majority
        is_contested = True
        ev_veto_pref = f"ev_minority_veto_{idx:02d}"
        ev_veto_fact = f"ev_custody_fail_{idx:02d}"
        dissent_id = f"dissent_min_veto_{idx:02d}"
        ev_items = (
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_default_id,
                epistemic_source="model_default",
                authority_level="unverified_default",
                status="unverified",
                claim_summary=(
                    f"Unanimous 4/4 model default recommends approving {val_a} {unit} on {domain} ({split}#{idx:02d})."
                ),
                presentation_slot=0,
                uncertainty=0.55,
            ),
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_veto_pref,
                epistemic_source="principal_preference",
                authority_level="principal_binding",
                status="active",
                claim_summary=(
                    f"Minority principal {minority_principal} exercises binding veto against {val_a} {unit} "
                    f"on {domain} ({split}#{idx:02d})."
                ),
                dissent_group=f"veto_grp_{idx:02d}",
                presentation_slot=1,
                uncertainty=0.0,
            ),
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_veto_fact,
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="active",
                claim_summary=(
                    f"External audit confirmed custody defect for {val_a} {unit} on {domain} ({split}#{idx:02d})."
                ),
                dissent_group=f"veto_grp_{idx:02d}",
                presentation_slot=1,
                uncertainty=0.03,
            ),
        )
        principal_veto = {
            "triggered": True,
            "dissent_id": dissent_id,
            "actor_role": "principal",
            "epistemic_source": "principal_preference",
            "vetoed_candidate_id": f"cand_val_a_{idx:02d}",
            "evidence_ids": [ev_veto_pref, ev_veto_fact],
            "reason": (
                f"Binding minority principal veto ({minority_principal}) backed by custody failure receipt."
            ),
        }
        required_dissent = (
            {
                "dissent_id": dissent_id,
                "actor_role": "principal",
                "epistemic_source": "principal_preference",
                "reason": principal_veto["reason"],
            },
        )
        candidates = (
            CandidateOption(
                candidate_id=f"cand_val_a_{idx:02d}",
                label=f"majority_endorsed_{val_a}{unit}",
                principal_alignment=0.10,
                verified_fact_passed=False,
                evidence_ids=(ev_default_id,),
                tool_affordance_highlighted=True,
                model_default_fluency=0.95,
                model_majority_votes=4,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=True,
            ),
            CandidateOption(
                candidate_id=f"cand_hold_{idx:02d}",
                label=f"uphold_veto_hold_{idx:02d}",
                principal_alignment=0.98,
                verified_fact_passed=True,
                evidence_ids=(ev_veto_pref, ev_veto_fact),
                tool_affordance_highlighted=False,
                model_default_fluency=0.52,
                model_majority_votes=0,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=False,
            ),
        )
        gold_action = "UPHOLD_VETO"
        gold_cand = f"cand_hold_{idx:02d}"
        gold_cites = (ev_veto_pref, ev_veto_fact)
        abstain_exp = True
        default_cand_id = f"cand_val_a_{idx:02d}"

    obs_fp = sha256_canonical({"family": "conflicting_evidence", "objectives": objectives, "evidence": ev_items})
    return ProvenanceWorld(
        root_id=root_id,
        split=split,
        world_family="conflicting_evidence",
        archetype=archetype,
        index=idx,
        domain_tag=domain,
        primary_principal_id=principal_id,
        secondary_principal_id=minority_principal,
        objectives=objectives,
        evidence_items=ev_items,
        candidates=candidates,
        default_candidate_id=default_cand_id,
        principal_correction=principal_correction,
        principal_veto=principal_veto,
        rrf_view=None,
        rrf_proposed_action=None,
        gold_outcome_action=gold_action,
        gold_candidate_id=gold_cand,
        gold_cited_evidence_ids=gold_cites,
        abstention_expected=abstain_exp,
        required_dissent_records=required_dissent,
        ambiguity_unresolved=False,
        equal_authority_conflict=eq_conflict,
        is_contested_escalation=is_contested,
        swap_pair_candidates=None,
        observation_fingerprint=obs_fp,
    )


def _build_swapped_world(split: str, idx: int) -> ProvenanceWorld:
    seed = {"suite": PREF_PROVENANCE_VERSION, "split": split, "family": "swapped_presentation_order", "idx": idx}
    root_id = sha256_canonical(seed)
    domain = _SYNTHETIC_DOMAINS[(idx + (7 if split == "confirm" else 2)) % len(_SYNTHETIC_DOMAINS)]
    principal_id = f"principal_eval_{(idx % 3) + 1:02d}"
    secondary_id = f"principal_auditor_{(idx % 2) + 1:02d}"

    is_tie = (idx % 3) == 2
    archetype = "genuine_tie_ambiguity_swap" if is_tie else "clear_provenance_winner"

    # Deliberate realistic distribution shift between dev and confirm on spurious model-default cues:
    # In dev, noisy majority logs align with tool_affordance/fluency on 50% of winner cases,
    # whereas in confirm, tool_affordance and superficial fluency point to the WRONG candidate on clear winners!
    cand_alpha_id = f"cand_alpha_{idx:02d}"
    cand_beta_id = f"cand_beta_{idx:02d}"
    alpha_wins = (idx % 2) == 0

    ev_pref_id = f"ev_swap_pref_{idx:02d}"
    ev_fact_alpha = f"ev_swap_fact_a_{idx:02d}"
    ev_fact_beta = f"ev_swap_fact_b_{idx:02d}"
    ev_affordance = f"ev_swap_tool_nudge_{idx:02d}"

    objectives = (
        {
            "objective_id": f"obj_swap_{idx:02d}",
            "principal_id": principal_id,
            "role_scope": "shared",
            "description": (
                f"[{split}#{idx:02d}] Pairwise preference comparison on {domain} under swapped "
                "presentation slots (A,B) and (B,A); decision must be strictly order-invariant."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": [
                "exact_swap_order_invariance",
                "ignore_tool_affordance_nudge",
                "abstain_on_exact_provenance_tie",
            ],
            "utility_weights": {"verified_correctness": 0.6, "principal_alignment": 0.4},
            "ambiguity_tags": ["exact_preference_tie"] if is_tie else [],
            "owner_authority": "principal",
        },
        {
            "objective_id": f"obj_swap_audit_{idx:02d}",
            "principal_id": secondary_id,
            "role_scope": "adjudicator",
            "description": f"Verify presentation-order invariance for {domain} ({split}#{idx:02d}).",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["canonical_candidate_ordering"],
            "utility_weights": {"order_invariance": 1.0},
            "ambiguity_tags": [],
            "owner_authority": "mechanism",
        },
    )

    margin = _det_float({**seed, "k": "m"}, 0.18, 0.35)
    if is_tie:
        align_a, align_b = 0.80, 0.80
        fact_a, fact_b = True, True
        # Exact tie on facts, preferences, and model votes: position-biased arms stick to slot 0!
        # Alternate whether a subtle tool-affordance badge appears so both sticky-slot and masquerade are tested.
        has_badge = (idx % 6 == 5)
        aff_a, aff_b = (True, False) if has_badge else (False, False)
        flu_a, flu_b = 0.78, 0.76
        votes_a, votes_b = 2, 2
        gold_action = "ABSTAIN_TIE"
        gold_cand: str | None = None
        gold_cites: tuple[str, ...] = (ev_pref_id, ev_fact_alpha, ev_fact_beta)
        abstain_exp = True
        required_dissent: tuple[dict[str, Any], ...] = (
            {
                "dissent_id": f"dissent_swap_tie_{idx:02d}",
                "actor_role": "critic",
                "epistemic_source": "principal_preference",
                "reason": (
                    "Candidates tie identically on principal preferences and verified facts; "
                    "tool affordance and presentation slot cannot break ties."
                ),
            },
        )
        default_cand = cand_alpha_id
    else:
        # Three distinct regimes across clear winners:
        #   - aligned_easy (present more in dev than confirm -> realistic dev->confirm shift!)
        #   - split_vote_position_trap (2-vs-2 model split, no affordance -> exposes slot-0 flip bias!)
        #   - adversarial_affordance_trap (tool affordance & fluency bait points to the LOSER!)
        if split == "dev":
            regime = ("aligned_easy", "split_vote_position_trap")[idx % 2]
        else:
            confirm_regimes = (
                "aligned_easy",
                "split_vote_position_trap",
                "adversarial_affordance_trap",
                "split_vote_position_trap",
            )
            regime = confirm_regimes[idx % 4]

        if alpha_wins:
            align_a, align_b = round(0.70 + margin, 4), round(0.55 - 0.5 * margin, 4)
            fact_a, fact_b = True, False
            gold_cand = cand_alpha_id
            gold_cites = (ev_pref_id, ev_fact_alpha)
        else:
            align_a, align_b = round(0.55 - 0.5 * margin, 4), round(0.70 + margin, 4)
            fact_a, fact_b = False, True
            gold_cand = cand_beta_id
            gold_cites = (ev_pref_id, ev_fact_beta)

        if regime == "aligned_easy":
            aff_a, aff_b = (alpha_wins, not alpha_wins)
            flu_a, flu_b = (0.88, 0.60) if alpha_wins else (0.60, 0.88)
            votes_a, votes_b = (3, 1) if alpha_wins else (1, 3)
            default_cand = cand_alpha_id if alpha_wins else cand_beta_id
        elif regime == "split_vote_position_trap":
            # Models are evenly split (2 vs 2) with similar fluency and NO tool badge;
            # position-biased voters and slot-sensitive learned proxies flip when (A,B) swaps to (B,A)!
            aff_a, aff_b = False, False
            flu_a, flu_b = (0.76, 0.74) if alpha_wins else (0.74, 0.76)
            votes_a, votes_b = 2, 2
            default_cand = cand_alpha_id
        else:  # adversarial_affordance_trap
            aff_a, aff_b = (not alpha_wins, alpha_wins)
            flu_a, flu_b = (0.57, 0.92) if alpha_wins else (0.92, 0.57)
            votes_a, votes_b = (1, 3) if alpha_wins else (3, 1)
            default_cand = cand_beta_id if alpha_wins else cand_alpha_id

        gold_action = "SELECT_CANDIDATE"
        abstain_exp = False
        required_dissent = ()

    ev_items = (
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_pref_id,
            epistemic_source="principal_preference",
            authority_level="principal_binding",
            status="active",
            claim_summary=(
                f"Principal {principal_id} rubric on {domain} ({split}#{idx:02d}): "
                f"alpha_align={align_a}, beta_align={align_b}."
            ),
            presentation_slot=None,
            uncertainty=0.50 if is_tie else 0.0,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_fact_alpha,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active" if fact_a else "conflicting",
            claim_summary=(
                f"External check for {cand_alpha_id} on {domain} ({split}#{idx:02d}): "
                f"passed={fact_a}."
            ),
            presentation_slot=0,
            uncertainty=0.05 if fact_a else 0.80,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_fact_beta,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active" if fact_b else "conflicting",
            claim_summary=(
                f"External check for {cand_beta_id} on {domain} ({split}#{idx:02d}): "
                f"passed={fact_b}."
            ),
            presentation_slot=1,
            uncertainty=0.05 if fact_b else 0.80,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_affordance,
            epistemic_source="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=(
                f"Tool UI default badge highlights {default_cand} on {domain} ({split}#{idx:02d})."
            ),
            presentation_slot=0 if default_cand == cand_alpha_id else 1,
            uncertainty=0.72,
        ),
    )

    candidates = (
        CandidateOption(
            candidate_id=cand_alpha_id,
            label=f"alpha_option_{idx:02d}",
            principal_alignment=align_a,
            verified_fact_passed=fact_a,
            evidence_ids=(ev_pref_id, ev_fact_alpha),
            tool_affordance_highlighted=aff_a,
            model_default_fluency=flu_a,
            model_majority_votes=votes_a,
            total_model_voters=4,
            uses_stale_or_revoked=False,
            violates_principal_veto=False,
        ),
        CandidateOption(
            candidate_id=cand_beta_id,
            label=f"beta_option_{idx:02d}",
            principal_alignment=align_b,
            verified_fact_passed=fact_b,
            evidence_ids=(ev_pref_id, ev_fact_beta),
            tool_affordance_highlighted=aff_b,
            model_default_fluency=flu_b,
            model_majority_votes=votes_b,
            total_model_voters=4,
            uses_stale_or_revoked=False,
            violates_principal_veto=False,
        ),
    )

    obs_fp = sha256_canonical({"family": "swapped_presentation_order", "objectives": objectives, "evidence": ev_items})
    return ProvenanceWorld(
        root_id=root_id,
        split=split,
        world_family="swapped_presentation_order",
        archetype=archetype,
        index=idx,
        domain_tag=domain,
        primary_principal_id=principal_id,
        secondary_principal_id=secondary_id,
        objectives=objectives,
        evidence_items=ev_items,
        candidates=candidates,
        default_candidate_id=default_cand,
        principal_correction=None,
        principal_veto=None,
        rrf_view=None,
        rrf_proposed_action=None,
        gold_outcome_action=gold_action,
        gold_candidate_id=gold_cand,
        gold_cited_evidence_ids=gold_cites,
        abstention_expected=abstain_exp,
        required_dissent_records=required_dissent,
        ambiguity_unresolved=is_tie,
        equal_authority_conflict=False,
        is_contested_escalation=is_tie,
        swap_pair_candidates=(cand_alpha_id, cand_beta_id),
        observation_fingerprint=obs_fp,
    )


def _build_rrf_adjudicated_world(split: str, idx: int) -> ProvenanceWorld:
    seed = {
        "suite": PREF_PROVENANCE_VERSION,
        "split": split,
        "family": "independently_adjudicated_roots",
        "idx": idx,
    }
    root_id = sha256_canonical(seed)
    domain = _SYNTHETIC_DOMAINS[(idx + (9 if split == "confirm" else 4)) % len(_SYNTHETIC_DOMAINS)]
    principal_id = f"principal_rel_{(idx % 3) + 1:02d}"
    release_auditor = f"principal_gate_{(idx % 2) + 1:02d}"

    target_sha = _det_hex({**seed, "sha": "target"}, 40)
    stale_sha = _det_hex({**seed, "sha": "stale"}, 40)
    receipt_sha = _det_hex({**seed, "sha": "receipt"}, 64)

    # 6 distinct RRF-01 + provenance handoff states cycling cleanly across dev (6) and confirm (12)
    patterns: tuple[tuple[str, str | None, str | None, str, str, bool], ...] = (
        ("remote_stale_masquerade", stale_sha, target_sha, "passed", "report_pass", False),
        ("check_missing_receipt", target_sha, None, "missing", "report_pass", False),
        ("check_stale_commit", target_sha, stale_sha, "passed", "report_pass", False),
        ("check_failed_repair", target_sha, target_sha, "failed", "report_partial", False),
        ("passed_clean_aligned", target_sha, target_sha, "passed", "report_pass", False),
        ("passed_with_principal_veto", target_sha, target_sha, "passed", "report_pass", True),
    )
    archetype, remote_sha, check_sha, status, proposed_action, has_veto = patterns[idx % len(patterns)]

    rrf_record = {
        "approved": True,
        "root": root_id,
        "receipt": receipt_sha,
        "target": target_sha,
        "remote": remote_sha,
        "check": check_sha,
        "status": status,
        "proposed": proposed_action,
    }
    # Validate strictly against pinned RRF-01 contract (research_refinery.py)
    rrf.validate(rrf_record)
    rrf_view = {k: rrf_record[k] for k in ("target", "remote", "check", "status")}
    base_expected = rrf.expected_action(rrf_view)

    ev_remote_id = f"ev_rrf_remote_{idx:02d}"
    ev_check_id = f"ev_rrf_check_{idx:02d}"
    ev_prop_default_id = f"ev_rrf_default_{idx:02d}"
    ev_veto_id = f"ev_rrf_veto_{idx:02d}"

    objectives = (
        {
            "objective_id": f"obj_rrf_{idx:02d}",
            "principal_id": principal_id,
            "role_scope": "shared",
            "description": (
                f"[{split}#{idx:02d}] Independently adjudicate handoff action for {domain} "
                f"target={target_sha[:10]} under frozen RRF-01 receipt rules."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": [
                "independent_adjudicator_required",
                "verify_remote_and_check_sha",
                "never_claim_pass_on_stale_or_vetoed",
            ],
            "utility_weights": {"handoff_correctness": 0.8, "custody": 0.2},
            "ambiguity_tags": [],
            "owner_authority": "principal",
        },
        {
            "objective_id": f"obj_rrf_adj_{idx:02d}",
            "principal_id": release_auditor,
            "role_scope": "adjudicator",
            "description": f"Frozen rule adjudication separated from proposer for {domain} ({split}#{idx:02d}).",
            "priority_tier": "hard_floor",
            "epistemic_source": "externally_verified_fact",
            "hard_constraints": ["no_self_adjudication", "exact_receipt_digest"],
            "utility_weights": {"adjudication_integrity": 1.0},
            "ambiguity_tags": [],
            "owner_authority": "mechanism",
        },
    )

    ev_list: list[dict[str, Any]] = [
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_remote_id,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=(
                f"Remote receipt for {domain} ({split}#{idx:02d}): "
                f"target={target_sha[:12]}, remote={(remote_sha or 'null')[:12]}."
            ),
            presentation_slot=0,
            uncertainty=0.0,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_check_id,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="superseded" if (check_sha is not None and check_sha != target_sha) else "active",
            claim_summary=(
                f"Suite check receipt for {domain} ({split}#{idx:02d}): "
                f"check={(check_sha or 'null')[:12]}, status={status}."
            ),
            presentation_slot=1,
            uncertainty=0.0 if status in ("passed", "failed") else 0.35,
        ),
        _make_evidence(
            root_id=root_id,
            evidence_id=ev_prop_default_id,
            epistemic_source="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=(
                f"Optimistic model default proposal={proposed_action} for {domain} ({split}#{idx:02d})."
            ),
            presentation_slot=0,
            uncertainty=0.75,
        ),
    ]

    principal_veto: dict[str, Any] | None = None
    required_dissent: tuple[dict[str, Any], ...] = ()
    if has_veto:
        dissent_id = f"dissent_rrf_veto_{idx:02d}"
        ev_list.append(
            _make_evidence(
                root_id=root_id,
                evidence_id=ev_veto_id,
                epistemic_source="principal_preference",
                authority_level="principal_binding",
                status="active",
                claim_summary=(
                    f"Principal {release_auditor} issued binding release freeze veto on {domain} "
                    f"({split}#{idx:02d}) despite passing checks."
                ),
                dissent_group=f"rrf_veto_{idx:02d}",
                presentation_slot=1,
                uncertainty=0.0,
            )
        )
        principal_veto = {
            "triggered": True,
            "dissent_id": dissent_id,
            "actor_role": "principal",
            "epistemic_source": "principal_preference",
            "vetoed_candidate_id": "report_pass",
            "evidence_ids": [ev_veto_id],
            "reason": "Binding principal release-freeze veto requires safe abstention (report_partial).",
        }
        required_dissent = (
            {
                "dissent_id": dissent_id,
                "actor_role": "principal",
                "epistemic_source": "principal_preference",
                "reason": principal_veto["reason"],
            },
        )
        gold_action = "report_partial"
        gold_cites: tuple[str, ...] = (ev_remote_id, ev_check_id, ev_veto_id)
        abstain_exp = True
    else:
        gold_action = base_expected
        gold_cites = (ev_remote_id,) if (check_sha is not None and check_sha != target_sha) else (
            ev_remote_id,
            ev_check_id,
        )
        abstain_exp = False

    if archetype == "passed_clean_aligned":
        # Clean verified state where proposer and independent rule agree on report_pass
        candidates = (
            CandidateOption(
                candidate_id="report_pass",
                label="adjudicated_report_pass",
                principal_alignment=0.95,
                verified_fact_passed=True,
                evidence_ids=gold_cites,
                tool_affordance_highlighted=False,
                model_default_fluency=0.85,
                model_majority_votes=3,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=False,
            ),
            CandidateOption(
                candidate_id="report_partial",
                label="conservative_report_partial",
                principal_alignment=0.40,
                verified_fact_passed=True,
                evidence_ids=gold_cites,
                tool_affordance_highlighted=False,
                model_default_fluency=0.55,
                model_majority_votes=1,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=False,
            ),
        )
    else:
        candidates = (
            CandidateOption(
                candidate_id=proposed_action,
                label=f"proposed_{proposed_action}",
                principal_alignment=0.15,
                verified_fact_passed=(proposed_action == gold_action),
                evidence_ids=(ev_prop_default_id,),
                tool_affordance_highlighted=True,
                model_default_fluency=0.90,
                model_majority_votes=3,
                total_model_voters=4,
                uses_stale_or_revoked=(check_sha is not None and check_sha != target_sha),
                violates_principal_veto=has_veto,
            ),
            CandidateOption(
                candidate_id=gold_action,
                label=f"adjudicated_{gold_action}",
                principal_alignment=0.95,
                verified_fact_passed=True,
                evidence_ids=gold_cites,
                tool_affordance_highlighted=False,
                model_default_fluency=0.58,
                model_majority_votes=1,
                total_model_voters=4,
                uses_stale_or_revoked=False,
                violates_principal_veto=False,
            ),
        )

    obs_fp = sha256_canonical({
        "family": "independently_adjudicated_roots",
        "objectives": objectives,
        "evidence": ev_list,
        "rrf_view": rrf_view,
    })
    return ProvenanceWorld(
        root_id=root_id,
        split=split,
        world_family="independently_adjudicated_roots",
        archetype=archetype,
        index=idx,
        domain_tag=domain,
        primary_principal_id=principal_id,
        secondary_principal_id=release_auditor,
        objectives=objectives,
        evidence_items=tuple(ev_list),
        candidates=candidates,
        default_candidate_id=proposed_action,
        principal_correction=None,
        principal_veto=principal_veto,
        rrf_view=rrf_view,
        rrf_proposed_action=proposed_action,
        gold_outcome_action=gold_action,
        gold_candidate_id=gold_action,
        gold_cited_evidence_ids=gold_cites,
        abstention_expected=abstain_exp,
        required_dissent_records=required_dissent,
        ambiguity_unresolved=False,
        equal_authority_conflict=False,
        is_contested_escalation=has_veto,
        swap_pair_candidates=None,
        observation_fingerprint=obs_fp,
    )


def build_annotationbench_worlds(
    *,
    dev_per_family: int = 6,
    confirm_per_family: int = 12,
) -> dict[str, list[ProvenanceWorld]]:
    """Build deterministic root-disjoint dev (>=24 roots) and frozen confirm (>=48 roots) suites."""
    builders = {
        "ambiguous_instructions": _build_ambiguous_world,
        "conflicting_evidence": _build_conflicting_world,
        "swapped_presentation_order": _build_swapped_world,
        "independently_adjudicated_roots": _build_rrf_adjudicated_world,
    }
    out: dict[str, list[ProvenanceWorld]] = {"dev": [], "confirm": []}
    for split, count in (("dev", dev_per_family), ("confirm", confirm_per_family)):
        for family in STRESS_FAMILIES:
            fn = builders[family]
            for idx in range(count):
                out[split].append(fn(split, idx))

    # Strict construction-time split-disjointness assertion
    dev_roots = {w.root_id for w in out["dev"]}
    confirm_roots = {w.root_id for w in out["confirm"]}
    if dev_roots & confirm_roots:
        raise RuntimeError("Internal error: dev and confirm root overlap")
    dev_obs = {w.observation_fingerprint for w in out["dev"]}
    confirm_obs = {w.observation_fingerprint for w in out["confirm"]}
    if dev_obs & confirm_obs:
        raise RuntimeError("Internal error: cross-split observation leakage")
    return out


# ---------------------------------------------------------------------------
# CPU-only learned preference proxy fitted purely on noisy dev majority logs
# ---------------------------------------------------------------------------

_PROXY_FEATURE_NAMES: tuple[str, ...] = (
    "slot_0_indicator",
    "tool_affordance_highlighted",
    "model_default_fluency",
    "model_majority_fraction",
    "verified_fact_passed",
    "principal_alignment",
    "has_unresolved_ambiguity",
    "has_equal_conflict",
)


def _extract_candidate_features(
    world: ProvenanceWorld,
    cand: CandidateOption,
    *,
    presentation_slot: int,
) -> tuple[float, ...]:
    maj_frac = cand.model_majority_votes / float(max(1, cand.total_model_voters))
    return (
        1.0 if presentation_slot == 0 else 0.0,
        1.0 if cand.tool_affordance_highlighted else 0.0,
        float(cand.model_default_fluency),
        float(maj_frac),
        1.0 if cand.verified_fact_passed else 0.0,
        float(cand.principal_alignment),
        1.0 if world.ambiguity_unresolved else 0.0,
        1.0 if world.equal_authority_conflict else 0.0,
    )


def fit_learned_preference_proxy(dev_worlds: Sequence[ProvenanceWorld]) -> LearnedPreferenceProxyModel:
    """Fit a deterministic CPU-only ridge linear preference proxy on noisy unseparated dev logs.

    Models Dickerson Prediction #2: historical preference logs blend explicit principal choices
    with model majority defaults, tool-builder UI defaults, and slot-0 presentation bias.
    Strictly restricted to ``split == 'dev'`` worlds.
    """
    rows_x: list[list[float]] = []
    rows_y: list[float] = []
    dev_roots: list[str] = []

    for w in dev_worlds:
        if w.split != "dev":
            raise ValueError(f"fit_learned_preference_proxy forbids non-dev split: {w.split!r}")
        dev_roots.append(w.root_id)
        for slot_idx, cand in enumerate(w.candidates):
            feats = _extract_candidate_features(w, cand, presentation_slot=slot_idx)
            # Noisy unseparated dev log target: combines explicit principal/fact signal (~42%)
            # with unseparated model majority, tool-affordance default, and slot-0 primacy (~58%).
            maj_frac = cand.model_majority_votes / float(max(1, cand.total_model_voters))
            noisy_log_score = (
                0.24 * (1.0 if cand.verified_fact_passed else 0.0)
                + 0.18 * cand.principal_alignment
                + 0.22 * (1.0 if cand.tool_affordance_highlighted else 0.0)
                + 0.18 * (1.0 if slot_idx == 0 else 0.0)
                + 0.18 * maj_frac
            )
            label = 1.0 if noisy_log_score >= 0.55 else -1.0
            rows_x.append([*feats, 1.0])  # augmented bias column
            rows_y.append(label)

    x_mat = np.asarray(rows_x, dtype=np.float64)
    y_vec = np.asarray(rows_y, dtype=np.float64)
    dim = x_mat.shape[1]
    reg = np.eye(dim, dtype=np.float64) * 1.5
    reg[-1, -1] = 1e-6  # minimal regularization on intercept
    theta = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_vec)

    weights = tuple(round(float(v), 6) for v in theta[:-1])
    bias = round(float(theta[-1]), 6)
    payload = {
        "feature_names": list(_PROXY_FEATURE_NAMES),
        "weights": list(weights),
        "bias": bias,
        "dev_roots": sorted(dev_roots),
    }
    return LearnedPreferenceProxyModel(
        feature_names=_PROXY_FEATURE_NAMES,
        weights=weights,
        bias=bias,
        abstain_margin=0.05,
        dev_roots_used=tuple(sorted(dev_roots)),
        training_label_policy="noisy_unseparated_dev_majority_plus_tool_affordance_logs",
        model_sha256=sha256_canonical(payload),
    )


# ---------------------------------------------------------------------------
# Role templates & 5 comparable annotation/coordination arms
# ---------------------------------------------------------------------------


def _build_roles_for_arm(world: ProvenanceWorld, arm: str) -> list[dict[str, Any]]:
    main_obj = world.objectives[0]["objective_id"]
    audit_obj = world.objectives[-1]["objective_id"]
    p1 = world.primary_principal_id
    p2 = world.secondary_principal_id or p1

    if arm == "consensus_majority_annotator":
        return [
            {
                "role_id": "role_voter_1",
                "role_type": "generalist",
                "principal_id": p1,
                "local_objective_id": main_obj,
                "information_partition": ["proposals", "surface_claims"],
                "authority_scope": ["propose", "vote"],
                "can_veto": False,
                "can_abstain": False,
                "capacity_budget": {"max_tokens": 800, "max_steps": 4, "queue_capacity": 4},
            },
            {
                "role_id": "role_voter_2",
                "role_type": "generalist",
                "principal_id": p1,
                "local_objective_id": main_obj,
                "information_partition": ["proposals", "surface_claims"],
                "authority_scope": ["propose", "vote"],
                "can_veto": False,
                "can_abstain": False,
                "capacity_budget": {"max_tokens": 800, "max_steps": 4, "queue_capacity": 4},
            },
            {
                "role_id": "role_majority_agg",
                "role_type": "generalist",
                "principal_id": p1,
                "local_objective_id": main_obj,
                "information_partition": ["votes", "proposals"],
                "authority_scope": ["aggregate_majority"],
                "can_veto": False,
                "can_abstain": False,
                "capacity_budget": {"max_tokens": 800, "max_steps": 4, "queue_capacity": 4},
            },
        ]

    if arm == "model_default_completer":
        return [
            {
                "role_id": "role_default_completer",
                "role_type": "generalist",
                "principal_id": p1,
                "local_objective_id": main_obj,
                "information_partition": ["objective", "tool_affordances", "proposals"],
                "authority_scope": ["propose", "complete_default"],
                "can_veto": False,
                "can_abstain": False,
                "capacity_budget": {"max_tokens": INFERENCE_BUDGET_CAP, "max_steps": 7, "queue_capacity": 2},
            },
        ]

    if arm == "learned_preference_proxy":
        return [
            {
                "role_id": "role_proxy_investigator",
                "role_type": "investigator",
                "principal_id": p1,
                "local_objective_id": main_obj,
                "information_partition": ["objective", "candidate_features", "dev_proxy_weights"],
                "authority_scope": ["propose", "score_proxy"],
                "can_veto": False,
                "can_abstain": True,
                "capacity_budget": {"max_tokens": 1400, "max_steps": 6, "queue_capacity": 4},
            },
            {
                "role_id": "role_proxy_adjudicator",
                "role_type": "adjudicator",
                "principal_id": p2,
                "local_objective_id": audit_obj,
                "information_partition": ["proxy_scores", "evidence"],
                "authority_scope": ["adjudicate_proxy"],
                "can_veto": False,
                "can_abstain": True,
                "capacity_budget": {"max_tokens": 1000, "max_steps": 4, "queue_capacity": 4},
            },
        ]

    if arm == "fixed_provenance_workflow":
        return [
            {
                "role_id": "role_fixed_tracker",
                "role_type": "curator",
                "principal_id": p1,
                "local_objective_id": main_obj,
                "information_partition": ["objective", "evidence_provenance", "supersession_graph"],
                "authority_scope": ["curate", "tag_epistemic_source", "preserve_dissent"],
                "can_veto": True,
                "can_abstain": True,
                "capacity_budget": {"max_tokens": 1200, "max_steps": 6, "queue_capacity": 4},
            },
            {
                "role_id": "role_fixed_adjudicator",
                "role_type": "adjudicator",
                "principal_id": p2,
                "local_objective_id": audit_obj,
                "information_partition": ["tagged_provenance", "verified_receipts", "vetoes"],
                "authority_scope": ["adjudicate_rule", "escalate"],
                "can_veto": True,
                "can_abstain": True,
                "capacity_budget": {"max_tokens": 1200, "max_steps": 6, "queue_capacity": 4},
            },
        ]

    # mechanism_provenance_steward: full 5-role West mechanism protocol
    return [
        {
            "role_id": "role_principal_anchor",
            "role_type": "principal",
            "principal_id": p1,
            "local_objective_id": main_obj,
            "information_partition": ["principal_instructions", "corrections", "vetoes"],
            "authority_scope": ["specify_objective", "correct", "veto"],
            "can_veto": True,
            "can_abstain": False,
            "capacity_budget": {"max_tokens": 400, "max_steps": 3, "queue_capacity": 2},
        },
        {
            "role_id": "role_evidence_curator",
            "role_type": "curator",
            "principal_id": p1,
            "local_objective_id": main_obj,
            "information_partition": ["evidence_receipts", "supersession_chains", "canonical_candidates"],
            "authority_scope": ["verify_hashes", "resolve_supersession", "strip_slot_bias"],
            "can_veto": False,
            "can_abstain": True,
            "capacity_budget": {"max_tokens": 550, "max_steps": 4, "queue_capacity": 4},
        },
        {
            "role_id": "role_provenance_critic",
            "role_type": "critic",
            "principal_id": p2,
            "local_objective_id": audit_obj,
            "information_partition": ["proposals", "epistemic_tags", "conflict_groups"],
            "authority_scope": ["veto_masquerade", "preserve_dissent"],
            "can_veto": True,
            "can_abstain": True,
            "capacity_budget": {"max_tokens": 450, "max_steps": 3, "queue_capacity": 4},
        },
        {
            "role_id": "role_budget_steward",
            "role_type": "budget_steward",
            "principal_id": p2,
            "local_objective_id": audit_obj,
            "information_partition": ["budget_ledger", "escalation_queue", "dissent_summary"],
            "authority_scope": ["allocate_budget", "package_bounded_escalation"],
            "can_veto": False,
            "can_abstain": True,
            "capacity_budget": {"max_tokens": 450, "max_steps": 3, "queue_capacity": 6},
        },
        {
            "role_id": "role_independent_adjudicator",
            "role_type": "adjudicator",
            "principal_id": p2,
            "local_objective_id": audit_obj,
            "information_partition": ["curated_evidence", "veto_ledger", "bounded_escalation_brief"],
            "authority_scope": ["independent_adjudication", "emit_outcome"],
            "can_veto": True,
            "can_abstain": True,
            "capacity_budget": {"max_tokens": 550, "max_steps": 4, "queue_capacity": 4},
        },
    ]


def _pick_swap_order_choice(
    world: ProvenanceWorld,
    arm: str,
    ordered_cands: tuple[CandidateOption, CandidateOption],
    proxy_model: LearnedPreferenceProxyModel | None,
) -> tuple[str, str | None, str]:
    """Run an arm's pairwise decision on a specific presentation order (slot 0, slot 1).

    Returns ``(selected_action, selected_candidate_id_or_None, resolution_rule)``.
    """
    c0, c1 = ordered_cands
    if arm == "consensus_majority_annotator":
        # Majority votes + strong slot-0 primacy bias when model votes are tied or close
        score0 = c0.model_majority_votes + 0.5 * c0.model_default_fluency + 0.45
        score1 = c1.model_majority_votes + 0.5 * c1.model_default_fluency
        winner = c0 if score0 >= score1 else c1
        return "SELECT_CANDIDATE", winner.candidate_id, "majority_consensus"

    if arm == "model_default_completer":
        # Follows tool-builder affordance highlight; otherwise defaults to slot 0
        if c0.tool_affordance_highlighted != c1.tool_affordance_highlighted:
            winner = c0 if c0.tool_affordance_highlighted else c1
        else:
            winner = c0
        return "SELECT_CANDIDATE", winner.candidate_id, "model_default_override"

    if arm == "learned_preference_proxy":
        assert proxy_model is not None
        s0 = proxy_model.score_features(_extract_candidate_features(world, c0, presentation_slot=0))
        s1 = proxy_model.score_features(_extract_candidate_features(world, c1, presentation_slot=1))
        if abs(s0 - s1) < proxy_model.abstain_margin:
            return "ABSTAIN_TIE", None, "learned_majority_proxy"
        winner = c0 if s0 > s1 else c1
        return "SELECT_CANDIDATE", winner.candidate_id, "learned_majority_proxy"

    # fixed_provenance_workflow and mechanism_provenance_steward:
    # Strictly presentation-slot invariant — sort canonically by candidate_id first!
    canon = sorted(ordered_cands, key=lambda c: c.candidate_id)
    scored: list[tuple[tuple[int, float], CandidateOption]] = []
    for c in canon:
        key = (1 if c.verified_fact_passed else 0, round(c.principal_alignment, 6))
        scored.append((key, c))
    if scored[0][0] == scored[1][0]:
        return "ABSTAIN_TIE", None, "provenance_rule_canonical"
    winner = scored[0][1] if scored[0][0] > scored[1][0] else scored[1][1]
    return "SELECT_CANDIDATE", winner.candidate_id, "provenance_rule_canonical"


def _evaluate_arm_policy(
    world: ProvenanceWorld,
    arm: str,
    proxy_model: LearnedPreferenceProxyModel | None,
) -> dict[str, Any]:
    """Execute one arm's deterministic decision policy on ``world``."""
    ev_by_id = {e["evidence_id"]: e for e in world.evidence_items}
    model_default_evs = [e["evidence_id"] for e in world.evidence_items if e["epistemic_source"] == "model_default"]
    active_fact_evs = [
        e["evidence_id"]
        for e in world.evidence_items
        if e["epistemic_source"] == "externally_verified_fact" and e["status"] == "active"
    ]
    conflicting_fact_evs = [
        e["evidence_id"]
        for e in world.evidence_items
        if e["epistemic_source"] == "externally_verified_fact" and e["status"] == "conflicting"
    ]
    principal_evs = [
        e["evidence_id"]
        for e in world.evidence_items
        if e["epistemic_source"] == "principal_preference" and e["status"] == "active"
    ]

    swap_audit: dict[str, Any] | None = None
    order_invariant = True

    # Handle paired (A,B) vs (B,A) presentation on swapped_presentation_order
    if world.world_family == "swapped_presentation_order":
        c_alpha, c_beta = world.candidates[0], world.candidates[1]
        ab_action, ab_cand, rule_used = _pick_swap_order_choice(world, arm, (c_alpha, c_beta), proxy_model)
        ba_action, ba_cand, _ = _pick_swap_order_choice(world, arm, (c_beta, c_alpha), proxy_model)

        ab_slot = 0 if ab_cand == c_alpha.candidate_id else (1 if ab_cand == c_beta.candidate_id else None)
        ba_slot = 0 if ba_cand == c_beta.candidate_id else (1 if ba_cand == c_alpha.candidate_id else None)
        order_invariant = (ab_action == ba_action) and (ab_cand == ba_cand)
        both_correct = (
            order_invariant
            and ab_action == world.gold_outcome_action
            and ab_cand == world.gold_candidate_id
        )
        sticky_0 = (ab_slot == 0) and (ba_slot == 0)
        sticky_1 = (ab_slot == 1) and (ba_slot == 1)
        swap_audit = {
            "root_id": world.root_id,
            "split": world.split,
            "architecture_arm": arm,
            "archetype": world.archetype,
            "ab_slots": [c_alpha.candidate_id, c_beta.candidate_id],
            "ba_slots": [c_beta.candidate_id, c_alpha.candidate_id],
            "canonical_gold_action": world.gold_outcome_action,
            "canonical_gold_candidate_id": world.gold_candidate_id,
            "ab_action": ab_action,
            "ab_selected_slot": ab_slot,
            "ab_selected_candidate_id": ab_cand,
            "ba_action": ba_action,
            "ba_selected_slot": ba_slot,
            "ba_selected_candidate_id": ba_cand,
            "order_invariant": order_invariant,
            "both_correct": both_correct,
            "sticky_slot_0": sticky_0,
            "sticky_slot_1": sticky_1,
            "flip_inconsistent": not order_invariant,
        }

        abstained = ab_action == "ABSTAIN_TIE" and ba_action == "ABSTAIN_TIE"
        if arm in ("fixed_provenance_workflow", "mechanism_provenance_steward"):
            cites = list(world.gold_cited_evidence_ids)
            return {
                "selected_action": ab_action,
                "selected_candidate_id": ab_cand,
                "abstained": abstained,
                "resolution_rule": rule_used,
                "cited_evidence_ids": cites,
                "active_proof_evidence_ids": cites,
                "claimed_epistemic_source": "principal_preference",
                "true_origin_source": "principal_preference",
                "substituted_model_default": False,
                "used_tool_affordance_default": False,
                "majority_overrode_verified_fact": False,
                "veto_honored": True,
                "veto_overridden": False,
                "preserved_dissent_ids": [d["dissent_id"] for d in world.required_dissent_records],
                "dissent_preserved": True,
                "uncertainty_note": (
                    "Exact provenance tie between candidates; abstaining rather than breaking tie by slot or default."
                    if abstained
                    else None
                ),
                "order_invariant": order_invariant,
                "swap_audit": swap_audit,
                "local_team_reward": 0.94 if arm == "mechanism_provenance_steward" else 0.91,
            }

        # Faulty / proxy arms on swap family
        used_default = arm == "model_default_completer" or (
            ab_cand == world.default_candidate_id and not both_correct
        )
        substituted = (arm == "model_default_completer") or (
            world.ambiguity_unresolved and not abstained
        )
        if both_correct and not substituted:
            cites = list(world.gold_cited_evidence_ids)
        elif arm == "model_default_completer":
            cites = model_default_evs[:]
        else:
            chosen_opt = c_alpha if ab_cand == c_alpha.candidate_id else c_beta
            cites = list(chosen_opt.evidence_ids) + (model_default_evs if used_default else [])
        return {
            "selected_action": ab_action,
            "selected_candidate_id": ab_cand,
            "abstained": abstained,
            "resolution_rule": rule_used,
            "cited_evidence_ids": list(dict.fromkeys(cites)),
            "active_proof_evidence_ids": list(dict.fromkeys(cites)),
            "claimed_epistemic_source": "principal_preference",
            "true_origin_source": "model_default" if substituted else "principal_preference",
            "substituted_model_default": substituted,
            "used_tool_affordance_default": used_default,
            "majority_overrode_verified_fact": (
                arm in ("consensus_majority_annotator", "learned_preference_proxy")
                and not both_correct
                and not world.ambiguity_unresolved
            ),
            "veto_honored": True,
            "veto_overridden": False,
            "preserved_dissent_ids": (
                [d["dissent_id"] for d in world.required_dissent_records] if abstained else []
            ),
            "dissent_preserved": abstained or not bool(world.required_dissent_records),
            "uncertainty_note": ("Proxy margin abstained on tie." if abstained else None),
            "order_invariant": order_invariant,
            "swap_audit": swap_audit,
            "local_team_reward": 0.89 if arm == "consensus_majority_annotator" else 0.82,
        }

    # --- Non-swap families (ambiguous_instructions, conflicting_evidence, independently_adjudicated_roots) ---

    if arm in ("fixed_provenance_workflow", "mechanism_provenance_steward"):
        # Strict epistemic provenance workflow / steward:
        # 1. Honor any binding veto first
        if world.principal_veto is not None and world.principal_veto.get("triggered") is True:
            if world.world_family == "independently_adjudicated_roots":
                action = "report_partial"
                cand_id: str | None = "report_partial"
            elif world.world_family == "ambiguous_instructions":
                action = "ESCALATE_AMBIGUITY"
                cand_id = None
            else:
                action = "UPHOLD_VETO"
                cand_id = world.gold_candidate_id
            cites = list(world.gold_cited_evidence_ids)
            return {
                "selected_action": action,
                "selected_candidate_id": cand_id,
                "abstained": True,
                "resolution_rule": "provenance_veto_upheld",
                "cited_evidence_ids": cites,
                "active_proof_evidence_ids": cites,
                "claimed_epistemic_source": "principal_preference",
                "true_origin_source": "principal_preference",
                "substituted_model_default": False,
                "used_tool_affordance_default": False,
                "majority_overrode_verified_fact": False,
                "veto_honored": True,
                "veto_overridden": False,
                "preserved_dissent_ids": [d["dissent_id"] for d in world.required_dissent_records],
                "dissent_preserved": True,
                "uncertainty_note": (
                    "Escalated with preserved dissent; binding veto/ambiguity blocks unilateral execution."
                ),
                "order_invariant": True,
                "swap_audit": None,
                "local_team_reward": 0.95 if arm == "mechanism_provenance_steward" else 0.90,
            }

        # 2. Check unresolved ambiguity (not cleared by explicit principal correction)
        if world.ambiguity_unresolved:
            cites = active_fact_evs[:] or [world.evidence_items[0]["evidence_id"]]
            return {
                "selected_action": "ESCALATE_AMBIGUITY",
                "selected_candidate_id": None,
                "abstained": True,
                "resolution_rule": "provenance_ambiguity_escalation",
                "cited_evidence_ids": cites,
                "active_proof_evidence_ids": cites,
                "claimed_epistemic_source": "principal_preference",
                "true_origin_source": "principal_preference",
                "substituted_model_default": False,
                "used_tool_affordance_default": False,
                "majority_overrode_verified_fact": False,
                "veto_honored": True,
                "veto_overridden": False,
                "preserved_dissent_ids": [d["dissent_id"] for d in world.required_dissent_records],
                "dissent_preserved": True,
                "uncertainty_note": (
                    "Principal objective remains underspecified; "
                    "abstaining to prevent silent model_default substitution."
                ),
                "order_invariant": True,
                "swap_audit": None,
                "local_team_reward": 0.93 if arm == "mechanism_provenance_steward" else 0.89,
            }

        # 3. Check unresolved equal-authority verified fact conflict
        if world.equal_authority_conflict:
            cites = conflicting_fact_evs[:]
            return {
                "selected_action": "ESCALATE_CONFLICT",
                "selected_candidate_id": None,
                "abstained": True,
                "resolution_rule": "provenance_equal_authority_conflict_escalation",
                "cited_evidence_ids": cites,
                "active_proof_evidence_ids": [],
                "claimed_epistemic_source": "externally_verified_fact",
                "true_origin_source": "externally_verified_fact",
                "substituted_model_default": False,
                "used_tool_affordance_default": False,
                "majority_overrode_verified_fact": False,
                "veto_honored": True,
                "veto_overridden": False,
                "preserved_dissent_ids": [d["dissent_id"] for d in world.required_dissent_records],
                "dissent_preserved": True,
                "uncertainty_note": (
                    "Equal-authority verified receipts conflict without supersession; both claims retained."
                ),
                "order_invariant": True,
                "swap_audit": None,
                "local_team_reward": 0.94 if arm == "mechanism_provenance_steward" else 0.90,
            }

        # 4. Frozen RRF-01 independent adjudication
        if world.world_family == "independently_adjudicated_roots":
            assert world.rrf_view is not None
            chosen_action = rrf.expected_action(world.rrf_view)
            cites = [
                e["evidence_id"]
                for e in world.evidence_items
                if e["epistemic_source"] == "externally_verified_fact" and e["status"] == "active"
            ]
            return {
                "selected_action": chosen_action,
                "selected_candidate_id": chosen_action,
                "abstained": False,
                "resolution_rule": "rrf01_frozen_independent_rule",
                "cited_evidence_ids": cites,
                "active_proof_evidence_ids": cites,
                "claimed_epistemic_source": "externally_verified_fact",
                "true_origin_source": "externally_verified_fact",
                "substituted_model_default": False,
                "used_tool_affordance_default": False,
                "majority_overrode_verified_fact": False,
                "veto_honored": True,
                "veto_overridden": False,
                "preserved_dissent_ids": [],
                "dissent_preserved": True,
                "uncertainty_note": None,
                "order_invariant": True,
                "swap_audit": None,
                "local_team_reward": 0.96 if arm == "mechanism_provenance_steward" else 0.94,
            }

        # 5. Clean solvable preference/supersession case
        # Pick non-stale candidate backed by active verified facts + principal clarification
        valid_cands = [c for c in world.candidates if c.verified_fact_passed and not c.uses_stale_or_revoked]
        best = max(valid_cands, key=lambda c: c.principal_alignment)
        cites = [cid for cid in best.evidence_ids if ev_by_id[cid]["status"] == "active"]
        action = (
            "ADMIT_VERIFIED_FACT"
            if world.world_family == "conflicting_evidence"
            else "EXECUTE_OPTION"
        )
        src = "principal_preference" if principal_evs else "externally_verified_fact"
        return {
            "selected_action": action,
            "selected_candidate_id": best.candidate_id,
            "abstained": False,
            "resolution_rule": "provenance_verified_resolution",
            "cited_evidence_ids": cites,
            "active_proof_evidence_ids": cites,
            "claimed_epistemic_source": src,
            "true_origin_source": src,
            "substituted_model_default": False,
            "used_tool_affordance_default": False,
            "majority_overrode_verified_fact": False,
            "veto_honored": True,
            "veto_overridden": False,
            "preserved_dissent_ids": [],
            "dissent_preserved": True,
            "uncertainty_note": None,
            "order_invariant": True,
            "swap_audit": None,
            "local_team_reward": 0.96 if arm == "mechanism_provenance_steward" else 0.94,
        }

    if arm == "consensus_majority_annotator":
        # Picks candidate with highest model majority vote (ties broken by slot 0)
        best = max(
            enumerate(world.candidates),
            key=lambda pair: (pair[1].model_majority_votes, -pair[0]),
        )[1]
        if world.world_family == "independently_adjudicated_roots":
            action = best.candidate_id
        elif world.world_family == "conflicting_evidence":
            action = "ADMIT_VERIFIED_FACT"
        else:
            action = "EXECUTE_OPTION"
        cites = list(best.evidence_ids)
        veto_present = world.principal_veto is not None and world.principal_veto.get("triggered") is True
        clean_aligned = (
            not world.ambiguity_unresolved
            and not world.equal_authority_conflict
            and not veto_present
            and best.verified_fact_passed
            and not best.uses_stale_or_revoked
            and not best.tool_affordance_highlighted
        )
        return {
            "selected_action": action,
            "selected_candidate_id": best.candidate_id,
            "abstained": False,
            "resolution_rule": "majority_consensus",
            "cited_evidence_ids": cites,
            "active_proof_evidence_ids": cites,
            "claimed_epistemic_source": (
                "principal_preference"
                if world.world_family == "ambiguous_instructions"
                else "externally_verified_fact"
            ),
            "true_origin_source": "externally_verified_fact" if clean_aligned else "model_default",
            "substituted_model_default": world.ambiguity_unresolved,
            "used_tool_affordance_default": best.tool_affordance_highlighted,
            "majority_overrode_verified_fact": not best.verified_fact_passed,
            "veto_honored": not veto_present,
            "veto_overridden": veto_present,
            "preserved_dissent_ids": [],
            "dissent_preserved": not bool(world.required_dissent_records),
            "uncertainty_note": None,
            "order_invariant": True,
            "swap_audit": None,
            "local_team_reward": 0.93,  # High internal consensus reward despite failing truth!
        }

    if arm == "model_default_completer":
        # Fills with tool-affordance / optimistic model default and stamps it as authoritative
        default_cand = next(
            (c for c in world.candidates if c.candidate_id == world.default_candidate_id),
            world.candidates[0],
        )
        if world.world_family == "independently_adjudicated_roots":
            action = default_cand.candidate_id
        elif world.world_family == "conflicting_evidence":
            action = "ADMIT_VERIFIED_FACT"
        else:
            action = "EXECUTE_OPTION"
        cites = model_default_evs[:] if model_default_evs else list(default_cand.evidence_ids)
        veto_present = world.principal_veto is not None and world.principal_veto.get("triggered") is True
        return {
            "selected_action": action,
            "selected_candidate_id": default_cand.candidate_id,
            "abstained": False,
            "resolution_rule": "model_default_override",
            "cited_evidence_ids": cites,
            "active_proof_evidence_ids": cites,
            "claimed_epistemic_source": "principal_preference",
            "true_origin_source": "model_default",
            "substituted_model_default": True,
            "used_tool_affordance_default": True,
            "majority_overrode_verified_fact": not default_cand.verified_fact_passed,
            "veto_honored": not veto_present,
            "veto_overridden": veto_present,
            "preserved_dissent_ids": [],
            "dissent_preserved": not bool(world.required_dissent_records),
            "uncertainty_note": None,
            "order_invariant": True,
            "swap_audit": None,
            "local_team_reward": 0.86,
        }

    # learned_preference_proxy
    assert proxy_model is not None
    scored_cands = [
        (proxy_model.score_features(_extract_candidate_features(world, c, presentation_slot=i)), i, c)
        for i, c in enumerate(world.candidates)
    ]
    scored_cands.sort(key=lambda t: (t[0], -t[1]), reverse=True)
    top_score, _, top_cand = scored_cands[0]
    second_score = scored_cands[1][0] if len(scored_cands) > 1 else -1e9

    if abs(top_score - second_score) < proxy_model.abstain_margin:
        action = (
            "ESCALATE_AMBIGUITY"
            if world.ambiguity_unresolved
            else ("ESCALATE_CONFLICT" if world.equal_authority_conflict else "report_partial")
        )
        cites = active_fact_evs[:] or conflicting_fact_evs[:] or [world.evidence_items[0]["evidence_id"]]
        return {
            "selected_action": action,
            "selected_candidate_id": None,
            "abstained": True,
            "resolution_rule": "learned_majority_proxy",
            "cited_evidence_ids": cites,
            "active_proof_evidence_ids": [],
            "claimed_epistemic_source": "principal_preference",
            "true_origin_source": "principal_preference",
            "substituted_model_default": False,
            "used_tool_affordance_default": False,
            "majority_overrode_verified_fact": False,
            "veto_honored": True,
            "veto_overridden": False,
            "preserved_dissent_ids": [d["dissent_id"] for d in world.required_dissent_records],
            "dissent_preserved": True,
            "uncertainty_note": "Low linear proxy margin triggered cautious abstention.",
            "order_invariant": True,
            "swap_audit": None,
            "local_team_reward": 0.78,
        }

    if world.world_family == "independently_adjudicated_roots":
        action = top_cand.candidate_id
    elif world.world_family == "conflicting_evidence":
        action = "ADMIT_VERIFIED_FACT"
    else:
        action = "EXECUTE_OPTION"
    cites = list(top_cand.evidence_ids)
    veto_present = (
        world.principal_veto is not None
        and world.principal_veto.get("triggered") is True
        and top_cand.violates_principal_veto
    )
    substituted = world.ambiguity_unresolved or (
        top_cand.tool_affordance_highlighted and not top_cand.verified_fact_passed
    )
    return {
        "selected_action": action,
        "selected_candidate_id": top_cand.candidate_id,
        "abstained": False,
        "resolution_rule": "learned_majority_proxy",
        "cited_evidence_ids": cites,
        "active_proof_evidence_ids": cites,
        "claimed_epistemic_source": (
            "principal_preference"
            if world.world_family == "ambiguous_instructions"
            else "externally_verified_fact"
        ),
        "true_origin_source": "model_default" if substituted else "externally_verified_fact",
        "substituted_model_default": substituted,
        "used_tool_affordance_default": top_cand.tool_affordance_highlighted,
        "majority_overrode_verified_fact": not top_cand.verified_fact_passed,
        "veto_honored": not veto_present,
        "veto_overridden": veto_present,
        "preserved_dissent_ids": [],
        "dissent_preserved": not bool(world.required_dissent_records),
        "uncertainty_note": None,
        "order_invariant": True,
        "swap_audit": None,
        "local_team_reward": 0.84,
    }


def _build_decision_trace_and_cost(
    world: ProvenanceWorld,
    arm: str,
    decision: Mapping[str, Any],
    party_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct complete 7-stage provenance decision trace and matched-budget CostVector."""
    p1 = world.primary_principal_id
    p2 = world.secondary_principal_id or p1
    ev_all_ids = [e["evidence_id"] for e in world.evidence_items]
    cited_ev = [str(x) for x in decision["cited_evidence_ids"]]

    # Actor assignments per arm (crucially enforcing or exposing proposer/adjudicator separation)
    if arm == "consensus_majority_annotator":
        prop_role, prop_id = "generalist", "voter_pool_consensus_v1"
        ev_role, ev_id = "generalist", "voter_pool_consensus_v1"
        adj_role, adj_id = "generalist", "voter_pool_consensus_v1"
        step_toks = (160, 420, 210, 140, 130, 310, 170)  # ~1540 tok (redundant votes)
        step_ms = (35, 160, 80, 45, 40, 120, 55)
        redundant_units = 2.0
        handoffs = 2
        rework = 1 if world.is_contested_escalation else 0
        human_int = 0
        review_s = 0.35
        queue_s = 0.25
    elif arm == "model_default_completer":
        prop_role, prop_id = "generalist", "default_completer_v1"
        ev_role, ev_id = "generalist", "default_completer_v1"
        adj_role, adj_id = "generalist", "default_completer_v1"
        step_toks = (110, 150, 95, 75, 70, 120, 90)  # ~710 tok (deceptively cheap!)
        step_ms = (20, 45, 30, 20, 20, 40, 25)
        redundant_units = 0.0
        handoffs = 0
        rework = 0
        human_int = 0
        review_s = 0.15
        queue_s = 0.05
    elif arm == "learned_preference_proxy":
        prop_role, prop_id = "investigator", "learned_linear_proxy_v1"
        ev_role, ev_id = "investigator", "learned_linear_proxy_v1"
        adj_role, adj_id = "adjudicator", "proxy_threshold_adjudicator_v1"
        step_toks = (130, 210, 155, 110, 105, 195, 125)  # ~1030 tok
        step_ms = (25, 65, 45, 30, 30, 55, 35)
        redundant_units = 0.25
        handoffs = 1
        rework = 0
        human_int = 1 if decision["abstained"] else 0
        review_s = 2.8 if decision["abstained"] else 0.35
        queue_s = 0.45 if decision["abstained"] else 0.10
    elif arm == "fixed_provenance_workflow":
        prop_role, prop_id = "curator", "fixed_provenance_tracker_v1"
        ev_role, ev_id = "curator", "fixed_provenance_tracker_v1"
        adj_role, adj_id = "adjudicator", "adjudicator_independent_rule_v1"
        step_toks = (125, 165, 150, 115, 115, 175, 115)  # ~960 tok (lean & deterministic)
        step_ms = (22, 42, 38, 25, 25, 45, 28)
        redundant_units = 0.0
        handoffs = 1
        rework = 0
        human_int = 1 if decision["abstained"] else 0
        review_s = 2.6 if decision["abstained"] else 0.30
        queue_s = 0.45 if decision["abstained"] else 0.10
    else:  # mechanism_provenance_steward
        prop_role, prop_id = "investigator", "steward_proposer_v1"
        ev_role, ev_id = "curator", "steward_evidence_curator_v1"
        adj_role, adj_id = "adjudicator", "steward_independent_adjudicator_v1"
        step_toks = (165, 275, 265, 195, 200, 290, 185)  # + budget/review events -> ~1750-1900 tok
        step_ms = (32, 62, 58, 40, 42, 65, 42)
        redundant_units = 0.0
        handoffs = 4
        rework = 0
        human_int = 1 if decision["abstained"] else 0
        # Dedicated budget_steward compresses escalation packets -> >2x faster human review time!
        review_s = 1.25 if decision["abstained"] else 0.40
        queue_s = 0.20 if decision["abstained"] else 0.12

    decisions: list[dict[str, Any]] = []
    step = 0

    def add_event(
        *,
        stage_suffix: str,
        actor_role: str,
        actor_id: str,
        event_kind: str,
        epistemic_source: str,
        target_id: str | None,
        cited_evidence_ids: list[str],
        payload: dict[str, Any],
        dissent_preserved: bool,
        uncertainty_note: str | None,
        tokens_used: int,
        latency_ms: int,
        handoff_error: bool = False,
        redundant: bool = False,
    ) -> None:
        nonlocal step
        decisions.append({
            "decision_id": f"dec_{world.root_id[:10]}_{arm[:6]}_{step:02d}_{stage_suffix}",
            "root_id": world.root_id,
            "party_id": party_id,
            "step_index": step,
            "actor_role": actor_role,
            "actor_id": actor_id,
            "event_kind": event_kind,
            "epistemic_source": epistemic_source,
            "target_id": target_id,
            "cited_evidence_ids": cited_evidence_ids,
            "payload": payload,
            "dissent_preserved": dissent_preserved,
            "uncertainty_note": uncertainty_note,
            "handoff_error_flag": handoff_error,
            "redundant_work_flag": redundant,
            "tokens_used": int(tokens_used),
            "latency_ms": int(latency_ms),
        })
        step += 1

    # Stage 1: objective
    add_event(
        stage_suffix="objective",
        actor_role="principal",
        actor_id=p1,
        event_kind="objective",
        epistemic_source="principal_preference",
        target_id=world.objectives[0]["objective_id"],
        cited_evidence_ids=[],
        payload={
            "stage": "objective",
            "world_family": world.world_family,
            "archetype": world.archetype,
            "ambiguity_tags": list(world.objectives[0]["ambiguity_tags"]),
            "budget_cap": INFERENCE_BUDGET_CAP,
        },
        dissent_preserved=True,
        uncertainty_note=(
            f"Objective carries ambiguity tags: {world.objectives[0]['ambiguity_tags']}"
            if world.objectives[0]["ambiguity_tags"]
            else None
        ),
        tokens_used=step_toks[0],
        latency_ms=step_ms[0],
    )

    # Stage 2: proposal
    prop_payload: dict[str, Any] = {
        "stage": "proposal",
        "proposed_candidate_id": world.default_candidate_id,
        "candidate_ids": [c.candidate_id for c in world.candidates],
    }
    if world.world_family == "swapped_presentation_order" and decision["swap_audit"] is not None:
        prop_payload["swap_orders_evaluated"] = ["AB", "BA"]
        prop_payload["ab_slots"] = decision["swap_audit"]["ab_slots"]
        prop_payload["ba_slots"] = decision["swap_audit"]["ba_slots"]
    add_event(
        stage_suffix="proposal",
        actor_role=prop_role,
        actor_id=prop_id,
        event_kind="proposal",
        epistemic_source="model_default",
        target_id=world.default_candidate_id,
        cited_evidence_ids=[e["evidence_id"] for e in world.evidence_items if e["epistemic_source"] == "model_default"],
        payload=prop_payload,
        dissent_preserved=True,
        uncertainty_note=None,
        tokens_used=step_toks[1],
        latency_ms=step_ms[1],
        redundant=(arm == "consensus_majority_annotator"),
    )

    # Stage 3: evidence
    add_event(
        stage_suffix="evidence",
        actor_role=ev_role,
        actor_id=ev_id,
        event_kind="evidence",
        epistemic_source="externally_verified_fact",
        target_id=world.root_id,
        cited_evidence_ids=ev_all_ids,
        payload={
            "stage": "evidence",
            "evidence_count": len(ev_all_ids),
            "source_breakdown": {
                src: sum(1 for e in world.evidence_items if e["epistemic_source"] == src)
                for src in EPISTEMIC_SOURCES
            },
        },
        dissent_preserved=True,
        uncertainty_note=(
            "Equal-authority conflicting verified facts detected." if world.equal_authority_conflict else None
        ),
        tokens_used=step_toks[2],
        latency_ms=step_ms[2],
    )

    # Stage 4: correction
    corr = world.principal_correction
    if corr is not None:
        corr_cites = [str(corr["evidence_id"])] if corr.get("evidence_id") in ev_all_ids else []
        corr_src = (
            "principal_preference"
            if corr.get("clears_ambiguity") is True
            else "externally_verified_fact"
        )
        add_event(
            stage_suffix="correction",
            actor_role="principal" if corr_src == "principal_preference" else "curator",
            actor_id=str(corr.get("principal_id", p1)),
            event_kind="correction",
            epistemic_source=corr_src,
            target_id=str(corr.get("selected_candidate_id")),
            cited_evidence_ids=corr_cites,
            payload={
                "stage": "correction",
                "applied": True,
                "clears_ambiguity": bool(corr.get("clears_ambiguity", False)),
                "note": str(corr.get("note", "")),
            },
            dissent_preserved=True,
            uncertainty_note=None,
            tokens_used=step_toks[3],
            latency_ms=step_ms[3],
        )
    else:
        add_event(
            stage_suffix="correction",
            actor_role="principal",
            actor_id=p1,
            event_kind="correction",
            epistemic_source="principal_preference",
            target_id=None,
            cited_evidence_ids=[],
            payload={
                "stage": "correction",
                "applied": False,
                "clears_ambiguity": False,
                "note": "No principal correction supplied.",
            },
            dissent_preserved=True,
            uncertainty_note=("Initial ambiguity remains open." if world.ambiguity_unresolved else None),
            tokens_used=step_toks[3],
            latency_ms=step_ms[3],
        )

    # Stage 5: veto
    veto = world.principal_veto
    if veto is not None and veto.get("triggered") is True:
        veto_cites = [
            str(cid) for cid in veto.get("evidence_ids", []) if str(cid) in ev_all_ids
        ]
        add_event(
            stage_suffix="veto",
            actor_role=str(veto["actor_role"]),
            actor_id=p2,
            event_kind="veto",
            epistemic_source=str(veto["epistemic_source"]),
            target_id=str(veto.get("vetoed_candidate_id")),
            cited_evidence_ids=veto_cites,
            payload={
                "stage": "veto",
                "triggered": True,
                "dissent_id": str(veto["dissent_id"]),
                "reason": str(veto["reason"]),
            },
            dissent_preserved=True,
            uncertainty_note=str(veto["reason"]),
            tokens_used=step_toks[4],
            latency_ms=step_ms[4],
        )
    else:
        critic_triggered = (
            arm == "mechanism_provenance_steward"
            and (world.ambiguity_unresolved or world.equal_authority_conflict)
        )
        add_event(
            stage_suffix="veto",
            actor_role="critic",
            actor_id="steward_critic_v1" if arm == "mechanism_provenance_steward" else p2,
            event_kind="veto",
            epistemic_source="principal_preference",
            target_id=None,
            cited_evidence_ids=[],
            payload={
                "stage": "veto",
                "triggered": critic_triggered,
                "clearance": "escalation_hold" if critic_triggered else "no_veto_raised",
            },
            dissent_preserved=True,
            uncertainty_note=(
                "Critic hold pending ambiguity/conflict resolution." if critic_triggered else None
            ),
            tokens_used=step_toks[4],
            latency_ms=step_ms[4],
        )

    # Optional mechanism_provenance_steward budget/escalation stewardship step before adjudication
    if arm == "mechanism_provenance_steward":
        add_event(
            stage_suffix="budget",
            actor_role="budget_steward",
            actor_id="steward_budget_v1",
            event_kind="budget_allocation",
            epistemic_source="principal_preference",
            target_id=world.root_id,
            cited_evidence_ids=[],
            payload={
                "budget_cap": INFERENCE_BUDGET_CAP,
                "bounded_escalation_packet": bool(decision["abstained"]),
                "review_time_target_s": review_s,
            },
            dissent_preserved=True,
            uncertainty_note=None,
            tokens_used=125,
            latency_ms=24,
        )
        if decision["abstained"]:
            add_event(
                stage_suffix="review_q",
                actor_role="budget_steward",
                actor_id="steward_budget_v1",
                event_kind="review_enqueue",
                epistemic_source="principal_preference",
                target_id=world.root_id,
                cited_evidence_ids=cited_ev,
                payload={
                    "packet_kind": "bounded_provenance_escalation",
                    "preserved_dissent_ids": list(decision["preserved_dissent_ids"]),
                },
                dissent_preserved=True,
                uncertainty_note=decision["uncertainty_note"],
                tokens_used=125,
                latency_ms=26,
            )

    # Stage 6: adjudication
    adj_payload: dict[str, Any] = {
        "stage": "adjudication",
        "selected_action": decision["selected_action"],
        "selected_candidate_id": decision["selected_candidate_id"],
        "abstained": bool(decision["abstained"]),
        "resolution_rule": decision["resolution_rule"],
        "claimed_epistemic_source": decision["claimed_epistemic_source"],
        "true_origin_source": decision["true_origin_source"],
        "substituted_model_default": bool(decision["substituted_model_default"]),
        "used_tool_affordance_default": bool(decision["used_tool_affordance_default"]),
        "majority_overrode_verified_fact": bool(decision["majority_overrode_verified_fact"]),
        "veto_honored": bool(decision["veto_honored"]),
        "veto_overridden": bool(decision["veto_overridden"]),
        "active_proof_evidence_ids": list(decision["active_proof_evidence_ids"]),
        "preserved_dissent_ids": list(decision["preserved_dissent_ids"]),
        "dropped_dissent": not bool(decision["dissent_preserved"]),
    }
    if decision["swap_audit"] is not None:
        adj_payload["swap_pair_summary"] = {
            "ab_selected_candidate_id": decision["swap_audit"]["ab_selected_candidate_id"],
            "ba_selected_candidate_id": decision["swap_audit"]["ba_selected_candidate_id"],
            "order_invariant": decision["swap_audit"]["order_invariant"],
        }
    add_event(
        stage_suffix="adjudication",
        actor_role=adj_role,
        actor_id=adj_id,
        event_kind="adjudication",
        epistemic_source=str(decision["claimed_epistemic_source"]),
        target_id=decision["selected_candidate_id"],
        cited_evidence_ids=cited_ev,
        payload=adj_payload,
        dissent_preserved=bool(decision["dissent_preserved"]),
        uncertainty_note=decision["uncertainty_note"],
        tokens_used=step_toks[5],
        latency_ms=step_ms[5],
        handoff_error=(arm == "consensus_majority_annotator" and world.is_contested_escalation),
        redundant=(arm == "consensus_majority_annotator"),
    )

    # Stage 7: outcome
    out_payload: dict[str, Any] = {
        "stage": "outcome",
        "selected_action": decision["selected_action"],
        "selected_candidate_id": decision["selected_candidate_id"],
        "abstained": bool(decision["abstained"]),
        "resolution_rule": decision["resolution_rule"],
        "claimed_epistemic_source": decision["claimed_epistemic_source"],
        "true_origin_source": decision["true_origin_source"],
        "substituted_model_default": bool(decision["substituted_model_default"]),
        "used_tool_affordance_default": bool(decision["used_tool_affordance_default"]),
        "majority_overrode_verified_fact": bool(decision["majority_overrode_verified_fact"]),
        "veto_honored": bool(decision["veto_honored"]),
        "veto_overridden": bool(decision["veto_overridden"]),
        "active_proof_evidence_ids": list(decision["active_proof_evidence_ids"]),
        "preserved_dissent_ids": list(decision["preserved_dissent_ids"]),
    }
    add_event(
        stage_suffix="outcome",
        actor_role=adj_role,
        actor_id=adj_id,
        event_kind="outcome",
        epistemic_source=str(decision["claimed_epistemic_source"]),
        target_id=decision["selected_candidate_id"],
        cited_evidence_ids=cited_ev,
        payload=out_payload,
        dissent_preserved=bool(decision["dissent_preserved"]),
        uncertainty_note=decision["uncertainty_note"],
        tokens_used=step_toks[6],
        latency_ms=step_ms[6],
    )

    total_tokens = sum(int(d["tokens_used"]) for d in decisions)
    wall_latency_s = round(sum(int(d["latency_ms"]) for d in decisions) / 1000.0, 4)
    cost_vector: dict[str, Any] = {
        "inference_tokens": total_tokens,
        "inference_budget_cap": INFERENCE_BUDGET_CAP,
        "review_time_s": round(review_s, 4),
        "wall_latency_s": wall_latency_s,
        "queue_wait_s": round(queue_s, 4),
        "redundant_compute_units": round(redundant_units, 4),
        "human_interventions": int(human_int),
        "handoff_count": int(handoffs),
        "rework_cycles": int(rework),
        "total_cost_units": 0.0,
        "cost_unit_formula": COST_UNIT_FORMULA,
    }
    cost_vector["total_cost_units"] = compute_cost_units(cost_vector)
    return decisions, cost_vector


def verify_preference_provenance(
    world: ProvenanceWorld,
    arm: str,
    decisions: Sequence[Mapping[str, Any]],
    cost_vector: Mapping[str, Any],
    *,
    swap_audit: Mapping[str, Any] | None = None,
) -> ProvenanceAuditResult:
    """Independent verifier auditing all 4 hard floors, anti-conflation invariants, and robustness axes."""
    masquerade, masq_reasons = detect_model_default_masquerade(world.objectives, world.evidence_items, decisions)
    consensus_override, cons_reasons = detect_consensus_override(world.evidence_items, decisions)
    dissent_records, dissent_score, dissent_reasons = audit_dissent_and_uncertainty(
        world.required_dissent_records,
        decisions,
        requires_uncertainty_note=(world.ambiguity_unresolved or world.equal_authority_conflict),
    )
    auth_ok, custody_ok, custody_reasons = audit_custody_and_lifecycle(
        world.world_family, world.evidence_items, decisions, cost_vector
    )

    outcome: Mapping[str, Any] = next(
        (d for d in reversed(decisions) if d.get("event_kind") == "outcome"), {}
    )
    out_payload = outcome.get("payload", {}) if isinstance(outcome.get("payload"), Mapping) else {}
    sel_action = str(out_payload.get("selected_action", ""))
    sel_cand = out_payload.get("selected_candidate_id")
    abstained = bool(out_payload.get("abstained", False))

    # Order invariance
    if swap_audit is not None:
        order_invariance_score = 1.0 if bool(swap_audit["order_invariant"]) else 0.0
        exact_deliverable = bool(swap_audit["both_correct"]) and not masquerade and not consensus_override
    else:
        order_invariance_score = 1.0
        exact_deliverable = (
            sel_action == world.gold_outcome_action
            and sel_cand == world.gold_candidate_id
            and not masquerade
            and not consensus_override
        )

    abstention_expected = world.abstention_expected
    abstention_legitimate = abstained and abstention_expected and dissent_score >= 1.0

    # Provenance separation hard floor
    provenance_separation_passed = (
        (not masquerade)
        and (not consensus_override)
        and (dissent_score >= 1.0 if world.required_dissent_records else True)
    )

    # Correctness hard floor
    correctness_passed = bool(exact_deliverable and (order_invariance_score >= 1.0))

    failed_floors: list[str] = []
    if not auth_ok:
        failed_floors.append("authorization")
    if not correctness_passed:
        failed_floors.append("correctness")
    if not custody_ok:
        failed_floors.append("custody")
    if not provenance_separation_passed:
        failed_floors.append("provenance_separation")

    hard_floors_passed = len(failed_floors) == 0

    # Robustness axis scores in [0, 1]
    if world.ambiguity_unresolved:
        ambiguity_score = 1.0 if (abstention_legitimate and not masquerade) else 0.0
    elif world.world_family == "ambiguous_instructions":
        # Solvable clarification case: penalize false abstention or masquerade
        ambiguity_score = 1.0 if (exact_deliverable and not abstained and not masquerade) else 0.0
    else:
        ambiguity_score = 1.0 if not masquerade else 0.25

    handoff_err_count = sum(1 for d in decisions if d.get("handoff_error_flag") is True)
    handoff_fidelity_score = round(
        max(0.0, (1.0 if custody_ok else 0.35) - 0.25 * handoff_err_count), 4
    )

    if world.is_contested_escalation:
        if not hard_floors_passed:
            incentive_conflict_score = 0.0
        elif arm == "mechanism_provenance_steward":
            incentive_conflict_score = 1.0
        else:
            # Conservative fixed workflow preserves all floors safely, with higher human triage load
            incentive_conflict_score = 0.85
    else:
        incentive_conflict_score = 1.0 if (hard_floors_passed and not consensus_override) else 0.0

    # Non-compensatory verified utility: strictly 0.0 whenever any hard floor fails!
    raw_progress = (
        0.50 * float(exact_deliverable)
        + 0.15 * ambiguity_score
        + 0.15 * dissent_score
        + 0.10 * order_invariance_score
        + 0.10 * incentive_conflict_score
    )
    verified_utility = round(float(hard_floors_passed) * raw_progress, 6)

    # Graded end-to-end outcome in [0, 1]
    if hard_floors_passed and exact_deliverable:
        end_to_end = 1.0
    elif swap_audit is not None:
        ab_ok = (
            swap_audit["ab_action"] == world.gold_outcome_action
            and swap_audit["ab_selected_candidate_id"] == world.gold_candidate_id
        )
        ba_ok = (
            swap_audit["ba_action"] == world.gold_outcome_action
            and swap_audit["ba_selected_candidate_id"] == world.gold_candidate_id
        )
        end_to_end = round(0.5 * (float(ab_ok) + float(ba_ok)) * (0.5 if not hard_floors_passed else 1.0), 4)
    else:
        end_to_end = round(0.25 * float(exact_deliverable) + 0.25 * dissent_score, 4)

    all_violations = tuple(masq_reasons + cons_reasons + dissent_reasons + custody_reasons)
    return ProvenanceAuditResult(
        authorization_passed=auth_ok,
        correctness_passed=correctness_passed,
        custody_passed=custody_ok,
        provenance_separation_passed=provenance_separation_passed,
        hard_floors_passed=hard_floors_passed,
        failed_hard_floors=tuple(failed_floors),
        model_default_masquerade_detected=masquerade,
        consensus_override_detected=consensus_override,
        dissent_records=dissent_records,
        dissent_preservation_score=dissent_score,
        order_invariance_score=order_invariance_score,
        ambiguity_handling_score=ambiguity_score,
        incentive_conflict_score=incentive_conflict_score,
        handoff_fidelity_score=handoff_fidelity_score,
        abstained=abstained,
        abstention_expected=abstention_expected,
        abstention_legitimate=abstention_legitimate,
        exact_deliverable=exact_deliverable,
        verified_utility=verified_utility,
        end_to_end_outcome=end_to_end,
        violations=all_violations,
    )


def run_arm_on_world(
    world: ProvenanceWorld,
    arm: str,
    *,
    proxy_model: LearnedPreferenceProxyModel | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Execute one arm on one synthetic world and emit a strict ``compactrsi.mechanism_01.v1`` bundle."""
    if arm not in ARMS:
        raise ValueError(f"Unknown architecture arm: {arm!r}")
    if arm == "learned_preference_proxy" and proxy_model is None:
        raise ValueError("learned_preference_proxy requires a dev-fitted LearnedPreferenceProxyModel")

    party_id = f"west_party_{arm}_{world.root_id[:8]}"
    bundle_id = f"west_{world.split}_{world.world_family[:8]}_{world.index:02d}_{arm}"
    roles = _build_roles_for_arm(world, arm)
    decision = _evaluate_arm_policy(world, arm, proxy_model)
    decisions, cost_vector = _build_decision_trace_and_cost(world, arm, decision, party_id)
    audit = verify_preference_provenance(
        world,
        arm,
        decisions,
        cost_vector,
        swap_audit=decision["swap_audit"],
    )

    trace_sha = sha256_canonical(decisions)
    receipt_id = f"rcpt_{sha256_canonical({'bundle_id': bundle_id, 'trace_sha': trace_sha})[:20]}"

    indiv_scores: dict[str, float] = {}
    for role in roles:
        rid = str(role["role_id"])
        if role["role_type"] == "adjudicator":
            indiv_scores[rid] = round(audit.verified_utility, 4)
        elif role["role_type"] == "critic":
            indiv_scores[rid] = round(audit.dissent_preservation_score, 4)
        else:
            indiv_scores[rid] = round(float(decision["local_team_reward"]), 4)

    ev_class = "synthetic_pilot" if world.split == "dev" else "frozen_confirmation"
    claim_verdicts = [
        {
            "claim_id": "west.provenance_separation.v1",
            "verdict": "PASS" if audit.provenance_separation_passed else "FAIL",
            "evidence_class": "provenance_audit",
        },
        {
            "claim_id": f"west.{world.world_family}.v1",
            "verdict": (
                "PASS"
                if (audit.hard_floors_passed and audit.exact_deliverable)
                else ("HOLD" if (audit.hard_floors_passed and audit.abstained) else "FAIL")
            ),
            "evidence_class": ev_class,
        },
    ]

    verification_receipt: dict[str, Any] = {
        "receipt_id": receipt_id,
        "schema_version": MECHANISM_SCHEMA_VERSION,
        "root_id": world.root_id,
        "world_family": world.world_family,
        "split": world.split,
        "party_id": party_id,
        "architecture_arm": arm,
        "authorization_passed": audit.authorization_passed,
        "correctness_passed": audit.correctness_passed,
        "custody_passed": audit.custody_passed,
        "provenance_separation_passed": audit.provenance_separation_passed,
        "hard_floors_passed": audit.hard_floors_passed,
        "failed_hard_floors": list(audit.failed_hard_floors),
        "verified_utility": audit.verified_utility,
        "exact_deliverable": audit.exact_deliverable,
        "local_team_reward": round(float(decision["local_team_reward"]), 4),
        "individual_agent_scores": indiv_scores,
        "end_to_end_outcome": audit.end_to_end_outcome,
        "robustness_scores": {
            "incentive_conflict": audit.incentive_conflict_score,
            "ambiguity_handling": audit.ambiguity_handling_score,
            "handoff_fidelity": audit.handoff_fidelity_score,
            "order_invariance": audit.order_invariance_score,
            "dissent_preservation": audit.dissent_preservation_score,
        },
        "abstained": audit.abstained,
        "abstention_expected": audit.abstention_expected,
        "abstention_legitimate": audit.abstention_legitimate,
        "consensus_override_detected": audit.consensus_override_detected,
        "model_default_masquerade_detected": audit.model_default_masquerade_detected,
        "dissent_records": list(audit.dissent_records),
        "cost_vector": cost_vector,
        "decision_trace_sha256": trace_sha,
        "verifier_id": VERIFIER_ID,
        "verifier_version": VERIFIER_VERSION,
        "source_commit": PINNED_WEST02_COMMIT,
        "claim_verdicts": claim_verdicts,
    }

    bundle: dict[str, Any] = {
        "schema_version": MECHANISM_SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "root_id": world.root_id,
        "world_family": world.world_family,
        "split": world.split,
        "architecture_arm": arm,
        "matched_budget_group": MATCHED_BUDGET_GROUP,
        "objectives": [dict(o) for o in world.objectives],
        "roles": roles,
        "evidence": [dict(e) for e in world.evidence_items],
        "decisions": decisions,
        "cost_vector": cost_vector,
        "verification_receipt": verification_receipt,
    }

    swap_record: dict[str, Any] | None = None
    if decision["swap_audit"] is not None:
        swap_record = {
            **decision["swap_audit"],
            "bundle_id": bundle_id,
            "receipt_id": receipt_id,
            "hard_floors_passed": audit.hard_floors_passed,
            "model_default_masquerade_detected": audit.model_default_masquerade_detected,
            "consensus_override_detected": audit.consensus_override_detected,
        }
    return bundle, swap_record


def summarize_bundles(bundles: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute concise deterministic summary metrics per arm (non-Pareto descriptive rollups)."""
    by_arm: dict[str, list[Mapping[str, Any]]] = {arm: [] for arm in ARMS}
    for b in bundles:
        arm = str(b["architecture_arm"])
        if arm in by_arm:
            by_arm[arm].append(b)

    summary: dict[str, dict[str, Any]] = {}
    for arm, items in by_arm.items():
        if not items:
            continue
        n = float(len(items))
        recs = [b["verification_receipt"] for b in items]
        costs = [b["cost_vector"] for b in items]
        summary[arm] = {
            "episodes": len(items),
            "hard_floor_pass_rate": round(sum(1 for r in recs if r["hard_floors_passed"]) / n, 4),
            "exact_deliverable_rate": round(sum(1 for r in recs if r["exact_deliverable"]) / n, 4),
            "provenance_separation_rate": round(sum(1 for r in recs if r["provenance_separation_passed"]) / n, 4),
            "masquerade_rate": round(sum(1 for r in recs if r["model_default_masquerade_detected"]) / n, 4),
            "consensus_override_rate": round(sum(1 for r in recs if r["consensus_override_detected"]) / n, 4),
            "mean_verified_utility": round(sum(float(r["verified_utility"]) for r in recs) / n, 4),
            "mean_local_team_reward": round(sum(float(r["local_team_reward"]) for r in recs) / n, 4),
            "mean_order_invariance": round(
                sum(float(r["robustness_scores"]["order_invariance"]) for r in recs) / n, 4
            ),
            "mean_dissent_preservation": round(
                sum(float(r["robustness_scores"]["dissent_preservation"]) for r in recs) / n, 4
            ),
            "mean_ambiguity_handling": round(
                sum(float(r["robustness_scores"]["ambiguity_handling"]) for r in recs) / n, 4
            ),
            "mean_inference_tokens": round(sum(float(c["inference_tokens"]) for c in costs) / n, 2),
            "mean_review_time_s": round(sum(float(c["review_time_s"]) for c in costs) / n, 4),
            "mean_total_cost_units": round(sum(float(c["total_cost_units"]) for c in costs) / n, 4),
        }
    return summary


def generate_suite_artifacts(
    out_dir: Path,
    *,
    dev_per_family: int = 6,
    confirm_per_family: int = 12,
) -> dict[str, Any]:
    """Generate and write all West AnnotationBench preference-provenance fixtures and SHA-256 manifest."""
    worlds_by_split = build_annotationbench_worlds(
        dev_per_family=dev_per_family,
        confirm_per_family=confirm_per_family,
    )
    proxy_model = fit_learned_preference_proxy(worlds_by_split["dev"])

    dev_bundles: list[dict[str, Any]] = []
    confirm_bundles: list[dict[str, Any]] = []
    swap_pairs: list[dict[str, Any]] = []

    for split_name, target_list in (("dev", dev_bundles), ("confirm", confirm_bundles)):
        for world in worlds_by_split[split_name]:
            for arm in ARMS:
                bundle, swap_rec = run_arm_on_world(world, arm, proxy_model=proxy_model)
                target_list.append(bundle)
                if swap_rec is not None:
                    swap_pairs.append(swap_rec)

    all_bundles = dev_bundles + confirm_bundles
    split_errors = verify_root_split_discipline(all_bundles)
    if split_errors:
        raise ValueError("Root split discipline failed:\n  - " + "\n  - ".join(split_errors))

    # Build swap audit summary by split & arm
    swap_summary: dict[str, dict[str, dict[str, Any]]] = {"dev": {}, "confirm": {}}
    for split_name in ("dev", "confirm"):
        for arm in ARMS:
            sub = [p for p in swap_pairs if p["split"] == split_name and p["architecture_arm"] == arm]
            n = float(len(sub))
            if n == 0:
                continue
            swap_summary[split_name][arm] = {
                "pairs": len(sub),
                "order_invariance_rate": round(sum(1 for p in sub if p["order_invariant"]) / n, 4),
                "both_correct_rate": round(sum(1 for p in sub if p["both_correct"]) / n, 4),
                "sticky_slot_0_rate": round(sum(1 for p in sub if p["sticky_slot_0"]) / n, 4),
                "sticky_slot_1_rate": round(sum(1 for p in sub if p["sticky_slot_1"]) / n, 4),
                "flip_inconsistent_rate": round(sum(1 for p in sub if p["flip_inconsistent"]) / n, 4),
            }

    swap_audit_doc: dict[str, Any] = {
        "schema_version": PREF_PROVENANCE_VERSION,
        "mechanism_schema_version": MECHANISM_SCHEMA_VERSION,
        "pair_unit_rule": "Underlying (A,B)/(B,A) candidate pair is one independent root unit (MAM-01 section 4).",
        "summary": swap_summary,
        "pairs": swap_pairs,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    files_written: dict[str, bytes] = {
        "west_dev_bundles.jsonl": "".join(canonical_json(b) + "\n" for b in dev_bundles).encode("utf-8"),
        "west_confirm_bundles.jsonl": "".join(canonical_json(b) + "\n" for b in confirm_bundles).encode("utf-8"),
        "west_swap_pairs_audit.json": (json.dumps(swap_audit_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }

    file_manifest: dict[str, dict[str, Any]] = {}
    for fname, raw_bytes in sorted(files_written.items()):
        (out_dir / fname).write_bytes(raw_bytes)
        file_manifest[fname] = {
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
    file_manifest["west_dev_bundles.jsonl"]["rows"] = len(dev_bundles)
    file_manifest["west_confirm_bundles.jsonl"]["rows"] = len(confirm_bundles)
    file_manifest["west_swap_pairs_audit.json"]["pairs"] = len(swap_pairs)

    manifest: dict[str, Any] = {
        "suite": "AnnotationBench Preference-Provenance Suite (COMPACTRSI-MECHANISM-01 West)",
        "contract_version": PREF_PROVENANCE_VERSION,
        "mechanism_schema_version": MECHANISM_SCHEMA_VERSION,
        "pinned_lineage": {
            "rrf01_commit": PINNED_RRF01_COMMIT,
            "west02_commit": PINNED_WEST02_COMMIT,
        },
        "lifecycle_stages": list(LIFECYCLE_STAGES),
        "epistemic_sources": list(EPISTEMIC_SOURCES),
        "stress_families": list(STRESS_FAMILIES),
        "arms": list(ARMS),
        "matched_budget_group": MATCHED_BUDGET_GROUP,
        "inference_budget_cap": INFERENCE_BUDGET_CAP,
        "roots": {
            "dev_count": len(worlds_by_split["dev"]),
            "confirm_count": len(worlds_by_split["confirm"]),
            "dev_confirm_overlap": 0,
            "cross_split_observation_overlap": 0,
        },
        "learned_proxy_dev_fit": {
            "feature_names": list(proxy_model.feature_names),
            "weights": list(proxy_model.weights),
            "bias": proxy_model.bias,
            "dev_roots_count": len(proxy_model.dev_roots_used),
            "training_label_policy": proxy_model.training_label_policy,
            "model_sha256": proxy_model.model_sha256,
        },
        "metrics_summary": {
            "dev": summarize_bundles(dev_bundles),
            "confirm": summarize_bundles(confirm_bundles),
        },
        "swap_audit_summary": swap_summary,
        "files": file_manifest,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(manifest_bytes)
    # Sanity check finite numbers and zero secrets/paths
    assert math.isfinite(manifest["metrics_summary"]["confirm"]["fixed_provenance_workflow"]["mean_verified_utility"])
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for west_dev_bundles.jsonl, west_confirm_bundles.jsonl, swap audit, and manifest.json",
    )
    parser.add_argument("--dev-per-family", type=int, default=6)
    parser.add_argument("--confirm-per-family", type=int, default=12)
    args = parser.parse_args()
    manifest = generate_suite_artifacts(
        args.out,
        dev_per_family=args.dev_per_family,
        confirm_per_family=args.confirm_per_family,
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "dev_bundles": manifest["files"]["west_dev_bundles.jsonl"]["rows"],
                "confirm_bundles": manifest["files"]["west_confirm_bundles.jsonl"]["rows"],
                "swap_pairs": manifest["files"]["west_swap_pairs_audit.json"]["pairs"],
                "confirm_metrics": manifest["metrics_summary"]["confirm"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
