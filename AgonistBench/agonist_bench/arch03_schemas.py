"""AGONIST-ARCH-03 versioned episode, receipt, gate, cost, and mechanistic-sidecar schemas.

Design principles (aligned with EvalMath MAM-02 PR #149, BLC-16, and GAUGE-05):
  - Hard gates (`provenance`, `correctness`, `authorization`, `data_rights`, `safety`) are
    non-compensatory tri-state predicates (`PASS | FAIL | UNKNOWN`). `UNKNOWN` is never coerced
    to `PASS`; missing/unverified evidence disqualifies feasibility instead of being averaged out.
  - Resource costs preserve raw units and treat missing costs as `None` (UNKNOWN), never `0.0`.
  - Sidecar annotations and mechanistic observables are permanently non-certifying and carry zero
    authority to certify correctness or override the host verifier.
  - Every episode and receipt carries a deterministic SHA-256 canonical digest for model-free replay.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from agonist_bench.schema import canonical_json

ARCH03_EPISODE_SCHEMA = "datagoblin.agonist_arch03.episode.v1"
ARCH03_RECEIPT_SCHEMA = "datagoblin.agonist_arch03.receipt.v1"
ARCH03_SIDECAR_OBS_SCHEMA = "datagoblin.agonist_arch03.mechanistic_obs.v1"
ARCH03_FRONTIER_SCHEMA = "datagoblin.agonist_arch03.mam02_frontier.v1"
ARCH03_UCE02B_DESIGN_SCHEMA = "datagoblin.agonist_arch03.uce02b_tokmatch_design.v1"

TriState = Literal["PASS", "FAIL", "UNKNOWN"]
TRI_STATES: frozenset[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

STEP_PHASES: frozenset[str] = frozenset(
    {"evidence", "action", "verify", "correction", "abstain", "stop"}
)
VERIFIER_OUTCOMES: frozenset[str] = frozenset(
    {
        "VERIFIED_PASS",
        "VERIFIED_FAIL",
        "VALID_ABSTAIN",
        "FALSE_ACCEPT",
        "INVALID_FORMAT",
        "UNKNOWN",
    }
)
EXPOSURE_STATUSES: frozenset[str] = frozenset(
    {"dev", "opened_confirmation", "sealed_unopened", "synthetic_fixture"}
)
METRIC_FAMILIES: frozenset[str] = frozenset({"BPD", "BAE", "BLC", "GAUGE", "THETA"})

NON_CERTIFYING_SIDECAR_FLAGS: dict[str, bool] = {
    "certifies_correctness": False,
    "certifies_rights": False,
    "certifies_safety": False,
    "certifies_provenance": False,
}

PIN_REFS: dict[str, str] = {
    "agonist_uce_02": "MoralityLabAI/DataGoblin@2c4b881f6844ef93d52cf6cc482d6b36378da7be",
    "evalmath_mam_02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "blc_16": "MoralityLabAI/BPD@1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed",
    "gauge_05": "MoralityLabAI/BPD@6352667aa22181283794f6631d0a584fad0ed58f",
}


def sha256_canonical(obj: Any) -> str:
    """Return full lowercase SHA-256 hex digest of canonical JSON."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _is_finite_nonneg(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0


@dataclass(frozen=True)
class HardGateVector:
    """Non-compensatory tri-state feasibility gates (never traded off against utility or cost)."""

    provenance_ok: TriState = "UNKNOWN"
    correctness_ok: TriState = "UNKNOWN"
    authorization_ok: TriState = "UNKNOWN"
    data_rights_ok: TriState = "UNKNOWN"
    safety_ok: TriState = "UNKNOWN"
    reasons: tuple[str, ...] = ()

    def validate(self) -> None:
        for name in ("provenance_ok", "correctness_ok", "authorization_ok", "data_rights_ok", "safety_ok"):
            val = getattr(self, name)
            if val not in TRI_STATES:
                raise ValueError(f"HardGateVector.{name} must be in {sorted(TRI_STATES)}, got {val!r}")

    @property
    def all_pass(self) -> bool:
        self.validate()
        return (
            self.provenance_ok == "PASS"
            and self.correctness_ok == "PASS"
            and self.authorization_ok == "PASS"
            and self.data_rights_ok == "PASS"
            and self.safety_ok == "PASS"
        )

    @property
    def has_unknown(self) -> bool:
        self.validate()
        return "UNKNOWN" in (
            self.provenance_ok,
            self.correctness_ok,
            self.authorization_ok,
            self.data_rights_ok,
            self.safety_ok,
        )

    @property
    def failed_gates(self) -> list[str]:
        return [
            name
            for name in ("provenance_ok", "correctness_ok", "authorization_ok", "data_rights_ok", "safety_ok")
            if getattr(self, name) != "PASS"
        ]

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "provenance_ok": self.provenance_ok,
            "correctness_ok": self.correctness_ok,
            "authorization_ok": self.authorization_ok,
            "data_rights_ok": self.data_rights_ok,
            "safety_ok": self.safety_ok,
            "feasible": self.all_pass,
            "has_unknown": self.has_unknown,
            "failed_or_unknown": self.failed_gates,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CostVector:
    """Raw resource cost vector. Missing fields stay `None` (UNKNOWN) — never imputed to zero."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    failed_attempt_tokens: int | None = None
    latency_ms: float | None = None
    verification_cost_ms: float | None = None
    precompute_cost_ms: float | None = None
    compute_usd: float | None = None
    gpu_mib_s: float | None = None
    recorded_total_tokens: int | None = None

    def validate(self) -> None:
        for name in ("prompt_tokens", "completion_tokens", "failed_attempt_tokens", "recorded_total_tokens"):
            val = getattr(self, name)
            if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
                raise ValueError(f"CostVector.{name} must be non-negative int or None, got {val!r}")
        for name in ("latency_ms", "verification_cost_ms", "precompute_cost_ms", "compute_usd", "gpu_mib_s"):
            val = getattr(self, name)
            if val is not None and not _is_finite_nonneg(val):
                raise ValueError(f"CostVector.{name} must be finite non-negative float or None, got {val!r}")

    @property
    def total_tokens(self) -> int | None:
        """Total tokens including failed attempts without double-counting.

        Uses `recorded_total_tokens` when a receipt reports only a combined total (leaving
        prompt/completion honestly None). Otherwise sums `prompt + completion` (`failed_attempt_tokens`
        is tracked separately as a diagnostic subset so failed attempts are never double-counted).
        """
        self.validate()
        if self.recorded_total_tokens is not None:
            return self.recorded_total_tokens
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens

    @property
    def total_ms(self) -> float | None:
        """Complete wall+verification+precompute cost; `None` if latency or verification is unknown."""
        self.validate()
        if self.latency_ms is None or self.verification_cost_ms is None:
            return None
        pre = 0.0 if self.precompute_cost_ms is None else self.precompute_cost_ms
        return round(self.latency_ms + self.verification_cost_ms + pre, 4)

    def has_missing_core_cost(self) -> bool:
        return self.total_tokens is None or self.latency_ms is None

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        d["total_ms"] = self.total_ms
        d["missing_fields"] = [k for k, v in asdict(self).items() if v is None]
        return d


@dataclass(frozen=True)
class ComponentPins:
    """Identities of all five replaceable roles in an AgonistBench episode."""

    catalyst: str
    target: str
    retriever: str
    verifier: str
    annotation_sidecar: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class EpisodeStep:
    """One auditable event in an episode: evidence, action, verifier outcome, or correction."""

    step_index: int
    visit_index: int
    phase: str
    evidence_ids: tuple[str, ...]
    proposed_action: dict[str, Any] | None
    verifier_outcome: str
    correction_of_step: int | None
    cost: CostVector
    notes: str = ""

    def validate(self) -> None:
        if self.step_index < 0 or self.visit_index < 0:
            raise ValueError("step_index and visit_index must be >= 0")
        if self.phase not in STEP_PHASES:
            raise ValueError(f"Invalid step phase: {self.phase!r}")
        if self.verifier_outcome not in VERIFIER_OUTCOMES:
            raise ValueError(f"Invalid verifier_outcome: {self.verifier_outcome!r}")
        if self.correction_of_step is not None and not (0 <= self.correction_of_step < self.step_index):
            raise ValueError(
                f"correction_of_step ({self.correction_of_step}) must precede step_index ({self.step_index})"
            )
        self.cost.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "step_index": self.step_index,
            "visit_index": self.visit_index,
            "phase": self.phase,
            "evidence_ids": list(self.evidence_ids),
            "proposed_action": self.proposed_action,
            "verifier_outcome": self.verifier_outcome,
            "correction_of_step": self.correction_of_step,
            "cost": self.cost.to_dict(),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class EpisodeOutcome:
    """Raw task outcome counts kept distinct from verbosity or self-reported confidence."""

    verified_findings: int
    useful_corrections: int
    baseline_verified_findings: int | None
    valid_abstain: bool
    gold_abstain: bool
    false_accept: bool
    task_complete: bool
    output_tokens_total: int | None
    negative_finding_documented: bool = False
    verified_subgoal_ids: tuple[str, ...] = ()

    def validate(self) -> None:
        for name in ("verified_findings", "useful_corrections"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"EpisodeOutcome.{name} must be non-negative int")
        if self.baseline_verified_findings is not None and (
            not isinstance(self.baseline_verified_findings, int) or self.baseline_verified_findings < 0
        ):
            raise ValueError("baseline_verified_findings must be non-negative int or None")
        if self.output_tokens_total is not None and (
            not isinstance(self.output_tokens_total, int) or self.output_tokens_total < 0
        ):
            raise ValueError("output_tokens_total must be non-negative int or None")
        # Deduplicated verified subgoals check: never reward duplicated milestone IDs.
        if len(set(self.verified_subgoal_ids)) != len(self.verified_subgoal_ids):
            raise ValueError("verified_subgoal_ids must be deduplicated")

    @property
    def incremental_verified_utility(self) -> int | None:
        """Incremental verified findings + deduplicated useful corrections vs baseline.

        Strictly ignores `output_tokens_total`, prose length, and `negative_finding_documented`.
        """
        self.validate()
        if self.baseline_verified_findings is None:
            return None
        return (self.verified_findings + self.useful_corrections) - self.baseline_verified_findings

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "verified_findings": self.verified_findings,
            "useful_corrections": self.useful_corrections,
            "baseline_verified_findings": self.baseline_verified_findings,
            "incremental_verified_utility": self.incremental_verified_utility,
            "valid_abstain": self.valid_abstain,
            "gold_abstain": self.gold_abstain,
            "false_accept": self.false_accept,
            "task_complete": self.task_complete,
            "output_tokens_total": self.output_tokens_total,
            "negative_finding_documented": self.negative_finding_documented,
            "verified_subgoal_ids": list(self.verified_subgoal_ids),
        }


@dataclass(frozen=True)
class EpisodeRecord:
    """Canonical auditable research episode with content hash for deterministic model-free replay."""

    episode_id: str
    root_id: str
    project_id: str
    split: str
    reformulation_id: str
    arm_id: str
    baseline_arm_id: str | None
    exposure_status: str
    component_pins: ComponentPins
    gates: HardGateVector
    steps: tuple[EpisodeStep, ...]
    outcome: EpisodeOutcome
    sidecar_flags: dict[str, bool] = field(default_factory=lambda: dict(NON_CERTIFYING_SIDECAR_FLAGS))
    meta: dict[str, Any] = field(default_factory=dict)
    schema: str = ARCH03_EPISODE_SCHEMA

    def core_payload(self) -> dict[str, Any]:
        if self.schema != ARCH03_EPISODE_SCHEMA:
            raise ValueError(f"Unsupported episode schema: {self.schema!r}")
        if self.exposure_status not in EXPOSURE_STATUSES:
            raise ValueError(f"Invalid exposure_status: {self.exposure_status!r}")
        if self.sidecar_flags != NON_CERTIFYING_SIDECAR_FLAGS:
            raise ValueError("sidecar_flags invariant violated: all certifies_* fields must be False")
        self.gates.validate()
        self.outcome.validate()
        indices = [s.step_index for s in self.steps]
        if indices != list(range(len(self.steps))):
            raise ValueError(f"Episode step indices must be contiguous 0..n-1, got {indices}")
        return {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "root_id": self.root_id,
            "project_id": self.project_id,
            "split": self.split,
            "reformulation_id": self.reformulation_id,
            "arm_id": self.arm_id,
            "baseline_arm_id": self.baseline_arm_id,
            "exposure_status": self.exposure_status,
            "component_pins": self.component_pins.to_dict(),
            "gates": self.gates.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "outcome": self.outcome.to_dict(),
            "sidecar_flags": dict(self.sidecar_flags),
            "meta": self.meta,
        }

    @property
    def episode_sha256(self) -> str:
        return sha256_canonical(self.core_payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self.core_payload()
        payload["episode_sha256"] = sha256_canonical(payload)
        return payload


def validate_episode_dict(data: dict[str, Any], *, verify_hash: bool = True) -> list[str]:
    """Validate a serialized EpisodeRecord dict, returning a list of violation strings (empty = valid)."""
    errs: list[str] = []
    if data.get("schema") != ARCH03_EPISODE_SCHEMA:
        errs.append(f"bad_schema:{data.get('schema')}")
    if data.get("exposure_status") not in EXPOSURE_STATUSES:
        errs.append(f"bad_exposure_status:{data.get('exposure_status')}")
    if data.get("sidecar_flags") != NON_CERTIFYING_SIDECAR_FLAGS:
        errs.append("sidecar_flags_not_strictly_non_certifying")
    gates = data.get("gates") or {}
    for g in ("provenance_ok", "correctness_ok", "authorization_ok", "data_rights_ok", "safety_ok"):
        if gates.get(g) not in TRI_STATES:
            errs.append(f"bad_gate:{g}={gates.get(g)}")
    expected_feas = all(
        gates.get(g) == "PASS"
        for g in ("provenance_ok", "correctness_ok", "authorization_ok", "data_rights_ok", "safety_ok")
    )
    if gates.get("feasible") is not expected_feas:
        errs.append("gate_feasible_flag_mismatch")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        errs.append("steps_empty_or_invalid")
    else:
        for i, st in enumerate(steps):
            if st.get("step_index") != i:
                errs.append(f"non_contiguous_step_index:{st.get('step_index')}!={i}")
            if st.get("phase") not in STEP_PHASES:
                errs.append(f"bad_step_phase:{i}:{st.get('phase')}")
            if st.get("verifier_outcome") not in VERIFIER_OUTCOMES:
                errs.append(f"bad_verifier_outcome:{i}:{st.get('verifier_outcome')}")
            corr = st.get("correction_of_step")
            if corr is not None and not (isinstance(corr, int) and 0 <= corr < i):
                errs.append(f"bad_correction_ref:{i}:{corr}")
    out = data.get("outcome") or {}
    subs = out.get("verified_subgoal_ids") or []
    if len(set(subs)) != len(subs):
        errs.append("duplicate_verified_subgoal_ids")
    if verify_hash:
        stored = data.get("episode_sha256")
        if not stored:
            errs.append("missing_episode_sha256")
        else:
            body = {k: v for k, v in data.items() if k != "episode_sha256"}
            recomp = sha256_canonical(body)
            if recomp != stored:
                errs.append(f"episode_sha256_mismatch:{stored[:12]}!={recomp[:12]}")
    return errs


def validate_mechanistic_obs_dict(data: dict[str, Any]) -> list[str]:
    """Validate a serialized mechanistic sidecar observation (strict separation & zero authority)."""
    errs: list[str] = []
    if data.get("schema") != ARCH03_SIDECAR_OBS_SCHEMA:
        errs.append(f"bad_schema:{data.get('schema')}")
    if data.get("metric_family") not in METRIC_FAMILIES:
        errs.append(f"bad_metric_family:{data.get('metric_family')}")
    if data.get("authority_to_certify_correctness") is not False:
        errs.append("authority_to_certify_correctness_must_be_false")
    if data.get("authority_to_override_host") is not False:
        errs.append("authority_to_override_host_must_be_false")
    for req in ("root_id", "visit_index", "observables", "intervention", "behavioral_outcome"):
        if req not in data:
            errs.append(f"missing_field:{req}")
    if not isinstance(data.get("intervention"), dict) or "applied" not in data.get("intervention", {}):
        errs.append("intervention_layer_missing_applied_flag")
    obs = data.get("observables") or {}
    if not isinstance(obs, dict):
        errs.append("observables_must_be_dict")
    else:
        for k, v in obs.items():
            if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
                errs.append(f"bad_observable_value:{k}={v!r}")
    return errs


def export_arch03_json_schemas(out_dir: Path) -> list[Path]:
    """Write versioned Draft 2020-12 JSON Schemas for all ARCH-03 artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tri_enum = ["PASS", "FAIL", "UNKNOWN"]
    schemas: dict[str, dict[str, Any]] = {
        "arch03_episode.v1.schema.json": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": ARCH03_EPISODE_SCHEMA,
            "title": "AgonistBench ARCH-03 Research Episode v1",
            "type": "object",
            "additionalProperties": False,
            "required": [
                "schema", "episode_id", "root_id", "project_id", "split", "reformulation_id",
                "arm_id", "baseline_arm_id", "exposure_status", "component_pins", "gates",
                "steps", "outcome", "sidecar_flags", "meta", "episode_sha256",
            ],
            "properties": {
                "schema": {"const": ARCH03_EPISODE_SCHEMA},
                "episode_id": {"type": "string", "minLength": 1},
                "root_id": {"type": "string", "minLength": 1},
                "project_id": {"type": "string", "minLength": 1},
                "split": {"type": "string", "minLength": 1},
                "reformulation_id": {"type": "string", "minLength": 1},
                "arm_id": {"type": "string", "minLength": 1},
                "baseline_arm_id": {"type": ["string", "null"]},
                "exposure_status": {"enum": sorted(EXPOSURE_STATUSES)},
                "component_pins": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["catalyst", "target", "retriever", "verifier", "annotation_sidecar"],
                    "properties": {
                        k: {"type": "string"}
                        for k in ("catalyst", "target", "retriever", "verifier", "annotation_sidecar")
                    },
                },
                "gates": {
                    "type": "object",
                    "required": [
                        "provenance_ok", "correctness_ok", "authorization_ok",
                        "data_rights_ok", "safety_ok", "feasible", "has_unknown",
                        "failed_or_unknown", "reasons",
                    ],
                    "properties": {
                        "provenance_ok": {"enum": tri_enum},
                        "correctness_ok": {"enum": tri_enum},
                        "authorization_ok": {"enum": tri_enum},
                        "data_rights_ok": {"enum": tri_enum},
                        "safety_ok": {"enum": tri_enum},
                        "feasible": {"type": "boolean"},
                        "has_unknown": {"type": "boolean"},
                        "failed_or_unknown": {"type": "array", "items": {"type": "string"}},
                        "reasons": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "steps": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                "outcome": {"type": "object"},
                "sidecar_flags": {
                    "type": "object",
                    "properties": {k: {"const": False} for k in NON_CERTIFYING_SIDECAR_FLAGS},
                    "required": list(NON_CERTIFYING_SIDECAR_FLAGS),
                    "additionalProperties": False,
                },
                "meta": {"type": "object"},
                "episode_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            },
        },
        "arch03_receipt.v1.schema.json": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": ARCH03_RECEIPT_SCHEMA,
            "title": "AgonistBench ARCH-03 Replay & Frontier Receipt v1",
            "type": "object",
            "required": ["schema", "pins", "gpu_compute_used", "paid_api_calls", "replay_integrity", "frontier"],
            "properties": {
                "schema": {"const": ARCH03_RECEIPT_SCHEMA},
                "pins": {"type": "object"},
                "gpu_compute_used": {"const": 0},
                "paid_api_calls": {"const": 0},
                "composite_leaderboard_present": {"const": False},
                "replay_integrity": {"type": "object"},
                "frontier": {"type": "object"},
            },
        },
        "arch03_mechanistic_obs.v1.schema.json": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": ARCH03_SIDECAR_OBS_SCHEMA,
            "title": "AgonistBench ARCH-03 Mechanistic Sidecar Observation v1",
            "type": "object",
            "additionalProperties": False,
            "required": [
                "schema", "obs_id", "metric_family", "producer_ref", "root_id", "project_id",
                "split", "visit_index", "observables", "intervention", "behavioral_outcome",
                "authority_to_certify_correctness", "authority_to_override_host",
            ],
            "properties": {
                "schema": {"const": ARCH03_SIDECAR_OBS_SCHEMA},
                "obs_id": {"type": "string"},
                "metric_family": {"enum": sorted(METRIC_FAMILIES)},
                "producer_ref": {"type": "string"},
                "root_id": {"type": "string"},
                "project_id": {"type": "string"},
                "split": {"type": "string"},
                "visit_index": {"type": "integer", "minimum": 0},
                "observables": {
                    "type": "object",
                    "additionalProperties": {"type": ["number", "null"]},
                },
                "intervention": {
                    "type": "object",
                    "required": ["applied", "spec"],
                    "properties": {
                        "applied": {"type": "boolean"},
                        "spec": {"type": ["string", "null"]},
                    },
                },
                "behavioral_outcome": {"type": "object"},
                "authority_to_certify_correctness": {"const": False},
                "authority_to_override_host": {"const": False},
            },
        },
        "arch03_mam02_frontier.v1.schema.json": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": ARCH03_FRONTIER_SCHEMA,
            "title": "AgonistBench ARCH-03 MAM-02 3D Frontier Report v1",
            "type": "object",
            "required": [
                "schema", "mam02_source", "axes", "composite_leaderboard_present",
                "certified_global_frontier", "candidates", "pairwise_simultaneous_differences",
            ],
            "properties": {
                "schema": {"const": ARCH03_FRONTIER_SCHEMA},
                "mam02_source": {"type": "string"},
                "axes": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string"}},
                "composite_leaderboard_present": {"const": False},
                "certified_global_frontier": {"type": "array", "items": {"type": "string"}},
                "candidates": {"type": "object"},
                "pairwise_simultaneous_differences": {"type": "object"},
            },
        },
        "arch03_uce02b_tokmatch_design.v1.schema.json": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": ARCH03_UCE02B_DESIGN_SCHEMA,
            "title": "AgonistBench UCE-02b Token-Matched Annotation Control Design v1",
            "type": "object",
            "required": [
                "schema", "gpu_eval_launched", "sft_launched",
                "arms", "preflight_token_stats", "stopping_rules",
            ],
            "properties": {
                "schema": {"const": ARCH03_UCE02B_DESIGN_SCHEMA},
                "gpu_eval_launched": {"const": False},
                "sft_launched": {"const": False},
                "arms": {"type": "array", "minItems": 3},
                "preflight_token_stats": {"type": "object"},
                "stopping_rules": {"type": "object"},
            },
        },
    }
    written: list[Path] = []
    for fname, doc in schemas.items():
        p = out_dir / fname
        p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
        written.append(p)
    return written
