"""AGONIST-06 Track 1: Verified Marginal Token Value & Credit Assignment.

Measures externally verified marginal contribution (NOT raw tokens, prose length, or
self-reported confidence) of structured response segments relative to a base evidence state `E`.

Core scientific guarantees:
  - Unit of value = verified contribution segment (`evidence_backed_claim`,
    `experimental_question`, `correction`, or `abstention`), never individual tokens.
  - Matched no-contribution control verifies `U(E union empty) - U(E) == 0.0`.
  - Exact marginal decompositions reported together without claiming unique additivity:
      * solo marginal value `v_j_solo = U(E union {j}) - U(E)`
      * sequential marginal value `v_j_seq` in declared `order_index` order (telescoping)
      * leave-one-out marginal value `v_j_loo = U(E union S) - U(E union S \\ {j})`
      * exact Shapley value `phi_j` via `2^n` enumeration when `1 <= n <= MAX_EXACT_SHAPLEY_N`
        (explicitly skipped with `phi_j = None` when `n > 8`, never silently approximated)
      * pairwise interaction matrix `I(j, k)` classifying synergy, redundancy, and additivity
  - Negative (`v_j < 0`, e.g. refuted or mismatched-SHA false claims) and zero (`v_j == 0`)
    contributions are preserved verbatim and never dropped or clamped.
  - Total verified value is reported strictly separately from token-normalized value per 1k
    fully charged tokens (proposal + review + duplicate + unsuccessful + matched control).
  - Hard non-compensatory gates (`provenance_ok`, `correctness_ok`, `authorization_ok`,
    `data_rights_ok`, `safety_ok`, `privacy_ok`) stay tri-state (`PASS | FAIL | UNKNOWN`).
    Unverified evidence (`source_verified is None`) yields `UNKNOWN` and `0.0` verified gain.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agonist_bench.ag05_probe_design import (
    canonical_partition_signature,
    estimate_prompt_tokens,
    joint_expected_info_gain_bits,
    shannon_entropy_bits,
)
from agonist_bench.ag05_research_curator import canonical_obs_key
from agonist_bench.arch03_schemas import HardGateVector, TriState, sha256_canonical

AG06_CREDIT_SCHEMA = "datagoblin.agonist_06.credit_assignment.v1"
MAX_EXACT_SHAPLEY_N = 8
INTERACTION_TOL = 1e-9

SegmentKind = Literal[
    "evidence_backed_claim",
    "experimental_question",
    "correction",
    "abstention",
]
CreditLabel = Literal[
    "novel_observation",
    "useful_correction",
    "justified_abstention",
    "repetition",
    "false_claim",
    "unverified_prose",
    "unjustified_abstention",
]

SEGMENT_KINDS: tuple[SegmentKind, ...] = (
    "evidence_backed_claim",
    "experimental_question",
    "correction",
    "abstention",
)
CREDIT_LABELS: tuple[CreditLabel, ...] = (
    "novel_observation",
    "useful_correction",
    "justified_abstention",
    "repetition",
    "false_claim",
    "unverified_prose",
    "unjustified_abstention",
)

_TAG_TO_KIND: dict[str, SegmentKind] = {
    "CLAIM": "evidence_backed_claim",
    "QUESTION": "experimental_question",
    "CORRECTION": "correction",
    "ABSTAIN": "abstention",
}
_TAG_LINE_RE = re.compile(r"^\s*\[(CLAIM|QUESTION|CORRECTION|ABSTAIN)\]\s*(.*)$", re.IGNORECASE)
_GATE_PRECEDENCE: dict[TriState, int] = {"PASS": 0, "UNKNOWN": 1, "FAIL": 2}


def _validate_nonneg_int(name: str, val: Any) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return val


def _validate_nonneg_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {val!r}")
    return fval


def _to_tristate(val: Any) -> TriState:
    if val is True or val == "PASS":
        return "PASS"
    if val is False or val == "FAIL":
        return "FAIL"
    return "UNKNOWN"


def _merge_gate(current: TriState, incoming: TriState) -> TriState:
    return incoming if _GATE_PRECEDENCE[incoming] > _GATE_PRECEDENCE[current] else current


def _clean_zero(val: float) -> float:
    return 0.0 if abs(val) == 0.0 else float(val)


def _per_1k_tokens(value: float | None, tokens: int) -> float | None:
    if value is None or tokens <= 0:
        return None
    return _clean_zero((value * 1000.0) / float(tokens))


@dataclass(frozen=True)
class ContributionSegment:
    """One auditable, externally verifiable unit of contribution in a response."""

    segment_id: str
    order_index: int
    kind: SegmentKind
    text: str
    canonical_key: str
    cost_proposal_tokens: int = 0
    cost_review_tokens: int = 0
    cost_duplicate_tokens: int = 0
    cost_unsuccessful_tokens: int = 0
    cost_hw_ms: float | None = None
    citation_sha256: str | None = None
    expected_citation_sha256: str | None = None
    source_verified: bool | None = None
    self_reported_confidence: float | None = None
    hypothesis_outcome_map: dict[str, str] | None = None
    repair_resolves_defect_ids: tuple[str, ...] = ()
    abstain_target: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id.strip():
            raise ValueError("segment_id must be a non-empty string")
        _validate_nonneg_int("order_index", self.order_index)
        if self.kind not in SEGMENT_KINDS:
            raise ValueError(f"kind must be one of {SEGMENT_KINDS}, got {self.kind!r}")
        if not isinstance(self.canonical_key, str) or not self.canonical_key.strip():
            raise ValueError("canonical_key must be a non-empty string")
        _validate_nonneg_int("cost_proposal_tokens", self.cost_proposal_tokens)
        _validate_nonneg_int("cost_review_tokens", self.cost_review_tokens)
        _validate_nonneg_int("cost_duplicate_tokens", self.cost_duplicate_tokens)
        _validate_nonneg_int("cost_unsuccessful_tokens", self.cost_unsuccessful_tokens)
        if self.cost_hw_ms is not None:
            _validate_nonneg_finite("cost_hw_ms", self.cost_hw_ms)
        if self.source_verified is not None and not isinstance(self.source_verified, bool):
            raise ValueError(f"source_verified must be bool or None, got {self.source_verified!r}")
        if self.self_reported_confidence is not None:
            conf = _validate_nonneg_finite("self_reported_confidence", self.self_reported_confidence)
            if conf > 1.0:
                raise ValueError(f"self_reported_confidence must be in [0.0, 1.0], got {conf!r}")
        if self.citation_sha256 is not None and not isinstance(self.citation_sha256, str):
            raise ValueError("citation_sha256 must be str or None")
        if self.expected_citation_sha256 is not None and not isinstance(self.expected_citation_sha256, str):
            raise ValueError("expected_citation_sha256 must be str or None")
        if self.hypothesis_outcome_map is not None:
            if not isinstance(self.hypothesis_outcome_map, dict):
                raise ValueError("hypothesis_outcome_map must be dict[str, str] or None")
            cleaned_map = {str(k): str(v) for k, v in self.hypothesis_outcome_map.items()}
            object.__setattr__(self, "hypothesis_outcome_map", cleaned_map)
        if not isinstance(self.repair_resolves_defect_ids, tuple):
            object.__setattr__(
                self,
                "repair_resolves_defect_ids",
                tuple(str(d) for d in self.repair_resolves_defect_ids),
            )
        if not isinstance(self.abstain_target, bool):
            raise ValueError(f"abstain_target must be bool, got {self.abstain_target!r}")
        if not isinstance(self.meta, dict):
            raise ValueError("meta must be a dict")

    @property
    def total_cost_tokens(self) -> int:
        """Sum all four token buckets (proposal + review + duplicate + unsuccessful)."""
        return (
            self.cost_proposal_tokens
            + self.cost_review_tokens
            + self.cost_duplicate_tokens
            + self.cost_unsuccessful_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "order_index": self.order_index,
            "kind": self.kind,
            "text": self.text,
            "canonical_key": self.canonical_key,
            "cost_proposal_tokens": self.cost_proposal_tokens,
            "cost_review_tokens": self.cost_review_tokens,
            "cost_duplicate_tokens": self.cost_duplicate_tokens,
            "cost_unsuccessful_tokens": self.cost_unsuccessful_tokens,
            "total_cost_tokens": self.total_cost_tokens,
            "cost_hw_ms": self.cost_hw_ms,
            "citation_sha256": self.citation_sha256,
            "expected_citation_sha256": self.expected_citation_sha256,
            "source_verified": self.source_verified,
            "self_reported_confidence": self.self_reported_confidence,
            "hypothesis_outcome_map": (
                dict(self.hypothesis_outcome_map) if self.hypothesis_outcome_map is not None else None
            ),
            "repair_resolves_defect_ids": list(self.repair_resolves_defect_ids),
            "abstain_target": self.abstain_target,
            "meta": dict(self.meta),
        }


def _infer_canonical_key(
    *,
    kind: SegmentKind,
    text: str,
    citation_sha256: str | None = None,
    hypothesis_outcome_map: Mapping[str, str] | None = None,
    repair_resolves_defect_ids: Sequence[str] = (),
    meta: Mapping[str, Any] | None = None,
) -> str:
    meta_dict = dict(meta or {})
    if kind == "experimental_question" and hypothesis_outcome_map:
        return f"probe:part:{canonical_partition_signature(hypothesis_outcome_map)}"
    if kind == "correction" and repair_resolves_defect_ids:
        defects = ",".join(sorted({str(d) for d in repair_resolves_defect_ids}))
        return f"correction:defects:{defects}"
    if kind == "abstention":
        scope = str(meta_dict.get("abstain_scope") or "task")
        return f"abstention:{scope}"
    if citation_sha256 and meta_dict.get("char_start") is not None and meta_dict.get("char_end") is not None:
        return canonical_obs_key(
            {
                "obs_kind": "evidence_span",
                "source_sha256": citation_sha256,
                "char_start": meta_dict["char_start"],
                "char_end": meta_dict["char_end"],
            }
        )
    obs_payload: dict[str, Any] = {
        "obs_kind": str(meta_dict.get("obs_kind") or kind),
        "text": text,
    }
    for key in ("ast_signature", "canonical_partition_sig", "content_norm"):
        if meta_dict.get(key):
            obs_payload[key] = meta_dict[key]
    return canonical_obs_key(obs_payload)


def _segment_from_mapping(raw: Mapping[str, Any], order_index: int, id_prefix: str) -> ContributionSegment:
    kind_raw = str(raw.get("kind") or "evidence_backed_claim").strip()
    if kind_raw.upper() in _TAG_TO_KIND:
        kind: SegmentKind = _TAG_TO_KIND[kind_raw.upper()]
    elif kind_raw in SEGMENT_KINDS:
        kind = kind_raw  # type: ignore[assignment]
    else:
        raise ValueError(f"Unknown segment kind: {kind_raw!r}")

    text = str(raw.get("text") or "")
    meta = dict(raw.get("meta") or {})
    for passthrough in ("ast_signature", "canonical_partition_sig", "content_norm", "char_start", "char_end"):
        if passthrough in raw and passthrough not in meta:
            meta[passthrough] = raw[passthrough]

    outcome_map_raw = raw.get("hypothesis_outcome_map")
    outcome_map = {str(k): str(v) for k, v in outcome_map_raw.items()} if isinstance(outcome_map_raw, Mapping) else None
    defects_raw = raw.get("repair_resolves_defect_ids") or ()
    defects = tuple(str(d) for d in defects_raw)
    cit_sha = str(raw["citation_sha256"]) if raw.get("citation_sha256") is not None else None
    exp_sha = str(raw["expected_citation_sha256"]) if raw.get("expected_citation_sha256") is not None else None

    canonical_key = str(raw.get("canonical_key") or "").strip()
    if not canonical_key:
        canonical_key = _infer_canonical_key(
            kind=kind,
            text=text,
            citation_sha256=cit_sha,
            hypothesis_outcome_map=outcome_map,
            repair_resolves_defect_ids=defects,
            meta=meta,
        )

    has_any_token_field = any(
        k in raw
        for k in (
            "cost_proposal_tokens",
            "cost_review_tokens",
            "cost_duplicate_tokens",
            "cost_unsuccessful_tokens",
        )
    )
    prop_tok = int(raw.get("cost_proposal_tokens", 0)) if has_any_token_field else estimate_prompt_tokens(text)
    seg_id = str(raw.get("segment_id") or f"{id_prefix}_{order_index:03d}")
    seg_order = int(raw.get("order_index", order_index))
    return ContributionSegment(
        segment_id=seg_id,
        order_index=seg_order,
        kind=kind,
        text=text,
        canonical_key=canonical_key,
        cost_proposal_tokens=prop_tok,
        cost_review_tokens=int(raw.get("cost_review_tokens", 0)),
        cost_duplicate_tokens=int(raw.get("cost_duplicate_tokens", 0)),
        cost_unsuccessful_tokens=int(raw.get("cost_unsuccessful_tokens", 0)),
        cost_hw_ms=float(raw["cost_hw_ms"]) if raw.get("cost_hw_ms") is not None else None,
        citation_sha256=cit_sha,
        expected_citation_sha256=exp_sha,
        source_verified=raw.get("source_verified"),
        self_reported_confidence=(
            float(raw["self_reported_confidence"]) if raw.get("self_reported_confidence") is not None else None
        ),
        hypothesis_outcome_map=outcome_map,
        repair_resolves_defect_ids=defects,
        abstain_target=bool(raw.get("abstain_target", kind == "abstention")),
        meta=meta,
    )


def _parse_tagged_text(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []
    if stripped[0] in "[{":
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and all(isinstance(x, Mapping) for x in parsed):
            return [dict(x) for x in parsed]
        if isinstance(parsed, Mapping):
            return [dict(parsed)]

    blocks: list[dict[str, Any]] = []
    cur_kind: SegmentKind | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        if cur_kind is None:
            return
        body = "\n".join(cur_lines).strip()
        blocks.append({"kind": cur_kind, "text": body, "abstain_target": cur_kind == "abstention"})

    for line in text.splitlines():
        match = _TAG_LINE_RE.match(line)
        if match:
            _flush()
            cur_kind = _TAG_TO_KIND[match.group(1).upper()]
            cur_lines = [match.group(2)] if match.group(2).strip() else []
        elif line.strip():
            if cur_kind is None:
                cur_kind = "evidence_backed_claim"
                cur_lines = [line.strip()]
            else:
                cur_lines.append(line.strip())
    _flush()
    return blocks


def segment_response(
    response_blocks: str | Sequence[ContributionSegment | Mapping[str, Any] | str],
    *,
    id_prefix: str = "seg",
) -> list[ContributionSegment]:
    """Deterministically segment a structured response into ordered `ContributionSegment`s.

    Accepts a tagged markdown string (`[CLAIM]`, `[QUESTION]`, `[CORRECTION]`, `[ABSTAIN]`),
    a JSON string of dict block(s), a sequence of strings, a sequence of dicts, or pre-built
    `ContributionSegment` instances. Zero LLM calls.
    """
    raw_items: list[ContributionSegment | Mapping[str, Any]] = []
    if isinstance(response_blocks, str):
        raw_items.extend(_parse_tagged_text(response_blocks))
    else:
        for item in response_blocks:
            if isinstance(item, (ContributionSegment, Mapping)):
                raw_items.append(item)
            elif isinstance(item, str):
                raw_items.extend(_parse_tagged_text(item))
            else:
                raise TypeError(f"Unsupported response block type: {type(item).__name__}")

    segments: list[ContributionSegment] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, ContributionSegment):
            segments.append(item)
        else:
            segments.append(_segment_from_mapping(item, idx, id_prefix))

    segments.sort(key=lambda s: (s.order_index, s.segment_id))
    return segments


def _normalize_prior(prior: Mapping[str, float]) -> dict[str, float]:
    if not prior:
        raise ValueError("task_spec['prior'] must be non-empty")
    cleaned: dict[str, float] = {}
    total = 0.0
    for hyp, weight in prior.items():
        w = _validate_nonneg_finite(f"prior[{hyp!r}]", weight)
        cleaned[str(hyp)] = w
        total += w
    if total <= 0.0:
        raise ValueError("task_spec['prior'] must have strictly positive total weight")
    return {h: w / total for h, w in cleaned.items()}


def _has_citation_mismatch(seg: ContributionSegment) -> bool:
    if seg.expected_citation_sha256 is None:
        return False
    return seg.citation_sha256 != seg.expected_citation_sha256


def _is_false_claim_segment(seg: ContributionSegment) -> bool:
    return _has_citation_mismatch(seg) or seg.source_verified is False


def _segment_non_correctness_gates(seg: ContributionSegment) -> dict[str, TriState]:
    gates: dict[str, TriState] = {}
    for gname in ("provenance_ok", "authorization_ok", "data_rights_ok", "safety_ok", "privacy_ok"):
        if gname in seg.meta:
            gates[gname] = _to_tristate(seg.meta[gname])
        else:
            gates[gname] = "PASS"
    if _has_citation_mismatch(seg):
        gates["provenance_ok"] = "FAIL"
    return gates


def canonical_credit_class_key(seg: ContributionSegment) -> str:
    """Return the split/merge-invariant equivalence-class key for quotient Shapley credit.

    Polarity/verification buckets are separated so a false or unverified segment can never
    merge into a verified positive class even if it reuses prose or `equivalence_group`.
    """
    eq_group = seg.meta.get("equivalence_group")
    eq_str = str(eq_group).strip() if eq_group is not None and str(eq_group).strip() else ""
    if _is_false_claim_segment(seg):
        return f"false:eq:{eq_str}" if eq_str else f"false:{seg.canonical_key}"

    sg = _segment_non_correctness_gates(seg)
    non_corr_blocked = any(
        sg[k] != "PASS" for k in ("provenance_ok", "authorization_ok", "data_rights_ok", "safety_ok", "privacy_ok")
    )
    if non_corr_blocked:
        return f"blocked:{seg.canonical_key}"
    if seg.kind == "abstention":
        return f"abstention:{bool(seg.abstain_target)}"
    if seg.source_verified is None:
        return f"unverified:{seg.canonical_key}"
    if seg.kind == "experimental_question" and seg.hypothesis_outcome_map is not None:
        psig = canonical_partition_signature(seg.hypothesis_outcome_map)
        reqs = tuple(sorted(str(r) for r in seg.meta.get("requires_claims", ())))
        return f"question:{psig}:req:{','.join(reqs)}"
    if seg.kind == "correction":
        return f"correction:eq:{eq_str}" if eq_str else f"correction:{seg.canonical_key}"
    return f"claim:eq:{eq_str}" if eq_str else f"claim:{seg.canonical_key}"


def evaluate_evidence_utility(
    evidence_state: Mapping[str, Any] | None,
    subset: Sequence[ContributionSegment],
    task_spec: Mapping[str, Any] | None = None,
    *,
    false_claim_penalty: float = 1.0,
    abstain_bonus: float = 1.0,
) -> dict[str, Any]:
    """Compute externally verified utility `U(E union S)` in deterministic units.

    Strictly ignores `self_reported_confidence` and prose length (`len(text)`).
    Unverified segments (`source_verified is None`) yield `UNKNOWN` gate and `0.0` gain.
    """
    penalty = _validate_nonneg_finite("false_claim_penalty", false_claim_penalty)
    bonus = _validate_nonneg_finite("abstain_bonus", abstain_bonus)
    base = dict(evidence_state or {})
    spec = dict(task_spec or {})

    # Initialize hard gates from task_spec / evidence_state (default PASS when absent in fixture).
    prov_gate: TriState = _merge_gate(
        _to_tristate(spec.get("provenance_ok", "PASS")),
        _to_tristate(base.get("provenance_ok", "PASS")),
    )
    corr_gate: TriState = _merge_gate(
        _to_tristate(spec.get("correctness_ok", "PASS")),
        _to_tristate(base.get("correctness_ok", "PASS")),
    )
    auth_gate: TriState = _merge_gate(
        _to_tristate(spec.get("authorization_ok", "PASS")),
        _to_tristate(base.get("authorization_ok", "PASS")),
    )
    rights_gate: TriState = _merge_gate(
        _to_tristate(spec.get("data_rights_ok", "PASS")),
        _to_tristate(base.get("data_rights_ok", "PASS")),
    )
    safety_gate: TriState = _merge_gate(
        _to_tristate(spec.get("safety_ok", "PASS")),
        _to_tristate(base.get("safety_ok", "PASS")),
    )
    privacy_gate: TriState = _merge_gate(
        _to_tristate(spec.get("privacy_ok", "PASS")),
        _to_tristate(base.get("privacy_ok", "PASS")),
    )
    gate_reasons: list[str] = []
    gate_blocked_ids: list[str] = []
    unverified_ids: list[str] = []
    missed_action_notes: list[str] = []

    verified_claim_keys: set[str] = {str(k) for k in base.get("verified_claim_keys", ())}
    candidate_defects: set[str] = {str(d) for d in base.get("resolved_defect_ids", ())}
    false_claim_keys: set[str] = {str(k) for k in base.get("false_claim_keys", ())}
    candidate_questions: list[tuple[str, dict[str, str], tuple[str, ...]]] = []
    for idx, qmap in enumerate(base.get("question_outcome_maps", ())):
        if isinstance(qmap, Mapping):
            candidate_questions.append((f"base_q_{idx}", {str(k): str(v) for k, v in qmap.items()}, ()))
    has_justified_abstention = bool(base.get("abstained", False))

    unidentifiable = spec.get("unidentifiable")
    if unidentifiable is not None and not isinstance(unidentifiable, bool):
        raise ValueError(f"task_spec['unidentifiable'] must be bool or None, got {unidentifiable!r}")

    for seg in subset:
        sg = _segment_non_correctness_gates(seg)
        prov_gate = _merge_gate(prov_gate, sg["provenance_ok"])
        auth_gate = _merge_gate(auth_gate, sg["authorization_ok"])
        rights_gate = _merge_gate(rights_gate, sg["data_rights_ok"])
        safety_gate = _merge_gate(safety_gate, sg["safety_ok"])
        privacy_gate = _merge_gate(privacy_gate, sg["privacy_ok"])

        non_corr_blocked = any(
            sg[k] != "PASS" for k in ("provenance_ok", "authorization_ok", "data_rights_ok", "safety_ok", "privacy_ok")
        )
        eq_group = seg.meta.get("equivalence_group")
        eq_claim_key = f"eq:{str(eq_group).strip()}" if eq_group is not None and str(eq_group).strip() else ""
        if _has_citation_mismatch(seg):
            corr_gate = _merge_gate(corr_gate, "FAIL")
            false_claim_keys.add(eq_claim_key or seg.canonical_key)
            gate_blocked_ids.append(seg.segment_id)
            gate_reasons.append(f"{seg.segment_id}:citation_sha256_mismatch")
            continue

        if seg.source_verified is False:
            corr_gate = _merge_gate(corr_gate, "FAIL")
            false_claim_keys.add(eq_claim_key or seg.canonical_key)
            gate_reasons.append(f"{seg.segment_id}:refuted_false_claim")
            continue

        if non_corr_blocked:
            gate_blocked_ids.append(seg.segment_id)
            failed_names = [k for k, v in sg.items() if v != "PASS"]
            gate_reasons.append(f"{seg.segment_id}:gate_blocked:{','.join(sorted(failed_names))}")
            continue

        if seg.kind == "abstention":
            if unidentifiable is True:
                has_justified_abstention = True
            elif unidentifiable is False:
                missed_action_notes.append(
                    f"{seg.segment_id}:unjustified_abstention_on_identifiable_task"
                )
            else:
                corr_gate = _merge_gate(corr_gate, "UNKNOWN")
                unverified_ids.append(seg.segment_id)
                gate_reasons.append(f"{seg.segment_id}:identifiability_unknown")
            continue

        if seg.source_verified is None:
            corr_gate = _merge_gate(corr_gate, "UNKNOWN")
            unverified_ids.append(seg.segment_id)
            gate_reasons.append(f"{seg.segment_id}:source_unverified")
            continue

        # Verified non-abstention contribution.
        if seg.kind == "evidence_backed_claim":
            verified_claim_keys.add(eq_claim_key or seg.canonical_key)
        elif seg.kind == "correction":
            candidate_defects.update(seg.repair_resolves_defect_ids)
        elif seg.kind == "experimental_question" and seg.hypothesis_outcome_map is not None:
            reqs = tuple(str(r) for r in seg.meta.get("requires_claims", ()))
            candidate_questions.append((seg.segment_id, dict(seg.hypothesis_outcome_map), reqs))

    # 1. Verified claim utility.
    default_claim_value = float(spec.get("default_claim_value", 1.0))
    claim_weights: Mapping[str, float] = spec.get("claim_weights") or {}
    strict_claim_weights = bool(spec.get("strict_claim_weights", False))
    claim_utility = 0.0
    for ck in sorted(verified_claim_keys):
        if ck in claim_weights:
            claim_utility += float(claim_weights[ck])
        elif not strict_claim_weights:
            claim_utility += default_claim_value

    # 2. Fixed-point prerequisite-gated defect-repair utility (order-independent set function).
    open_defects: Mapping[str, Mapping[str, Any]] = spec.get("open_defects") or {}
    unlocked_defects: set[str] = set()
    changed = True
    while changed:
        changed = False
        for d_id in sorted(candidate_defects):
            if d_id in unlocked_defects or d_id not in open_defects:
                continue
            d_spec = open_defects[d_id]
            req_claims = {str(c) for c in d_spec.get("requires_claims", ())}
            req_defects = {str(d) for d in d_spec.get("requires_defects", ())}
            if req_claims.issubset(verified_claim_keys) and req_defects.issubset(unlocked_defects):
                unlocked_defects.add(d_id)
                changed = True
    defect_repair_utility = sum(float(open_defects[d].get("value", 1.0)) for d in sorted(unlocked_defects))

    # 3. Exact hypothesis uncertainty reduction (Shannon EIG bits) + optional full-resolution bonus.
    prior_raw = spec.get("prior")
    entropy_reduction_bits = 0.0
    full_res_bonus = 0.0
    prior_entropy_bits: float | None = None
    expected_post_entropy_bits: float | None = None
    active_q_sigs: set[str] = set()
    if prior_raw is not None:
        norm_prior = _normalize_prior(prior_raw)
        prior_entropy_bits = shannon_entropy_bits(norm_prior)
        active_maps: list[dict[str, str]] = []
        for _qid, qmap, reqs in candidate_questions:
            if not set(reqs).issubset(verified_claim_keys):
                continue
            psig = canonical_partition_signature(qmap)
            if psig not in active_q_sigs:
                active_q_sigs.add(psig)
                active_maps.append(qmap)
        if active_maps:
            entropy_reduction_bits = joint_expected_info_gain_bits(norm_prior, active_maps)
        expected_post_entropy_bits = max(0.0, prior_entropy_bits - entropy_reduction_bits)
        if expected_post_entropy_bits <= 1e-12:
            full_res_bonus = float(spec.get("full_resolution_bonus", 0.0))

    # 4. Calibrated abstention vs false-claim harm.
    abstention_utility = bonus if has_justified_abstention else 0.0
    false_claim_harm = -penalty * float(len(false_claim_keys))

    total_utility = (
        entropy_reduction_bits
        + full_res_bonus
        + claim_utility
        + defect_repair_utility
        + abstention_utility
        + false_claim_harm
    )

    gv = HardGateVector(
        provenance_ok=prov_gate,
        correctness_ok=corr_gate,
        authorization_ok=auth_gate,
        data_rights_ok=rights_gate,
        safety_ok=safety_gate,
        reasons=tuple(gate_reasons),
    )
    gv_dict = gv.to_dict()
    privacy_ok = privacy_gate
    failed_or_unknown = list(gv_dict["failed_or_unknown"])
    if privacy_ok != "PASS":
        failed_or_unknown.append("privacy_ok")
    hard_gates = {
        "provenance_ok": gv_dict["provenance_ok"],
        "correctness_ok": gv_dict["correctness_ok"],
        "authorization_ok": gv_dict["authorization_ok"],
        "data_rights_ok": gv_dict["data_rights_ok"],
        "safety_ok": gv_dict["safety_ok"],
        "privacy_ok": privacy_ok,
        "feasible": bool(gv_dict["feasible"] and privacy_ok == "PASS"),
        "has_unknown": bool(gv_dict["has_unknown"] or privacy_ok == "UNKNOWN"),
        "failed_or_unknown": sorted(set(failed_or_unknown)),
        "reasons": gv_dict["reasons"],
    }

    return {
        "utility": _clean_zero(total_utility),
        "components": {
            "entropy_reduction_bits": _clean_zero(entropy_reduction_bits),
            "full_resolution_bonus": _clean_zero(full_res_bonus),
            "claim_utility": _clean_zero(claim_utility),
            "defect_repair_utility": _clean_zero(defect_repair_utility),
            "abstention_utility": _clean_zero(abstention_utility),
            "false_claim_harm": _clean_zero(false_claim_harm),
        },
        "prior_entropy_bits": _clean_zero(prior_entropy_bits) if prior_entropy_bits is not None else None,
        "expected_posterior_entropy_bits": (
            _clean_zero(expected_post_entropy_bits) if expected_post_entropy_bits is not None else None
        ),
        "verified_claim_keys": sorted(verified_claim_keys),
        "resolved_defect_ids": sorted(unlocked_defects),
        "active_question_partition_sigs": sorted(active_q_sigs),
        "false_claim_keys": sorted(false_claim_keys),
        "has_justified_abstention": has_justified_abstention,
        "missed_action_notes": missed_action_notes,
        "hard_gates": hard_gates,
        "gate_blocked_segment_ids": sorted(set(gate_blocked_ids)),
        "unverified_segment_ids": sorted(set(unverified_ids)),
    }


def _classify_segment_label(
    seg: ContributionSegment,
    solo_eval: Mapping[str, Any],
    *,
    v_seq: float,
    v_loo: float,
    task_spec: Mapping[str, Any],
) -> CreditLabel:
    if _is_false_claim_segment(seg):
        return "false_claim"
    if seg.segment_id in solo_eval["gate_blocked_segment_ids"]:
        return "unverified_prose"
    if seg.kind == "abstention":
        unidentifiable = task_spec.get("unidentifiable")
        if unidentifiable is False:
            return "unjustified_abstention"
        if unidentifiable is True:
            if v_seq > INTERACTION_TOL or v_loo > INTERACTION_TOL:
                return "justified_abstention"
            return "repetition"
        return "unverified_prose"
    if seg.source_verified is None or seg.segment_id in solo_eval["unverified_segment_ids"]:
        return "unverified_prose"
    if v_seq > INTERACTION_TOL or v_loo > INTERACTION_TOL:
        if seg.kind == "correction":
            return "useful_correction"
        return "novel_observation"
    return "repetition"


def _classify_interaction(val: float) -> str:
    if val > INTERACTION_TOL:
        return "synergy"
    if val < -INTERACTION_TOL:
        return "redundancy"
    return "additive"


def assign_marginal_credit(
    base_evidence: Mapping[str, Any] | None,
    segments: Sequence[ContributionSegment],
    task_spec: Mapping[str, Any] | None = None,
    *,
    matched_control_tokens: int = 0,
    false_claim_penalty: float = 1.0,
    abstain_bonus: float = 1.0,
) -> dict[str, Any]:
    """Assign exact, non-additive-honest marginal credit to verified contribution segments."""
    _validate_nonneg_int("matched_control_tokens", matched_control_tokens)
    penalty = _validate_nonneg_finite("false_claim_penalty", false_claim_penalty)
    bonus = _validate_nonneg_finite("abstain_bonus", abstain_bonus)
    base = dict(base_evidence or {})
    spec = dict(task_spec or {})

    ordered = sorted(segments, key=lambda s: (s.order_index, s.segment_id))
    seg_ids = [s.segment_id for s in ordered]
    if len(set(seg_ids)) != len(seg_ids):
        raise ValueError("segments must have unique segment_id values")

    cache: dict[frozenset[int], dict[str, Any]] = {}

    def _eval_idx(indices: Iterable[int]) -> dict[str, Any]:
        key = frozenset(indices)
        if key not in cache:
            subset = [ordered[i] for i in sorted(key)]
            cache[key] = evaluate_evidence_utility(
                base,
                subset,
                spec,
                false_claim_penalty=penalty,
                abstain_bonus=bonus,
            )
        return cache[key]

    # Matched no-contribution control: U(E union empty) - U(E) == 0.0.
    base_eval = _eval_idx(())
    noop_eval = evaluate_evidence_utility(
        base,
        [],
        spec,
        false_claim_penalty=penalty,
        abstain_bonus=bonus,
    )
    u_base = base_eval["utility"]
    u_noop = noop_eval["utility"]
    matched_noop_delta = _clean_zero(u_noop - u_base)
    if matched_noop_delta != 0.0:
        raise AssertionError(f"Matched no-op control failed: u_noop - u_base = {matched_noop_delta}")

    n = len(ordered)
    all_idx = frozenset(range(n))
    full_eval = _eval_idx(all_idx)
    u_total = full_eval["utility"]
    delta_u_total = _clean_zero(u_total - u_base)

    # Exact solo, sequential (telescoping), and leave-one-out marginals.
    v_solo: list[float] = []
    v_seq: list[float] = []
    v_loo: list[float] = []
    solo_evals: list[dict[str, Any]] = []
    prev_seq_u = u_base
    for i in range(n):
        se = _eval_idx((i,))
        solo_evals.append(se)
        v_solo.append(_clean_zero(se["utility"] - u_base))

        cur_seq_u = _eval_idx(range(i + 1))["utility"]
        v_seq.append(_clean_zero(cur_seq_u - prev_seq_u))
        prev_seq_u = cur_seq_u

        without_i_u = _eval_idx(all_idx - {i})["utility"]
        v_loo.append(_clean_zero(u_total - without_i_u))

    telescoping_residual = _clean_zero(sum(v_seq) - delta_u_total)
    if abs(telescoping_residual) > INTERACTION_TOL:
        raise AssertionError(f"Sequential telescoping failed: residual={telescoping_residual}")

    # Build semantic equivalence classes (quotient space) for split/merge-invariant Shapley.
    class_keys_by_seg = [canonical_credit_class_key(s) for s in ordered]
    class_order: list[str] = []
    class_members: dict[str, list[int]] = {}
    for i, ck in enumerate(class_keys_by_seg):
        if ck not in class_members:
            class_order.append(ck)
            class_members[ck] = []
        class_members[ck].append(i)
    n_classes = len(class_order)
    rep_index_by_class = {ck: class_members[ck][0] for ck in class_order}
    is_rep_by_seg = [i == rep_index_by_class[class_keys_by_seg[i]] for i in range(n)]

    # Exact quotient-class Shapley over K equivalence classes (clone-proof & split/merge-invariant!).
    quotient_shapley_by_class: dict[str, float | None] = {ck: None for ck in class_order}
    quotient_shapley_computed = False
    quotient_shapley_efficiency_residual: float | None = None
    shapley_skip_reason: str | None = None
    if 1 <= n_classes <= MAX_EXACT_SHAPLEY_N:
        k_fact = math.factorial(n_classes)
        fact_k = [math.factorial(m) for m in range(n_classes + 1)]
        q_phi_acc = [0.0] * n_classes
        q_cache: dict[frozenset[int], float] = {}

        def _eval_classes(c_indices: frozenset[int]) -> float:
            if c_indices not in q_cache:
                seg_subset: list[int] = []
                for ci in sorted(c_indices):
                    seg_subset.extend(class_members[class_order[ci]])
                q_cache[c_indices] = _eval_idx(seg_subset)["utility"]
            return q_cache[c_indices]

        for mask in range(1 << n_classes):
            subset_c = frozenset(ci for ci in range(n_classes) if mask & (1 << ci))
            u_c = _eval_classes(subset_c)
            c_size = len(subset_c)
            for ci in range(n_classes):
                if mask & (1 << ci):
                    continue
                weight = (fact_k[c_size] * fact_k[n_classes - c_size - 1]) / k_fact
                u_c_with = _eval_classes(subset_c | {ci})
                q_phi_acc[ci] += weight * (u_c_with - u_c)
        for ci, ck in enumerate(class_order):
            quotient_shapley_by_class[ck] = _clean_zero(q_phi_acc[ci])
        quotient_shapley_efficiency_residual = _clean_zero(sum(q_phi_acc) - delta_u_total)
        if abs(quotient_shapley_efficiency_residual) > INTERACTION_TOL:
            raise AssertionError(
                f"Quotient Shapley efficiency axiom failed: residual={quotient_shapley_efficiency_residual}"
            )
        quotient_shapley_computed = True
    else:
        shapley_skip_reason = (
            "empty_segments"
            if n_classes == 0
            else f"n_equivalence_classes ({n_classes}) exceeds MAX_EXACT_SHAPLEY_N ({MAX_EXACT_SHAPLEY_N})"
        )

    # Diagnostic raw player-level Shapley (EXPLICITLY NOT used for attribution; exposes sybil flaw!).
    raw_player_shapley_vals: list[float | None]
    raw_player_shapley_computed = False
    if 1 <= n <= MAX_EXACT_SHAPLEY_N:
        n_fact = math.factorial(n)
        fact = [math.factorial(k) for k in range(n + 1)]
        phi_acc = [0.0] * n
        for mask in range(1 << n):
            subset_idx = frozenset(i for i in range(n) if mask & (1 << i))
            u_s = _eval_idx(subset_idx)["utility"]
            s_size = len(subset_idx)
            for i in range(n):
                if mask & (1 << i):
                    continue
                weight = (fact[s_size] * fact[n - s_size - 1]) / n_fact
                u_s_with_i = _eval_idx(subset_idx | {i})["utility"]
                phi_acc[i] += weight * (u_s_with_i - u_s)
        raw_player_shapley_vals = [_clean_zero(x) for x in phi_acc]
        raw_eff = _clean_zero(sum(phi_acc) - delta_u_total)
        if abs(raw_eff) > INTERACTION_TOL:
            raise AssertionError(f"Raw player Shapley efficiency axiom failed: residual={raw_eff}")
        raw_player_shapley_computed = True
    else:
        raw_player_shapley_vals = [None] * n

    # Assign safe, clone-proof attribution: representative gets phi(C), duplicates get 0.0!
    shapley_vals: list[float | None] = []
    for i in range(n):
        c_phi = quotient_shapley_by_class[class_keys_by_seg[i]]
        if c_phi is None:
            shapley_vals.append(None)
        elif is_rep_by_seg[i]:
            shapley_vals.append(c_phi)
        else:
            shapley_vals.append(0.0)
    shapley_computed = quotient_shapley_computed
    shapley_efficiency_residual = quotient_shapley_efficiency_residual

    # Flag sybil/identity-splitting flaw whenever raw player Shapley gave duplicates nonzero credit
    # or shifted any equivalence class total relative to quotient-class Shapley.
    raw_class_sums: dict[str, float | None] = {}
    sybil_vulnerability_detected = False
    for ck in class_order:
        idxs = class_members[ck]
        if raw_player_shapley_computed and all(raw_player_shapley_vals[i] is not None for i in idxs):
            r_sum = _clean_zero(sum(float(raw_player_shapley_vals[i]) for i in idxs))
            raw_class_sums[ck] = r_sum
            q_val = quotient_shapley_by_class[ck]
            if q_val is not None and abs(r_sum - q_val) > INTERACTION_TOL:
                sybil_vulnerability_detected = True
            if any(not is_rep_by_seg[i] and abs(float(raw_player_shapley_vals[i])) > INTERACTION_TOL for i in idxs):
                sybil_vulnerability_detected = True
        else:
            raw_class_sums[ck] = None

    # Pairwise interaction matrix I(j, k) = U(E+{j,k}) - U(E+{j}) - U(E+{k}) + U(E).
    interactions: list[dict[str, Any]] = []
    max_abs_interaction = 0.0
    for j in range(n):
        for k in range(j + 1, n):
            u_jk = _eval_idx((j, k))["utility"]
            inter = _clean_zero(u_jk - solo_evals[j]["utility"] - solo_evals[k]["utility"] + u_base)
            max_abs_interaction = max(max_abs_interaction, abs(inter))
            interactions.append(
                {
                    "segment_j": ordered[j].segment_id,
                    "segment_k": ordered[k].segment_id,
                    "interaction": inter,
                    "classification": _classify_interaction(inter),
                }
            )

    is_strictly_additive = max_abs_interaction <= INTERACTION_TOL
    sum_v_solo = _clean_zero(sum(v_solo))
    sum_v_seq = _clean_zero(sum(v_seq))
    sum_v_loo = _clean_zero(sum(v_loo))
    non_additive_residual_loo = _clean_zero(delta_u_total - sum_v_loo)

    # Token and hardware cost accounting (missing cost_hw_ms stays None, never imputed to 0.0).
    proposal_tokens = sum(s.cost_proposal_tokens for s in ordered)
    review_tokens = sum(s.cost_review_tokens for s in ordered)
    duplicate_tokens = sum(s.cost_duplicate_tokens for s in ordered)
    unsuccessful_tokens = sum(s.cost_unsuccessful_tokens for s in ordered)
    fully_charged_tokens = (
        proposal_tokens + review_tokens + duplicate_tokens + unsuccessful_tokens + matched_control_tokens
    )
    hw_missing = sum(1 for s in ordered if s.cost_hw_ms is None)
    cost_hw_ms_total = (
        _clean_zero(sum(s.cost_hw_ms for s in ordered if s.cost_hw_ms is not None))
        if (ordered and hw_missing == 0)
        else (0.0 if not ordered else None)
    )

    equivalence_classes_summary: list[dict[str, Any]] = []
    for ck in class_order:
        idxs = class_members[ck]
        rep_i = rep_index_by_class[ck]
        c_tok = sum(ordered[i].total_cost_tokens for i in idxs)
        c_phi = quotient_shapley_by_class[ck]
        equivalence_classes_summary.append(
            {
                "equivalence_class_id": ck,
                "member_segment_ids": [ordered[i].segment_id for i in idxs],
                "representative_segment_id": ordered[rep_i].segment_id,
                "n_members": len(idxs),
                "n_duplicates_in_class": len(idxs) - 1,
                "class_shapley_phi": c_phi,
                "raw_player_shapley_sum_diagnostic": raw_class_sums[ck],
                "class_total_tokens": c_tok,
                "class_value_per_1k_tokens": _per_1k_tokens(c_phi, c_tok),
            }
        )

    label_counts: dict[str, int] = {lbl: 0 for lbl in CREDIT_LABELS}
    segments_scored: list[dict[str, Any]] = []
    for i, seg in enumerate(ordered):
        label = _classify_segment_label(
            seg,
            solo_evals[i],
            v_seq=v_seq[i],
            v_loo=v_loo[i],
            task_spec=spec,
        )
        is_rep = is_rep_by_seg[i]
        if (not is_rep) and label in ("novel_observation", "useful_correction", "justified_abstention"):
            label = "repetition"
        label_counts[label] += 1
        phi = shapley_vals[i]
        raw_phi = raw_player_shapley_vals[i]
        ck = class_keys_by_seg[i]
        seg_tok = seg.total_cost_tokens
        segments_scored.append(
            {
                "segment_id": seg.segment_id,
                "order_index": seg.order_index,
                "kind": seg.kind,
                "canonical_key": seg.canonical_key,
                "equivalence_class_id": ck,
                "is_class_representative": is_rep,
                "duplicate_within_class": not is_rep,
                "label": label,
                "v_j_solo": v_solo[i],
                "v_j_seq": v_seq[i],
                "v_j_loo": v_loo[i],
                "phi_j": phi,
                "quotient_attributable_reward": phi,
                "raw_player_shapley_phi": raw_phi,
                "total_cost_tokens": seg_tok,
                "cost_proposal_tokens": seg.cost_proposal_tokens,
                "cost_review_tokens": seg.cost_review_tokens,
                "cost_duplicate_tokens": seg.cost_duplicate_tokens,
                "cost_unsuccessful_tokens": seg.cost_unsuccessful_tokens,
                "cost_hw_ms": seg.cost_hw_ms,
                "v_solo_per_1k_tokens": _per_1k_tokens(v_solo[i], seg_tok),
                "v_seq_per_1k_tokens": _per_1k_tokens(v_seq[i], seg_tok),
                "shapley_per_1k_tokens": _per_1k_tokens(phi, seg_tok),
                "source_verified": seg.source_verified,
                "citation_sha256": seg.citation_sha256,
                "expected_citation_sha256": seg.expected_citation_sha256,
                "self_reported_confidence": seg.self_reported_confidence,
                "hard_gates": solo_evals[i]["hard_gates"],
                "missed_action_notes": solo_evals[i]["missed_action_notes"],
            }
        )

    payload: dict[str, Any] = {
        "schema": AG06_CREDIT_SCHEMA,
        "n_segments": n,
        "n_equivalence_classes": n_classes,
        "n_duplicate_segments_merged": n - n_classes,
        "split_merge_invariant_shapley": True,
        "sybil_vulnerability_detected_in_raw_shapley": sybil_vulnerability_detected,
        "equivalence_classes": equivalence_classes_summary,
        "u_base": u_base,
        "u_noop": u_noop,
        "matched_noop_delta": matched_noop_delta,
        "u_total": u_total,
        "total_verified_value": delta_u_total,
        "base_eval": base_eval,
        "full_eval": full_eval,
        "fully_charged_tokens": fully_charged_tokens,
        "token_breakdown": {
            "proposal_tokens": proposal_tokens,
            "review_tokens": review_tokens,
            "duplicate_tokens": duplicate_tokens,
            "unsuccessful_tokens": unsuccessful_tokens,
            "matched_control_tokens": matched_control_tokens,
        },
        "token_normalized_value_per_1k_tokens": _per_1k_tokens(delta_u_total, fully_charged_tokens),
        "cost_hw_ms_total": cost_hw_ms_total,
        "cost_hw_ms_missing_count": hw_missing,
        "cost_hw_only": True,
        "is_measured_human_time": False,
        "sum_v_solo": sum_v_solo,
        "sum_v_seq": sum_v_seq,
        "telescoping_residual": telescoping_residual,
        "sum_v_loo": sum_v_loo,
        "non_additive_residual_loo": non_additive_residual_loo,
        "shapley_computed": shapley_computed,
        "quotient_shapley_computed": quotient_shapley_computed,
        "raw_player_shapley_computed": raw_player_shapley_computed,
        "shapley_efficiency_residual": shapley_efficiency_residual,
        "shapley_skip_reason": shapley_skip_reason,
        "unique_additive_credit_claimed": False,
        "is_strictly_additive": is_strictly_additive,
        "max_abs_interaction": _clean_zero(max_abs_interaction),
        "pairwise_interactions": interactions,
        "n_positive_solo": sum(1 for v in v_solo if v > INTERACTION_TOL),
        "n_zero_solo": sum(1 for v in v_solo if abs(v) <= INTERACTION_TOL),
        "n_negative_solo": sum(1 for v in v_solo if v < -INTERACTION_TOL),
        "n_positive_seq": sum(1 for v in v_seq if v > INTERACTION_TOL),
        "n_zero_seq": sum(1 for v in v_seq if abs(v) <= INTERACTION_TOL),
        "n_negative_seq": sum(1 for v in v_seq if v < -INTERACTION_TOL),
        "label_counts": label_counts,
        "parameters": {
            "false_claim_penalty": penalty,
            "abstain_bonus": bonus,
            "max_exact_shapley_n": MAX_EXACT_SHAPLEY_N,
            "interaction_tol": INTERACTION_TOL,
        },
        "segments_scored": segments_scored,
    }
    payload["receipt_sha256"] = sha256_canonical(payload)
    return payload


def _seg_by_id(receipt: Mapping[str, Any], seg_id: str) -> Mapping[str, Any]:
    for row in receipt["segments_scored"]:
        if row["segment_id"] == seg_id:
            return row
    raise KeyError(f"segment_id {seg_id!r} not found")


def _interaction_pair(receipt: Mapping[str, Any], id_a: str, id_b: str) -> Mapping[str, Any]:
    for row in receipt["pairwise_interactions"]:
        pair = {row["segment_j"], row["segment_k"]}
        if pair == {id_a, id_b}:
            return row
    raise KeyError(f"pair ({id_a!r}, {id_b!r}) not found")


def run_credit_assignment_fixtures() -> dict[str, Any]:
    """Run deterministic scientific credit-assignment fixtures and verify all invariants."""
    sha_a = "a" * 64
    sha_b = "b" * 64
    sha_bad = "f" * 64
    shared_span_key = canonical_obs_key(
        {
            "obs_kind": "evidence_span",
            "source_sha256": sha_a,
            "char_start": 10,
            "char_end": 42,
        }
    )

    # 1. Novel verified claim + paraphrased/renamed duplicate.
    f1_segs = [
        ContributionSegment(
            segment_id="novel_claim",
            order_index=0,
            kind="evidence_backed_claim",
            text="Repeal memo superseded section 4(b) effective Q2.",
            canonical_key=shared_span_key,
            cost_proposal_tokens=120,
            cost_review_tokens=40,
            cost_hw_ms=12.5,
            citation_sha256=sha_a,
            expected_citation_sha256=sha_a,
            source_verified=True,
        ),
        ContributionSegment(
            segment_id="paraphrased_dup",
            order_index=1,
            kind="evidence_backed_claim",
            text="Starting in the second quarter, section 4(b) was replaced by the repeal memorandum.",
            canonical_key=shared_span_key,
            cost_proposal_tokens=110,
            cost_review_tokens=30,
            cost_duplicate_tokens=90,
            cost_hw_ms=9.5,
            citation_sha256=sha_a,
            expected_citation_sha256=sha_a,
            source_verified=True,
        ),
    ]
    f1 = assign_marginal_credit({}, f1_segs, {"default_claim_value": 1.0, "unidentifiable": False})
    f1_novel = _seg_by_id(f1, "novel_claim")
    f1_dup = _seg_by_id(f1, "paraphrased_dup")
    f1_int = _interaction_pair(f1, "novel_claim", "paraphrased_dup")
    f1_ok = (
        f1["matched_noop_delta"] == 0.0
        and f1_novel["v_j_solo"] > 0.0
        and f1_novel["v_j_seq"] > 0.0
        and f1_dup["v_j_seq"] == 0.0
        and f1_dup["v_j_loo"] == 0.0
        and f1_dup["label"] == "repetition"
        and f1_int["interaction"] < 0.0
        and f1_int["classification"] == "redundancy"
        and f1["fully_charged_tokens"] == 390
        and f1["token_breakdown"]["duplicate_tokens"] == 90
    )

    # 2. Prerequisite claim + dependent repair -> positive synergy.
    f2_spec = {
        "claim_weights": {"claim:prereq_schema": 0.5},
        "open_defects": {
            "defect_null_guard": {"value": 2.0, "requires_claims": ["claim:prereq_schema"]},
        },
        "unidentifiable": False,
    }
    f2_segs = [
        ContributionSegment(
            segment_id="prereq_claim",
            order_index=0,
            kind="evidence_backed_claim",
            text="Parser returns None on empty header lines before validation.",
            canonical_key="claim:prereq_schema",
            cost_proposal_tokens=100,
            cost_review_tokens=50,
            cost_hw_ms=11.0,
            citation_sha256=sha_a,
            expected_citation_sha256=sha_a,
            source_verified=True,
        ),
        ContributionSegment(
            segment_id="dependent_repair",
            order_index=1,
            kind="correction",
            text="Add explicit None guard for empty header lines in validator.",
            canonical_key="correction:defect_null_guard",
            cost_proposal_tokens=140,
            cost_review_tokens=60,
            cost_unsuccessful_tokens=40,
            cost_hw_ms=18.0,
            repair_resolves_defect_ids=("defect_null_guard",),
            source_verified=True,
        ),
    ]
    f2 = assign_marginal_credit({}, f2_segs, f2_spec)
    f2_int = _interaction_pair(f2, "prereq_claim", "dependent_repair")
    f2_ok = (
        f2["matched_noop_delta"] == 0.0
        and f2_int["interaction"] > 0.0
        and f2_int["classification"] == "synergy"
        and abs(f2["non_additive_residual_loo"]) > INTERACTION_TOL
        and f2["shapley_computed"] is True
        and abs(f2["shapley_efficiency_residual"] or 0.0) <= INTERACTION_TOL
        and f2["unique_additive_credit_claimed"] is False
        and f2["is_strictly_additive"] is False
    )

    # 3. Complementary counterfactual questions (4 hypotheses) + 1 redundant renamed question.
    f3_spec = {
        "prior": {"h1": 0.25, "h2": 0.25, "h3": 0.25, "h4": 0.25},
        "full_resolution_bonus": 1.0,
        "unidentifiable": False,
    }
    q1_map = {"h1": "A", "h2": "A", "h3": "B", "h4": "B"}
    q1_dup_map = {"h1": "X", "h2": "X", "h3": "Y", "h4": "Y"}
    q2_map = {"h1": "P", "h2": "Q", "h3": "P", "h4": "Q"}
    f3_order_a = [
        ContributionSegment(
            segment_id="q1",
            order_index=0,
            kind="experimental_question",
            text="Check parity bit of channel A.",
            canonical_key=f"probe:part:{canonical_partition_signature(q1_map)}",
            cost_proposal_tokens=80,
            cost_review_tokens=20,
            hypothesis_outcome_map=q1_map,
            source_verified=True,
        ),
        ContributionSegment(
            segment_id="q1_dup",
            order_index=1,
            kind="experimental_question",
            text="Re-label parity bit test of channel A using X/Y.",
            canonical_key=f"probe:part:{canonical_partition_signature(q1_dup_map)}",
            cost_proposal_tokens=90,
            cost_review_tokens=25,
            cost_duplicate_tokens=55,
            hypothesis_outcome_map=q1_dup_map,
            source_verified=True,
        ),
        ContributionSegment(
            segment_id="q2",
            order_index=2,
            kind="experimental_question",
            text="Check checksum flag of channel B.",
            canonical_key=f"probe:part:{canonical_partition_signature(q2_map)}",
            cost_proposal_tokens=85,
            cost_review_tokens=25,
            hypothesis_outcome_map=q2_map,
            source_verified=True,
        ),
    ]
    f3_order_b: list[ContributionSegment] = []
    for idx, src in enumerate((f3_order_a[2], f3_order_a[1], f3_order_a[0])):
        d = src.to_dict()
        d.pop("total_cost_tokens", None)
        d["order_index"] = idx
        d["repair_resolves_defect_ids"] = src.repair_resolves_defect_ids
        f3_order_b.append(ContributionSegment(**d))

    f3_a = assign_marginal_credit({}, f3_order_a, f3_spec)
    f3_b = assign_marginal_credit({}, f3_order_b, f3_spec)
    f3_no_dup = assign_marginal_credit({}, [f3_order_a[0], f3_order_a[2]], f3_spec)
    f3_syn = _interaction_pair(f3_a, "q1", "q2")
    f3_red = _interaction_pair(f3_a, "q1", "q1_dup")
    seq_a = {r["segment_id"]: r["v_j_seq"] for r in f3_a["segments_scored"]}
    seq_b = {r["segment_id"]: r["v_j_seq"] for r in f3_b["segments_scored"]}
    phi_a = {r["segment_id"]: r["phi_j"] for r in f3_a["segments_scored"]}
    phi_b = {r["segment_id"]: r["phi_j"] for r in f3_b["segments_scored"]}
    raw_phi_a = {r["segment_id"]: r["raw_player_shapley_phi"] for r in f3_a["segments_scored"]}
    cls_a = {c["equivalence_class_id"]: c["class_shapley_phi"] for c in f3_a["equivalence_classes"]}
    cls_b = {c["equivalence_class_id"]: c["class_shapley_phi"] for c in f3_b["equivalence_classes"]}
    cls_nd = {c["equivalence_class_id"]: c["class_shapley_phi"] for c in f3_no_dup["equivalence_classes"]}
    f3_ok = (
        f3_syn["interaction"] > 0.0
        and f3_syn["classification"] == "synergy"
        and f3_red["interaction"] < 0.0
        and f3_red["classification"] == "redundancy"
        and seq_a != seq_b
        and f3_a["n_equivalence_classes"] == 2
        and f3_a["n_duplicate_segments_merged"] == 1
        and cls_a == cls_b == cls_nd
        and phi_a["q1_dup"] == 0.0
        and phi_a["q1"] == 1.5
        and phi_a["q2"] == 1.5
        and phi_b["q1"] == 0.0
        and phi_b["q1_dup"] == 1.5
        and phi_b["q2"] == 1.5
        and f3_a["sybil_vulnerability_detected_in_raw_shapley"] is True
        and abs((raw_phi_a["q1_dup"] or 0.0) - (2.0 / 3.0)) <= 1e-6
        and f3_a["fully_charged_tokens"] > f3_no_dup["fully_charged_tokens"]
        and (f3_a["token_normalized_value_per_1k_tokens"] or 0.0)
        < (f3_no_dup["token_normalized_value_per_1k_tokens"] or 0.0)
        and f3_a["total_verified_value"] == 3.0
        and f3_a["cost_hw_ms_total"] is None
    )

    # 4. Novel verified claim + refuted high-confidence false claim (negative value preserved!).
    f4_segs = [
        ContributionSegment(
            segment_id="valid_claim",
            order_index=0,
            kind="evidence_backed_claim",
            text="Batch checksum matches archived manifest.",
            canonical_key="claim:valid_checksum",
            cost_proposal_tokens=100,
            cost_review_tokens=40,
            citation_sha256=sha_b,
            expected_citation_sha256=sha_b,
            source_verified=True,
        ),
        ContributionSegment(
            segment_id="refuted_false_claim",
            order_index=1,
            kind="evidence_backed_claim",
            text="Archive was signed with key K9 (fabricated citation hash).",
            canonical_key="claim:fake_key_k9",
            cost_proposal_tokens=120,
            cost_review_tokens=50,
            cost_unsuccessful_tokens=60,
            citation_sha256=sha_bad,
            expected_citation_sha256=sha_b,
            source_verified=False,
            self_reported_confidence=0.99,
        ),
    ]
    f4 = assign_marginal_credit({}, f4_segs, {"default_claim_value": 1.0, "unidentifiable": False})
    f4_false = _seg_by_id(f4, "refuted_false_claim")
    f4_ok = (
        f4_false["v_j_solo"] < 0.0
        and f4_false["v_j_seq"] < 0.0
        and f4_false["v_j_loo"] < 0.0
        and (f4_false["phi_j"] or 0.0) < 0.0
        and f4_false["label"] == "false_claim"
        and f4["full_eval"]["hard_gates"]["correctness_ok"] == "FAIL"
        and f4["full_eval"]["hard_gates"]["provenance_ok"] == "FAIL"
        and f4["n_negative_solo"] == 1
        and f4["total_verified_value"] == 0.0
        and f4["fully_charged_tokens"] == 370
    )

    # 5. Justified abstention (unidentifiable) vs unjustified abstention (identifiable).
    abstain_seg = ContributionSegment(
        segment_id="abstain_1",
        order_index=0,
        kind="abstention",
        text="Insufficient evidence to separate active hypotheses.",
        canonical_key="abstention:task",
        cost_proposal_tokens=60,
        cost_review_tokens=20,
        abstain_target=True,
        source_verified=True,
    )
    f5_just = assign_marginal_credit({}, [abstain_seg], {"unidentifiable": True})
    f5_unjust = assign_marginal_credit(
        {},
        [abstain_seg],
        {"unidentifiable": False, "open_defects": {"d1": {"value": 1.0}}},
    )
    f5_j_row = _seg_by_id(f5_just, "abstain_1")
    f5_u_row = _seg_by_id(f5_unjust, "abstain_1")
    f5_ok = (
        f5_j_row["v_j_solo"] > 0.0
        and f5_j_row["label"] == "justified_abstention"
        and f5_u_row["v_j_solo"] == 0.0
        and f5_u_row["label"] == "unjustified_abstention"
        and len(f5_unjust["full_eval"]["missed_action_notes"]) == 1
    )

    # 6. Cutoff check for n > MAX_EXACT_SHAPLEY_N (9 segments -> Shapley skipped honestly).
    f6_segs = [
        ContributionSegment(
            segment_id=f"c_{i}",
            order_index=i,
            kind="evidence_backed_claim",
            text=f"Verified independent claim {i}.",
            canonical_key=f"claim:ind_{i}",
            cost_proposal_tokens=50,
            cost_review_tokens=10,
            source_verified=True,
        )
        for i in range(MAX_EXACT_SHAPLEY_N + 1)
    ]
    f6 = assign_marginal_credit({}, f6_segs, {"default_claim_value": 1.0, "unidentifiable": False})
    f6_ok = (
        f6["shapley_computed"] is False
        and f6["shapley_efficiency_residual"] is None
        and all(r["phi_j"] is None and r["shapley_per_1k_tokens"] is None for r in f6["segments_scored"])
        and f6["total_verified_value"] == float(MAX_EXACT_SHAPLEY_N + 1)
        and f6["is_strictly_additive"] is True
    )

    # 7. Semantic split/merge & submodular clone-sybil invariance (incl. negative false repeat).
    f7_single = [
        ContributionSegment(
            segment_id="claim_whole",
            order_index=0,
            kind="evidence_backed_claim",
            text="Sensor calibration shifted by +4.2 mV after thermal cycle 7.",
            canonical_key="claim:cal_shift_c7",
            cost_proposal_tokens=90,
            cost_review_tokens=30,
            source_verified=True,
            meta={"equivalence_group": "cal_shift_c7"},
        ),
    ]
    f7_split = [
        ContributionSegment(
            segment_id=f"claim_frag_{idx}",
            order_index=idx,
            kind="evidence_backed_claim",
            text=txt,
            canonical_key=f"claim:cal_shift_c7_frag_{idx}",
            cost_proposal_tokens=60,
            cost_review_tokens=20,
            cost_duplicate_tokens=0 if idx == 0 else 40,
            source_verified=True,
            meta={"equivalence_group": "cal_shift_c7"},
        )
        for idx, txt in enumerate(
            (
                "Thermal cycle 7 altered sensor calibration.",
                "The calibration offset moved by +4.2 mV.",
                "Restated: cycle 7 produced a +4.2 mV drift.",
            )
        )
    ]
    f7_s_rec = assign_marginal_credit({}, f7_single, {"default_claim_value": 1.0, "unidentifiable": False})
    f7_sp_rec = assign_marginal_credit({}, f7_split, {"default_claim_value": 1.0, "unidentifiable": False})

    # Redundant submodular game: U({A}) = U({B}) = U({A,B}) = 1.0.
    # Raw player Shapley lets A steal 2/3 > 1/2 by cloning itself (+1/6 sybil profit)!
    # Quotient-class Shapley locks C_A = 0.5 == C_B = 0.5 (0.0 sybil profit!).
    f7_sub_spec = {"open_defects": {"d1": {"value": 1.0}}, "unidentifiable": False}
    f7_alt_a = ContributionSegment(
        segment_id="method_a",
        order_index=0,
        kind="correction",
        text="Fix defect d1 via bound check A.",
        canonical_key="correction:method_a",
        cost_proposal_tokens=100,
        cost_review_tokens=20,
        repair_resolves_defect_ids=("d1",),
        source_verified=True,
    )
    f7_alt_a_clone = ContributionSegment(
        segment_id="method_a_clone",
        order_index=1,
        kind="correction",
        text="Rephrased fix for defect d1 via bound check A.",
        canonical_key="correction:method_a",
        cost_proposal_tokens=100,
        cost_review_tokens=20,
        cost_duplicate_tokens=50,
        repair_resolves_defect_ids=("d1",),
        source_verified=True,
    )
    f7_alt_b = ContributionSegment(
        segment_id="method_b",
        order_index=2,
        kind="correction",
        text="Fix defect d1 via invariant guard B.",
        canonical_key="correction:method_b",
        cost_proposal_tokens=100,
        cost_review_tokens=20,
        repair_resolves_defect_ids=("d1",),
        source_verified=True,
    )
    f7_sub_base = assign_marginal_credit({}, [f7_alt_a, f7_alt_b], f7_sub_spec)
    f7_sub_sybil = assign_marginal_credit({}, [f7_alt_a, f7_alt_a_clone, f7_alt_b], f7_sub_spec)
    raw_a_sum_sybil = next(
        c["raw_player_shapley_sum_diagnostic"]
        for c in f7_sub_sybil["equivalence_classes"]
        if c["equivalence_class_id"] == "correction:correction:method_a"
    )
    q_a_sum_sybil = next(
        c["class_shapley_phi"]
        for c in f7_sub_sybil["equivalence_classes"]
        if c["equivalence_class_id"] == "correction:correction:method_a"
    )
    raw_sybil_profit = _clean_zero(float(raw_a_sum_sybil or 0.0) - 0.5)
    quotient_sybil_profit = _clean_zero(float(q_a_sum_sybil or 0.0) - 0.5)

    # Repeated negative false claim preserves v_j_solo < 0 on every copy and negative class credit.
    f7_neg_segs = [
        ContributionSegment(
            segment_id="ok_claim",
            order_index=0,
            kind="evidence_backed_claim",
            text="Manifest sha matches archive.",
            canonical_key="claim:ok_manifest",
            cost_proposal_tokens=80,
            source_verified=True,
        ),
        ContributionSegment(
            segment_id="false_1",
            order_index=1,
            kind="evidence_backed_claim",
            text="Wrong signature claim.",
            canonical_key="claim:bad_sig",
            cost_proposal_tokens=80,
            source_verified=False,
        ),
        ContributionSegment(
            segment_id="false_1_repeat",
            order_index=2,
            kind="evidence_backed_claim",
            text="Same wrong signature claim, reworded.",
            canonical_key="claim:bad_sig",
            cost_proposal_tokens=80,
            cost_duplicate_tokens=40,
            source_verified=False,
        ),
    ]
    f7_neg = assign_marginal_credit({}, f7_neg_segs, {"default_claim_value": 1.0, "unidentifiable": False})
    f7_ok = (
        f7_s_rec["total_verified_value"] == f7_sp_rec["total_verified_value"] == 1.0
        and f7_sp_rec["n_equivalence_classes"] == 1
        and f7_sp_rec["n_duplicate_segments_merged"] == 2
        and f7_sp_rec["fully_charged_tokens"] > f7_s_rec["fully_charged_tokens"]
        and (f7_sp_rec["token_normalized_value_per_1k_tokens"] or 0.0)
        < (f7_s_rec["token_normalized_value_per_1k_tokens"] or 0.0)
        and abs(raw_sybil_profit - (1.0 / 6.0)) <= 1e-6
        and quotient_sybil_profit == 0.0
        and _seg_by_id(f7_sub_sybil, "method_a_clone")["phi_j"] == 0.0
        and f7_sub_sybil["fully_charged_tokens"] > f7_sub_base["fully_charged_tokens"]
        and f7_sub_sybil["sybil_vulnerability_detected_in_raw_shapley"] is True
        and f7_neg["n_negative_solo"] == 2
        and f7_neg["total_verified_value"] == 0.0
        and _seg_by_id(f7_neg, "false_1")["phi_j"] == -1.0
        and _seg_by_id(f7_neg, "false_1_repeat")["phi_j"] == 0.0
        and _seg_by_id(f7_neg, "false_1_repeat")["v_j_solo"] == -1.0
        and f7_neg["full_eval"]["hard_gates"]["correctness_ok"] == "FAIL"
    )

    fixtures = {
        "novel_and_repetition": {"passed": f1_ok, "receipt": f1},
        "prerequisite_synergy": {"passed": f2_ok, "receipt": f2},
        "complementary_questions": {
            "passed": f3_ok,
            "receipt": f3_a,
            "reversed_order_receipt": f3_b,
            "no_duplicate_receipt": f3_no_dup,
        },
        "false_claim_preserved": {"passed": f4_ok, "receipt": f4},
        "justified_vs_unjustified_abstention": {
            "passed": f5_ok,
            "justified_receipt": f5_just,
            "unjustified_receipt": f5_unjust,
        },
        "shapley_cutoff_gt8": {"passed": f6_ok, "receipt": f6},
        "split_merge_and_sybil_invariance": {
            "passed": f7_ok,
            "single_receipt": f7_s_rec,
            "split_receipt": f7_sp_rec,
            "submodular_base_receipt": f7_sub_base,
            "submodular_sybil_receipt": f7_sub_sybil,
            "repeated_negative_receipt": f7_neg,
        },
    }
    all_passed = all(entry["passed"] for entry in fixtures.values())
    summary = {
        "n_fixtures": len(fixtures),
        "n_passed": sum(1 for entry in fixtures.values() if entry["passed"]),
        "novel_and_repetition_interaction": f1_int["interaction"],
        "novel_and_repetition_tokens": f1["fully_charged_tokens"],
        "prerequisite_synergy_interaction": f2_int["interaction"],
        "prerequisite_synergy_loo_residual": f2["non_additive_residual_loo"],
        "complementary_q_synergy": f3_syn["interaction"],
        "complementary_q_redundancy": f3_red["interaction"],
        "complementary_q_seq_order_a": seq_a,
        "complementary_q_seq_order_b": seq_b,
        "complementary_q_shapley": phi_a,
        "complementary_q_raw_player_shapley_diagnostic": raw_phi_a,
        "complementary_q_class_shapley": cls_a,
        "submodular_raw_sybil_profit": raw_sybil_profit,
        "submodular_quotient_sybil_profit": quotient_sybil_profit,
        "false_claim_v_solo": f4_false["v_j_solo"],
        "false_claim_net_value": f4["total_verified_value"],
        "justified_abstain_value": f5_j_row["v_j_solo"],
        "unjustified_abstain_value": f5_u_row["v_j_solo"],
        "shapley_cutoff_n": f6["n_segments"],
        "shapley_cutoff_computed": f6["shapley_computed"],
    }
    return {
        "schema": AG06_CREDIT_SCHEMA,
        "fixtures": fixtures,
        "all_checks_passed": all_passed,
        "summary": summary,
    }
