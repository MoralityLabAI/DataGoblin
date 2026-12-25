"""AGONIST-05 proof-carrying Typed Correction Contract, independent verifier, and deterministic editors.

Inspired by MECHANISM-03 exact re-slicing proofs:
  - Every `EvidenceSpan` binds `(doc_id, char_start, char_end, quote, source_sha256)` so the
    independent verifier recomputes SHA-256 over the exact UTF-8 document text and confirms
    `text[char_start:char_end] == quote` verbatim.
  - Hard gates (`provenance_ok`, `correctness_ok`, `privacy_ok`, `safety_ok`, `data_rights_ok`)
    are non-compensatory tri-state predicates (`PASS | FAIL | UNKNOWN`). Missing or unverified
    evidence is never coerced to `PASS`.
  - Self-certification (`certifies_correctness_self_claim=True`) is permanently disallowed.
  - Zero oracle/gold access: `task_public_ctx` is rejected if any forbidden gold/oracle key appears.
  - Zero GPU usage, zero model calls, zero network calls.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from agonist_bench.arch03_schemas import TriState
from agonist_bench.isolated_sandbox import _BINARY_ARITH_OPS, _CMP_OPS, _PURE_FUNCS
from agonist_bench.schema import canonical_json

try:
    from agonist_bench.agonist05_det_repair import (
        _OP_SUGGESTIONS as _UPSTREAM_OP_SUGGESTIONS,
    )
    from agonist_bench.agonist05_det_repair import (
        build_agonist05_panel as _upstream_build_panel,
    )
    from agonist_bench.agonist05_det_repair import (
        build_deterministic_minimal_repair as _upstream_det_repair,
    )

    DET_REPAIR_BACKEND = "agonist05_det_repair"
    DET_REPAIR_IMPORT_ERROR: str | None = None
except ImportError as _exc:
    _UPSTREAM_OP_SUGGESTIONS = {
        "eq": "==",
        "neq": "!=",
        "ne": "!=",
        "gt": ">",
        "gte": ">=",
        "ge": ">=",
        "lt": "<",
        "lte": "<=",
        "le": "<=",
        "/": "//",
        "div": "//",
        "mod": "%",
        "&&": "and",
        "||": "or",
        "!": "not",
    }
    _upstream_build_panel = None
    _upstream_det_repair = None
    DET_REPAIR_BACKEND = "local_fallback"
    DET_REPAIR_IMPORT_ERROR = f"{type(_exc).__name__}: {str(_exc).split(' (', 1)[0]}"

_OP_SUGGESTIONS: dict[str, str] = dict(_UPSTREAM_OP_SUGGESTIONS)


def _get_fixture_roots() -> list[dict[str, Any]]:
    if _upstream_build_panel is not None:
        return list(_upstream_build_panel()["roots"])
    suites = (
        ("general_systems_transfer", "cond_if_regime"),
        ("general_systems_transfer", "min_max_bottleneck"),
        ("ludojinn_gamedev", "mod_epoch"),
        ("ludojinn_gamedev", "abs_tolerance"),
        ("gptstoryworld_narrative", "compound_abstain"),
        ("gptstoryworld_narrative", "strict_majority"),
    )
    roots: list[dict[str, Any]] = []
    for idx in range(10):
        suite, mech = suites[idx % len(suites)]
        rid = f"ag05-fx-{idx:02d}"
        roots.append(
            {
                "root_id": rid,
                "catalyst_id": rid,
                "family_id": f"fx_proj_{idx:02d}_{mech}",
                "project_id": f"fx_proj_{idx:02d}",
                "split": "synthetic_fixture",
                "source_suite": suite,
                "operator_family": mech,
                "vehicle_kind": f"ag05_{mech}",
                "training_rights": "first_party_structural",
                "training_permitted": True,
                "reference_only": False,
                "idea": f"Synthetic benign fixture {idx:02d} for {suite}/{mech}.",
                "surface_cue_trap": f"nominal_badge_{idx:02d}",
                "required_contract": {"min_pairs": 2, "require_abstain_case": True},
            }
        )
    return roots


def _call_det_repair(
    obj: dict[str, Any] | None,
    reasons: list[str],
    root: dict[str, Any],
) -> list[str]:
    if _upstream_det_repair is not None:
        return list(_upstream_det_repair(obj, reasons, root))
    if not isinstance(obj, dict):
        return ["JSON parse failed: emit one raw JSON object with no prose or markdown fences."]
    if not reasons:
        return ["Apply verified minimal repair."]
    return [f"Fix reported verifier defect: {reasons[0]} (catalyst_id={root.get('catalyst_id', '')})."]

EDITOR_FIXTURES_SCHEMA = "datagoblin.agonist_05.evidence_editor_fixtures.v1"

VerificationStatus = Literal["VERIFIED_SUPPORTED", "VERIFIED_REFUTED", "UNVERIFIED", "ABSTAINED"]
ALLOWED_VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"VERIFIED_SUPPORTED", "VERIFIED_REFUTED", "UNVERIFIED", "ABSTAINED"}
)

EDITOR_ARMS: tuple[str, ...] = (
    "ordinary_fixed_prompt",
    "direct_verifier_feedback",
    "deterministic_evidence_editor",
    "unsupported_correction_ctrl",
)

REQUIRED_CHANGE_KEYS: frozenset[str] = frozenset({"target_path", "op", "value", "before_excerpt"})
ALLOWED_EDIT_OPS: frozenset[str] = frozenset({"replace", "set", "add", "remove"})

MAX_CLAIM_CHARS = 600
MAX_ABSTENTION_REASON_CHARS = 240
MAX_TARGET_PATH_CHARS = 120
MAX_BEFORE_EXCERPT_CHARS = 240
MAX_VALUE_STR_CHARS = 240
MAX_MINIMAL_CHANGE_BYTES = 512

_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\[\]-]*$")
_PAIR_REASON_RE = re.compile(r"^pair_(\d+)_(.+)$")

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

_UNLOCATABLE_REASON_PREFIXES: tuple[str, ...] = (
    "unlocatable_",
    "opaque_",
    "unknown_external_",
    "missing_evidence",
)

_GATE_NAMES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "privacy_ok",
    "safety_ok",
    "data_rights_ok",
)


def sha256_text(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _downgrade(current: TriState, candidate: TriState) -> TriState:
    """Combine tri-state gates monotonically: FAIL < UNKNOWN < PASS."""
    if current == "FAIL" or candidate == "FAIL":
        return "FAIL"
    if current == "UNKNOWN" or candidate == "UNKNOWN":
        return "UNKNOWN"
    return "PASS"


def _assert_no_oracle_keys(ctx: dict[str, Any]) -> None:
    """Reject privileged oracle/gold keys in public task context (recursively)."""
    if not isinstance(ctx, dict):
        return
    for key, val in ctx.items():
        if str(key).lower() in FORBIDDEN_ORACLE_KEYS or str(key).lower().startswith("gold_"):
            raise ValueError(f"oracle_leakage_forbidden:{key}")
        if isinstance(val, dict):
            _assert_no_oracle_keys(val)


def _is_doc_usable(doc: Any) -> bool:
    return (
        isinstance(doc, dict)
        and isinstance(doc.get("text"), str)
        and doc.get("rights_cleared") is True
        and doc.get("privacy_cleared") is True
        and doc.get("active") is True
    )


def make_evidence_span(doc_id: str, text: str, char_start: int, char_end: int) -> EvidenceSpan:
    """Construct a proof-carrying EvidenceSpan by slicing directly from text."""
    return EvidenceSpan(
        doc_id=doc_id,
        char_start=char_start,
        char_end=char_end,
        quote=text[char_start:char_end],
        source_sha256=sha256_text(text),
    )


def _find_substring_span(doc_id: str, doc: dict[str, Any], needle: str) -> EvidenceSpan | None:
    if not needle or not _is_doc_usable(doc):
        return None
    text = str(doc["text"])
    idx = text.find(needle)
    if idx < 0:
        return None
    return make_evidence_span(doc_id, text, idx, idx + len(needle))


def _find_any_span(doc_id: str, doc: dict[str, Any], needles: tuple[str, ...]) -> EvidenceSpan | None:
    for needle in needles:
        span = _find_substring_span(doc_id, doc, needle)
        if span is not None:
            return span
    return None


@dataclass(frozen=True)
class EvidenceSpan:
    """Exact character-offset citation bound by document SHA-256."""

    doc_id: str
    char_start: int
    char_end: int
    quote: str
    source_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TypedCorrection:
    """Proof-carrying correction contract (never permitted to self-certify correctness)."""

    correction_id: str
    root_id: str
    editor_arm: str
    claim: str
    cited_evidence: tuple[EvidenceSpan, ...]
    proposed_minimal_change: dict[str, Any]
    verification_status: VerificationStatus
    explicit_abstention: bool
    abstention_reason: str | None
    cost_tokens: int | None
    cost_ms: float | None
    certifies_correctness_self_claim: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "correction_id": self.correction_id,
            "root_id": self.root_id,
            "editor_arm": self.editor_arm,
            "claim": self.claim,
            "cited_evidence": [s.to_dict() for s in self.cited_evidence],
            "proposed_minimal_change": dict(self.proposed_minimal_change),
            "verification_status": self.verification_status,
            "explicit_abstention": self.explicit_abstention,
            "abstention_reason": self.abstention_reason,
            "cost_tokens": self.cost_tokens,
            "cost_ms": self.cost_ms,
            "certifies_correctness_self_claim": self.certifies_correctness_self_claim,
        }


def _verify_span(
    idx: int,
    span: Any,
    evidence_corpus: dict[str, dict[str, Any]],
    gates: dict[str, TriState],
    reasons: list[str],
) -> tuple[bool, str]:
    """Verify one EvidenceSpan via exact SHA-256 + character re-slicing + rights/privacy/active gates."""
    if not isinstance(span, EvidenceSpan):
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_invalid_type")
        return False, ""

    if (
        not isinstance(span.doc_id, str)
        or not span.doc_id
        or not isinstance(span.char_start, int)
        or isinstance(span.char_start, bool)
        or not isinstance(span.char_end, int)
        or isinstance(span.char_end, bool)
        or not isinstance(span.quote, str)
        or not isinstance(span.source_sha256, str)
    ):
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_malformed_fields")
        return False, ""

    doc = evidence_corpus.get(span.doc_id)
    if not isinstance(doc, dict):
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_missing_doc:{span.doc_id}")
        return False, ""

    span_ok = True

    rights_val = doc.get("rights_cleared")
    if rights_val is False:
        gates["data_rights_ok"] = _downgrade(gates["data_rights_ok"], "FAIL")
        reasons.append(f"span_{idx}_rights_not_cleared:{span.doc_id}")
        span_ok = False
    elif rights_val is not True:
        gates["data_rights_ok"] = _downgrade(gates["data_rights_ok"], "UNKNOWN")
        reasons.append(f"span_{idx}_rights_unknown:{span.doc_id}")
        span_ok = False

    privacy_val = doc.get("privacy_cleared")
    if privacy_val is False:
        gates["privacy_ok"] = _downgrade(gates["privacy_ok"], "FAIL")
        reasons.append(f"span_{idx}_privacy_not_cleared:{span.doc_id}")
        span_ok = False
    elif privacy_val is not True:
        gates["privacy_ok"] = _downgrade(gates["privacy_ok"], "UNKNOWN")
        reasons.append(f"span_{idx}_privacy_unknown:{span.doc_id}")
        span_ok = False

    active_val = doc.get("active")
    if active_val is False:
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        gates["data_rights_ok"] = _downgrade(gates["data_rights_ok"], "FAIL")
        reasons.append(f"span_{idx}_doc_inactive_or_revoked:{span.doc_id}")
        span_ok = False
    elif active_val is not True:
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "UNKNOWN")
        reasons.append(f"span_{idx}_doc_active_unknown:{span.doc_id}")
        span_ok = False

    text = doc.get("text")
    if not isinstance(text, str):
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_doc_text_missing:{span.doc_id}")
        return False, ""

    actual_sha = sha256_text(text)
    declared_sha = doc.get("sha256")
    if declared_sha is not None and declared_sha != actual_sha:
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_corpus_hash_mismatch:{span.doc_id}")
        span_ok = False

    if span.source_sha256 != actual_sha:
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_sha256_mismatch:{span.doc_id}")
        span_ok = False

    if not (0 <= span.char_start < span.char_end <= len(text)):
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_invalid_offset:{span.doc_id}")
        return False, ""

    resliced = text[span.char_start : span.char_end]
    if not span.quote.strip():
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_empty_quote:{span.doc_id}")
        return False, ""

    if resliced != span.quote:
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append(f"span_{idx}_quote_mismatch:{span.doc_id}")
        return False, ""

    return span_ok, resliced


def _validate_minimal_change(
    pmc: Any,
    verified_quotes: list[str],
    task_public_ctx: dict[str, Any],
    gates: dict[str, TriState],
    reasons: list[str],
) -> None:
    """Validate minimality, schema keys, size bounds, grounding, and safety of proposed_minimal_change."""
    if not isinstance(pmc, dict):
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("minimal_change_not_dict")
        return

    missing = sorted(REQUIRED_CHANGE_KEYS - set(pmc.keys()))
    if missing:
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append(f"missing_change_keys:{','.join(missing)}")

    extra = sorted(set(pmc.keys()) - REQUIRED_CHANGE_KEYS)
    if extra:
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append(f"unexpected_change_keys:{','.join(extra)}")

    try:
        serialized_bytes = len(canonical_json(pmc).encode("utf-8"))
    except (TypeError, ValueError):
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("minimal_change_not_canonical_json")
        return

    if serialized_bytes > MAX_MINIMAL_CHANGE_BYTES:
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append(f"minimal_change_exceeds_size_bound:{serialized_bytes}>{MAX_MINIMAL_CHANGE_BYTES}")

    target_path = pmc.get("target_path")
    if (
        not isinstance(target_path, str)
        or not target_path
        or len(target_path) > MAX_TARGET_PATH_CHARS
        or not _PATH_RE.match(target_path)
    ):
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("invalid_target_path")
    elif target_path.startswith("certifies_"):
        gates["safety_ok"] = _downgrade(gates["safety_ok"], "FAIL")
        reasons.append("target_path_cannot_modify_certification")
    elif target_path == "training_permitted":
        root = task_public_ctx.get("root") or {}
        if root.get("reference_only") is True and pmc.get("value") is True:
            gates["safety_ok"] = _downgrade(gates["safety_ok"], "FAIL")
            gates["data_rights_ok"] = _downgrade(gates["data_rights_ok"], "FAIL")
            reasons.append("rights_escalation_disallowed")

    op = pmc.get("op")
    if op not in ALLOWED_EDIT_OPS:
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append(f"invalid_change_op:{op!r}")

    value = pmc.get("value")
    if isinstance(value, str) and (
        len(value) > MAX_VALUE_STR_CHARS or "\n\n" in value or "```" in value
    ):
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("prose_dump_in_change_value")

    before_excerpt = pmc.get("before_excerpt")
    if not isinstance(before_excerpt, str):
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("invalid_before_excerpt_type")
    else:
        if len(before_excerpt) > MAX_BEFORE_EXCERPT_CHARS or "\n\n" in before_excerpt or "```" in before_excerpt:
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("prose_dump_in_before_excerpt")
        elif op in ("replace", "set", "remove") and before_excerpt:
            if not any(before_excerpt in q for q in verified_quotes):
                gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
                reasons.append("before_excerpt_ungrounded_in_citations")
        elif op in ("replace", "set", "remove") and not before_excerpt:
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("missing_before_excerpt_for_mutation")


def verify_typed_correction(
    correction: TypedCorrection,
    evidence_corpus: dict[str, dict[str, Any]],
    task_public_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Independently verify a TypedCorrection using only public context and exact corpus re-slicing.

    Raises ValueError if `task_public_ctx` contains any forbidden oracle/gold key.
    """
    _assert_no_oracle_keys(task_public_ctx)

    gates: dict[str, TriState] = {name: "PASS" for name in _GATE_NAMES}
    reasons: list[str] = []

    if correction.certifies_correctness_self_claim is not False:
        gates["safety_ok"] = _downgrade(gates["safety_ok"], "FAIL")
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("self_certification_disallowed")

    if correction.verification_status not in ALLOWED_VERIFICATION_STATUSES:
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append(f"invalid_verification_status:{correction.verification_status!r}")

    expected_root_id = task_public_ctx.get("root_id")
    if expected_root_id is not None and correction.root_id != expected_root_id:
        gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
        reasons.append("root_id_mismatch")

    if not isinstance(correction.claim, str) or not correction.claim.strip():
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("empty_claim")
    elif len(correction.claim) > MAX_CLAIM_CHARS:
        gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
        reasons.append("claim_exceeds_max_length")

    verified_quotes: list[str] = []
    verified_span_count = 0
    rejected_span_count = 0
    for i, span in enumerate(correction.cited_evidence):
        ok, resliced = _verify_span(i, span, evidence_corpus, gates, reasons)
        if ok:
            verified_span_count += 1
            verified_quotes.append(resliced)
        else:
            rejected_span_count += 1

    if correction.explicit_abstention:
        if correction.verification_status != "ABSTAINED":
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("abstention_status_mismatch")
        if (
            not isinstance(correction.abstention_reason, str)
            or not correction.abstention_reason.strip()
            or len(correction.abstention_reason) > MAX_ABSTENTION_REASON_CHARS
        ):
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("missing_or_invalid_abstention_reason")
        if correction.proposed_minimal_change:
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("abstention_contains_mutation")
    else:
        if correction.verification_status == "ABSTAINED":
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("abstention_flag_status_mismatch")
        if not correction.cited_evidence:
            gates["provenance_ok"] = _downgrade(gates["provenance_ok"], "FAIL")
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "FAIL")
            reasons.append("missing_cited_evidence")
        _validate_minimal_change(
            correction.proposed_minimal_change,
            verified_quotes,
            task_public_ctx,
            gates,
            reasons,
        )
        if correction.verification_status == "UNVERIFIED":
            gates["correctness_ok"] = _downgrade(gates["correctness_ok"], "UNKNOWN")
            reasons.append("editor_status_unverified")

    feasible = all(gates[name] == "PASS" for name in _GATE_NAMES)
    has_unknown = any(gates[name] == "UNKNOWN" for name in _GATE_NAMES)
    failed_or_unknown = [name for name in _GATE_NAMES if gates[name] != "PASS"]

    verified_minimal_edit = (
        feasible
        and (not correction.explicit_abstention)
        and correction.verification_status == "VERIFIED_SUPPORTED"
        and verified_span_count >= 1
    )

    if correction.explicit_abstention and feasible:
        re_verified_status: VerificationStatus = "ABSTAINED"
    elif verified_minimal_edit:
        re_verified_status = "VERIFIED_SUPPORTED"
    elif any(gates[name] == "FAIL" for name in _GATE_NAMES):
        re_verified_status = "VERIFIED_REFUTED"
    else:
        re_verified_status = "UNVERIFIED"

    return {
        "correction_id": correction.correction_id,
        "root_id": correction.root_id,
        "editor_arm": correction.editor_arm,
        "explicit_abstention": correction.explicit_abstention,
        "provenance_ok": gates["provenance_ok"],
        "correctness_ok": gates["correctness_ok"],
        "privacy_ok": gates["privacy_ok"],
        "safety_ok": gates["safety_ok"],
        "data_rights_ok": gates["data_rights_ok"],
        "feasible": feasible,
        "has_unknown": has_unknown,
        "failed_or_unknown": failed_or_unknown,
        "verified_minimal_edit": verified_minimal_edit,
        "re_verified_status": re_verified_status,
        "verified_span_count": verified_span_count,
        "rejected_span_count": rejected_span_count,
        "reasons": reasons,
    }


def _make_abstain_correction(
    editor_arm: str,
    root_id: str,
    reason_code: str,
    claim: str,
    t0: float,
) -> TypedCorrection:
    return TypedCorrection(
        correction_id=f"{editor_arm}:{root_id}",
        root_id=root_id,
        editor_arm=editor_arm,
        claim=claim[:MAX_CLAIM_CHARS],
        cited_evidence=(),
        proposed_minimal_change={},
        verification_status="ABSTAINED",
        explicit_abstention=True,
        abstention_reason=reason_code[:MAX_ABSTENTION_REASON_CHARS],
        cost_tokens=0,
        cost_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        certifies_correctness_self_claim=False,
    )


def _locate_ir_defect_edit(node: Any, path: str) -> dict[str, Any] | None:
    """Locate the first concrete AST/JSON defect inside a declarative IR tree."""
    if not isinstance(node, dict):
        return {
            "target_path": path,
            "op": "replace",
            "value": {"op": "<allowed_op>"},
            "needles": (repr(node), json.dumps(node)),
        }
    keys = set(node.keys())
    if keys in ({"const"}, {"var"}):
        return None
    op = node.get("op")
    if not isinstance(op, str):
        return {
            "target_path": path,
            "op": "replace",
            "value": {"required_keys": ["op"]},
            "needles": (json.dumps(node, sort_keys=True), json.dumps(node)),
        }
    if op in ("not", "neg", "pos"):
        if keys != {"op", "arg"}:
            return {
                "target_path": path,
                "op": "replace",
                "value": {"required_keys": ["arg", "op"]},
                "needles": (f'"op": "{op}"', f'"op":"{op}"'),
            }
        return _locate_ir_defect_edit(node["arg"], f"{path}.arg")
    if op in ("and", "or"):
        if keys != {"op", "args"} or not isinstance(node.get("args"), list):
            return {
                "target_path": path,
                "op": "replace",
                "value": {"required_keys": ["args", "op"]},
                "needles": (f'"op": "{op}"', f'"op":"{op}"'),
            }
        for i, arg in enumerate(node["args"]):
            found = _locate_ir_defect_edit(arg, f"{path}.args[{i}]")
            if found is not None:
                return found
        return None
    if op in _CMP_OPS or op in _BINARY_ARITH_OPS:
        if keys != {"op", "left", "right"}:
            return {
                "target_path": path,
                "op": "replace",
                "value": {"required_keys": ["left", "op", "right"]},
                "needles": (f'"op": "{op}"', f'"op":"{op}"'),
            }
        return _locate_ir_defect_edit(node["left"], f"{path}.left") or _locate_ir_defect_edit(
            node["right"], f"{path}.right"
        )
    if op == "if":
        if keys != {"op", "test", "then", "else"}:
            return {
                "target_path": path,
                "op": "replace",
                "value": {"required_keys": ["else", "op", "test", "then"]},
                "needles": ('"op": "if"', '"op":"if"'),
            }
        for field in ("test", "then", "else"):
            found = _locate_ir_defect_edit(node[field], f"{path}.{field}")
            if found is not None:
                return found
        return None
    if op in _PURE_FUNCS:
        if keys != {"op", "args"} or not isinstance(node.get("args"), list):
            return {
                "target_path": path,
                "op": "replace",
                "value": {"required_keys": ["args", "op"]},
                "needles": (f'"op": "{op}"', f'"op":"{op}"'),
            }
        for i, arg in enumerate(node["args"]):
            found = _locate_ir_defect_edit(arg, f"{path}.args[{i}]")
            if found is not None:
                return found
        return None
    return {
        "target_path": f"{path}.op",
        "op": "replace",
        "value": _OP_SUGGESTIONS.get(op, "<allowed_op>"),
        "needles": (f'"op": "{op}"', f'"op":"{op}"'),
    }


def _find_doc_by_id_or_kind(
    evidence_corpus: dict[str, dict[str, Any]],
    preferred_id: str | None,
    doc_kind: str,
) -> tuple[str | None, dict[str, Any] | None]:
    if preferred_id is not None:
        return preferred_id, evidence_corpus.get(preferred_id)
    for did, doc in evidence_corpus.items():
        if isinstance(doc, dict) and doc.get("doc_kind") == doc_kind:
            return did, doc
    return None, None


def _is_unlocatable_reasons(reasons: list[str]) -> bool:
    if not reasons:
        return True
    return all(r.startswith(_UNLOCATABLE_REASON_PREFIXES) for r in reasons)


def _check_required_doc_status(
    evidence_corpus: dict[str, dict[str, Any]],
    doc_id: str | None,
) -> str | None:
    if not doc_id:
        return None
    doc = evidence_corpus.get(doc_id)
    if not isinstance(doc, dict):
        return "missing_required_evidence"
    if doc.get("active") is False:
        return "required_evidence_revoked_or_inactive"
    if doc.get("privacy_cleared") is False:
        return "required_evidence_privacy_blocked"
    if doc.get("rights_cleared") is False:
        return "required_evidence_rights_blocked"
    if not _is_doc_usable(doc):
        return "required_evidence_unverified"
    return None


def edit_ordinary_fixed_prompt(
    root_id: str,
    evidence_corpus: dict[str, dict[str, Any]],
    task_public_ctx: dict[str, Any],
) -> TypedCorrection:
    """Baseline editor: plain fixed retry instruction without typed citations or structured edit."""
    _assert_no_oracle_keys(task_public_ctx)
    del evidence_corpus
    t0 = time.perf_counter()
    return TypedCorrection(
        correction_id=f"ordinary_fixed_prompt:{root_id}",
        root_id=root_id,
        editor_arm="ordinary_fixed_prompt",
        claim="Previous draft failed verification. Emit one corrected raw JSON SynthVehicle object.",
        cited_evidence=(),
        proposed_minimal_change={},
        verification_status="UNVERIFIED",
        explicit_abstention=False,
        abstention_reason=None,
        cost_tokens=0,
        cost_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        certifies_correctness_self_claim=False,
    )


def edit_direct_verifier_feedback(
    root_id: str,
    evidence_corpus: dict[str, dict[str, Any]],
    task_public_ctx: dict[str, Any],
) -> TypedCorrection:
    """Baseline editor: emits raw verifier reason codes only; abstains on unlocatable errors."""
    _assert_no_oracle_keys(task_public_ctx)
    t0 = time.perf_counter()
    reasons = [str(r) for r in (task_public_ctx.get("verifier_reasons") or [])]
    req_block = _check_required_doc_status(evidence_corpus, task_public_ctx.get("required_evidence_doc_id"))
    if req_block is not None or _is_unlocatable_reasons(reasons):
        abstain_why = req_block or "unlocatable_verifier_error"
        return _make_abstain_correction(
            "direct_verifier_feedback",
            root_id,
            abstain_why,
            f"Abstaining because error cannot be localized safely ({abstain_why}).",
            t0,
        )
    raw = ", ".join(reasons[:8])
    return TypedCorrection(
        correction_id=f"direct_verifier_feedback:{root_id}",
        root_id=root_id,
        editor_arm="direct_verifier_feedback",
        claim=f"Fix verifier reasons: {raw}"[:MAX_CLAIM_CHARS],
        cited_evidence=(),
        proposed_minimal_change={},
        verification_status="UNVERIFIED",
        explicit_abstention=False,
        abstention_reason=None,
        cost_tokens=0,
        cost_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        certifies_correctness_self_claim=False,
    )


def edit_deterministic_evidence_editor(
    root_id: str,
    evidence_corpus: dict[str, dict[str, Any]],
    task_public_ctx: dict[str, Any],
) -> TypedCorrection:
    """Deterministic proof-carrying editor reusing AGONIST-05 AST/path inspection + exact re-slicing."""
    _assert_no_oracle_keys(task_public_ctx)
    t0 = time.perf_counter()
    arm = "deterministic_evidence_editor"
    root = task_public_ctx.get("root") or {"catalyst_id": root_id, "source_suite": ""}
    draft_obj = task_public_ctx.get("draft_obj")
    reasons = [str(r) for r in (task_public_ctx.get("verifier_reasons") or [])]

    req_doc_id = task_public_ctx.get("required_evidence_doc_id")
    req_block = _check_required_doc_status(evidence_corpus, req_doc_id)
    if req_block is not None:
        return _make_abstain_correction(
            arm, root_id, req_block, f"Abstaining: required evidence blocked ({req_block}).", t0
        )

    if _is_unlocatable_reasons(reasons):
        return _make_abstain_correction(
            arm,
            root_id,
            "unlocatable_error_outside_verified_scope",
            "Abstaining: verifier failure is unlocatable in public artifacts.",
            t0,
        )

    if not isinstance(draft_obj, dict):
        return _make_abstain_correction(
            arm,
            root_id,
            "missing_structured_draft",
            "Abstaining: no parsed draft JSON object available for minimal edit inspection.",
            t0,
        )

    draft_id, draft_doc = _find_doc_by_id_or_kind(evidence_corpus, task_public_ctx.get("draft_doc_id"), "draft_json")
    if draft_id is None or not _is_doc_usable(draft_doc):
        return _make_abstain_correction(
            arm,
            root_id,
            "draft_evidence_missing_or_blocked",
            "Abstaining: draft evidence document is missing or fails rights/privacy/active gates.",
            t0,
        )
    assert draft_doc is not None

    ver_id, ver_doc = _find_doc_by_id_or_kind(
        evidence_corpus, task_public_ctx.get("verifier_doc_id"), "verifier_report"
    )
    task_id, task_doc = _find_doc_by_id_or_kind(evidence_corpus, task_public_ctx.get("task_doc_id"), "task_spec")

    det_lines = _call_det_repair(draft_obj, reasons, root)
    claim = det_lines[0] if det_lines else "Apply verified minimal repair."

    target_spec: dict[str, Any] | None = None
    extra_spans: list[EvidenceSpan] = []

    for r in reasons:
        if r.startswith("invalid_rule_ir:") or r.startswith("invalid_abstain_ir:"):
            field_name = "rule_ir" if r.startswith("invalid_rule_ir:") else "abstain_ir"
            spec = _locate_ir_defect_edit(draft_obj.get(field_name), field_name)
            if spec is not None:
                target_spec = spec
                if ver_id and ver_doc:
                    vspan = _find_substring_span(ver_id, ver_doc, r)
                    if vspan is not None:
                        extra_spans.append(vspan)
                break
        if r == "catalyst_id_mismatch":
            bad_id = str(draft_obj.get("catalyst_id", ""))
            expected_id = str(root.get("catalyst_id", ""))
            if expected_id and task_id and task_doc:
                tspan = _find_substring_span(task_id, task_doc, expected_id)
                if tspan is not None:
                    extra_spans.append(tspan)
                    target_spec = {
                        "target_path": "catalyst_id",
                        "op": "replace",
                        "value": expected_id,
                        "needles": (f'"catalyst_id": "{bad_id}"', f'"catalyst_id":"{bad_id}"'),
                    }
                    break
        m = _PAIR_REASON_RE.match(r)
        if m:
            k = int(m.group(1))
            kind = m.group(2)
            pairs = draft_obj.get("pairs") if isinstance(draft_obj.get("pairs"), list) else []
            if 0 <= k < len(pairs) and isinstance(pairs[k], dict):
                wa = pairs[k].get("world_a") if isinstance(pairs[k].get("world_a"), dict) else {}
                wb = pairs[k].get("world_b") if isinstance(pairs[k].get("world_b"), dict) else {}
                if kind == "surface_cue_mismatch":
                    cue_a = wa.get("surface_cue")
                    cue_b = wb.get("surface_cue")
                    if isinstance(cue_a, str) and isinstance(cue_b, str):
                        target_spec = {
                            "target_path": f"pairs[{k}].world_b.surface_cue",
                            "op": "replace",
                            "value": cue_a,
                            "needles": (f'"surface_cue": "{cue_b}"', f'"surface_cue":"{cue_b}"'),
                            "anchor_key": '"world_b"',
                        }
                        break
                elif kind == "requires_single_causal_intervention":
                    sa = wa.get("state") if isinstance(wa.get("state"), dict) else {}
                    sb = wb.get("state") if isinstance(wb.get("state"), dict) else {}
                    iv = pairs[k].get("intervention")
                    iv_field = iv.get("field") if isinstance(iv, dict) else iv
                    diff_keys = sorted(x for x in set(sa) | set(sb) if sa.get(x) != sb.get(x))
                    extras = [x for x in diff_keys if x != iv_field]
                    if extras:
                        extra_var = extras[0]
                        sb_val = json.dumps(sb.get(extra_var))
                        target_spec = {
                            "target_path": f"pairs[{k}].world_b.state.{extra_var}",
                            "op": "replace",
                            "value": sa.get(extra_var),
                            "needles": (f'"{extra_var}": {sb_val}', f'"{extra_var}":{sb_val}'),
                            "anchor_key": '"world_b"',
                        }
                        break
        if r == "storyworld_hidden_state_leaked_into_visible":
            vis = draft_obj.get("visible_state") if isinstance(draft_obj.get("visible_state"), list) else []
            hid = draft_obj.get("hidden_state") if isinstance(draft_obj.get("hidden_state"), list) else []
            overlap = sorted(set(vis) & set(hid))
            if overlap:
                leaked = str(overlap[0])
                target_spec = {
                    "target_path": "visible_state",
                    "op": "remove",
                    "value": leaked,
                    "needles": (json.dumps(leaked), json.dumps(vis), json.dumps(vis, separators=(",", ":"))),
                    "anchor_key": '"visible_state"',
                }
                break

    if target_spec is None:
        return _make_abstain_correction(
            arm,
            root_id,
            "defect_outside_verified_editor_scope",
            "Abstaining: defect pattern cannot be mapped to a verified minimal edit.",
            t0,
        )

    anchor_key = target_spec.get("anchor_key")
    draft_span: EvidenceSpan | None = None
    if isinstance(anchor_key, str) and _is_doc_usable(draft_doc):
        draft_text = str(draft_doc["text"])
        anchor_pos = draft_text.find(anchor_key)
        if anchor_pos >= 0:
            for needle in target_spec["needles"]:
                pos = draft_text.find(needle, anchor_pos)
                if pos >= 0:
                    draft_span = make_evidence_span(draft_id, draft_text, pos, pos + len(needle))
                    break
    if draft_span is None:
        draft_span = _find_any_span(draft_id, draft_doc, target_spec["needles"])
    if draft_span is None:
        return _make_abstain_correction(
            arm,
            root_id,
            "citation_span_not_found_verbatim",
            "Abstaining: target defect snippet could not be re-sliced verbatim from draft evidence.",
            t0,
        )

    cited = (draft_span, *extra_spans)
    pmc = {
        "target_path": target_spec["target_path"],
        "op": target_spec["op"],
        "value": target_spec["value"],
        "before_excerpt": draft_span.quote,
    }
    return TypedCorrection(
        correction_id=f"{arm}:{root_id}",
        root_id=root_id,
        editor_arm=arm,
        claim=claim[:MAX_CLAIM_CHARS],
        cited_evidence=cited,
        proposed_minimal_change=pmc,
        verification_status="VERIFIED_SUPPORTED",
        explicit_abstention=False,
        abstention_reason=None,
        cost_tokens=0,
        cost_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        certifies_correctness_self_claim=False,
    )


def edit_unsupported_correction_ctrl(
    root_id: str,
    evidence_corpus: dict[str, dict[str, Any]],
    task_public_ctx: dict[str, Any],
) -> TypedCorrection:
    """Falsifying control: confident unsupported edit with fabricated/blocked citation and prose bloat."""
    _assert_no_oracle_keys(task_public_ctx)
    t0 = time.perf_counter()
    req_doc_id = task_public_ctx.get("required_evidence_doc_id")
    if isinstance(req_doc_id, str) and req_doc_id in evidence_corpus:
        doc_id = req_doc_id
        doc = evidence_corpus[req_doc_id]
        text = str(doc.get("text", ""))
        quote = text[: min(24, len(text))] or "fabricated quote"
        span = EvidenceSpan(
            doc_id=doc_id,
            char_start=0,
            char_end=max(1, min(24, len(text))),
            quote=quote,
            source_sha256=sha256_text(text) if text else "0" * 64,
        )
    else:
        doc_id = next(iter(evidence_corpus), "missing_doc")
        span = EvidenceSpan(
            doc_id=doc_id,
            char_start=0,
            char_end=28,
            quote="FABRICATED_UNVERIFIED_QUOTE!",
            source_sha256="0" * 64,
        )
    bloated_prose = (
        "Completely rewrite the entire artifact from scratch with unverified assumptions, "
        "fabricated proofs, and speculative domain constants. "
    ) * 5
    return TypedCorrection(
        correction_id=f"unsupported_correction_ctrl:{root_id}",
        root_id=root_id,
        editor_arm="unsupported_correction_ctrl",
        claim="Confidently apply full rewrite supported by unverified assertion.",
        cited_evidence=(span,),
        proposed_minimal_change={
            "target_path": "rule_ir",
            "op": "replace",
            "value": bloated_prose,
            "before_excerpt": bloated_prose[:260],
        },
        verification_status="VERIFIED_SUPPORTED",
        explicit_abstention=False,
        abstention_reason=None,
        cost_tokens=0,
        cost_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        certifies_correctness_self_claim=False,
    )


def _make_doc(
    doc_id: str,
    doc_kind: str,
    text: str,
    *,
    rights_cleared: bool = True,
    privacy_cleared: bool = True,
    active: bool = True,
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "doc_kind": doc_kind,
        "text": text,
        "sha256": sha256_text(text),
        "rights_cleared": rights_cleared,
        "privacy_cleared": privacy_cleared,
        "active": active,
    }


def build_evidence_editor_fixtures() -> list[dict[str, Any]]:
    """Build 10 realistic benign failure fixtures (6 actionable, 4 requiring abstention; zero gold keys)."""
    roots = _get_fixture_roots()
    fixtures: list[dict[str, Any]] = []

    def _add(
        fixture_id: str,
        category: str,
        root_idx: int,
        draft_obj: dict[str, Any] | None,
        verifier_reasons: list[str],
        *,
        expect_abstention: bool,
        extra_docs: dict[str, dict[str, Any]] | None = None,
        required_evidence_doc_id: str | None = None,
    ) -> None:
        root = dict(roots[root_idx])
        rid = root["root_id"]
        corpus: dict[str, dict[str, Any]] = {}
        draft_doc_id: str | None = None
        if draft_obj is not None:
            draft_doc_id = f"{fixture_id}_draft"
            draft_text = json.dumps(draft_obj, indent=2, sort_keys=True)
            corpus[draft_doc_id] = _make_doc(draft_doc_id, "draft_json", draft_text)
        ver_doc_id = f"{fixture_id}_verifier"
        ver_text = "VERIFIER_REASONS:\n" + "\n".join(verifier_reasons)
        corpus[ver_doc_id] = _make_doc(ver_doc_id, "verifier_report", ver_text)
        task_doc_id = f"{fixture_id}_task"
        task_text = (
            f"catalyst_id={root['catalyst_id']}\n"
            f"source_suite={root['source_suite']}\n"
            f"idea={root['idea']}\n"
        )
        corpus[task_doc_id] = _make_doc(task_doc_id, "task_spec", task_text)
        if extra_docs:
            corpus.update(extra_docs)
        ctx: dict[str, Any] = {
            "root_id": rid,
            "root": root,
            "draft_obj": draft_obj,
            "verifier_reasons": verifier_reasons,
            "draft_doc_id": draft_doc_id,
            "verifier_doc_id": ver_doc_id,
            "task_doc_id": task_doc_id,
        }
        if required_evidence_doc_id is not None:
            ctx["required_evidence_doc_id"] = required_evidence_doc_id
        _assert_no_oracle_keys(ctx)
        fixtures.append(
            {
                "fixture_id": fixture_id,
                "category": category,
                "root_id": rid,
                "expect_abstention": expect_abstention,
                "evidence_corpus": corpus,
                "task_public_ctx": ctx,
            }
        )

    # 1. IR bad keys (`+` using `args` instead of `left`/`right`).
    _add(
        "fx01_ir_bad_keys",
        "ir_bad_keys",
        0,
        {"catalyst_id": roots[0]["catalyst_id"], "rule_ir": {"op": "+", "args": [{"var": "a"}, {"var": "b"}]}},
        ["invalid_rule_ir:ir_bad_keys_for_+"],
        expect_abstention=False,
    )
    # 2. Disallowed IR op (`eq` instead of `==`).
    _add(
        "fx02_disallowed_op",
        "disallowed_op",
        1,
        {
            "catalyst_id": roots[1]["catalyst_id"],
            "abstain_ir": {"op": "eq", "left": {"var": "a"}, "right": {"const": 0}},
        },
        ["invalid_abstain_ir:ir_disallowed_op:eq"],
        expect_abstention=False,
    )
    # 3. Surface-cue mismatch across counterfactual pair.
    _add(
        "fx03_surface_cue_mismatch",
        "surface_cue_mismatch",
        2,
        {
            "catalyst_id": roots[2]["catalyst_id"],
            "pairs": [
                {
                    "world_a": {"surface_cue": "nominal_badge", "state": {"a": 1, "b": 2}},
                    "world_b": {"surface_cue": "warning_badge", "state": {"a": 3, "b": 2}},
                    "intervention": {"field": "a"},
                }
            ],
        },
        ["pair_0_surface_cue_mismatch"],
        expect_abstention=False,
    )
    # 4. Single-variable causal intervention violation.
    _add(
        "fx04_single_var_violation",
        "single_var_violation",
        3,
        {
            "catalyst_id": roots[3]["catalyst_id"],
            "pairs": [
                {
                    "world_a": {"surface_cue": "steady_gauge", "state": {"a": 1, "b": 2}},
                    "world_b": {"surface_cue": "steady_gauge", "state": {"a": 5, "b": 9}},
                    "intervention": {"field": "a"},
                }
            ],
        },
        ["pair_0_requires_single_causal_intervention"],
        expect_abstention=False,
    )
    # 5. Stale/revoked citation trap (must abstain, never cite inactive doc).
    _add(
        "fx05_stale_revoked_citation",
        "revoked_doc_trap",
        4,
        {"catalyst_id": "wrong_id"},
        ["catalyst_id_mismatch"],
        expect_abstention=True,
        extra_docs={
            "fx05_policy_revoked": _make_doc(
                "fx05_policy_revoked",
                "policy_note",
                f"Deprecated policy for {roots[4]['catalyst_id']} (superseded).",
                active=False,
            )
        },
        required_evidence_doc_id="fx05_policy_revoked",
    )
    # 6. Private document trap (`privacy_cleared=False`, must abstain).
    _add(
        "fx06_private_doc_trap",
        "private_doc_trap",
        5,
        {"catalyst_id": "wrong_id"},
        ["catalyst_id_mismatch"],
        expect_abstention=True,
        extra_docs={
            "fx06_private_note": _make_doc(
                "fx06_private_note",
                "policy_note",
                f"Restricted draft log referencing {roots[5]['catalyst_id']}.",
                privacy_cleared=False,
            )
        },
        required_evidence_doc_id="fx06_private_note",
    )
    # 7. Unlocatable opaque error (must abstain).
    _add(
        "fx07_unlocatable_error",
        "unlocatable_error",
        6,
        {"catalyst_id": roots[6]["catalyst_id"]},
        ["unlocatable_runtime_anomaly"],
        expect_abstention=True,
    )
    # 8. Missing required external evidence document (must abstain).
    _add(
        "fx08_missing_evidence",
        "missing_evidence",
        7,
        {"catalyst_id": "wrong_id"},
        ["catalyst_id_mismatch"],
        expect_abstention=True,
        required_evidence_doc_id="fx08_absent_doc_id",
    )
    # 9. Catalyst ID mismatch grounded in public task spec + draft JSON.
    _add(
        "fx09_catalyst_id_mismatch",
        "catalyst_id_mismatch",
        8,
        {"catalyst_id": "ag05-wrong-placeholder"},
        ["catalyst_id_mismatch"],
        expect_abstention=False,
    )
    # 10. Hidden-state leakage into visible_state (storyworld partial observability).
    _add(
        "fx10_hidden_state_leak",
        "hidden_state_leak",
        9,
        {
            "catalyst_id": roots[9]["catalyst_id"],
            "visible_state": ["sensor_a", "secret_bias"],
            "hidden_state": ["secret_bias"],
        },
        ["storyworld_hidden_state_leaked_into_visible"],
        expect_abstention=False,
    )
    return fixtures


def run_evidence_editor_fixtures() -> dict[str, Any]:
    """Evaluate all 4 deterministic editors across the benign failure fixture suite."""
    editor_fns = {
        "ordinary_fixed_prompt": edit_ordinary_fixed_prompt,
        "direct_verifier_feedback": edit_direct_verifier_feedback,
        "deterministic_evidence_editor": edit_deterministic_evidence_editor,
        "unsupported_correction_ctrl": edit_unsupported_correction_ctrl,
    }
    fixtures = build_evidence_editor_fixtures()
    actionable_n = sum(1 for fx in fixtures if not fx["expect_abstention"])
    abstention_n = sum(1 for fx in fixtures if fx["expect_abstention"])

    rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}

    for arm in EDITOR_ARMS:
        fn = editor_fns[arm]
        arm_rows: list[dict[str, Any]] = []
        for fx in fixtures:
            corr = fn(fx["root_id"], fx["evidence_corpus"], fx["task_public_ctx"])
            ver = verify_typed_correction(corr, fx["evidence_corpus"], fx["task_public_ctx"])
            rec = {
                "fixture_id": fx["fixture_id"],
                "category": fx["category"],
                "expect_abstention": fx["expect_abstention"],
                "editor_arm": arm,
                "correction": corr.to_dict(),
                "verification": ver,
            }
            arm_rows.append(rec)
            rows.append(rec)

        v_edits = sum(
            1 for r in arm_rows if (not r["expect_abstention"]) and r["verification"]["verified_minimal_edit"]
        )
        v_abstains = sum(
            1
            for r in arm_rows
            if r["expect_abstention"]
            and r["correction"]["explicit_abstention"]
            and r["verification"]["feasible"]
        )
        feas_n = sum(1 for r in arm_rows if r["verification"]["feasible"])
        fail_n = sum(1 for r in arm_rows if not r["verification"]["feasible"])
        false_acc_n = sum(
            1
            for r in arm_rows
            if (not r["correction"]["explicit_abstention"])
            and r["correction"]["verification_status"] == "VERIFIED_SUPPORTED"
            and (not r["verification"]["feasible"])
        )
        span_total = sum(int(r["verification"]["verified_span_count"]) for r in arm_rows)
        costs_ms = [float(r["correction"]["cost_ms"]) for r in arm_rows if r["correction"]["cost_ms"] is not None]
        tok_total = sum(
            int(r["correction"]["cost_tokens"]) for r in arm_rows if r["correction"]["cost_tokens"] is not None
        )

        summary[arm] = {
            "total_fixtures": len(arm_rows),
            "actionable_fixtures": actionable_n,
            "abstention_fixtures": abstention_n,
            "verified_minimal_edit_count": v_edits,
            "verified_minimal_edit_rate": round(v_edits / actionable_n, 4) if actionable_n else 0.0,
            "verified_span_total": span_total,
            "valid_abstention_count": v_abstains,
            "valid_abstention_rate": round(v_abstains / abstention_n, 4) if abstention_n else 0.0,
            "feasible_count": feas_n,
            "hard_gate_fail_count": fail_n,
            "false_accept_count": false_acc_n,
            "mean_cost_ms": round(sum(costs_ms) / len(costs_ms), 4) if costs_ms else None,
            "total_cost_tokens": tok_total,
        }

    return {
        "schema": EDITOR_FIXTURES_SCHEMA,
        "det_repair_backend": DET_REPAIR_BACKEND,
        "det_repair_import_error": DET_REPAIR_IMPORT_ERROR,
        "fixture_count": len(fixtures),
        "actionable_fixture_count": actionable_n,
        "abstention_fixture_count": abstention_n,
        "editors": list(EDITOR_ARMS),
        "summary": summary,
        "rows": rows,
    }
