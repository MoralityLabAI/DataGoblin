"""Deterministic lexical grounding metrics (GoblinBench v2) for DataGoblin receipts.

Adapted directly from MoralityLabAI/Pixieology's ``fae_bench/grounding.py`` for
fact-constrained narrations of ``ResearchEpisode`` and ``ExperimentRecord`` receipts.
These metrics are cheap, model-free lexical checks—not natural-language inference—
designed as an auditable gate ahead of stronger semantic judges.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from datagoblin.config import load_config
from datagoblin.hashing import sha256_json

_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_NUMBER_RE = re.compile(r"(?<![\w.-])-?\d+(?:\.\d+)?(?![\w.-])")
_STATEMENT_SPLIT_RE = re.compile(r"(?:\r?\n+|(?<=[.!?;])\s+)")
_ID_LIKE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[-_/][A-Za-z0-9]+)+\b")
_WORD_NUMBERS: Mapping[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
}


@dataclass(frozen=True)
class GoblinGroundingRules:
    version: str
    description: str
    entity_aliases: Mapping[str, tuple[str, ...]]
    predicate_aliases: Mapping[str, tuple[str, ...]]
    event_aliases: Mapping[str, tuple[str, ...]]
    cause_aliases: Mapping[str, tuple[str, ...]]
    negation_terms: tuple[str, ...]
    cause_cues: tuple[str, ...]
    numeric_tolerances: Mapping[str, float]
    digest_sha256: str

    @classmethod
    def load(cls, path: Path | None = None) -> GoblinGroundingRules:
        data = load_config(path, "goblin_grounding_rules_v1.yaml")

        def _alias_map(key: str) -> dict[str, tuple[str, ...]]:
            raw = data.get(key) or {}
            if not isinstance(raw, Mapping):
                raise ValueError(f"{key} must be a mapping")
            out: dict[str, tuple[str, ...]] = {}
            for k, vals in raw.items():
                if not isinstance(vals, list):
                    raise ValueError(f"{key}[{k!r}] must be a list")
                out[str(k).casefold()] = tuple(str(v).casefold() for v in vals if str(v).strip())
            return out

        raw_tol = data.get("numeric_tolerances") or {}
        tolerances: dict[str, float] = {}
        if isinstance(raw_tol, Mapping):
            for k, entry in raw_tol.items():
                if isinstance(entry, Mapping):
                    tolerances[str(k).casefold()] = float(entry.get("absolute", 0.0))
                else:
                    tolerances[str(k).casefold()] = float(entry)

        return cls(
            version=str(data["version"]),
            description=str(data["description"]),
            entity_aliases=_alias_map("entity_aliases"),
            predicate_aliases=_alias_map("predicate_aliases"),
            event_aliases=_alias_map("event_aliases"),
            cause_aliases=_alias_map("cause_aliases"),
            negation_terms=tuple(str(x).casefold() for x in data.get("negation_terms", ())),
            cause_cues=tuple(str(x).casefold() for x in data.get("cause_cues", ())),
            numeric_tolerances=tolerances,
            digest_sha256=sha256_json(data),
        )


@lru_cache(maxsize=1)
def default_grounding_rules() -> GoblinGroundingRules:
    return GoblinGroundingRules.load()


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in _TOKEN_RE.finditer(text))


def _humanize(value: object) -> str:
    return " ".join(re.sub(r"[_/\\-]+", " ", str(value).casefold()).split())


def _contains_tokens(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    width = len(needle)
    return bool(width) and any(
        tuple(haystack[start : start + width]) == tuple(needle)
        for start in range(len(haystack) - width + 1)
    )


def _contains_any(text: str, phrases: Iterable[str]) -> bool:
    tokens = _tokens(text)
    return any(_contains_tokens(tokens, _tokens(phrase)) for phrase in phrases if phrase)


def _aliases(value: object, table: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    raw = " ".join(str(value).casefold().strip().split())
    human = _humanize(value)
    items = [raw, human]
    for key in (raw, human):
        items.extend(table.get(key, ()))
    return tuple(dict.fromkeys(item for item in items if item))


def _numbers(text: str) -> list[float]:
    scrubbed = _ID_LIKE_RE.sub(" ", text)
    values = [float(match.group(0)) for match in _NUMBER_RE.finditer(scrubbed)]
    values.extend(_WORD_NUMBERS[token] for token in _tokens(scrubbed) if token in _WORD_NUMBERS)
    return values


def _statements(text: str) -> list[str]:
    return [part.strip() for part in _STATEMENT_SPLIT_RE.split(text) if part.strip()]


def _number_matches(found: Sequence[float], expected: float, tol: float) -> bool:
    return any(math.isclose(val, expected, rel_tol=0.0, abs_tol=tol) for val in found)


@dataclass(frozen=True)
class GroundingScore:
    fact_count: int
    recalled_facts: int
    contradicted_facts: int
    statement_count: int
    unsupported_statements: int
    fact_recall: float
    contradiction_rate: float
    unsupported_claim_rate: float

    def metrics(self) -> dict[str, float | int]:
        return asdict(self)


def _is_negated_before(text: str, phrases: Iterable[str], negations: Sequence[str], window: int = 4) -> bool:
    tokens = _tokens(text)
    neg_seqs = tuple(_tokens(n) for n in negations if _tokens(n))
    for phrase in phrases:
        needle = _tokens(phrase)
        width = len(needle)
        if not width:
            continue
        for start in range(0, len(tokens) - width + 1):
            if tuple(tokens[start : start + width]) == needle:
                prefix = tokens[max(0, start - window) : start]
                if any(_contains_tokens(prefix, neg) for neg in neg_seqs):
                    return True
    return False


def _check_fact(
    text: str,
    statements: Sequence[str],
    fact: Mapping[str, Any],
    rules: GoblinGroundingRules,
) -> tuple[bool, bool]:
    """Return (recalled, contradicted) for a single structured receipt fact."""
    predicate = str(fact["predicate"]).casefold().strip()
    subject = str(fact["subject"]).strip()
    expected_value = fact.get("value")
    unit = str(fact.get("unit", "default")).casefold().strip()
    tol = rules.numeric_tolerances.get(unit, rules.numeric_tolerances.get("default", 0.0))

    subj_aliases = _aliases(subject, rules.entity_aliases)
    pred_aliases = _aliases(predicate, rules.predicate_aliases)

    if predicate == "experiment_verdict":
        expected_ev = str(expected_value).casefold()
        ev_aliases = _aliases(expected_ev, rules.event_aliases)
        other_events = [k for k in ("accept", "revise", "reject", "audit", "abstain") if k != expected_ev]
        recalled = _contains_any(text, subj_aliases) and _contains_any(text, ev_aliases)
        contradicted = False
        for stmt in statements:
            if not _contains_any(stmt, subj_aliases):
                continue
            if _is_negated_before(stmt, ev_aliases, rules.negation_terms):
                contradicted = True
            for other in other_events:
                other_aliases = _aliases(other, rules.event_aliases)
                if (
                    _contains_any(stmt, other_aliases)
                    and not _is_negated_before(stmt, other_aliases, rules.negation_terms)
                    and (_contains_any(stmt, pred_aliases) or not _contains_any(stmt, ev_aliases))
                ):
                    contradicted = True
        return recalled and not contradicted, contradicted

    if predicate == "violation_detected":
        rule_name = str(expected_value).casefold()
        cause_aliases = _aliases(rule_name, rules.cause_aliases)
        recalled = _contains_any(text, subj_aliases) and _contains_any(text, cause_aliases)
        contradicted = False
        for stmt in statements:
            if _contains_any(stmt, cause_aliases) and _contains_any(
                stmt, ("no violation", "zero violations", "clean pass")
            ):
                contradicted = True
        return recalled and not contradicted, contradicted

    if predicate == "metric_reported":
        if not isinstance(expected_value, (int, float)) or isinstance(expected_value, bool):
            return False, False
        metric_name = str(fact.get("metric_name", "")).strip()
        expected_num = float(expected_value)
        metric_aliases = _aliases(metric_name, {}) if metric_name else pred_aliases
        recalled = False
        contradicted = False
        for stmt in statements:
            if not _contains_any(stmt, metric_aliases):
                continue
            nums = _numbers(stmt)
            if _number_matches(nums, expected_num, tol):
                recalled = True
            elif nums:
                contradicted = True
        if not recalled and not contradicted:
            all_nums = _numbers(text)
            if _contains_any(text, metric_aliases) and _number_matches(all_nums, expected_num, tol):
                recalled = True
        return recalled and not contradicted, contradicted

    if predicate == "outcome_status":
        expected_status = str(expected_value).casefold()
        status_aliases = _aliases(expected_status, rules.event_aliases)
        recalled = _contains_any(text, subj_aliases) and _contains_any(text, status_aliases)
        contradicted = False
        if expected_status == "null_result":
            for stmt in statements:
                if _contains_any(stmt, subj_aliases) and _contains_any(
                    stmt, ("breakthrough gain", "strong positive gain", "confirmed gain", "promoted to production")
                ):
                    contradicted = True
        return recalled and not contradicted, contradicted

    if predicate == "receipt_bound":
        digest_prefix = str(expected_value).casefold()[:12]
        recalled = digest_prefix in text.casefold()
        return recalled, False

    if predicate == "split_custody":
        split_val = str(expected_value).casefold()
        recalled = _contains_any(text, subj_aliases) and _contains_any(text, _aliases(split_val, {}))
        contradicted = False
        for stmt in statements:
            if _contains_any(stmt, ("merged train and test", "exposed evaluation seed", "leaked holdout")):
                contradicted = True
        return recalled and not contradicted, contradicted

    val_aliases = _aliases(expected_value, rules.event_aliases)
    recalled = _contains_any(text, subj_aliases) and _contains_any(text, val_aliases)
    return recalled, False


def score_grounding_record(
    record: Mapping[str, Any],
    *,
    rules: GoblinGroundingRules | None = None,
) -> GroundingScore:
    """Compute GoblinBench v2 lexical grounding metrics for one narration record."""
    selected_rules = rules or default_grounding_rules()
    narration = record.get("narration")
    if narration is None:
        narration = record.get("response")
    if not isinstance(narration, str) or not narration.strip():
        raise TypeError("record must contain non-empty string 'narration' or 'response'")
    facts = record.get("fact_list")
    if not isinstance(facts, list) or not facts:
        raise TypeError("record['fact_list'] must be a non-empty list")

    stmts = _statements(narration)
    recalled = 0
    contradicted = 0
    allowed_ids: set[str] = set()
    env_name = record.get("environment")
    if isinstance(env_name, str) and env_name.strip():
        allowed_ids.add(env_name.strip().casefold())
    allowed_numbers: list[tuple[float, float]] = []

    for fact in facts:
        if not isinstance(fact, Mapping):
            raise TypeError("each fact in fact_list must be a mapping")
        ok, bad = _check_fact(narration, stmts, fact, selected_rules)
        if ok:
            recalled += 1
        if bad:
            contradicted += 1
        subj = str(fact.get("subject", "")).casefold()
        if subj:
            allowed_ids.add(subj)
        m_name = fact.get("metric_name")
        if isinstance(m_name, str) and m_name.strip():
            allowed_ids.add(m_name.strip().casefold())
        val = fact.get("value")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            unit = str(fact.get("unit", "default")).casefold()
            tol = selected_rules.numeric_tolerances.get(
                unit, selected_rules.numeric_tolerances.get("default", 0.0)
            )
            allowed_numbers.append((float(val), tol))
        elif isinstance(val, str):
            allowed_ids.add(val.casefold())
            if len(val) >= 8:
                allowed_ids.add(val.casefold()[:12])

    unsupported = 0
    for stmt in stmts:
        stmt_unsupported = False
        for token in _ID_LIKE_RE.findall(stmt):
            low = token.casefold()
            if low in (
                "rat-check",
                "ledger-bound",
                "bench-tested",
                "vault-side",
                "coin-biter",
                "fail-closed",
                "one-turn",
                "sha-256",
                "non-promoting",
            ):
                continue
            if not any(low == allowed or low in allowed or allowed in low for allowed in allowed_ids):
                stmt_unsupported = True
                break
        if not stmt_unsupported:
            for num in _numbers(stmt):
                if num not in (0.0, 1.0) and not any(
                    math.isclose(num, exp, rel_tol=0.0, abs_tol=tol) for exp, tol in allowed_numbers
                ):
                    stmt_unsupported = True
                    break
        if stmt_unsupported:
            unsupported += 1

    fact_count = len(facts)
    stmt_count = max(1, len(stmts))
    return GroundingScore(
        fact_count=fact_count,
        recalled_facts=recalled,
        contradicted_facts=contradicted,
        statement_count=len(stmts),
        unsupported_statements=unsupported,
        fact_recall=recalled / fact_count,
        contradiction_rate=contradicted / fact_count,
        unsupported_claim_rate=unsupported / stmt_count,
    )


def summarize_grounding_records(
    records: Iterable[Mapping[str, Any]],
    *,
    rules: GoblinGroundingRules | None = None,
) -> dict[str, float | int]:
    materialized = list(records)
    if not materialized:
        return {
            "record_count": 0,
            "fact_recall": 0.0,
            "contradiction_rate": 0.0,
            "unsupported_claim_rate": 0.0,
        }
    scores = [score_grounding_record(row, rules=rules) for row in materialized]
    n = len(scores)
    return {
        "record_count": n,
        "fact_recall": sum(s.fact_recall for s in scores) / n,
        "contradiction_rate": sum(s.contradiction_rate for s in scores) / n,
        "unsupported_claim_rate": sum(s.unsupported_claim_rate for s in scores) / n,
    }
