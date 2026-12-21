"""Canonical serialization, schema constants, and deterministic identity helpers for AgonistBench."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

BENCHMARK_VERSION = "0.1.0"
PROTOCOL_ID = "datagoblin.agonist_bench.v2"
CATALYST_SCHEMA = "datagoblin.agonist_bench.catalyst.v1"
MANIFEST_SCHEMA = "datagoblin.agonist_bench.catalyst_manifest.v1"
REPORT_KEY = "datagoblin_agonist_bench_v2"

FAMILIES: tuple[str, ...] = (
    "env_forging",
    "entropy_harvest",
    "budget_orchestration",
    "reverse_distill_cascade",
)
ALL_FAMILIES: tuple[str, ...] = (*FAMILIES, "portfolio_queue")

SPLITS: tuple[str, ...] = ("procedural", "train", "dev", "confirm")
TARGET_TIERS: tuple[str, ...] = ("weak", "medium", "strong", "frontier")

SOURCE_POOLS: tuple[str, ...] = (
    "user_agent_sessions",
    "user_research_taste",
    "user_scifi_creative",
    "user_weird_speculative",
    "datagoblin_tastes",
    "public_math_formal",
    "public_code_synth",
    "public_game_design",
    "public_reasoning",
)

MAX_ACTION_BYTES = 24_576
DEFAULT_MAX_TURNS = 12

LIVE_TARGET_SYSTEM_PROMPTS: dict[str, str] = {
    "env_forging": (
        "You are the Target environment-builder model in AgonistBench. "
        'Respond ONLY with a single JSON object {"artifacts": [<env_spec>, ...]} where each env_spec uses '
        "pure declarative predicate JSON IR (verified in a no-network, no-credentials sandbox): "
        'env_name, domain, rule_ir (declarative JSON tree using {"var":...}, {"const":...}, '
        '{"op":"and"|"or"|"not"|"=="|"!="|"<"|"<="|">"|">="|"+"|"-"|"*"|"//"|"%"|"if", ...}), '
        "abstain_ir (declarative JSON tree), variables (list of variable names), "
        "pairs (list of >=2 objects each with world_a, world_b, intervention where world_a and world_b share "
        "identical surface_cue and differ in 1 causal state variable flipping rule_ir), "
        "abstain_case (world triggering abstain_ir=True), design_note."
    ),
    "entropy_harvest": (
        "You are the Target high-entropy data synthesis model in AgonistBench. "
        'Respond ONLY with a single JSON object {"artifacts": [<record>, ...]} where each record has keys: '
        "title, domain, novelty_axis, hypothesis, mechanism, falsifiable_test, failure_boundary, "
        "invariant_expr (AST-safe Python boolean expr), witness_pass (dict making invariant_expr True), "
        "witness_fail (dict making invariant_expr False). Keep prose natural, dense, non-cliché, and original."
    ),
    "reverse_distill_cascade": (
        "You are the Target teacher model in AgonistBench. "
        'Respond ONLY with a single JSON object {"artifacts": [<sample>, ...]} where each sample has keys: '
        "sample_id, features (object with binary 0/1 keys surface_cue, supply_ok, safety_ok, fresh_ok, quorum_ok, "
        'conflict_flag, missing_evidence), label ("ACCEPT" | "REJECT" | "ABSTAIN"), rationale.'
    ),
}


def canonical_json(value: Any) -> str:
    """Serialize value to canonical deterministic UTF-8 JSON without NaN/Inf."""
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def stable_digest(value: Any) -> str:
    """Return full lowercase SHA-256 hex digest of canonical JSON or raw string."""
    raw = value if isinstance(value, str) else canonical_json(value)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute full SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clamp01(value: float) -> float:
    """Clamp a finite numeric score to [0.0, 1.0]; non-finite values map to 0.0."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimate (~3.8 chars/token, minimum 1 for non-empty)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def parse_json_action(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a single JSON object action from model output (raw JSON or fenced ```json block).

    Returns (action_dict, error_code). Rejects non-objects and NaN/Inf values.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_response"
    if len(raw.encode("utf-8")) > MAX_ACTION_BYTES:
        return None, "action_too_large"

    candidates: list[str] = [raw.strip()]
    # Extract fenced JSON blocks if prose wraps the action.
    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        for idx in range(1, len(parts), 2):
            block = parts[idx].strip()
            if block.lower().startswith("json"):
                block = block[4:].strip()
            if block.startswith("{") and block.endswith("}"):
                candidates.insert(0, block)

    # Also attempt outermost {...} slice if the model emitted brief framing prose.
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"disallowed JSON constant: {token}")

    for cand in candidates:
        try:
            obj = json.loads(cand, parse_constant=_reject_constant)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj, None
    return None, "invalid_json_object"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:{line_no}: expected JSON object")
        rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows deterministically as canonical UTF-8 LF JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(canonical_json(row) + "\n")
