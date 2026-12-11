"""Canonical JSON serialization, strict finite parsing, and SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
from typing import Any

MAX_WIRE_BYTES = 1_000_000


def canon(value: Any) -> str:
    """Serialize deterministically with sorted keys and compact separators."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value: Any) -> str:
    """Return canonical SHA-256 hex digest of any JSON-serializable object."""
    return hashlib.sha256(canon(value).encode("utf-8")).hexdigest()


def parse_strict(text: str) -> Any:
    """Parse JSON rejecting duplicate keys, NaN/Inf, and oversized payloads."""

    def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def _bad_const(val: str) -> Any:
        raise ValueError(f"nonfinite JSON constant: {val}")

    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_WIRE_BYTES:
        raise ValueError("wire byte limit exceeded")
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_bad_const)
