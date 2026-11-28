"""Stage K: Promotional credit budget ledger, reservation accounting, and secret safety.

Guarantees:
- Never prints, logs, copies into artifacts, or commits API keys.
- Reserves maximum possible billed charge (input + max_output + buffer) BEFORE submission.
- Reconciles actual usage (input, output/thinking, cache creation/read, retries, billed failures).
- Enforces an explicit spending cap in USD (hard stop before exceeding authorized budget).
- Deduplicates requests by custom_id across restarts via persistent resumable ledger.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_json

# Claude Fable 5.2 pricing verified 2026-11-28:
# Standard: $8/1M in, $40/1M out, $0.20/1M cache read, $10/1M cache write
# Message Batches (50% off): $4/1M in, $20/1M out, $0.10/1M cache read, $5/1M cache write
# Stored in micro-USD per 1M tokens -> micro-USD per token = rate / 1_000_000, so we store nano-USD per token
# or micro-USD per 1k tokens cleanly as exact integers in nano-USD per token:
#   batch input:  $4.00 / 1M  = 4_000 nano-USD / token = 4 micro-USD / token
#   batch output: $20.00 / 1M = 20_000 nano-USD / token = 20 micro-USD / token
#   std input:    $8.00 / 1M  = 8 micro-USD / token
#   std output:   $40.00 / 1M = 40 micro-USD / token
FABLE_52_MODEL_ID = "claude-fable-5-2"

PRICING_MICRO_USD_PER_TOKEN: dict[str, dict[str, float]] = {
    "batch": {
        "input": 4.0,
        "output": 20.0,
        "cache_creation": 5.0,
        "cache_read": 0.1,
    },
    "standard": {
        "input": 8.0,
        "output": 40.0,
        "cache_creation": 10.0,
        "cache_read": 0.2,
    },
}

# Default scaled wave allocation for a $80.00 round cap (with 10% uncommitted reserve)
DEFAULT_WAVE_ALLOCATIONS_FRACTION: dict[str, Decimal] = {
    "pilot": Decimal("0.125"),  # $10.00 of $80
    "exploration": Decimal("0.225"),  # $18.00 of $80
    "deep": Decimal("0.375"),  # $30.00 of $80
    "critique": Decimal("0.175"),  # $14.00 of $80
    "reserve": Decimal("0.100"),  # $8.00 uncommitted reserve
}


def load_anthropic_api_key(key_file: Path | None = None) -> str:
    """Load Anthropic API key at runtime without ever logging or returning it to artifacts."""
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key
    candidates = []
    if key_file is not None:
        candidates.append(key_file)
    candidates.extend(
        [
            Path.home() / "OneDrive" / "Desktop" / "claude.txt.txt",
            Path.home() / "OneDrive" / "Desktop" / "claude.txt",
            Path.home() / "Desktop" / "claude.txt",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8").strip()
            if raw:
                return raw
    raise RuntimeError("Anthropic API key not found in ANTHROPIC_API_KEY or configured secret file")


def estimate_max_cost_micro_usd(
    *,
    input_tokens_est: int,
    max_output_tokens: int,
    mode: str = "batch",
    input_safety_multiplier: float = 1.25,
) -> int:
    """Conservative upper bound on request cost in micro-USD before submission."""
    if mode not in PRICING_MICRO_USD_PER_TOKEN:
        raise ValueError(f"unknown pricing mode: {mode}")
    rates = PRICING_MICRO_USD_PER_TOKEN[mode]
    buffered_input = int(input_tokens_est * input_safety_multiplier) + 256
    raw = buffered_input * rates["input"] + max_output_tokens * rates["output"]
    return round(raw)


def compute_actual_cost_micro_usd(usage: dict[str, Any], mode: str = "batch") -> int:
    """Reconcile actual provider-reported token usage into micro-USD.

    Anthropic's output_tokens already includes billed adaptive thinking tokens.
    Cache creation and cache read tokens are priced explicitly.
    """
    rates = PRICING_MICRO_USD_PER_TOKEN[mode]
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    cc_tok = int(usage.get("cache_creation_input_tokens", 0) or 0)
    cr_tok = int(usage.get("cache_read_input_tokens", 0) or 0)
    raw = (
        in_tok * rates["input"]
        + out_tok * rates["output"]
        + cc_tok * rates["cache_creation"]
        + cr_tok * rates["cache_read"]
    )
    return round(raw)


@dataclass
class BudgetLedger:
    """Persistent, resumable micro-USD budget ledger with request deduplication."""

    path: Path
    cap_micro_usd: int
    reserve_fraction: Decimal = Decimal("0.10")
    data: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cap_micro_usd <= 0:
            raise ValueError("cap_micro_usd must be positive")
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if int(self.data["cap_micro_usd"]) != self.cap_micro_usd:
                raise ValueError(
                    f"ledger cap mismatch: file has {self.data['cap_micro_usd']}, requested {self.cap_micro_usd}"
                )
        else:
            usable = int(Decimal(self.cap_micro_usd) * (Decimal("1") - self.reserve_fraction))
            self.data = {
                "schema_version": "dg.cotp02.budget_ledger.v1",
                "model_id": FABLE_52_MODEL_ID,
                "cap_micro_usd": self.cap_micro_usd,
                "usable_cap_micro_usd": usable,
                "uncommitted_reserve_micro_usd": self.cap_micro_usd - usable,
                "wave_caps_micro_usd": {
                    w: int(Decimal(self.cap_micro_usd) * frac) for w, frac in DEFAULT_WAVE_ALLOCATIONS_FRACTION.items()
                },
                "batches": {},
                "requests": {},
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.data["summary"] = self.summary()
        self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        reqs = self.data["requests"].values()
        reserved_open = sum(int(r["reserved_micro_usd"]) for r in reqs if r["status"] == "reserved")
        reconciled = sum(int(r["reconciled_micro_usd"]) for r in reqs if r["status"] != "reserved")
        committed = reserved_open + reconciled
        usable = int(self.data["usable_cap_micro_usd"])
        return {
            "cap_usd": round(self.cap_micro_usd / 1_000_000, 6),
            "usable_cap_usd": round(usable / 1_000_000, 6),
            "reserved_open_micro_usd": reserved_open,
            "reconciled_micro_usd": reconciled,
            "committed_micro_usd": committed,
            "committed_usd": round(committed / 1_000_000, 6),
            "remaining_usable_micro_usd": max(0, usable - committed),
            "remaining_usable_usd": round(max(0, usable - committed) / 1_000_000, 6),
            "total_requests": len(self.data["requests"]),
            "completed_requests": sum(1 for r in reqs if r["status"] == "succeeded"),
            "failed_requests": sum(1 for r in reqs if r["status"] in {"failed", "errored", "canceled", "expired"}),
            "pending_requests": sum(1 for r in reqs if r["status"] == "reserved"),
            "total_input_tokens": sum(int(r.get("usage", {}).get("input_tokens", 0) or 0) for r in reqs),
            "total_output_tokens": sum(int(r.get("usage", {}).get("output_tokens", 0) or 0) for r in reqs),
        }

    def has_request(self, custom_id: str) -> bool:
        return custom_id in self.data["requests"]

    def reserve_request(
        self,
        *,
        custom_id: str,
        wave: str,
        root_id: str,
        mode: str,
        input_tokens_est: int,
        max_output_tokens: int,
        payload_sha256: str,
    ) -> int:
        """Reserve worst-case charge for a new request; reject duplicates and cap overruns."""
        if custom_id in self.data["requests"]:
            raise ValueError(f"duplicate request custom_id={custom_id} blocked by deduplication guard")
        est = estimate_max_cost_micro_usd(
            input_tokens_est=input_tokens_est,
            max_output_tokens=max_output_tokens,
            mode=mode,
        )
        cur = self.summary()
        if cur["committed_micro_usd"] + est > int(self.data["usable_cap_micro_usd"]):
            raise ValueError(
                f"budget cap exceeded: committed={cur['committed_micro_usd']} + est={est} "
                f"> usable_cap={self.data['usable_cap_micro_usd']}"
            )
        self.data["requests"][custom_id] = {
            "custom_id": custom_id,
            "wave": wave,
            "root_id": root_id,
            "mode": mode,
            "status": "reserved",
            "reserved_micro_usd": est,
            "reconciled_micro_usd": 0,
            "input_tokens_est": input_tokens_est,
            "max_output_tokens": max_output_tokens,
            "payload_sha256": payload_sha256,
            "provider_message_id": None,
            "usage": {},
            "retries": 0,
        }
        self.save()
        return est

    def record_batch(self, batch_id: str, wave: str, custom_ids: list[str], meta: dict[str, Any]) -> None:
        self.data["batches"][batch_id] = {
            "batch_id": batch_id,
            "wave": wave,
            "custom_ids": list(custom_ids),
            "meta": meta,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "batch_manifest_sha256": sha256_json({"batch_id": batch_id, "wave": wave, "custom_ids": custom_ids}),
        }
        self.save()

    def reconcile_request(
        self,
        *,
        custom_id: str,
        status: str,
        usage: dict[str, Any] | None = None,
        provider_message_id: str | None = None,
        billed_on_failure: bool = False,
    ) -> int:
        if custom_id not in self.data["requests"]:
            raise KeyError(f"unknown custom_id={custom_id}")
        entry = self.data["requests"][custom_id]
        mode = str(entry["mode"])
        actual = 0
        if usage:
            actual = compute_actual_cost_micro_usd(usage, mode=mode)
        elif status != "succeeded" and billed_on_failure:
            actual = int(entry["reserved_micro_usd"])
        entry["status"] = status
        entry["usage"] = dict(usage or {})
        entry["reconciled_micro_usd"] = actual
        entry["provider_message_id"] = provider_message_id
        entry["reconciled_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.save()
        return actual
