"""Budget specifications and output-budget-aware action generation for GB-BF-01."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .serialization import (
    SERIALIZATION_MODES,
    PersistentResearchStateBF01,
    serialize_compact_skill_factory,
    serialize_original_skill_factory,
)

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")


@dataclass(frozen=True)
class BudgetSpec:
    """Explicit operating point on the (context, recurrence, output-budget) frontier."""

    context_tokens: int = 2048
    max_new_tokens: int = 512
    recurrent_passes: int | None = None
    serialization_mode: str = "compact_decision"
    adaptive_fallback: bool = True

    def __post_init__(self) -> None:
        if self.context_tokens <= 0 or self.max_new_tokens <= 0:
            raise ValueError("context_tokens and max_new_tokens must be positive")
        if self.max_new_tokens >= self.context_tokens:
            raise ValueError("max_new_tokens must be strictly less than context_tokens")
        if self.serialization_mode not in SERIALIZATION_MODES:
            raise ValueError(f"Unsupported serialization_mode: {self.serialization_mode}")
        if self.recurrent_passes is not None and self.recurrent_passes < 1:
            raise ValueError("recurrent_passes must be >= 1")

    @property
    def prompt_budget(self) -> int:
        return self.context_tokens - self.max_new_tokens

    def label(self) -> str:
        rec = f"k{self.recurrent_passes}" if self.recurrent_passes is not None else "fixed"
        return f"ctx{self.context_tokens}_out{self.max_new_tokens}_{rec}_{self.serialization_mode}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_tokens": self.context_tokens,
            "max_new_tokens": self.max_new_tokens,
            "prompt_budget": self.prompt_budget,
            "recurrent_passes": self.recurrent_passes,
            "serialization_mode": self.serialization_mode,
            "adaptive_fallback": self.adaptive_fallback,
        }


def extract_budget_safe_json(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse strict JSON first; if output budget clipped trailing whitespace/markdown, extract cleanly.

    Returns (parsed_action_or_None, parse_status).
    Never invents choices or artifact IDs — only strips fenced wrappers or trailing text
    around a complete balanced JSON object.
    """
    s = raw_text.strip()
    if not s:
        return None, "empty"
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, "strict_json"
    except Exception:
        pass
    # Search for a complete single-level JSON object inside brief prose
    for match in _JSON_OBJ_RE.finditer(s):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and "action" in obj:
                return obj, "extracted_json"
        except Exception:
            continue
    return None, "malformed_or_truncated"


class OutputBudgetController:
    """Selects prompt serialization & output framing to prevent context/output budget failures.

    Given an exact model tokenizer function `count_tokens(prompt) -> int`:
    - Verifies prompt fits within `spec.prompt_budget = context_tokens - max_new_tokens`.
    - When `adaptive_fallback=True` and the requested compact mode still exceeds `prompt_budget`,
      escalates deterministically (`compact_decision` -> `compact_ultra`) and logs the exact
      fallback event (`context_overflow_prevented = True`).
    - When `serialization_mode == "original"` and `adaptive_fallback=False`, preserves the exact
      original failure boundary (e.g., GSF-10 Turn 4 overflow) for apples-to-apples comparison.
    """

    def __init__(self, spec: BudgetSpec) -> None:
        self.spec = spec

    def build_prompt(
        self,
        *,
        public: dict[str, Any],
        observation: dict[str, Any],
        state: PersistentResearchStateBF01,
        count_tokens: Callable[[str], int],
    ) -> dict[str, Any]:
        requested = self.spec.serialization_mode
        if requested == "original":
            candidates = ["original"]
            if self.spec.adaptive_fallback:
                candidates.extend(["compact_decision", "compact_ultra"])
        elif requested == "compact_decision":
            candidates = ["compact_decision", "compact_ultra"] if self.spec.adaptive_fallback else ["compact_decision"]
        else:
            candidates = ["compact_ultra"]

        orig_text = serialize_original_skill_factory(public, observation)
        orig_tokens = int(count_tokens(orig_text))

        chosen_mode = candidates[-1]
        chosen_text = orig_text
        chosen_tokens = orig_tokens
        fits_budget = False
        fallback_used = False

        for idx, mode in enumerate(candidates):
            text = (
                orig_text
                if mode == "original"
                else serialize_compact_skill_factory(
                    public,
                    observation,
                    state,
                    mode=mode,
                    max_new_tokens=self.spec.max_new_tokens,
                )
            )
            toks = orig_tokens if mode == "original" else int(count_tokens(text))
            chosen_mode = mode
            chosen_text = text
            chosen_tokens = toks
            if toks <= self.spec.prompt_budget:
                fits_budget = True
                fallback_used = idx > 0
                break

        return {
            "prompt": chosen_text,
            "requested_mode": requested,
            "used_mode": chosen_mode,
            "original_prompt_tokens": orig_tokens,
            "prompt_tokens": chosen_tokens,
            "prompt_budget": self.spec.prompt_budget,
            "headroom_tokens": self.spec.prompt_budget - chosen_tokens,
            "fits_budget": fits_budget,
            "fallback_used": fallback_used,
            "context_overflow_prevented": bool(orig_tokens > self.spec.prompt_budget and fits_budget),
            "recommended_max_new_tokens": min(
                self.spec.max_new_tokens,
                max(1, self.spec.context_tokens - chosen_tokens),
            ),
        }
