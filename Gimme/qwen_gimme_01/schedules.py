"""Loop Schedule Algebra (LSA) definitions for QWEN-GIMME-01.

Preserves all 32 physical blocks of the Qwen3.5-4B text backbone with exact
stage boundaries aligned to the 4-layer hybrid attention period
(3 x linear_attention GatedDeltaNet + 1 x full_attention):

  - P4: physical blocks  0..3   (3 linear + 1 full) — prelude
  - A8: physical blocks  4..11  (6 linear + 2 full) — fast inner core
  - B8: physical blocks 12..19  (6 linear + 2 full) — slow integrator
  - M4: physical blocks 20..23  (3 linear + 1 full) — existing 4-block candidate meta-coda
  - C8: physical blocks 24..31  (6 linear + 2 full) — terminal coda

Execution graphs parameterized by (d_in, d_out):
  - Q0 (stock):  (1, 1) -> P4 A8 B8 M4 C8               (32 visits)
  - Q1 (flat):   (2, 2) -> P4 A8^4 B8^2 M4^2 C8         (68 visits)
  - Q2 (nested): (2, 2) -> P4 ((A8)^2 B8 M4)^2 C8       (68 visits)

At (d_in=1, d_out=1), Q0, Q1, and Q2 all reduce identically to [0, 1, ..., 31].
For every (d_in, d_out), Q1 and Q2 share identical physical blocks and exact
per-block visit multiplicities; only execution order differs.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

CANONICAL_NUM_LAYERS = 32
CANONICAL_FULL_ATTN_INTERVAL = 4

CANONICAL_STAGE_BLOCKS: dict[str, tuple[int, ...]] = {
    "P4": tuple(range(0, 4)),
    "A8": tuple(range(4, 12)),
    "B8": tuple(range(12, 20)),
    "M4": tuple(range(20, 24)),
    "C8": tuple(range(24, 32)),
}

# Explicit fixture partition for 24-layer Qwen3.5-0.8B local real-weight smoke only.
# Never used as a substitute for the canonical 32-block Qwen3.5-4B experiment.
FIXTURE_24L_STAGE_BLOCKS: dict[str, tuple[int, ...]] = {
    "P4": tuple(range(0, 4)),
    "A4": tuple(range(4, 8)),
    "B4": tuple(range(8, 12)),
    "M4": tuple(range(12, 16)),
    "C8": tuple(range(16, 24)),
}

CANONICAL_ARMS = ("Q0", "Q1", "Q2")


def canonical_qwen35_layer_types(num_layers: int = CANONICAL_NUM_LAYERS, interval: int = 4) -> tuple[str, ...]:
    if num_layers <= 0 or num_layers % interval != 0:
        raise ValueError(f"num_layers={num_layers} must be a positive multiple of interval={interval}")
    return tuple("full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers))


def verify_qwen35_hybrid_config(config: Any, *, require_32_layers: bool = True) -> dict[str, Any]:
    """Inspect and validate a Qwen3.5 text config (or multimodal config wrapping text_config)."""
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    num_layers = int(text_cfg.num_hidden_layers)
    interval = int(getattr(text_cfg, "full_attention_interval", CANONICAL_FULL_ATTN_INTERVAL))
    layer_types = tuple(getattr(text_cfg, "layer_types", ()))
    expected = canonical_qwen35_layer_types(num_layers, interval)
    if require_32_layers and num_layers != CANONICAL_NUM_LAYERS:
        raise ValueError(f"Canonical QWEN-GIMME-01 requires num_hidden_layers={CANONICAL_NUM_LAYERS}, got {num_layers}")
    if layer_types != expected:
        raise ValueError(
            f"Unexpected Qwen3.5 hybrid layer_types: expected 3:1 repeating pattern (interval={interval}), "
            f"got {layer_types!r}"
        )
    linear_indices = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    full_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    rope_params = dict(getattr(text_cfg, "rope_parameters", {}) or {})
    return {
        "model_type": getattr(text_cfg, "model_type", "unknown"),
        "num_hidden_layers": num_layers,
        "hidden_size": int(text_cfg.hidden_size),
        "intermediate_size": int(text_cfg.intermediate_size),
        "vocab_size": int(text_cfg.vocab_size),
        "tie_word_embeddings": bool(getattr(text_cfg, "tie_word_embeddings", True)),
        "full_attention_interval": interval,
        "num_linear_attention_blocks": len(linear_indices),
        "num_full_attention_blocks": len(full_indices),
        "linear_block_indices": linear_indices,
        "full_block_indices": full_indices,
        "num_attention_heads": int(text_cfg.num_attention_heads),
        "num_key_value_heads": int(text_cfg.num_key_value_heads),
        "head_dim": int(text_cfg.head_dim),
        "attn_output_gate": bool(getattr(text_cfg, "attn_output_gate", True)),
        "linear_conv_kernel_dim": int(text_cfg.linear_conv_kernel_dim),
        "linear_key_head_dim": int(text_cfg.linear_key_head_dim),
        "linear_value_head_dim": int(text_cfg.linear_value_head_dim),
        "linear_num_key_heads": int(text_cfg.linear_num_key_heads),
        "linear_num_value_heads": int(text_cfg.linear_num_value_heads),
        "mamba_ssm_dtype": str(getattr(text_cfg, "mamba_ssm_dtype", "float32")),
        "partial_rotary_factor": float(rope_params.get("partial_rotary_factor", 1.0)),
        "mrope_interleaved": bool(rope_params.get("mrope_interleaved", False)),
        "mrope_section": list(rope_params.get("mrope_section", [])),
        "rope_theta": rope_params.get("rope_theta"),
        "rms_norm_eps": float(text_cfg.rms_norm_eps),
    }


@dataclass(frozen=True)
class VisitSpec:
    visit_idx: int
    physical_layer_idx: int
    stage: str
    stage_role: str
    inner_cycle: int
    outer_cycle: int
    occurrence_of_physical: int
    layer_type: str
    is_stage_exit: bool
    is_metacoda_exit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "visit_idx": self.visit_idx,
            "physical_layer_idx": self.physical_layer_idx,
            "stage": self.stage,
            "stage_role": self.stage_role,
            "inner_cycle": self.inner_cycle,
            "outer_cycle": self.outer_cycle,
            "occurrence_of_physical": self.occurrence_of_physical,
            "layer_type": self.layer_type,
            "is_stage_exit": self.is_stage_exit,
            "is_metacoda_exit": self.is_metacoda_exit,
        }


@dataclass(frozen=True)
class ExecutionSchedule:
    arm: str
    lsa_word: str
    d_in: int
    d_out: int
    num_physical_layers: int
    fixture_mode: str | None
    stage_blocks: dict[str, tuple[int, ...]]
    visits: tuple[VisitSpec, ...]
    fingerprint: str

    @property
    def num_visits(self) -> int:
        return len(self.visits)

    @property
    def physical_order(self) -> tuple[int, ...]:
        return tuple(v.physical_layer_idx for v in self.visits)

    @property
    def visit_layer_types(self) -> tuple[str, ...]:
        return tuple(v.layer_type for v in self.visits)

    @property
    def is_stock_identity(self) -> bool:
        return self.physical_order == tuple(range(self.num_physical_layers))

    @property
    def has_repeated_blocks(self) -> bool:
        return len(self.physical_order) != len(set(self.physical_order))

    @property
    def physical_visit_counts(self) -> dict[int, int]:
        counts = Counter(self.physical_order)
        return {idx: counts[idx] for idx in range(self.num_physical_layers)}

    @property
    def linear_visit_count(self) -> int:
        return sum(1 for v in self.visits if v.layer_type == "linear_attention")

    @property
    def full_visit_count(self) -> int:
        return sum(1 for v in self.visits if v.layer_type == "full_attention")

    @property
    def metacoda_exit_visit_indices(self) -> tuple[int, ...]:
        return tuple(v.visit_idx for v in self.visits if v.is_metacoda_exit)

    def to_summary(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "lsa_word": self.lsa_word,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "num_physical_layers": self.num_physical_layers,
            "num_visits": self.num_visits,
            "linear_visits": self.linear_visit_count,
            "full_visits": self.full_visit_count,
            "is_stock_identity": self.is_stock_identity,
            "has_repeated_blocks": self.has_repeated_blocks,
            "fixture_mode": self.fixture_mode,
            "stage_blocks": {k: list(v) for k, v in self.stage_blocks.items()},
            "physical_visit_counts": self.physical_visit_counts,
            "metacoda_exit_visits": list(self.metacoda_exit_visit_indices),
            "physical_order": list(self.physical_order),
            "fingerprint": self.fingerprint,
        }


def _resolve_stage_blocks(
    num_layers: int, fixture_mode: str | None
) -> tuple[dict[str, tuple[int, ...]], tuple[str, str, str, str, str]]:
    if fixture_mode is None:
        if num_layers != CANONICAL_NUM_LAYERS:
            raise ValueError(
                f"Canonical schedules require num_layers={CANONICAL_NUM_LAYERS}; "
                f"got {num_layers}. Pass explicit fixture_mode for non-32L fixtures."
            )
        return CANONICAL_STAGE_BLOCKS, ("P4", "A8", "B8", "M4", "C8")
    if fixture_mode == "qwen35_08b_24l":
        if num_layers != 24:
            raise ValueError(f"fixture_mode='qwen35_08b_24l' requires num_layers=24, got {num_layers}")
        return FIXTURE_24L_STAGE_BLOCKS, ("P4", "A4", "B4", "M4", "C8")
    raise ValueError(f"Unsupported fixture_mode={fixture_mode!r}")


def build_schedule(
    arm: str,
    *,
    d_in: int | None = None,
    d_out: int | None = None,
    layer_types: Sequence[str] | None = None,
    num_layers: int = CANONICAL_NUM_LAYERS,
    fixture_mode: str | None = None,
) -> ExecutionSchedule:
    """Build a verified QWEN-GIMME-01 execution schedule.

    Default depths:
      - Q0: (d_in=1, d_out=1)
      - Q1: (d_in=2, d_out=2)
      - Q2: (d_in=2, d_out=2)
    """
    arm_key = arm.upper().strip()
    if arm_key not in CANONICAL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {CANONICAL_ARMS}")

    if d_in is None:
        d_in = 1 if arm_key == "Q0" else 2
    if d_out is None:
        d_out = 1 if arm_key == "Q0" else 2
    if d_in < 1 or d_out < 1:
        raise ValueError(f"Recurrence depths must be >= 1, got (d_in={d_in}, d_out={d_out})")
    if arm_key == "Q0" and (d_in != 1 or d_out != 1):
        raise ValueError(f"Q0 is the stock identity control and requires (d_in=1, d_out=1), got ({d_in}, {d_out})")

    stage_blocks, (s_p, s_a, s_b, s_m, s_c) = _resolve_stage_blocks(num_layers, fixture_mode)
    if layer_types is None:
        resolved_layer_types = canonical_qwen35_layer_types(num_layers, CANONICAL_FULL_ATTN_INTERVAL)
    else:
        resolved_layer_types = tuple(layer_types)
        if len(resolved_layer_types) != num_layers:
            raise ValueError(f"layer_types length {len(resolved_layer_types)} != num_layers {num_layers}")

    # Segment list: (stage_name, stage_role, inner_cycle, outer_cycle)
    segments: list[tuple[str, str, int, int]] = [(s_p, "prelude", 1, 1)]
    if arm_key == "Q0":
        segments.extend(
            [
                (s_a, "inner_core", 1, 1),
                (s_b, "slow_integrator", 1, 1),
                (s_m, "metacoda", 1, 1),
            ]
        )
        lsa_word = f"{s_p} {s_a} {s_b} {s_m} {s_c}"
    elif arm_key == "Q1":
        # Flat control: preserves exact per-block visit counts of Q2(d_in, d_out)
        total_a = d_in * d_out
        for a_idx in range(1, total_a + 1):
            segments.append((s_a, "inner_core", a_idx, 1))
        for b_idx in range(1, d_out + 1):
            segments.append((s_b, "slow_integrator", 1, b_idx))
        for m_idx in range(1, d_out + 1):
            segments.append((s_m, "metacoda", 1, m_idx))
        a_pow = "" if total_a == 1 else f"^{total_a}"
        b_pow = "" if d_out == 1 else f"^{d_out}"
        m_pow = "" if d_out == 1 else f"^{d_out}"
        lsa_word = f"{s_p} {s_a}{a_pow} {s_b}{b_pow} {s_m}{m_pow} {s_c}"
    else:
        # Q2 nested: P ((A)^d_in B M)^d_out C
        for out_idx in range(1, d_out + 1):
            for in_idx in range(1, d_in + 1):
                segments.append((s_a, "inner_core", in_idx, out_idx))
            segments.append((s_b, "slow_integrator", d_in, out_idx))
            segments.append((s_m, "metacoda", d_in, out_idx))
        if d_in == 1 and d_out == 1:
            lsa_word = f"{s_p} {s_a} {s_b} {s_m} {s_c}"
        else:
            lsa_word = f"{s_p} (({s_a})^{d_in} {s_b} {s_m})^{d_out} {s_c}"
    segments.append((s_c, "terminal_coda", 1, 1))

    visits: list[VisitSpec] = []
    seen_counts: Counter[int] = Counter()
    visit_idx = 0
    for stage_name, stage_role, inner_c, outer_c in segments:
        blocks = stage_blocks[stage_name]
        for pos_in_stage, phys_idx in enumerate(blocks):
            seen_counts[phys_idx] += 1
            is_stage_exit = pos_in_stage == len(blocks) - 1
            visits.append(
                VisitSpec(
                    visit_idx=visit_idx,
                    physical_layer_idx=phys_idx,
                    stage=stage_name,
                    stage_role=stage_role,
                    inner_cycle=inner_c,
                    outer_cycle=outer_c,
                    occurrence_of_physical=seen_counts[phys_idx],
                    layer_type=resolved_layer_types[phys_idx],
                    is_stage_exit=is_stage_exit,
                    is_metacoda_exit=(stage_role == "metacoda" and is_stage_exit),
                )
            )
            visit_idx += 1

    # Verify every physical layer is covered at least once
    covered = set(seen_counts.keys())
    expected_phys = set(range(num_layers))
    if covered != expected_phys:
        raise RuntimeError(f"Schedule {arm_key} missed physical layers: {expected_phys - covered}")

    fp_payload = json.dumps(
        {
            "arm": arm_key,
            "d_in": d_in,
            "d_out": d_out,
            "num_layers": num_layers,
            "fixture_mode": fixture_mode,
            "physical_order": [v.physical_layer_idx for v in visits],
            "layer_types": [v.layer_type for v in visits],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    fingerprint = hashlib.sha256(fp_payload).hexdigest()

    return ExecutionSchedule(
        arm=arm_key,
        lsa_word=lsa_word,
        d_in=d_in,
        d_out=d_out,
        num_physical_layers=num_layers,
        fixture_mode=fixture_mode,
        stage_blocks=stage_blocks,
        visits=tuple(visits),
        fingerprint=fingerprint,
    )
