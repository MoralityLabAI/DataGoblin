"""Visit-indexed hybrid KV + GatedDeltaNet cache for recurrent Qwen3.5 execution.

Why this exists:
  Qwen3.5-4B interleaves 3 GatedDeltaNet (linear_attention) blocks with 1 full-attention
  block across 32 physical layers. Stock transformers `DynamicCache` indexes cache slots
  by physical `layer_idx` (0..31). Under recurrent execution (Q1/Q2, 68 visits over 32
  physical blocks), passing a physical-indexed cache would silently overwrite/concatenate
  both full-attention KV caches and linear-attention conv/recurrent states across visits
  of the same physical block.

Design guarantees:
  1. Allocates one independent cache layer per logical visit (51 LinearAttentionLayer +
     17 DynamicLayer for Q1/Q2; 24 + 8 for Q0), never mutating physical module `layer_idx`.
  2. Routes layer calls through an explicit `visit_scope(visit_idx, physical_layer_idx)`
     context manager and asserts physical-layer match on every cache read/write.
  3. Rejects incompatible caches loudly (ValueError): a stock physical-indexed
     `DynamicCache` is accepted ONLY for stock-identity schedules (Q0 / (1,1)); passing it
     to Q1/Q2 or passing a VisitIndexedHybridCache with a mismatched schedule fingerprint
     raises immediately rather than corrupting state.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from transformers.cache_utils import (
    Cache,
    CacheLayerMixin,
    DynamicCache,
    DynamicLayer,
    LinearAttentionLayer,
)

from .schedules import ExecutionSchedule


class VisitIndexedHybridCache(Cache):
    """Transformers-compatible hybrid cache indexed by logical visit rather than physical layer."""

    def __init__(self, schedule: ExecutionSchedule, *, offloading: bool = False) -> None:
        self.schedule = schedule
        self.schedule_fingerprint = schedule.fingerprint
        self.expected_physical_layers = schedule.physical_order
        self._active_visit_idx: int | None = None
        self._active_physical_idx: int | None = None

        layers = []
        for visit in schedule.visits:
            if visit.layer_type == "linear_attention":
                layers.append(LinearAttentionLayer(number_of_states=1))
            elif visit.layer_type == "full_attention":
                layers.append(DynamicLayer())
            else:
                raise ValueError(f"Unsupported Qwen3.5 layer_type {visit.layer_type!r} at visit {visit.visit_idx}")

        super().__init__(layers=layers, offloading=offloading, offload_only_non_sliding=False)

        full_visit_indices = [idx for idx, layer in enumerate(self.layers) if isinstance(layer, CacheLayerMixin)]
        if not full_visit_indices:
            raise ValueError("Schedule contains no full_attention visits; sequence length cannot be tracked.")
        self._first_full_visit_idx = full_visit_indices[0]
        self._full_visit_indices = tuple(full_visit_indices)
        self._linear_visit_indices = tuple(idx for idx in range(len(self.layers)) if idx not in full_visit_indices)

    @contextmanager
    def visit_scope(self, visit_idx: int, physical_layer_idx: int) -> Iterator[None]:
        if self._active_visit_idx is not None:
            raise RuntimeError(
                f"Nested visit_scope is not allowed (active={self._active_visit_idx}, requested={visit_idx})"
            )
        if not (0 <= visit_idx < len(self.layers)):
            raise IndexError(f"visit_idx={visit_idx} out of range for {len(self.layers)} visit slots")
        expected_phys = self.expected_physical_layers[visit_idx]
        if expected_phys != physical_layer_idx:
            raise ValueError(
                f"Visit scope mismatch at visit {visit_idx}: expected physical layer {expected_phys}, "
                f"got {physical_layer_idx}"
            )
        self._active_visit_idx = visit_idx
        self._active_physical_idx = physical_layer_idx
        try:
            yield
        finally:
            self._active_visit_idx = None
            self._active_physical_idx = None

    def _resolve_visit_slot(self, physical_layer_idx: int, op: str) -> int:
        if self._active_visit_idx is None:
            raise RuntimeError(
                f"VisitIndexedHybridCache.{op}(layer_idx={physical_layer_idx}) called outside visit_scope; "
                "refusing ambiguous physical-layer cache access."
            )
        if self._active_physical_idx != physical_layer_idx:
            raise ValueError(
                f"VisitIndexedHybridCache.{op} received layer_idx={physical_layer_idx}, "
                f"but active visit {self._active_visit_idx} expects physical layer {self._active_physical_idx}."
            )
        return self._active_visit_idx

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visit_idx = self._resolve_visit_slot(layer_idx, "update")
        if cache_kwargs is not None:
            return super().update(key_states, value_states, visit_idx, cache_kwargs=cache_kwargs, **kwargs)
        return super().update(key_states, value_states, visit_idx, **kwargs)

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        visit_idx = self._resolve_visit_slot(layer_idx, "get_conv_state")
        return super().get_conv_state(visit_idx, state_idx=state_idx)

    def update_conv_state(
        self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs: Any
    ) -> torch.Tensor:
        visit_idx = self._resolve_visit_slot(layer_idx, "update_conv_state")
        return super().update_conv_state(conv_states, visit_idx, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        visit_idx = self._resolve_visit_slot(layer_idx, "get_recurrent_state")
        return super().get_recurrent_state(visit_idx, state_idx=state_idx)

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs: Any
    ) -> torch.Tensor:
        visit_idx = self._resolve_visit_slot(layer_idx, "update_recurrent_state")
        return super().update_recurrent_state(recurrent_states, visit_idx, state_idx=state_idx, **kwargs)

    def is_recording_past(self, layer_idx: int) -> bool:
        visit_idx = self._resolve_visit_slot(layer_idx, "is_recording_past")
        return super().is_recording_past(visit_idx)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._active_visit_idx is not None:
            idx = self._active_visit_idx
            if isinstance(self.layers[idx], CacheLayerMixin):
                return self.layers[idx].get_seq_length()
        return self.layers[self._first_full_visit_idx].get_seq_length()

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        if self._active_visit_idx is not None and isinstance(self.layers[self._active_visit_idx], CacheLayerMixin):
            return self.layers[self._active_visit_idx].get_mask_sizes(query_length)
        return self.layers[self._first_full_visit_idx].get_mask_sizes(query_length)

    def assert_step_consistency(self) -> dict[str, int]:
        """Verify all full-attention visit slots agree on sequence length and linear slots initialized."""
        full_lens = {idx: self.layers[idx].get_seq_length() for idx in self._full_visit_indices}
        unique_lens = set(full_lens.values())
        if len(unique_lens) != 1:
            raise AssertionError(f"Inconsistent full-attention KV lengths across visits: {full_lens}")
        seq_len = next(iter(unique_lens))
        lin_init = sum(1 for idx in self._linear_visit_indices if self.layers[idx].has_previous_state[0])
        if seq_len > 0 and lin_init != len(self._linear_visit_indices):
            raise AssertionError(
                f"Linear visit state count mismatch: {lin_init} initialized != {len(self._linear_visit_indices)}"
            )
        return {
            "num_visit_slots": len(self.layers),
            "full_attention_slots": len(self._full_visit_indices),
            "linear_attention_slots": len(self._linear_visit_indices),
            "linear_slots_initialized": lin_init,
            "seq_length": seq_len,
        }


def validate_cache_for_schedule(cache: Cache | None, schedule: ExecutionSchedule) -> None:
    """Fail loudly if an incompatible cache object is passed to a recurrent schedule."""
    if cache is None:
        return
    if isinstance(cache, VisitIndexedHybridCache):
        if cache.schedule_fingerprint != schedule.fingerprint:
            raise ValueError(
                f"Incompatible VisitIndexedHybridCache for arm={schedule.arm} ({schedule.lsa_word}): "
                f"cache fingerprint {cache.schedule_fingerprint[:12]} != schedule {schedule.fingerprint[:12]}. "
                "Refusing to reuse cross-schedule cache state."
            )
        if len(cache.layers) != schedule.num_visits:
            raise ValueError(f"VisitIndexedHybridCache has {len(cache.layers)} slots, expected {schedule.num_visits}.")
        return
    if isinstance(cache, DynamicCache):
        if not schedule.is_stock_identity:
            raise ValueError(
                f"Incompatible physical-indexed DynamicCache passed to recurrent schedule "
                f"{schedule.arm} ({schedule.lsa_word}, {schedule.num_visits} visits across "
                f"{schedule.num_physical_layers} physical blocks). Use VisitIndexedHybridCache "
                "or pass cache=None with use_cache=True so a visit-indexed cache is allocated."
            )
        if len(cache.layers) != schedule.num_physical_layers:
            raise ValueError(
                f"Stock DynamicCache has {len(cache.layers)} layers, expected {schedule.num_physical_layers}."
            )
        return
    raise ValueError(
        f"Unsupported cache class {type(cache).__name__} for schedule {schedule.arm}. "
        "Only VisitIndexedHybridCache (all arms) or stock DynamicCache (Q0 / (1,1) identity only) are supported."
    )
