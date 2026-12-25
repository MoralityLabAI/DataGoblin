"""Visit-indexed hybrid KV + GatedDeltaNet caches for recurrent Qwen3.5 execution.

Provides two transformers-compatible visit-indexed caches:
  1. `VisitIndexedHybridCache`: dynamic KV + GatedDeltaNet cache (exact match to stock
     `DynamicCache` at (1,1); independent visit slots on Q1/Q2).
  2. `StaticVisitIndexedHybridCache`: fixed-shape static KV + GatedDeltaNet cache designed
     for Google Colab TPU v5e (XLA) so single-token autoregressive decode compiles ONCE
     with zero per-step shape recompilation.

Both fail closed (`ValueError`) if a physical-indexed `DynamicCache` is passed to Q1/Q2
or if a cache with a mismatched schedule fingerprint is reused across arms.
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


class StaticKVVisitLayer(CacheLayerMixin):
    """Fixed-max-length KV cache layer for XLA/TPU zero-recompilation single-token decode."""

    is_sliding = False

    def __init__(self, max_cache_len: int) -> None:
        super().__init__()
        self.max_cache_len = int(max_cache_len)
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self._seen_tokens = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor | None = None) -> None:
        del value_states
        bsz, n_kv, _, head_dim = key_states.shape
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.keys = torch.zeros((bsz, n_kv, self.max_cache_len, head_dim), dtype=self.dtype, device=self.device)
        self.values = torch.zeros((bsz, n_kv, self.max_cache_len, head_dim), dtype=self.dtype, device=self.device)
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del args
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        assert self.keys is not None and self.values is not None
        seq_len = int(key_states.shape[-2])
        start = self._seen_tokens
        if start + seq_len > self.max_cache_len:
            raise ValueError(
                f"StaticKVVisitLayer overflow: start={start} + seq_len={seq_len} > max_cache_len={self.max_cache_len}"
            )
        extra_kw = cache_kwargs or kwargs.get("kwargs") or kwargs
        cache_pos = extra_kw.get("cache_position") if isinstance(extra_kw, dict) else None
        if cache_pos is not None and isinstance(cache_pos, torch.Tensor):
            idx = cache_pos.to(device=self.keys.device, dtype=torch.long)
            self.keys.index_copy_(2, idx, key_states)
            self.values.index_copy_(2, idx, value_states)
            self._seen_tokens = max(self._seen_tokens, int(start + seq_len))
        else:
            idx = torch.arange(start, start + seq_len, device=self.keys.device, dtype=torch.long)
            self.keys.index_copy_(2, idx, key_states)
            self.values.index_copy_(2, idx, value_states)
            self._seen_tokens += seq_len
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        del query_length
        return self.max_cache_len, 0

    def get_seq_length(self) -> int:
        return self._seen_tokens

    def get_max_length(self) -> int:
        return self.max_cache_len

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def reset(self) -> None:
        if self.keys is not None:
            self.keys.zero_()
        if self.values is not None:
            self.values.zero_()
        self._seen_tokens = 0
        super().reset()

    def crop(self, max_length: int) -> None:
        self._seen_tokens = min(self._seen_tokens, int(max_length))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.keys is not None and self.values is not None:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
            self.values = self.values.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.keys is not None and self.values is not None:
            self.keys = self.keys.index_select(0, indices)
            self.values = self.values.index_select(0, indices)


class VisitIndexedHybridCache(Cache):
    """Transformers-compatible hybrid cache indexed by logical visit rather than physical layer."""

    def __init__(
        self,
        schedule: ExecutionSchedule,
        *,
        offloading: bool = False,
        static_max_cache_len: int | None = None,
    ) -> None:
        self.schedule = schedule
        self.schedule_fingerprint = schedule.fingerprint
        self.expected_physical_layers = schedule.physical_order
        self.static_max_cache_len = static_max_cache_len
        self._active_visit_idx: int | None = None
        self._active_physical_idx: int | None = None

        layers = []
        for visit in schedule.visits:
            if visit.layer_type == "linear_attention":
                layers.append(LinearAttentionLayer(number_of_states=1))
            elif visit.layer_type == "full_attention":
                if static_max_cache_len is not None:
                    layers.append(StaticKVVisitLayer(static_max_cache_len))
                else:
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

    @property
    def is_static_xla(self) -> bool:
        return self.static_max_cache_len is not None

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

    def build_static_causal_mask(
        self,
        query_len: int,
        past_seen: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Build fixed-shape [1, 1, query_len, max_cache_len] additive causal mask for XLA static decode."""
        if self.static_max_cache_len is None:
            raise ValueError("build_static_causal_mask requires static_max_cache_len to be set.")
        q_pos = (
            torch.arange(query_len, device=device, dtype=torch.long)
            + torch.tensor(past_seen, device=device, dtype=torch.long)
        )[:, None]
        k_pos = torch.arange(self.static_max_cache_len, device=device)[None, :]
        allowed = k_pos <= q_pos
        neg_inf = torch.finfo(dtype).min
        zeros = torch.zeros((), dtype=dtype, device=device)
        negs = torch.tensor(neg_inf, dtype=dtype, device=device)
        mask = torch.where(allowed, zeros, negs)
        return mask[None, None, :, :]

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
            "static_max_cache_len": self.static_max_cache_len or 0,
        }


def StaticVisitIndexedHybridCache(schedule: ExecutionSchedule, *, max_cache_len: int = 512) -> VisitIndexedHybridCache:
    """Factory creating a fixed-shape XLA/TPU-friendly visit-indexed hybrid cache."""
    return VisitIndexedHybridCache(schedule, static_max_cache_len=max_cache_len)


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
            raise ValueError(
                f"VisitIndexedHybridCache has {len(cache.layers)} slots, expected {schedule.num_visits}."
            )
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
