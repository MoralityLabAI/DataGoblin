"""XLA / TPU v5e-native GatedDeltaNet and static-shape loss kernels for QWEN-GIMME-01.

Why this module exists:
  1. `flash-linear-attention` (Triton) is CUDA-only and cannot run on Google Colab TPU v5e.
  2. Stock transformers `torch_chunk_gated_delta_rule` calls `torch.linalg.solve_triangular`
     on a 64x64 unit-lower-triangular matrix `I + L`, where `L` is strictly lower triangular
     (`L^64 == 0` identically). On XLA/TPU, we replace `solve_triangular` with the exact
     algebraic nilpotent matrix-squaring identity:
       (I + L)^{-1} = (I - L)(I + L^2)(I + L^4)(I + L^8)(I + L^16)(I + L^32)
     This uses 6 pure batched 64x64 matmuls on TPU MXUs with zero dynamic control flow,
     zero CPU fallback, and exact FP32 equivalence (~1e-6) to `solve_triangular`.
  3. Static-shape sequence-axis chunked cross-entropy avoids dynamic `tensor[mask]` indexing
     and host-sync `.item()` calls that would otherwise recompile XLA on every step.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def invert_unit_lower_triangular_nilpotent(strictly_lower: torch.Tensor) -> torch.Tensor:
    """Exact inverse of (I + L) for strictly lower-triangular L of size C x C (C <= 64).

    Uses ceil(log2(C)) batched matmuls via (I + L)^{-1} = (I - L) * prod_{k=0}^{p-1} (I + L^{2^k}).
    Algebraically exact because L^C == 0 for strictly lower-triangular L.
    """
    c = strictly_lower.shape[-1]
    eye = torch.eye(c, dtype=strictly_lower.dtype, device=strictly_lower.device)
    inv = eye - strictly_lower
    power = strictly_lower @ strictly_lower
    # Since power = L^2, multiplying (I + L^2)(I + L^4)...(I + L^{2^k}) covers up to 2^(k+1) > c
    step = 2
    while step < c:
        inv = inv + inv @ power
        step *= 2
        if step < c:
            power = power @ power
    return inv


def xla_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """XLA/TPU-pure drop-in replacement for `modeling_qwen3_5.torch_chunk_gated_delta_rule`."""
    del kwargs
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32).contiguous() for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], num_chunks, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], num_chunks, chunk_size)

    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)

    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Exact nilpotent inversion for unit lower triangular (I + L), zero solve_triangular calls
    strictly_lower = ut_system.tril(-1)
    ut_inv = invert_unit_lower_triangular_nilpotent(strictly_lower)
    new_values = ut_inv @ v_beta
    k_cumdecay = ut_inv @ decayed_k_beta

    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(dtype=new_values.dtype, device=new_values.device)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Collect chunk outputs in a Python list + torch.stack (avoids in-place slice writes on XLA)
    chunk_outs: list[torch.Tensor] = []
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        chunk_outs.append(inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new)
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    core_attn_out = torch.stack(chunk_outs, dim=2)
    final_state = last_recurrent_state if output_final_state else None
    core_attn_out = core_attn_out.reshape(padded_output_shape)[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype).contiguous()
    return core_attn_out, final_state


@contextmanager
def use_xla_delta_rule(enabled: bool = True) -> Iterator[None]:
    """Context manager swapping Qwen3.5's chunked GatedDeltaNet to the pure-MXU XLA kernel."""
    if not enabled:
        yield
        return
    orig_fn = modeling_qwen3_5.torch_chunk_gated_delta_rule
    modeling_qwen3_5.torch_chunk_gated_delta_rule = xla_chunk_gated_delta_rule
    try:
        yield
    finally:
        modeling_qwen3_5.torch_chunk_gated_delta_rule = orig_fn


def compute_static_chunked_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape shifted cross-entropy along the sequence axis (zero XLA recompilation).

    Never indexes dynamically with `tensor[mask]` and never calls `.item()` inside the graph.
    Returns `(mean_loss_scalar_tensor, supervised_count_tensor)`.
    """
    shift_hidden = hidden_states[:, :-1, :]  # [B, S-1, D]
    shift_labels = labels[:, 1:]  # [B, S-1]
    seq_len = shift_hidden.shape[1]

    total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    valid_count = (shift_labels != ignore_index).to(torch.float32).sum()

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        h_chunk = shift_hidden[:, start:end, :].reshape(-1, shift_hidden.shape[-1])
        y_chunk = shift_labels[:, start:end].reshape(-1)
        logits_chunk = F.linear(h_chunk, lm_head_weight).float()
        total_loss = total_loss + F.cross_entropy(
            logits_chunk,
            y_chunk,
            ignore_index=ignore_index,
            reduction="sum",
        )

    mean_loss = total_loss / valid_count.clamp_min(1.0)
    return mean_loss, valid_count
