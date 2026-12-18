"""BASIL-GAUNTLET-02: Controlled Basil-1B / Basil-1B-TSD Capability, Think-Budget Cap & Specialist Router Gauntlet.

Executes 100%-CUDA BF16 weight-matched Basil-1B & Basil-1B-TSD on NVIDIA RTX 5080 via vramorama
(~2.2 GiB VRAM, zero network downloads, exact dequant of basil-1b-npu / basil-1b-tsd-npu weights).
Runs all 11 pinned public benchmarks (n=40 per benchmark = 440 items/arm, seed=20261217) across 6 arms:
  1. basil_1b_gated_of_R4_nothink
  2. basil_1b_tsd_gated_of_R1_nothink
  3. basil_1b_tsd_gated_of_R4_nothink
  4. basil_1b_tsd_gated_of_R4_think_unbounded
  5. basil_1b_tsd_gated_of_R4_think_cap60  (hard <=60% think budget + forced </think>\\n\\n close)
  6. basil_1b_gated_of_R4_think_cap60      (hard <=60% think budget + forced </think>\\n\\n close)
and evaluates both the priori Basil Specialist Router and a strict 50/50 held-out calibrated router.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
TRIAD_DIR = REPO_ROOT / "research" / "triad_loop_01"
if str(TRIAD_DIR) not in sys.path:
    sys.path.insert(0, str(TRIAD_DIR))

from triad_bench import (
    build_prompt,
    load_triad_suite,
    score_item,
)
from npu_deli.basil_runner import (
    BasilGenStats,
    BasilNPURunner,
    _apply_rotary_halved,
    _timestep_sinusoidal,
)
from npu_deli.weights import DeliWeightStore

ALL_BENCHES = [
    "GSM8K",
    "MATH-500",
    "MBPP",
    "HumanEval",
    "ARC-Challenge",
    "MMLU-Pro-STEM",
    "GPQA-Diamond",
    "OpenBookQA-Closed",
    "OpenBookQA-Open",
    "varchain",
    "boolean_repair",
]


# ---------------------------------------------------------------------------
# 100% On-GPU BF16 KV Cache + Full-CUDA Basil Runner (~2.2 GiB VRAM, 0 per-layer CPU copies)
# ---------------------------------------------------------------------------

class CudaBasilKVCache:
    """On-GPU FP32 clean-stream KV cache indexed by execution schedule step (matches BasilNPURunner)."""

    def __init__(self, n_steps: int, n_heads: int, head_dim: int, device: torch.device, initial_cap: int = 1024) -> None:
        self.n_steps = n_steps
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.device = device
        self.cap = initial_cap
        self.length = 0
        self.k = torch.empty((n_steps, n_heads, initial_cap, head_dim), dtype=torch.float32, device=device)
        self.v = torch.empty((n_steps, n_heads, initial_cap, head_dim), dtype=torch.float32, device=device)

    def reset(self) -> None:
        self.length = 0

    def ensure_capacity(self, needed: int) -> None:
        if needed <= self.cap:
            return
        new_cap = max(needed, self.cap * 2)
        new_k = torch.empty((self.n_steps, self.n_heads, new_cap, self.head_dim), dtype=torch.float32, device=self.device)
        new_v = torch.empty((self.n_steps, self.n_heads, new_cap, self.head_dim), dtype=torch.float32, device=self.device)
        if self.length > 0:
            new_k[:, :, : self.length, :] = self.k[:, :, : self.length, :]
            new_v[:, :, : self.length, :] = self.v[:, :, : self.length, :]
        self.k = new_k
        self.v = new_v
        self.cap = new_cap

    def append_step(self, step: int, k_new: torch.Tensor, v_new: torch.Tensor, start: int, end: int) -> None:
        cnt = end - start
        self.k[step, :, start:end, :] = k_new[0, :, :cnt, :]
        self.v[step, :, start:end, :] = v_new[0, :, :cnt, :]


def _ln_nobias_gpu(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (w.shape[0],), w, None, eps)


def _linear_bf16_to_f32(x_f32: torch.Tensor, w_bf16: torch.Tensor, b_f32: Optional[torch.Tensor] = None) -> torch.Tensor:
    y = F.linear(x_f32.to(torch.bfloat16), w_bf16).float()
    return y if b_f32 is None else (y + b_f32)


class FullCudaBasilRunner(BasilNPURunner):
    """Exact Q4->BF16 Basil-1B / Basil-1B-TSD runner executing 100% on CUDA (zero per-layer CPU copies)."""

    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        super().__init__(model_dir, backend=None, use_npu=False, fast_mode=False)
        self.device = torch.device(device)
        t0 = time.perf_counter()

        # Dequantize all 58 Q4 matrices + Q8_0 embed onto CUDA BF16 once
        self._cw: Dict[str, torch.Tensor] = {}
        for name, meta in self.store.manifest["q4_matrices"].items():
            N, _K = meta["shape"]
            w_cpu = self.store.dequant_matrix_cpu(name, 0, N)
            self._cw[name] = w_cpu.to(device=self.device, dtype=torch.bfloat16).contiguous()

        assert self.store._emb_q is not None and self.store._emb_s is not None
        V, D = self.store._emb_q.shape
        g = self.store._emb_group
        emb = (
            torch.from_numpy(np.array(self.store._emb_q, copy=True)).float().view(V, D // g, g)
            * torch.from_numpy(np.array(self.store._emb_s, copy=True)).float().unsqueeze(-1)
        ).view(V, D)
        self._c_emb = emb.to(device=self.device, dtype=torch.bfloat16).contiguous()

        # Move all scalar norms, biases, adaLN weights, DiagonalWrite vectors, and RoPE tables to CUDA
        def _to_f32(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.to(device=self.device, dtype=torch.float32).contiguous()

        def _to_bf16(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.to(device=self.device, dtype=torch.bfloat16).contiguous()

        self._c_sigma_w0, self._c_sigma_b0 = _to_f32(self._sigma_w0), _to_f32(self._sigma_b0)
        self._c_sigma_w2, self._c_sigma_b2 = _to_f32(self._sigma_w2), _to_f32(self._sigma_b2)
        self._c_lmap_w0, self._c_lmap_b0 = _to_f32(self._loop_map_w0), _to_f32(self._loop_map_b0)
        self._c_lmap_w2, self._c_lmap_b2 = _to_f32(self._loop_map_w2), _to_f32(self._loop_map_b2)
        self._c_loophole_nw = _to_f32(self._loophole_norm_w)
        self._c_final_nw = _to_f32(self._final_norm_w)
        self._c_final_ada_w, self._c_final_ada_b = _to_f32(self._final_ada_w), _to_f32(self._final_ada_b)
        self._c_lw_delta = _to_f32(self._lw_delta)
        self._c_lw_alpha = _to_f32(self._lw_alpha)

        self._c_norm1_w = [_to_f32(t) for t in self._layer_norm1_w]
        self._c_norm2_w = [_to_f32(t) for t in self._layer_norm2_w]
        self._c_ada_w = [_to_f32(t) for t in self._layer_ada_w]
        self._c_ada_b = [_to_f32(t) for t in self._layer_ada_b]
        self._c_mlp0_b = [_to_f32(t) for t in self._layer_mlp0_b]
        self._c_mlp2_b = [_to_f32(t) for t in self._layer_mlp2_b]
        self._c_qkv_w = [self._cw[n] for n in self._layer_qkv_names]
        self._c_o_w = [self._cw[n] for n in self._layer_o_names]
        self._c_mlp0_w = [self._cw[n] for n in self._layer_mlp0_names]
        self._c_mlp2_w = [self._cw[n] for n in self._layer_mlp2_names]
        self._c_lw_proj_w = self._cw[self._lw_proj_name] if self._has_loop_write else None
        self._c_lm_head_w = self._cw["lm_head.weight"]

        self._c_rope_cos = self._rope_cos.to(device=self.device, dtype=torch.float32).contiguous()
        self._c_rope_sin = self._rope_sin.to(device=self.device, dtype=torch.float32).contiguous()

        # Close CPU mmap files to keep host RAM minimal
        self.store.close()
        torch.cuda.synchronize()
        vram_mb = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
        print(
            f"Loaded {model_dir.name} 100%-CUDA BF16 in {time.perf_counter()-t0:.2f}s (VRAM={vram_mb:.1f} MiB)",
            flush=True,
        )

    def create_cache(self, n_loops: Optional[int] = None, initial_cap: int = 1024) -> CudaBasilKVCache:
        sched, _ = self._schedule(n_loops)
        return CudaBasilKVCache(len(sched), self.num_heads, self.head_dim, self.device, initial_cap=initial_cap)

    def _get_rope_gpu(self, start: int, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need = start + length
        if need > self._c_rope_cos.shape[0]:
            self._rope_cos, self._rope_sin = self._build_rope_table(max(need, self._c_rope_cos.shape[0] * 2))
            self._c_rope_cos = self._rope_cos.to(device=self.device, dtype=torch.float32).contiguous()
            self._c_rope_sin = self._rope_sin.to(device=self.device, dtype=torch.float32).contiguous()
        return (
            self._c_rope_cos[start:need].unsqueeze(0).unsqueeze(0),
            self._c_rope_sin[start:need].unsqueeze(0).unsqueeze(0),
        )

    def _cond_gpu(self, sigma: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.adaLN:
            return None
        feats = _timestep_sinusoidal(sigma.cpu(), dim=256).to(device=self.device, dtype=torch.float32)
        h = F.silu(F.linear(feats, self._c_sigma_w0, self._c_sigma_b0))
        return F.linear(h, self._c_sigma_w2, self._c_sigma_b2).reshape(*sigma.shape, self.cond_dim)

    def _loop_cond_gpu(self, cond: Optional[torch.Tensor], n_loops: int) -> Optional[torch.Tensor]:
        if cond is None or self._c_lmap_w0 is None or self._c_lmap_w2 is None:
            return None
        feats = _timestep_sinusoidal(torch.arange(n_loops, dtype=torch.float32), dim=256).to(device=self.device)
        h = F.silu(F.linear(feats, self._c_lmap_w0, self._c_lmap_b0))
        offsets = F.linear(h, self._c_lmap_w2, self._c_lmap_b2)
        bcast = (n_loops,) + (1,) * (cond.ndim - 1) + (offsets.shape[-1],)
        return F.silu(cond.unsqueeze(0) + offsets.view(bcast))

    def _run_block_gpu(
        self,
        x: torch.Tensor,
        layer_idx: int,
        step_idx: int,
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        c_act: Optional[torch.Tensor],
        kv_cache: Optional[CudaBasilKVCache],
        write_kv_range: Optional[Tuple[int, int]],
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, S, D = x.shape
        x_skip = x
        x_norm = _ln_nobias_gpu(x, self._c_norm1_w[layer_idx])
        if self.adaLN and c_act is not None:
            mod = F.linear(c_act, self._c_ada_w[layer_idx], self._c_ada_b[layer_idx])
            if mod.ndim == 2:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(6, dim=-1)
            else:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
            x_norm = x_norm * (1.0 + scale_msa) + shift_msa
        else:
            gate_msa = gate_mlp = shift_mlp = scale_mlp = None

        qkv = _linear_bf16_to_f32(x_norm, self._c_qkv_w[layer_idx]).view(B, S, 3, self.num_heads, self.head_dim)
        q = _apply_rotary_halved(qkv[:, :, 0].transpose(1, 2), cos_b, sin_b)
        k = _apply_rotary_halved(qkv[:, :, 1].transpose(1, 2), cos_b, sin_b)
        v = qkv[:, :, 2].transpose(1, 2)

        if kv_cache is not None and write_kv_range is not None:
            st, en = write_kv_range
            kv_cache.append_step(step_idx, k, v, st, en)
            k_all = kv_cache.k[step_idx, :, :en, :].unsqueeze(0)
            v_all = kv_cache.v[step_idx, :, :en, :].unsqueeze(0)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        elif kv_cache is not None and kv_cache.length > 0:
            kv_len = kv_cache.length
            k_pref = kv_cache.k[step_idx, :, :kv_len, :].unsqueeze(0).expand(B, -1, -1, -1)
            v_pref = kv_cache.v[step_idx, :, :kv_len, :].unsqueeze(0).expand(B, -1, -1, -1)
            k_all = torch.cat((k_pref, k), dim=2)
            v_all = torch.cat((v_pref, v), dim=2)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        attn_2d = attn.transpose(1, 2).contiguous().view(B, S, D)
        attn_out = _linear_bf16_to_f32(attn_2d, self._c_o_w[layer_idx])
        x = x_skip + (gate_msa * attn_out if gate_msa is not None else attn_out)

        h_mlp = _ln_nobias_gpu(x, self._c_norm2_w[layer_idx])
        if shift_mlp is not None and scale_mlp is not None:
            h_mlp = h_mlp * (1.0 + scale_mlp) + shift_mlp
        mlp_h = F.gelu(_linear_bf16_to_f32(h_mlp, self._c_mlp0_w[layer_idx], self._c_mlp0_b[layer_idx]), approximate="tanh")
        mlp_out = _linear_bf16_to_f32(mlp_h, self._c_mlp2_w[layer_idx], self._c_mlp2_b[layer_idx])
        return x + (gate_mlp * mlp_out if gate_mlp is not None else mlp_out)

    @torch.no_grad()
    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        pos_start: int,
        sigma: torch.Tensor | float,
        *,
        latent: Optional[torch.Tensor] = None,
        kv_cache: Optional[CudaBasilKVCache] = None,
        write_kv_range: Optional[Tuple[int, int]] = None,
        attn_mask: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[Any] = None,
        use_npu: Optional[bool] = None,
        noise_generator: Optional[torch.Generator] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S = input_ids.shape
        schedule, loops = self._schedule(n_loops)

        h = F.embedding(input_ids.to(self.device), self._c_emb).float()  # [B, S, D] fp32
        if latent is not None and self.loophole:
            lat_g = latent.to(device=self.device, dtype=torch.float32)
            if lat_g.shape[0] == 1 and B > 1:
                lat_g = lat_g.expand(B, -1, -1)
            h = h + _ln_nobias_gpu(lat_g, self._c_loophole_nw)

        sig_t = torch.as_tensor(sigma, dtype=torch.float32)
        if sig_t.ndim == 0:
            sig_t = sig_t.expand(B)
        elif sig_t.ndim == 2 and sig_t.shape == (B, S):
            pass
        else:
            sig_t = sig_t.reshape(B)
        cond = self._cond_gpu(sig_t)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_cond_gpu(cond, loops)
        cos_b, sin_b = self._get_rope_gpu(pos_start, S)
        mask_g = None if attn_mask is None else attn_mask.to(device=self.device)

        write_src: Optional[torch.Tensor] = h if self.loop_input_injection == "embed" else None
        write_term: Optional[torch.Tensor] = None

        for step_idx, (layer_idx, iteration) in enumerate(schedule):
            if iteration is None:
                c_act = base_cond
            else:
                if self._has_loop_write and self.loop_layers and layer_idx == self.loop_layers[0]:
                    if write_src is None:
                        write_src = h
                    if write_term is None:
                        write_term = self._c_lw_delta * _linear_bf16_to_f32(write_src, self._c_lw_proj_w)
                    if iteration == 0 and self.loop_state_init == "noise":
                        if noise_generator is not None:
                            h = (torch.randn(h.shape, dtype=torch.float32, generator=noise_generator) * (self.hidden_size ** -0.5)).to(self.device)
                        else:
                            h = torch.randn(h.shape, dtype=torch.float32, device=self.device) * (self.hidden_size ** -0.5)
                    h = self._c_lw_alpha * h + write_term
                c_act = base_cond if loop_conds is None else loop_conds[iteration]

            h = self._run_block_gpu(h, layer_idx, step_idx, cos_b, sin_b, c_act, kv_cache, write_kv_range, mask_g)

        latent_out = h
        out = _ln_nobias_gpu(h, self._c_final_nw)
        if self.adaLN and base_cond is not None:
            f_mod = F.linear(base_cond, self._c_final_ada_w, self._c_final_ada_b)
            shift_f, scale_f = (f_mod.unsqueeze(1) if f_mod.ndim == 2 else f_mod).chunk(2, dim=-1)
            out = out * (1.0 + scale_f) + shift_f
        return out, latent_out

    @torch.no_grad()
    def forward_block_top1_entropy(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        cache: CudaBasilKVCache,
        *,
        latent: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[Any] = None,
        use_npu: Optional[bool] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lo = block_index * self.block_size
        sigma = -torch.log(alpha_batch.float().clamp(min=1e-12))
        out, lat_out = self.forward_backbone(
            xt_batch, pos_start=lo, sigma=sigma, latent=latent,
            kv_cache=cache, n_loops=n_loops, noise_generator=noise_generator,
        )
        orig_shape = out.shape
        logits = _linear_bf16_to_f32(out.reshape(-1, orig_shape[-1]), self._c_lm_head_w)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        top_p, top_i = probs.max(dim=-1)
        ent = (-(probs * torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)).clamp_min(0.0)
        os_ = orig_shape[:-1]
        return (
            top_i.to("cpu", torch.long).reshape(os_),
            top_p.to("cpu", torch.float32).reshape(os_),
            ent.to("cpu", torch.float32).reshape(os_),
            lat_out,
        )

    def release_gpu(self) -> None:
        self._cw.clear()
        self._c_qkv_w.clear()
        self._c_o_w.clear()
        self._c_mlp0_w.clear()
        self._c_mlp2_w.clear()
        self._c_emb = None
        self._c_lm_head_w = None
        torch.cuda.empty_cache()

    @torch.no_grad()
    def generate_with_think_cap(
        self,
        prompt_text: str,
        *,
        max_new_tokens: int,
        preset: str = "gated_of",
        n_loops: int = 4,
        think: bool = False,
        think_cap_ratio: Optional[float] = None,
        seed: int = 20261217,
    ) -> Tuple[str, BasilGenStats, Dict[str, Any]]:
        tok = self.tokenizer
        think_end_id = tok.ids["think_end"]
        stop_id = tok.stop_id

        if (not think) or (think_cap_ratio is None):
            pids = tok.build_prompt(prompt_text, reserve=max_new_tokens + 32, think=think, align_block=32)
            gen_ids, stats = self.generate_tokens(
                pids, mode=preset, max_new_tokens=max_new_tokens, n_loops=n_loops, seed=seed,
            )
            raw_with_sp = tok.decode(gen_ids, skip_special_tokens=False)
            closed_naturally = ("</think>" in raw_with_sp)
            if closed_naturally:
                ans_text = raw_with_sp.split("</think>", 1)[1].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            else:
                ans_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            return ans_text, stats, {
                "think_closed_naturally": closed_naturally,
                "think_force_closed": False,
                "phase1_tokens": len(gen_ids),
                "phase2_tokens": 0,
            }

        raw_cap = int(max_new_tokens * think_cap_ratio)
        think_budget = max(32, (raw_cap // 32) * 32)
        if think_budget >= max_new_tokens:
            think_budget = max(32, max_new_tokens - 32)
        ans_budget = max(32, max_new_tokens - think_budget)

        pids = tok.build_prompt(prompt_text, reserve=max_new_tokens + 64, think=True, align_block=32)
        t_start = time.perf_counter()
        g1, s1 = self.generate_tokens(
            pids, mode=preset, max_new_tokens=think_budget, n_loops=n_loops, seed=seed,
        )
        hit_stop = (stop_id in g1) or (tok.eos_id in g1)
        has_think_end = (think_end_id in g1)

        if hit_stop:
            raw_sp = tok.decode(g1, skip_special_tokens=False)
            ans_text = (
                raw_sp.split("</think>", 1)[1].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                if "</think>" in raw_sp
                else tok.decode(g1, skip_special_tokens=True).strip()
            )
            return ans_text, s1, {
                "think_closed_naturally": has_think_end,
                "think_force_closed": False,
                "phase1_tokens": len(g1),
                "phase2_tokens": 0,
            }

        if has_think_end:
            p2_tokens = pids + list(g1)
            force_closed = False
        else:
            p2_tokens = pids + list(g1) + [think_end_id] + tok.separator_ids
            force_closed = True

        rem = (-len(p2_tokens)) % 32
        if rem:
            p2_tokens = [tok.pad_id] * rem + p2_tokens

        g2, s2 = self.generate_tokens(
            p2_tokens, mode=preset, max_new_tokens=ans_budget, n_loops=n_loops, seed=seed + 100003,
        )
        comb = BasilGenStats(
            tokens=s1.tokens + s2.tokens,
            forward_passes=s1.forward_passes + s2.forward_passes,
            verify_iters=s1.verify_iters + s2.verify_iters,
            total_accepted=s1.total_accepted + s2.total_accepted,
            prefill_s=s1.prefill_s + s2.prefill_s,
            decode_s=s1.decode_s + s2.decode_s,
            elapsed_s=time.perf_counter() - t_start,
        )
        if force_closed:
            ans_text = tok.decode(g2, skip_special_tokens=True).strip()
        else:
            raw_sp = tok.decode(list(g1) + list(g2), skip_special_tokens=False)
            ans_text = (
                raw_sp.split("</think>", 1)[1].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                if "</think>" in raw_sp
                else tok.decode(g2, skip_special_tokens=True).strip()
            )
        return ans_text, comb, {
            "think_closed_naturally": has_think_end,
            "think_force_closed": force_closed,
            "phase1_tokens": len(g1),
            "phase2_tokens": len(g2),
        }


def _max_tokens_for_bench(bench: str, think: bool) -> int:
    if bench in ("ARC-Challenge", "MMLU-Pro-STEM", "GPQA-Diamond", "OpenBookQA-Closed", "OpenBookQA-Open"):
        return 128 if think else 32
    if bench == "boolean_repair":
        return 128 if think else 32
    if bench == "varchain":
        return 160 if think else 64
    if bench in ("GSM8K", "MATH-500"):
        return 256 if think else 256
    return 256 if think else 192


def _active_gflops(n_loops: int) -> float:
    steps = 2 + 5 * n_loops + 7
    return round(3.28 * (steps / 29.0), 2)


def run_arm(
    runner: FullCudaBasilRunner,
    arm_key: str,
    model_name: str,
    benches: Dict[str, List[Dict[str, Any]]],
    *,
    preset: str,
    n_loops: int,
    think: bool,
    think_cap_ratio: Optional[float],
    seed: int,
) -> Dict[str, Any]:
    t0_arm = time.perf_counter()
    print(f"\n=== Running {arm_key} (n_loops={n_loops}, think={think}, cap={think_cap_ratio}) ===", flush=True)
    bench_summaries: Dict[str, Any] = {}
    all_items: List[Dict[str, Any]] = []

    for bname in ALL_BENCHES:
        items = benches[bname]
        max_tok = _max_tokens_for_bench(bname, think)
        correct = trunc = rep_loops = think_auto = think_forced = tot_tok = 0
        tot_dec_s = 0.0
        tb0 = time.perf_counter()

        for idx, item in enumerate(items):
            prompt_str, _default_max = build_prompt(item, short_base_style=False)
            ans_text, stats, meta = runner.generate_with_think_cap(
                prompt_str,
                max_new_tokens=max_tok,
                preset=preset,
                n_loops=n_loops,
                think=think,
                think_cap_ratio=think_cap_ratio,
                seed=seed + idx,
            )
            sc = score_item(item, ans_text)
            ok = bool(sc["correct"])
            is_rep = bool(sc["repetition_loop"])
            is_trunc = (stats.tokens >= max_tok) and (not ok)
            correct += int(ok)
            trunc += int(is_trunc)
            rep_loops += int(is_rep)
            think_auto += int(meta["think_closed_naturally"])
            think_forced += int(meta["think_force_closed"])
            tot_tok += stats.tokens
            tot_dec_s += stats.decode_s

            all_items.append({
                "bench": bname,
                "suite": item["suite"],
                "id": item["id"],
                "gold": sc["gold"],
                "correct": ok,
                "pred": str(sc["pred"])[:160],
                "output": ans_text[:400],
                "gen_tokens": int(stats.tokens),
                "truncated": is_trunc,
                "repetition_loop": is_rep,
                "think_closed_naturally": bool(meta["think_closed_naturally"]),
                "think_force_closed": bool(meta["think_force_closed"]),
            })

        acc = round(correct / max(len(items), 1), 4)
        tps = round(tot_tok / max(tot_dec_s, 1e-6), 2)
        bench_summaries[bname] = {
            "n": len(items),
            "correct": correct,
            "accuracy": acc,
            "truncations": trunc,
            "repetition_loops": rep_loops,
            "think_closed_naturally": think_auto,
            "think_force_closed": think_forced,
            "mean_gen_tokens": round(tot_tok / max(len(items), 1), 1),
            "decode_tps": tps,
            "elapsed_s": round(time.perf_counter() - tb0, 2),
        }
        print(
            f"  [{arm_key}] {bname:18s}: {correct:2d}/{len(items)} ({acc*100:5.1f}%) | "
            f"trunc={trunc:2d} rep={rep_loops:2d} forced_close={think_forced:2d} | {tps:5.1f} tok/s",
            flush=True,
        )

    obqa_delta = round(
        bench_summaries["OpenBookQA-Open"]["accuracy"] - bench_summaries["OpenBookQA-Closed"]["accuracy"],
        4,
    )
    overall = round(float(np.mean([bench_summaries[b]["accuracy"] for b in ALL_BENCHES])), 4)
    print(f"==> [{arm_key}] OVERALL={overall*100:.1f}% | ΔOBQA={obqa_delta*100:+.1f}% | {time.perf_counter()-t0_arm:.1f}s", flush=True)
    return {
        "arm": arm_key,
        "model": model_name,
        "preset": preset,
        "n_loops": n_loops,
        "think": think,
        "think_cap_ratio": think_cap_ratio,
        "active_gflops_per_tok": _active_gflops(n_loops),
        "overall_accuracy": overall,
        "openbookqa_open_minus_closed": obqa_delta,
        "elapsed_s": round(time.perf_counter() - t0_arm, 2),
        "benchmarks": bench_summaries,
        "items": all_items,
    }


def evaluate_specialist_router(arms: Dict[str, Any]) -> Dict[str, Any]:
    by_arm_id = {ak: {(x["bench"], x["id"]): x for x in arm["items"]} for ak, arm in arms.items()}
    first_key = next(iter(arms))
    by_bench: Dict[str, List[Tuple[str, str]]] = {}
    for k in sorted(by_arm_id[first_key].keys()):
        by_bench.setdefault(k[0], []).append(k)

    cal_keys: List[Tuple[str, str]] = []
    ho_keys: List[Tuple[str, str]] = []
    for b, ks in sorted(by_bench.items()):
        mid = len(ks) // 2
        cal_keys.extend(ks[:mid])
        ho_keys.extend(ks[mid:])

    priori_policy = {}
    for b in ALL_BENCHES:
        if b in ("MBPP", "HumanEval"):
            priori_policy[b] = "basil_1b_tsd_gated_of_R1_nothink"
        elif b in ("GSM8K", "MATH-500", "varchain"):
            priori_policy[b] = "basil_1b_tsd_gated_of_R4_think_cap60"
        else:
            priori_policy[b] = "basil_1b_gated_of_R4_nothink"

    cal_policy = {}
    for b, ks in sorted(by_bench.items()):
        cks = ks[: len(ks) // 2]
        best_arm = max(
            arms.keys(),
            key=lambda ak: (
                sum(int(by_arm_id[ak][k]["correct"]) for k in cks),
                -arms[ak]["active_gflops_per_tok"],
            ),
        )
        cal_policy[b] = best_arm

    def _score_policy(ks: List[Tuple[str, str]], pol: Dict[str, str]) -> Dict[str, float]:
        hits = sum(int(by_arm_id[pol[k[0]]][k]["correct"]) for k in ks)
        gf = sum(arms[pol[k[0]]]["active_gflops_per_tok"] for k in ks)
        return {
            "accuracy": round(hits / max(len(ks), 1), 4),
            "mean_active_gflops_tok": round(gf / max(len(ks), 1), 2),
        }

    standalone_ho = {ak: _score_policy(ho_keys, {b: ak for b in ALL_BENCHES}) for ak in arms}
    oracle_ho = round(
        sum(int(any(by_arm_id[ak][k]["correct"] for ak in arms)) for k in ho_keys) / max(len(ho_keys), 1),
        4,
    )
    return {
        "calibration_n": len(cal_keys),
        "holdout_n": len(ho_keys),
        "priori_policy_by_bench": priori_policy,
        "calibrated_policy_by_bench": cal_policy,
        "holdout_standalone": standalone_ho,
        "holdout_priori_router": _score_policy(ho_keys, priori_policy),
        "holdout_calibrated_router": _score_policy(ho_keys, cal_policy),
        "holdout_oracle_upper_bound": oracle_ho,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=None, help="Override NPU_DELI_MODELS_DIR")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-per-bench", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    models_dir = args.models_dir or Path(os.environ["NPU_DELI_MODELS_DIR"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"Loading pinned 11-benchmark suite (n={args.n_per_bench}/bench, seed={args.seed})...", flush=True)
    benches = load_triad_suite(n_per_bench=args.n_per_bench, seed=args.seed)

    arms: Dict[str, Any] = {}

    r_base = FullCudaBasilRunner(models_dir / "basil-1b-npu", device="cuda")
    arms["basil_1b_gated_of_R4_nothink"] = run_arm(
        r_base, "basil_1b_gated_of_R4_nothink", "Basil-1B (Q4->BF16)", benches,
        preset="gated_of", n_loops=4, think=False, think_cap_ratio=None, seed=args.seed,
    )
    arms["basil_1b_gated_of_R4_think_cap60"] = run_arm(
        r_base, "basil_1b_gated_of_R4_think_cap60", "Basil-1B (Q4->BF16)", benches,
        preset="gated_of", n_loops=4, think=True, think_cap_ratio=0.60, seed=args.seed,
    )
    r_base.release_gpu()
    del r_base

    r_tsd = FullCudaBasilRunner(models_dir / "basil-1b-tsd-npu", device="cuda")
    arms["basil_1b_tsd_gated_of_R1_nothink"] = run_arm(
        r_tsd, "basil_1b_tsd_gated_of_R1_nothink", "Basil-1B-TSD (Q4->BF16)", benches,
        preset="gated_of", n_loops=1, think=False, think_cap_ratio=None, seed=args.seed,
    )
    arms["basil_1b_tsd_gated_of_R4_nothink"] = run_arm(
        r_tsd, "basil_1b_tsd_gated_of_R4_nothink", "Basil-1B-TSD (Q4->BF16)", benches,
        preset="gated_of", n_loops=4, think=False, think_cap_ratio=None, seed=args.seed,
    )
    arms["basil_1b_tsd_gated_of_R4_think_unbounded"] = run_arm(
        r_tsd, "basil_1b_tsd_gated_of_R4_think_unbounded", "Basil-1B-TSD (Q4->BF16)", benches,
        preset="gated_of", n_loops=4, think=True, think_cap_ratio=None, seed=args.seed,
    )
    arms["basil_1b_tsd_gated_of_R4_think_cap60"] = run_arm(
        r_tsd, "basil_1b_tsd_gated_of_R4_think_cap60", "Basil-1B-TSD (Q4->BF16)", benches,
        preset="gated_of", n_loops=4, think=True, think_cap_ratio=0.60, seed=args.seed,
    )
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    r_tsd.release_gpu()
    del r_tsd

    router_eval = evaluate_specialist_router(arms)

    payload = {
        "schema": "basil_gauntlet_02.results.v1",
        "hardware": f"NVIDIA RTX 5080 Laptop GPU BF16 (100%-CUDA exact Basil-NPU Q4->BF16, peak_vram={peak_vram_mib} MiB)",
        "n_per_bench": args.n_per_bench,
        "seed": args.seed,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": peak_vram_mib,
        "arms": arms,
        "specialist_router_eval": router_eval,
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    out_json = args.out_dir / "basil_gauntlet_02_results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = args.out_dir / "basil_gauntlet_02_table.csv"
    fields = ["arm", "n_loops", "think", "think_cap_ratio", "active_gflops_per_tok", "overall_accuracy", "openbookqa_delta"] + ALL_BENCHES
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for ak, a in arms.items():
            row = {
                "arm": ak,
                "n_loops": a["n_loops"],
                "think": a["think"],
                "think_cap_ratio": a["think_cap_ratio"],
                "active_gflops_per_tok": a["active_gflops_per_tok"],
                "overall_accuracy": a["overall_accuracy"],
                "openbookqa_delta": a["openbookqa_open_minus_closed"],
            }
            for b in ALL_BENCHES:
                row[b] = a["benchmarks"][b]["accuracy"]
            w.writerow(row)

    lines = [
        f"# BASIL-GAUNTLET-02: Think-Budget Cap & Specialist Router (`n={args.n_per_bench}`/bench, `N={args.n_per_bench*len(ALL_BENCHES)}` items/arm)",
        "",
        f"Hardware: RTX 5080 BF16 (`peak_vram={peak_vram_mib} MiB`, exact Q4->BF16 `basil-1b-npu` / `basil-1b-tsd-npu` weights), pinned seed `{args.seed}`, `\\$0.00` API spend.",
        "",
        "| Arm | R | Think | Active GF/tok | GSM8K | MATH-500 | MBPP | HumanEval | ARC-C | MMLU-Pro | GPQA-D | OBQA-C | OBQA-O | ΔOBQA | varchain | bool | Overall |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ak, a in arms.items():
        bm = a["benchmarks"]
        th = "cap60" if a["think_cap_ratio"] else ("unbounded" if a["think"] else "no")
        lines.append(
            f"| `{ak}` | {a['n_loops']} | {th} | {a['active_gflops_per_tok']:.2f} | "
            + " | ".join(f"{bm[b]['accuracy']*100:.1f}%" for b in ALL_BENCHES[:9])
            + f" | {a['openbookqa_open_minus_closed']*100:+.1f}% | "
            + " | ".join(f"{bm[b]['accuracy']*100:.1f}%" for b in ALL_BENCHES[9:])
            + f" | **{a['overall_accuracy']*100:.1f}%** |"
        )
    pr = router_eval["holdout_priori_router"]
    cr = router_eval["holdout_calibrated_router"]
    best_sa = max(router_eval["holdout_standalone"].items(), key=lambda x: x[1]["accuracy"])
    lines.extend([
        "",
        f"## Strict 50/50 Held-Out Basil Specialist Router (`N={router_eval['holdout_n']}`)",
        "",
        f"- **Best Standalone Arm (`{best_sa[0]}`):** `{best_sa[1]['accuracy']*100:.1f}%` (`{best_sa[1]['mean_active_gflops_tok']}` GF/tok)",
        f"- **Priori Specialist Router (`code->TSD-R1`, `math/varchain->TSD-R4-cap60`, `general->Basil-1B-R4`):** **`{pr['accuracy']*100:.1f}%`** (`{pr['mean_active_gflops_tok']}` GF/tok)",
        f"- **Calibrated Specialist Router (fit on cal `N={router_eval['calibration_n']}`):** **`{cr['accuracy']*100:.1f}%`** (`{cr['mean_active_gflops_tok']}` GF/tok)",
        f"- **Basil 6-Arm Oracle Upper Bound:** `{router_eval['holdout_oracle_upper_bound']*100:.1f}%`",
    ])
    (args.out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\nSaved {out_json} | sha256={payload['sha256'][:16]} | "
        f"priori_router={pr['accuracy']*100:.1f}% cal_router={cr['accuracy']*100:.1f}% (best_sa={best_sa[1]['accuracy']*100:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
