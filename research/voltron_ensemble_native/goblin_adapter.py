"""Native 14-block Aleph (DataGoblin) PyTorch inference & recurrence-intervention adapter."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

ALEPH_RMS_EPS = 1.1920928955078125e-7


def rotary_interleaved(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    k = x.shape[-1]
    freq = base ** (-torch.arange(0, k, 2, device=x.device, dtype=torch.float32) / k)
    phase = positions.float()[:, :, None] * freq
    c = phase.cos().to(x.dtype)[:, None]
    s = phase.sin().to(x.dtype)[:, None]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class AlephBlock(nn.Module):
    def __init__(self, d: int = 2048, heads: int = 16, kv: int = 4, ff: int = 8192, eps: float = ALEPH_RMS_EPS):
        super().__init__()
        self.h, self.kv, self.k = heads, kv, d // heads
        self.n1 = nn.RMSNorm(d, eps=eps)
        self.n2 = nn.RMSNorm(d, eps=eps)
        self.q = nn.Linear(d, d, bias=False)
        self.kp = nn.Linear(d, kv * self.k, bias=False)
        self.v = nn.Linear(d, kv * self.k, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.gate = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, t, d = x.shape
        if positions is None:
            positions = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
        z = self.n1(x)
        q = rotary_interleaved(self.q(z).view(b, t, self.h, self.k).transpose(1, 2), positions)
        k = rotary_interleaved(self.kp(z).view(b, t, self.kv, self.k).transpose(1, 2), positions)
        v = self.v(z).view(b, t, self.kv, self.k).transpose(1, 2)
        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            new_cache = {"k": k, "v": v}
            k_rep = k.repeat_interleave(self.h // self.kv, dim=1)
            v_rep = v.repeat_interleave(self.h // self.kv, dim=1)
            attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(t > 1 and "k" not in kv_cache))
            x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
            z = self.n2(x)
            return x + self.down(F.silu(self.gate(z)) * self.up(z)), new_cache
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = v.repeat_interleave(self.h // self.kv, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
        z = self.n2(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))


class NativeAlephModel(nn.Module):
    """14-block looped Aleph model supporting configurable recurrence passes `r` and state hooks."""

    def __init__(self, width: int = 2048, vocab: int = 49152, heads: int = 16, kv: int = 4, shell_ff: int = 8192, core_ff: int = 8960):
        super().__init__()
        self.width = width
        self.vocab = vocab
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            AlephBlock(width, heads, kv, core_ff if 1 <= i <= 10 else shell_ff) for i in range(14)
        )
        self.norm = nn.RMSNorm(width, eps=ALEPH_RMS_EPS)

    @staticmethod
    def schedule(r: int = 2, s: int = 1) -> list[int]:
        return [0] + list(range(1, 11)) * r + [11, 12] * s + [13]

    def forward_with_trace(
        self,
        input_ids: torch.Tensor,
        r: int = 2,
        s: int = 1,
        capture_visits: set[int] | None = None,
        interventions: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        b, t = input_ids.shape
        positions = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, -1)
        x = self.embed(input_ids)
        word = self.schedule(r=r, s=s)
        traces: dict[int, torch.Tensor] = {}
        for visit_idx, phys in enumerate(word):
            if interventions and visit_idx in interventions:
                x = interventions[visit_idx](x)
            if capture_visits is not None and visit_idx in capture_visits:
                traces[visit_idx] = x.detach()
            x = self.blocks[phys](x, positions=positions)
        if interventions and len(word) in interventions:
            x = interventions[len(word)](x)
        if capture_visits is not None and len(word) in capture_visits:
            traces[len(word)] = x.detach()
        logits = F.linear(self.norm(x), self.embed.weight)
        return logits, traces

    def forward(self, input_ids: torch.Tensor, r: int = 2, s: int = 1) -> torch.Tensor:
        logits, _ = self.forward_with_trace(input_ids, r=r, s=s)
        return logits

    @torch.inference_mode()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        r: int = 2,
        s: int = 1,
        eos_token_id: int | None = 0,
        temperature: float = 0.0,
        seed: int = 0,
        interventions: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        cur = input_ids
        g = torch.Generator(device=input_ids.device).manual_seed(seed) if temperature > 0 else None
        if use_kv_cache and input_ids.shape[1] + max_new_tokens <= 2048:
            word = self.schedule(r=r, s=s)
            kv: list[dict[str, torch.Tensor]] = [{} for _ in word]
            pos0 = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand(input_ids.shape[0], -1)
            x = self.embed(input_ids)
            for v_i, phys in enumerate(word):
                if interventions and v_i in interventions:
                    x = interventions[v_i](x)
                x, kv[v_i] = self.blocks[phys](x, positions=pos0, kv_cache=kv[v_i])
            if interventions and len(word) in interventions:
                x = interventions[len(word)](x)
            logits = F.linear(self.norm(x), self.embed.weight)
            offset = input_ids.shape[1]
            for _ in range(max_new_tokens):
                last = logits[:, -1, :].float()
                nxt = last.argmax(dim=-1, keepdim=True) if temperature <= 0.0 else torch.multinomial(F.softmax(last / temperature, dim=-1), num_samples=1, generator=g)
                cur = torch.cat([cur, nxt], dim=1)
                if eos_token_id is not None and int(nxt.item()) == eos_token_id:
                    break
                pos_t = torch.full((input_ids.shape[0], 1), offset, device=input_ids.device, dtype=torch.long)
                x = self.embed(nxt)
                for v_i, phys in enumerate(word):
                    x, kv[v_i] = self.blocks[phys](x, positions=pos_t, kv_cache=kv[v_i])
                logits = F.linear(self.norm(x), self.embed.weight)
                offset += 1
            return cur

        for _ in range(max_new_tokens):
            ctx = cur[:, -2048:] if cur.shape[1] > 2048 else cur
            logits, _ = self.forward_with_trace(ctx, r=r, s=s, interventions=interventions)
            last = logits[:, -1, :].float()
            if temperature <= 0.0:
                nxt = last.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(last / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=g)
            cur = torch.cat([cur, nxt], dim=1)
            if eos_token_id is not None and int(nxt.item()) == eos_token_id:
                break
        return cur


def load_native_aleph(
    weights_path: str | Path,
    tokenizer_dir: str | Path = r"C:\Users\patri\aleph-100m-export\llama24",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    model = NativeAlephModel()
    sd = load_file(str(weights_path))
    converted = {k: v.to(dtype) for k, v in sd.items()}
    model.load_state_dict(converted, strict=True)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer
