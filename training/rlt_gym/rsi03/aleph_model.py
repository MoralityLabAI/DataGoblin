"""Pure-PyTorch Aleph 1B looped-transformer with LoRA adapters and intermediate state capture."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AlephConfig:
    width: int = 2048
    vocab: int = 49152
    heads: int = 16
    kv: int = 4
    core_ff: int = 8960
    shell_ff: int = 8192
    num_physical_blocks: int = 14
    core_start: int = 1
    core_end: int = 11
    context: int = 2048

    def block_ff(self, idx: int) -> int:
        return self.core_ff if self.core_start <= idx < self.core_end else self.shell_ff

    @classmethod
    def tiny(cls) -> AlephConfig:
        """Small config for fast deterministic unit tests."""
        return cls(width=32, vocab=128, heads=4, kv=2, core_ff=48, shell_ff=40,
                   num_physical_blocks=4, core_start=1, core_end=3, context=128)


def make_schedule(cfg: AlephConfig, reasoning: int = 2, answer: int = 1) -> tuple[int, ...]:
    prelude = tuple(range(0, cfg.core_start))
    core = tuple(range(cfg.core_start, cfg.core_end))
    coda = tuple(range(cfg.core_end, cfg.num_physical_blocks))
    if cfg.num_physical_blocks == 14 and cfg.core_start == 1 and cfg.core_end == 11:
        return (0, *(core * reasoning), *((11, 12) * answer), 13)
    return (*prelude, *(core * reasoning), *(coda * answer))


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1.1920929e-07):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class LoRALinear(nn.Module):
    """Frozen linear base + trainable FP32 low-rank adapter (B=0 init -> exact base parity)."""

    def __init__(self, in_f: int, out_f: int, rank: int = 0, alpha: float = 8.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f), requires_grad=False)
        nn.init.normal_(self.weight, std=0.02)
        self.rank = rank
        self.scale = alpha / rank if rank > 0 else 0.0
        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight)
        if self.rank > 0:
            xf = x.float()
            delta = F.linear(F.linear(xf, self.lora_a), self.lora_b) * self.scale
            out = out + delta.to(out.dtype)
        return out


def _rotary_table(head_dim: int, length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 10000.0 ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    pos = torch.arange(length, device=device, dtype=torch.float32)
    ang = pos[:, None] * inv[None, :]
    return ang.cos()[None, None], ang.sin()[None, None]


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    even, odd = xf[..., 0::2], xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out.to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: AlephConfig, ff: int, lora_rank: int = 0, lora_alpha: float = 8.0):
        super().__init__()
        d = cfg.width
        hd = d // cfg.heads
        self.heads, self.kv, self.hd = cfg.heads, cfg.kv, hd
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.q = LoRALinear(d, d, lora_rank, lora_alpha)
        self.kp = LoRALinear(d, cfg.kv * hd, lora_rank, lora_alpha)
        self.v = LoRALinear(d, cfg.kv * hd, lora_rank, lora_alpha)
        self.o = LoRALinear(d, d, lora_rank, lora_alpha)
        self.up = LoRALinear(d, ff, 0)
        self.gate = LoRALinear(d, ff, 0)
        self.down = LoRALinear(ff, d, 0)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, d = x.shape
        h = self.n1(x)
        q = self.q(h).view(bsz, seq, self.heads, self.hd).transpose(1, 2)
        k = self.kp(h).view(bsz, seq, self.kv, self.hd).transpose(1, 2)
        v = self.v(h).view(bsz, seq, self.kv, self.hd).transpose(1, 2)
        q = _rope(q, cos, sin)
        k = _rope(k, cos, sin)
        rep = self.heads // self.kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(attn.transpose(1, 2).contiguous().view(bsz, seq, d))
        h2 = self.n2(x)
        return x + self.down(F.silu(self.gate(h2)) * self.up(h2))


class AlephLoRA(nn.Module):
    """Weight-tied looped transformer with LoRA on core blocks."""

    def __init__(self, cfg: AlephConfig, lora_rank: int = 4, lora_alpha: float = 8.0):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.norm = RMSNorm(cfg.width)
        self.blocks = nn.ModuleList([
            Block(cfg, cfg.block_ff(i),
                  lora_rank if cfg.core_start <= i < cfg.core_end else 0, lora_alpha)
            for i in range(cfg.num_physical_blocks)
        ])

        for n, p in self.named_parameters():
            if "lora_" not in n:
                p.requires_grad_(False)

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if "lora_" in n]

    def reset_lora(self, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        for m in self.modules():
            if isinstance(m, LoRALinear) and m.rank > 0:
                nn.init.kaiming_uniform_(m.lora_a, a=math.sqrt(5), generator=g)
                nn.init.zeros_(m.lora_b)

    def forward(self, ids: torch.Tensor, schedule: tuple[int, ...],
                capture_states: bool = False) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embed(ids)
        cos, sin = _rotary_table(self.cfg.width // self.cfg.heads, ids.shape[1], ids.device)
        states: list[torch.Tensor] = []
        for idx in schedule:
            x = self.blocks[idx](x, cos, sin)
            if capture_states:
                states.append(x[:, -1, :].detach().float())
        logits = F.linear(self.norm(x), self.embed.weight)
        return logits, states


def load_aleph_bf16(weights_path: Path, cfg: AlephConfig | None = None,
                    lora_rank: int = 4, lora_alpha: float = 8.0) -> AlephLoRA:
    """Load safetensors into bfloat16 base with FP32 LoRA adapters without duplicating 4GB FP32 weights."""
    cfg = cfg or AlephConfig()
    with torch.device("meta"):
        model = AlephLoRA(cfg, lora_rank=lora_rank, lora_alpha=lora_alpha)
    tensors = {}
    with safe_open(str(weights_path), framework="pt") as f:
        for k in list(f.keys()):
            tensors[k] = f.get_tensor(k).to(torch.bfloat16)
    # Materialize parameters on CPU
    model.to_empty(device="cpu")
    for name, param in model.named_parameters():
        if name in tensors:
            param.data = tensors[name]
            param.requires_grad_(False)
    model.reset_lora(0)
    return model
