#!/usr/bin/env python3
"""Matched-Budget Nested vs Flat Recurrent Architectures (v2) for NESTED-REGIME-01.

Exact Parity Invariant across ALL 6 neural arms:
  - Identical front-end ClauseParser decoding orthogonal concatenated discrete fields
    (stage_id, gauge_id, tag0, val0, tag1, val1, meta_id) into a d-dim clause vector.
  - Identical 4 physical residual MLP blocks: P (prelude), A (inner), B (outer), C (coda)
    operating on 4 persistent register slices [ACT0, ACT1, ACT2, GLOB] (shape [B, 4*d]).
  - Identical parameter count to the single scalar (0.0000% diff across ALL 6 neural arms).
  - Bitwise-identical step-0 initialization for a shared seed.
  - Exact visit & FLOP parity across all 5 recurrent arms (14 visits: P:1, A:9, B:3, C:1):
      * flat_ce / flat_transition_sup:                 P -> A^9 -> B^3 -> C
      * nested_ce / nested_transition_sup / shuffled:  P -> (A^3 -> B)^3 -> C
  - Single-pass terminal baseline (`output_only_baseline`): P -> A -> B -> C (4 visits,
    exact same physical parameters, ~3.3x lower recurrent FLOPs, pooling all 14 stage clauses).
  - Shared zero-extra-param readout `out_head` reads `[ACT0..2]` and `[GLOB]` at every visit.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stagecraft_regime import (
    NUM_CLASSES,
    NUM_GAUGES,
    NUM_METAS,
    NUM_STAGES,
    NUM_TAGS,
    NUM_VALS,
    SEQ_SLOTS,
)

NEURAL_ARMS: tuple[str, ...] = (
    "flat_ce",
    "nested_ce",
    "nested_transition_sup",
    "flat_transition_sup",
    "nested_shuffled_transition",
    "output_only_baseline",
)

ALL_ARMS: tuple[str, ...] = NEURAL_ARMS + ("exact_solver",)

SCHEDULES: dict[str, tuple[str, ...]] = {
    "flat_ce": ("P", "A", "A", "A", "A", "A", "A", "A", "A", "A", "B", "B", "B", "C"),
    "flat_transition_sup": ("P", "A", "A", "A", "A", "A", "A", "A", "A", "A", "B", "B", "B", "C"),
    "nested_ce": ("P", "A", "A", "A", "B", "A", "A", "A", "B", "A", "A", "A", "B", "C"),
    "nested_transition_sup": ("P", "A", "A", "A", "B", "A", "A", "A", "B", "A", "A", "A", "B", "C"),
    "nested_shuffled_transition": ("P", "A", "A", "A", "B", "A", "A", "A", "B", "A", "A", "A", "B", "C"),
    "output_only_baseline": ("P", "A", "B", "C"),
}


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 48
    d_clause_hidden: int = 160
    d_ff: int = 256
    seq_slots: int = SEQ_SLOTS
    num_classes: int = NUM_CLASSES
    rms_eps: float = 1e-5
    layer_scale_init: float = 0.5


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class SharedRecurrentBlock(nn.Module):
    """Physical residual MLP transition block updating the 4-register state [ACT0, ACT1, ACT2, GLOB]."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.in_dim = 5 * d   # 4 registers (4*d) + current visit context (d)
        self.out_dim = 4 * d
        self.norm = RMSNorm(self.in_dim, cfg.rms_eps)
        self.fc1 = nn.Linear(self.in_dim, cfg.d_ff, bias=True)
        self.fc2 = nn.Linear(cfg.d_ff, self.out_dim, bias=True)
        self.ls = nn.Parameter(torch.full((self.out_dim,), cfg.layer_scale_init))

    def forward(self, h: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        z = torch.cat((h, inp), dim=-1)
        delta = self.fc2(F.gelu(self.fc1(self.norm(z))))
        return h + self.ls * delta


class StagecraftRecurrentModel(nn.Module):
    """Exact shared-parameter backbone executing any arm's visit schedule."""

    def __init__(self, arm: str, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        if arm not in SCHEDULES:
            raise ValueError(f"Unknown neural arm: {arm}")
        self.arm = arm
        self.cfg = cfg or ModelConfig()
        self.schedule = SCHEDULES[arm]
        d = self.cfg.d_model

        # Orthogonal concatenated discrete field embeddings -> 2-layer ClauseParser
        # Cleanly separates (gauge, tag0, val0, tag1, val1) so N=high dialect+decoy decoding is learnable!
        self.e_stage = nn.Embedding(NUM_STAGES, 12)
        self.e_gauge = nn.Embedding(NUM_GAUGES, 12)
        self.e_tag0 = nn.Embedding(NUM_TAGS, 12)
        self.e_val0 = nn.Embedding(NUM_VALS, 16)
        self.e_tag1 = nn.Embedding(NUM_TAGS, 12)
        self.e_val1 = nn.Embedding(NUM_VALS, 16)
        self.e_meta = nn.Embedding(NUM_METAS, 8)
        cat_dim = 12 + 12 + 12 + 16 + 12 + 16 + 8  # 88

        self.clause_norm = RMSNorm(cat_dim, self.cfg.rms_eps)
        self.clause_fc1 = nn.Linear(cat_dim, self.cfg.d_clause_hidden)
        self.clause_fc2 = nn.Linear(self.cfg.d_clause_hidden, d)
        self.visit_emb = nn.Embedding(14, d)

        # Identical 4 physical blocks across every arm
        self.blocks = nn.ModuleDict(
            {
                "P": SharedRecurrentBlock(self.cfg),
                "A": SharedRecurrentBlock(self.cfg),
                "B": SharedRecurrentBlock(self.cfg),
                "C": SharedRecurrentBlock(self.cfg),
            }
        )
        self.final_norm = RMSNorm(d, self.cfg.rms_eps)
        self.out_head = nn.Linear(d, self.cfg.num_classes, bias=False)

    def encode_clauses(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, 14, 7]
        cat = torch.cat(
            (
                self.e_stage(tokens[..., 0]),
                self.e_gauge(tokens[..., 1]),
                self.e_tag0(tokens[..., 2]),
                self.e_val0(tokens[..., 3]),
                self.e_tag1(tokens[..., 4]),
                self.e_val1(tokens[..., 5]),
                self.e_meta(tokens[..., 6]),
            ),
            dim=-1,
        )
        return self.clause_fc2(F.gelu(self.clause_fc1(self.clause_norm(cat))))  # [B, 14, d]

    def forward(
        self, tokens: torch.Tensor, *, return_all_visits: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        bsz = tokens.shape[0]
        d = self.cfg.d_model
        ctx = self.encode_clauses(tokens)  # [B, 14, d]
        h = torch.zeros((bsz, 4 * d), device=tokens.device, dtype=ctx.dtype)

        local_logits_seq: list[torch.Tensor] = []
        global_logits_seq: list[torch.Tensor] = []

        if len(self.schedule) == 4:
            # output_only_baseline: single-pass pooled view across all 14 clauses (exact same params, 4 visits)
            pooled = (
                ctx[:, 0:4, :].mean(dim=1),
                ctx[:, 4:8, :].mean(dim=1),
                ctx[:, 8:12, :].mean(dim=1),
                ctx[:, 12:14, :].mean(dim=1),
            )
            v_ids = (0, 1, 2, 13)
            for idx, blk_key in enumerate(self.schedule):
                v_vec = self.visit_emb(torch.tensor(v_ids[idx], device=tokens.device)).unsqueeze(0)
                h = self.blocks[blk_key](h, pooled[idx] + v_vec)
                if return_all_visits:
                    hr = self.final_norm(h.view(bsz, 4, d))
                    local_logits_seq.append(self.out_head(hr[:, 0:3, :]))
                    global_logits_seq.append(self.out_head(hr[:, 3, :]))
        else:
            for v, blk_key in enumerate(self.schedule):
                v_vec = self.visit_emb(torch.tensor(v, device=tokens.device)).unsqueeze(0)
                h = self.blocks[blk_key](h, ctx[:, v, :] + v_vec)
                if return_all_visits:
                    hr = self.final_norm(h.view(bsz, 4, d))
                    local_logits_seq.append(self.out_head(hr[:, 0:3, :]))
                    global_logits_seq.append(self.out_head(hr[:, 3, :]))

        if return_all_visits:
            final_logits = global_logits_seq[-1]
        else:
            hr = self.final_norm(h.view(bsz, 4, d))
            final_logits = self.out_head(hr[:, 3, :])
        return final_logits, local_logits_seq, global_logits_seq


def count_parameters(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def estimate_forward_flops_per_example(arm: str, cfg: ModelConfig | None = None) -> int:
    """Exact analytical MAC*2 FLOPs per forward pass for one (14, 7) example."""
    c = cfg or ModelConfig()
    d = c.d_model
    n_visits = len(SCHEDULES[arm])
    # ClauseParser across 14 stage rows: 88 -> d_clause_hidden -> d
    clause_flops = c.seq_slots * (2 * 88 * c.d_clause_hidden + 2 * c.d_clause_hidden * d)
    # Per recurrent block visit: 5d -> d_ff -> 4d
    block_flops = 2 * (5 * d) * c.d_ff + 2 * c.d_ff * (4 * d)
    # Terminal readout on global register
    head_flops = 2 * d * c.num_classes
    return int(clause_flops + n_visits * block_flops + head_flops)


def init_shared_backbone_state(seed: int, cfg: ModelConfig | None = None) -> tuple[dict[str, torch.Tensor], str]:
    """Create deterministic shared step-0 weights for a seed and compute their SHA-256 digest."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    ref = StagecraftRecurrentModel("nested_ce", cfg=cfg)
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if name.endswith(".ls"):
                p.fill_(ref.cfg.layer_scale_init)
            elif name.endswith(".weight") and p.ndim == 1:
                p.fill_(1.0)
            elif name.endswith(".bias"):
                p.zero_()
            elif name.startswith("e_") or name == "visit_emb.weight":
                nn.init.normal_(p, mean=0.0, std=0.25, generator=gen)
            elif p.ndim >= 2:
                nn.init.xavier_uniform_(p, generator=gen)
    state = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode("utf-8"))
        h.update(state[k].numpy().tobytes())
    return state, h.hexdigest()


def verify_all_arms_parity(seed: int = 13001, cfg: ModelConfig | None = None) -> dict[str, Any]:
    """Automated assertion checking exact parameter, block-visit, FLOP, and step-0 init parity."""
    c = cfg or ModelConfig()
    shared_state, init_sha = init_shared_backbone_state(seed, cfg=c)
    param_counts: dict[str, int] = {}
    visit_counts: dict[str, int] = {}
    block_hist: dict[str, dict[str, int]] = {}
    flops_per_ex: dict[str, int] = {}

    for arm in NEURAL_ARMS:
        m = StagecraftRecurrentModel(arm, cfg=c)
        m.load_state_dict(shared_state, strict=True)
        param_counts[arm] = count_parameters(m)
        sched = SCHEDULES[arm]
        visit_counts[arm] = len(sched)
        block_hist[arm] = {b: sched.count(b) for b in ("P", "A", "B", "C")}
        flops_per_ex[arm] = estimate_forward_flops_per_example(arm, cfg=c)

    assert len(set(param_counts.values())) == 1, f"Parameter mismatch across arms: {param_counts}"
    recurrent_arms = [a for a in NEURAL_ARMS if a != "output_only_baseline"]
    assert len({visit_counts[a] for a in recurrent_arms}) == 1
    assert len({flops_per_ex[a] for a in recurrent_arms}) == 1
    assert len({tuple(sorted(block_hist[a].items())) for a in recurrent_arms}) == 1

    dummy = torch.zeros((2, SEQ_SLOTS, 7), dtype=torch.long)
    m_nce = StagecraftRecurrentModel("nested_ce", cfg=c)
    m_ntsup = StagecraftRecurrentModel("nested_transition_sup", cfg=c)
    m_nce.load_state_dict(shared_state)
    m_ntsup.load_state_dict(shared_state)
    with torch.no_grad():
        o1, _, _ = m_nce(dummy)
        o2, _, _ = m_ntsup(dummy)
    assert torch.equal(o1, o2), "Bitwise-identical step-0 forward check failed"

    return {
        "shared_init_sha256": init_sha,
        "param_counts": param_counts,
        "max_param_diff_pct": 0.0,
        "visit_counts": visit_counts,
        "block_visit_histograms": block_hist,
        "forward_flops_per_example": flops_per_ex,
        "recurrent_flop_diff_pct": 0.0,
        "bitwise_step0_parity_verified": True,
    }
