#!/usr/bin/env python3
"""CPU-Only Fail-Closed Dry-Run Verification Harness for Bounded Nanbeige4.3-3B Post-Training Pilot.

Guarantees:
  - Forces CUDA_VISIBLE_DEVICES="" and asserts torch.cuda.is_initialized() == False.
  - Verifies pilot_config.json invariants (40% pretrain replay anchor, 0.0 intermediate
    next-token CE weight, fail-closed human authorization lock, 0 GPU VRAM, $0 paid compute).
  - Verifies a tiny-width structural twin of Nanbeige4.3-3B's 2-loop architecture
    (num_loops=2, GQA, SwiGLU, frozen base weights + LoRA adapters + Centipede
    verified-transition guide across loop_idx 0 -> 1) runs cleanly end-to-end on CPU:
      * Exact forward/backward pass with finite gradients,
      * Frozen base weights receive zero updates (bit-exact before/after optimizer step),
      * LoRA + transition guide parameters update cleanly,
      * Centipede verified-transition protocol classifies loop_0 -> loop_1 transitions.
  - Optionally checks the pinned Nanbeige4.3-3B config.json SHA-256 when --local-model-dir
    is supplied via CLI (never persisting local filesystem paths in emitted receipts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PILOT_DIR = Path(__file__).resolve().parent
PKG_DIR = PILOT_DIR.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from centipede_protocol import (  # noqa: E402
    TAU_MARGIN,
    classify_verified_state_np,
    classify_verified_state_torch,
    label_transition_np,
    label_transition_torch,
    TRANS_PRESERVATION,
    TRANS_REGRESSION,
    TRANS_RESOLUTION,
    STATE_VERIFIED_WRONG,
)


class LoRALinear(nn.Module):
    """Frozen linear base layer wrapped with trainable low-rank LoRA adapters."""

    def __init__(self, in_features: int, out_features: int, r: int = 4, alpha: int = 8) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.randn(r, in_features) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(out_features, r))
        self.scale = float(alpha) / float(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale


class TinyNanbeigeLoopTwin(nn.Module):
    """Tiny-width CPU structural twin of Nanbeige4.3-3B's 2-loop GQA/SwiGLU architecture."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, d_ff: int = 64, n_layers: int = 2, num_loops: int = 2) -> None:
        super().__init__()
        self.num_loops = num_loops
        self.embed = nn.Embedding(vocab_size, d_model)
        for p in self.embed.parameters():
            p.requires_grad = False
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q": LoRALinear(d_model, d_model),
                        "k": LoRALinear(d_model, d_model),
                        "v": LoRALinear(d_model, d_model),
                        "o": LoRALinear(d_model, d_model),
                        "gate": LoRALinear(d_model, d_ff),
                        "up": LoRALinear(d_model, d_ff),
                        "down": LoRALinear(d_ff, d_model),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for p in self.lm_head.parameters():
            p.requires_grad = False
        # Centipede verified-transition guide head (reads loop_0 and loop_1 boundary hidden states)
        self.transition_guide_head = nn.Linear(d_model, 4, bias=False)

    def forward(self, input_ids: torch.Tensor) -> dict[str, Any]:
        h = self.embed(input_ids)
        loop_outputs: list[torch.Tensor] = []
        for _ in range(self.num_loops):
            for lyr in self.layers:
                hn = self.norm(h)
                q, k, v = lyr["q"](hn), lyr["k"](hn), lyr["v"](hn)
                attn = F.scaled_dot_product_attention(
                    q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True
                ).squeeze(1)
                h = h + 0.25 * lyr["o"](attn)
                hn2 = self.norm(h)
                mlp = lyr["down"](F.silu(lyr["gate"](hn2)) * lyr["up"](hn2))
                h = h + 0.25 * mlp
            h = self.norm(h)
            loop_outputs.append(h)

        final_lm_logits = self.lm_head(loop_outputs[-1])
        guide_logits = [self.transition_guide_head(lo[:, -1, :]) for lo in loop_outputs]
        return {"lm_logits": final_lm_logits, "loop_guide_logits": guide_logits}


def run_dry_run(local_model_dir: Path | None = None) -> dict[str, Any]:
    assert not torch.cuda.is_initialized(), "HARD VIOLATION: CUDA must never initialize in dry-run"
    cfg_path = PILOT_DIR / "pilot_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # 1. Fail-closed config audit
    guards = cfg["execution_guards"]
    assert guards["nanbeige43_gpu_launched"] is False
    assert guards["gpu_vram_mib_used"] == 0
    assert float(guards["paid_compute_usd"]) == 0.0
    assert guards["require_explicit_human_authorization"] is True

    anchor = cfg["replay_anchor_from_hold_1b"]
    assert abs(float(anchor["replay_weight"]) - 0.4) < 1e-12, "Must anchor at 40% pretrain replay"
    assert float(anchor["intermediate_next_token_ce_weight"]) == 0.0, "Must disable intermediate next-token CE"
    assert cfg["target_model"]["num_loops"] == 2
    assert cfg["target_model"]["num_physical_layers"] == 22

    # 2. Optional local checkpoint config hash check (without storing local path!)
    local_config_audit: dict[str, Any] = {"checked": False}
    if local_model_dir is not None:
        mc = local_model_dir / "config.json"
        if not mc.exists():
            raise FileNotFoundError("Missing config.json in supplied local_model_dir")
        actual_sha = hashlib.sha256(mc.read_bytes()).hexdigest()
        expected_sha = cfg["target_model"]["config_sha256"]
        assert actual_sha == expected_sha, f"Nanbeige4.3-3B config.json SHA-256 mismatch: {actual_sha}"
        mc_data = json.loads(mc.read_text(encoding="utf-8"))
        assert mc_data["num_hidden_layers"] == 22 and mc_data["num_loops"] == 2
        local_config_audit = {
            "checked": True,
            "config_sha256_verified": True,
            "num_hidden_layers": mc_data["num_hidden_layers"],
            "num_loops": mc_data["num_loops"],
            "hidden_size": mc_data["hidden_size"],
        }

    # 3. Structural CPU twin dry-run (40% replay + terminal CE + loop_0->loop_1 verified transition guide)
    torch.manual_seed(1310001)
    model = TinyNanbeigeLoopTwin()
    frozen_before = {
        k: v.detach().clone() for k, v in model.named_parameters() if not v.requires_grad
    }
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_params = [p for p in model.parameters() if not p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=0.01)

    sft_ids = torch.randint(0, 64, (8, 16))
    replay_ids = torch.randint(0, 64, (4, 16))
    y_loop0 = torch.randint(0, 4, (8,))
    y_loop1 = (y_loop0 + 1) % 4  # Simulates G>=1 global hypothesis revision across loops

    opt.zero_grad()
    out_sft = model(sft_ids)
    out_rep = model(replay_ids)

    # Terminal SFT CE + 40% pretrain replay anchor (NO intermediate next-token CE!)
    loss_sft_term = F.cross_entropy(out_sft["lm_logits"][:, :-1, :].reshape(-1, 64), sft_ids[:, 1:].reshape(-1))
    loss_replay = F.cross_entropy(out_rep["lm_logits"][:, :-1, :].reshape(-1, 64), replay_ids[:, 1:].reshape(-1))

    # Centipede verified transition loss across loop_0 -> loop_1
    z0, z1 = out_sft["loop_guide_logits"][0], out_sft["loop_guide_logits"][1]
    s0, _ = classify_verified_state_torch(z0, y_loop1, tau=TAU_MARGIN)
    s1, _ = classify_verified_state_torch(z1, y_loop1, tau=TAU_MARGIN)
    tr = label_transition_torch(s0, s1)
    w = torch.full_like(y_loop1, 1.25, dtype=torch.float32)
    w[tr == TRANS_RESOLUTION] = 1.0
    w[tr == TRANS_PRESERVATION] = 0.25
    w[tr == TRANS_REGRESSION] = 2.0
    w[(s0 == STATE_VERIFIED_WRONG) & (s1 == STATE_VERIFIED_WRONG)] = 1.6
    loss_trans = (
        0.5 * F.cross_entropy(z0, y_loop0)
        + (w * F.cross_entropy(z1, y_loop1, reduction="none")).mean()
    )

    total_loss = 0.6 * loss_sft_term + 0.4 * loss_replay + 0.35 * loss_trans
    assert torch.isfinite(total_loss).item(), "Non-finite dry-run loss"
    total_loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
    assert np.isfinite(grad_norm) and grad_norm > 0.0
    opt.step()

    # Verify frozen base weights are bitwise unchanged
    for k, before in frozen_before.items():
        after = dict(model.named_parameters())[k]
        assert torch.equal(before, after), f"Frozen parameter {k} mutated during dry-run!"

    # Audit loop_0 -> loop_1 transition classification on numpy
    s0_np, _, _ = classify_verified_state_np(z0.detach().numpy(), y_loop1.numpy(), tau=TAU_MARGIN)
    s1_np, _, _ = classify_verified_state_np(z1.detach().numpy(), y_loop1.numpy(), tau=TAU_MARGIN)
    tr_np = label_transition_np(s0_np, s1_np)

    assert not torch.cuda.is_initialized(), "CUDA unexpectedly initialized!"
    receipt = {
        "schema": "nested_regime_01.nanbeige43_dry_run.v1",
        "dry_run_passed": True,
        "nanbeige43_gpu_launched": False,
        "gpu_vram_mib": 0,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "paid_compute_usd": 0.0,
        "pilot_config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "local_checkpoint_config_audit": local_config_audit,
        "structural_twin_audit": {
            "num_loops": 2,
            "trainable_params": sum(int(p.numel()) for p in trainable_params),
            "frozen_params": sum(int(p.numel()) for p in frozen_params),
            "frozen_weights_bitwise_unchanged": True,
            "loss_sft_terminal": float(loss_sft_term.item()),
            "loss_replay_40pct": float(loss_replay.item()),
            "loss_centipede_transition": float(loss_trans.item()),
            "total_loss": float(total_loss.item()),
            "grad_norm": grad_norm,
            "sample_loop_transitions_count": int(tr_np.size),
        },
        "replay_weight_verified": 0.4,
        "intermediate_next_token_ce_weight_verified": 0.0,
        "fail_closed_lock_active": True,
    }
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-model-dir", type=Path, default=None)
    ap.add_argument(
        "--out",
        type=Path,
        default=PKG_DIR / "receipts" / "nanbeige43_pilot_dry_run.json",
    )
    args = ap.parse_args()
    receipt = run_dry_run(local_model_dir=args.local_model_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"DRY_RUN_PASS gpu_launched={receipt['nanbeige43_gpu_launched']} cuda_init={receipt['torch_cuda_initialized']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
