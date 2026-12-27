#!/usr/bin/env python3
"""Phase C — Matched Neural Arms Built Directly on Official `wwillchen/ebr@5036bda8` Primitives.

Four neural arms with exact parameter-count parity (< 0.1% diff) and exact analytical training-FLOPs matching:
  - Arm 1 (`ebr_native`): Official unmodified `EnergyReasoner` + `LossHead` (`stablemax` CE +
    correctness-conditioned convergence loss + Forward SXM `explore_k=2` + Reverse SXM
    `late_nearest_ce_steps=3` + `noisy_solution_init=True` + Muon/AdamW + EMA 0.999).
  - Arm 2 (`recurrent_transformer`): Ordinary Recurrent Transformer with identical `embed_tokens`,
    `lm_head`, 2D RoPE, `2` Attention+SwiGLU blocks, `rms_norm` + `sphere`, and a matched residual
    update projection (matching `PerCellEnergyHead` params within 0.015%), trained with identical
    `stablemax` CE + Reverse SXM + Muon/AdamW + EMA, ZERO scalar energy / `dE/dz` differentiation,
    and training steps calibrated to match Arm 1's total training FLOPs.
  - Arm 3 (`ebr_ablated`): Identical `EnergyReasoner` WITHOUT SXM (`explore_k=1`,
    `late_nearest_ce_steps=0`, `noisy_solution_init=False`) and WITHOUT convergence supervision
    (`convergence_loss_weight=0.0`), training steps calibrated to match Arm 1's total training FLOPs.
  - Arm 4 (`ebr_progress_sup`): Separate experimental arm combining `EnergyReasoner` with
    independent verifier-labeled progress supervision during training ONLY (aligning scalar energy
    to verified constraint violation deficit `V_exact(x, y_hat)` across graded microsteps; ZERO
    verifier calls at inference time!), matched training FLOPs.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from stagecraft_benchmark import (
    BOARD_H,
    BOARD_SEQ_LEN,
    BOARD_W,
    VOCAB_SIZE,
    StagecraftSpec,
    decode_board_to_spec,
    decode_prediction_from_board,
    verify_stagecraft_assignment,
)
from torch import nn


def ensure_ebr_on_path(ebr_repo: str | Path) -> None:
    p = str(Path(ebr_repo).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Exact Analytical FLOPs Accounting (Transformer Block + Descent / Recurrence)
# ---------------------------------------------------------------------------
def single_block_forward_flops(
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    num_heads: int,
    num_layers: int,
    expansion: float,
) -> float:
    """Exact MAC*2 FLOPs for one forward pass through `num_layers` EnergyReasoningBlocks + head."""
    B, S, D = float(batch_size), float(seq_len), float(hidden_size)
    inter = round(expansion * hidden_size * 2 / 3)
    inter = float(-(inter // -256) * 256)

    # Per block:
    #   qkv_proj: 2 * B * S * D * (3D)
    #   o_proj:   2 * B * S * D * D
    #   attn QK^T + AV: 2 * (2 * B * H * S * S * head_dim) = 4 * B * S * S * D
    #   SwiGLU gate_up (D -> 2*inter) + down (inter -> D): 2 * B * S * (3 * D * inter)
    per_layer = 2.0 * B * S * (4.0 * D * D + 3.0 * D * inter) + 4.0 * B * S * S * D
    # Energy head (D -> D -> 1) or matched step_proj (D -> D)
    head_flops = 2.0 * B * S * (D * D + D)
    return float(num_layers * per_layer + head_flops)


def arm_flops_per_train_step(
    arm_name: str,
    *,
    batch_size: int,
    seq_len: int = BOARD_SEQ_LEN,
    hidden_size: int = 256,
    num_heads: int = 4,
    num_layers: int = 2,
    expansion: float = 4.0,
    mean_cycles: float = 13.0,
    grad_cycles: int = 5,
    explore_k: int = 2,
) -> float:
    """Analytical FLOPs per optimizer step for each neural arm.

    Standard exact differentiation multipliers:
      - Plain forward block:                       1.0x F_blk
      - Plain forward + 1st-order param backward:  3.0x F_blk
      - No-grad energy microstep (E + dE/dz):      3.0x F_blk
      - Graded energy microstep (2nd-order HVP):   9.0x F_blk
    """
    f_blk = single_block_forward_flops(
        batch_size=batch_size,
        seq_len=seq_len,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=num_layers,
        expansion=expansion,
    )
    prefix = max(0.0, mean_cycles - grad_cycles)
    if arm_name == "ebr_native":
        # Forward SXM explore (K*B no-grad for mean_cycles) + winner graded window
        # (B for grad_cycles, reuse_prefix=True)
        mult = explore_k * mean_cycles * 3.0 + grad_cycles * 9.0
    elif arm_name == "ebr_progress_sup":
        # Same as ebr_native + 1 extra scalar energy forward+backward pass at segment endpoint for progress alignment
        mult = explore_k * mean_cycles * 3.0 + grad_cycles * 9.0 + 3.0
    elif arm_name == "ebr_ablated":
        # Single trajectory (explore_k=1): prefix no-grad energy microsteps + grad_cycles graded microsteps
        mult = prefix * 3.0 + grad_cycles * 9.0
    elif arm_name == "recurrent_transformer":
        # Ordinary recurrence: prefix no-grad forward steps + grad_cycles graded forward+backward steps
        mult = prefix * 1.0 + grad_cycles * 3.0
    else:
        raise ValueError(f"Unknown neural arm: {arm_name}")
    return float(mult * f_blk)


def arm_flops_per_eval_sample(
    arm_name: str,
    *,
    depth_segments: int,
    cycles_per_segment: int = 15,
    seq_len: int = BOARD_SEQ_LEN,
    hidden_size: int = 256,
    num_heads: int = 4,
    num_layers: int = 2,
    expansion: float = 4.0,
) -> float:
    """Analytical inference FLOPs per single trajectory sample (B=1)."""
    f_blk = single_block_forward_flops(
        batch_size=1,
        seq_len=seq_len,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=num_layers,
        expansion=expansion,
    )
    total_steps = float(depth_segments * cycles_per_segment)
    if arm_name == "recurrent_transformer":
        return float(total_steps * 1.0 * f_blk)
    # EBR arms: each microstep evaluates E + dE/dz (3x) + 1 final energy measurement (3x)
    return float((total_steps * 3.0 + 3.0) * f_blk)


def compute_flops_matched_steps(
    base_ebr_steps: int,
    *,
    batch_size: int,
    mean_cycles: float = 13.0,
    grad_cycles: int = 5,
) -> dict[str, dict[str, float]]:
    """Compute exact optimizer steps per arm so ALL 4 neural arms spend matched total training FLOPs (within <1%)."""
    f_native = arm_flops_per_train_step(
        "ebr_native", batch_size=batch_size, mean_cycles=mean_cycles, grad_cycles=grad_cycles
    )
    target_total = f_native * float(base_ebr_steps)
    plan: dict[str, dict[str, float]] = {}
    for arm in ("ebr_native", "recurrent_transformer", "ebr_ablated", "ebr_progress_sup"):
        f_step = arm_flops_per_train_step(arm, batch_size=batch_size, mean_cycles=mean_cycles, grad_cycles=grad_cycles)
        steps = max(1, round(target_total / f_step))
        actual_total = f_step * float(steps)
        plan[arm] = {
            "steps": int(steps),
            "flops_per_step": f_step,
            "total_train_flops": actual_total,
            "rel_diff_vs_ebr_native": abs(actual_total - target_total) / max(target_total, 1.0),
        }
    return plan


# ---------------------------------------------------------------------------
# Arm 2: Parameter-Matched Ordinary Recurrent Transformer (No dE/dz)
# ---------------------------------------------------------------------------
def build_recurrent_transformer(
    *,
    hidden_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    expansion: float = 4.0,
    cycles: int = 15,
    grad_cycles: int = 5,
    halt_max_steps: int = 4,
    forward_dtype: str = "bfloat16",
    attn_backend: str = "math",
    attn_nograd_backend: str = "sdpa_auto",
    rope_impl: str = "broadcast",
    late_nearest_ce_steps: int = 3,
    late_nearest_pool_coverage: float = 0.75,
    noise_scale: float = 0.05,
    noise_settle_hot: float = 0.4,
    microstep_ce: float = 0.5,
    microstep_ce_ramp: float = 1.0,
) -> nn.Module:
    """Build parameter-matched Ordinary Recurrent Transformer reusing official EBR blocks & losses."""
    from models.attention import EnergyReasoningBlock, second_order_window
    from models.energy import LatentCarry, ModelCarry, sphere
    from models.layers import (
        RMS_NORM_EPS,
        CastedEmbedding,
        CastedLinear,
        RotaryEmbedding2D,
        RotaryTable2D,
        rms_norm,
        trunc_normal_init_,
    )
    from models.losses import IGNORE_LABEL_ID, stablemax_cross_entropy
    from models.sxm import reverse_sxm_targets, solution_sets

    @dataclass
    class _BlockCfg:
        hidden_size: int
        num_heads: int
        expansion: float
        attn_backend: str
        attn_nograd_backend: str

    class RecurrentTransformerReasoner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.seq_len = BOARD_SEQ_LEN
            self.vocab_size = VOCAB_SIZE
            self.cycles = cycles
            self.grad_cycles = grad_cycles
            self.halt_max_steps = halt_max_steps
            self.forward_dtype = getattr(torch, forward_dtype)
            self.late_nearest_ce_steps = late_nearest_ce_steps
            self.late_nearest_pool_coverage = late_nearest_pool_coverage
            self.noise_scale = noise_scale
            self.noise_settle_hot = noise_settle_hot
            self.microstep_ce = microstep_ce
            self.microstep_ce_ramp = microstep_ce_ramp
            self.embed_scale = math.sqrt(hidden_size)

            self.embed_tokens = CastedEmbedding(
                VOCAB_SIZE, hidden_size, init_std=1.0 / self.embed_scale, cast_to=self.forward_dtype
            )
            self.lm_head = CastedLinear(hidden_size, VOCAB_SIZE, bias=False)
            head_dim = hidden_size // num_heads
            rope_cls = RotaryTable2D if rope_impl == "fused" else RotaryEmbedding2D
            self.rotary_emb = rope_cls(head_dim, BOARD_H, BOARD_W)

            bcfg = _BlockCfg(hidden_size, num_heads, expansion, attn_backend, attn_nograd_backend)
            self.layers = nn.ModuleList(EnergyReasoningBlock(bcfg) for _ in range(num_layers))
            # Matched to PerCellEnergyHead (hidden: 256x256+256, output: 256 -> diff = 256 params = 0.014%!)
            self.step_proj = CastedLinear(hidden_size, hidden_size, bias=True)

        def initial_carry(self, batch: dict[str, torch.Tensor]) -> ModelCarry:
            rows = batch["inputs"].shape[0]
            dev = batch["inputs"].device
            z = torch.empty((rows, self.seq_len, self.hidden_size), dtype=self.forward_dtype, device=dev)
            return ModelCarry(
                inner_carry=LatentCarry(z=z),
                steps=torch.zeros((rows,), dtype=torch.int32, device=dev),
                halted=torch.ones((rows,), dtype=torch.bool, device=dev),
                current_data={k: torch.empty_like(v) for k, v in batch.items()},
            )

        def _microstep(self, z: torch.Tensor, x: torch.Tensor, cos_sin: Any, sigma: torch.Tensor) -> torch.Tensor:
            v = rms_norm(z, variance_epsilon=RMS_NORM_EPS)
            if sigma is not None:
                v = v + torch.randn_like(v) * sigma.to(dtype=v.dtype)
            h = v + x
            # Plain forward blocks, NO inner dE/dz differentiation!
            with second_order_window(False):
                for layer in self.layers:
                    h = layer(cos_sin=cos_sin, hidden_states=h)
            delta = self.step_proj(F.silu(h))
            return sphere(v + delta, RMS_NORM_EPS)

        def forward(self, carry: ModelCarry, batch: dict[str, torch.Tensor], return_keys: Any = ()):
            dev = batch["inputs"].device
            rows = batch["inputs"].shape[0]
            reset = carry.halted.to(device=dev)

            if self.training and self.late_nearest_ce_steps:
                sets = solution_sets(batch["inputs"], batch["labels"], 64)
                if "rank_label_set" not in carry.current_data:
                    carry.current_data["rank_label_set"] = torch.full_like(sets, IGNORE_LABEL_ID)
                batch = {**batch, "rank_label_set": sets}
            elif "rank_label_set" in carry.current_data and "rank_label_set" not in batch:
                blank_rank = torch.full_like(carry.current_data["rank_label_set"], IGNORE_LABEL_ID)
                batch = {**batch, "rank_label_set": blank_rank}

            z = carry.inner_carry.z.to(device=dev)
            current_data = {k: v.to(device=batch[k].device) for k, v in carry.current_data.items()}
            reset_rows = reset.nonzero(as_tuple=False).flatten()
            if reset_rows.numel():
                z_empty = torch.empty(
                    (reset_rows.numel(), self.seq_len, self.hidden_size), dtype=z.dtype, device=dev
                )
                z[reset_rows] = trunc_normal_init_(z_empty, std=1.0)
                for k, v in current_data.items():
                    v[reset_rows] = batch[k][reset_rows]

            steps = torch.where(reset, torch.zeros_like(carry.steps, device=dev), carry.steps.to(device=dev))
            seg_f = steps.to(torch.float32)
            ramp = 0.5 * (1.0 + torch.cos(math.pi * seg_f / float(max(1, self.halt_max_steps - 1))))
            sigma = (self.noise_scale + (self.noise_settle_hot - self.noise_scale) * ramp).view(-1, 1, 1)

            x = self.embed_scale * self.embed_tokens(current_data["inputs"].to(torch.int32))
            cos_sin = self.rotary_emb()

            loop = (
                int(torch.randint(max(self.grad_cycles, self.cycles - 4), self.cycles + 1, (1,), device=dev).item())
                if self.training
                else self.cycles
            )
            window = min(self.grad_cycles, loop)
            prefix = loop - window
            if prefix > 0:
                with torch.no_grad():
                    for _ in range(prefix):
                        z = self._microstep(z, x, cos_sin, sigma)

            graded_states = []
            moves = []
            for _ in range(window):
                z_next = self._microstep(z, x, cos_sin, sigma)
                if self.training:
                    graded_states.append(z_next)
                moves.append((z.detach(), z_next.detach()))
                z = z_next

            logits = self.lm_head(z).contiguous()
            labels = current_data["labels"].to(dev)
            graded_labels = labels
            sets = current_data.get("rank_label_set")
            if self.training and self.late_nearest_ce_steps and sets is not None:
                graded_labels, _, _ = reverse_sxm_targets(
                    logits, sets.to(dev), labels, current_data["inputs"], self.late_nearest_pool_coverage
                )

            cells = graded_labels != IGNORE_LABEL_ID
            divisor = cells.sum(-1).clamp_min(1).unsqueeze(-1)
            lm_loss = (stablemax_cross_entropy(logits, graded_labels, valid_mask=cells) / divisor).sum()
            total_loss = lm_loss

            if self.training and self.microstep_ce and graded_states:
                per_step = []
                n_late = min(self.late_nearest_ce_steps, len(graded_states)) if sets is not None else 0
                for t_i, st in enumerate(graded_states):
                    st_logits = self.lm_head(st)
                    st_lbl = labels
                    if sets is not None and t_i >= len(graded_states) - n_late:
                        st_lbl, _, _ = reverse_sxm_targets(
                            st_logits, sets.to(dev), labels, current_data["inputs"], self.late_nearest_pool_coverage
                        )
                    st_cells = st_lbl != IGNORE_LABEL_ID
                    per_c = stablemax_cross_entropy(st_logits, st_lbl, valid_mask=st_cells)
                    st_div = st_cells.sum(-1).clamp_min(1).unsqueeze(-1).to(torch.float32)
                    per_step.append((per_c / st_div).sum(-1).mean())
                stacked = torch.stack(per_step)
                w = torch.arange(1, len(per_step) + 1, dtype=torch.float32, device=dev).pow(self.microstep_ce_ramp)
                total_loss = total_loss + self.microstep_ce * (stacked * (w / w.sum())).sum() * rows

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                solved = (cells & (preds == graded_labels)).sum(-1) == cells.sum(-1)
                # Compute relative move residual for reporting (not supervised in ordinary recurrent baseline)
                b0, a0 = moves[-1]
                r_move = (a0.float() - b0.float()).flatten(1).norm(dim=1) / b0.float().flatten(1).norm(dim=1).clamp_min(
                    1e-6
                )
                conv_logit = (0.25 - r_move) / 0.05
                steps = steps + 1
                halted = steps >= self.halt_max_steps

            new_carry = ModelCarry(LatentCarry(z.detach()), steps, halted, current_data)
            outputs = {"logits": logits, "preds": preds, "convergence_logit": conv_logit}
            detached = {k: outputs[k].detach() for k in return_keys if k in outputs}
            metrics = {
                "total_loss": total_loss.detach(),
                "lm_loss": lm_loss.detach(),
                "exact_accuracy": solved.float().sum(),
                "count": torch.tensor(float(rows), device=dev),
            }
            return new_carry, total_loss, metrics, detached, halted.all()

    return RecurrentTransformerReasoner()


# ---------------------------------------------------------------------------
# Official EBR Builders for Arms 1, 3, 4 (Exact `wwillchen/ebr@5036bda8`)
# ---------------------------------------------------------------------------
def build_ebr_arm(
    arm_name: str,
    *,
    hidden_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    expansion: float = 4.0,
    cycles: int = 15,
    grad_cycles: int = 5,
    halt_max_steps: int = 4,
    forward_dtype: str = "bfloat16",
    use_fused_triton: bool = True,
    energy_compile: bool = True,
) -> nn.Module:
    """Build Arm 1 (`ebr_native`), Arm 3 (`ebr_ablated`), or Arm 4 (`ebr_progress_sup`) from `EnergyReasoner`."""
    from models.energy import EnergyReasoner
    from models.losses import LossHead

    is_ablated = arm_name == "ebr_ablated"
    cfg_dict: dict[str, Any] = {
        "seq_len": BOARD_SEQ_LEN,
        "vocab_size": VOCAB_SIZE,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "expansion": expansion,
        "num_heads": num_heads,
        "board_height": BOARD_H,
        "board_width": BOARD_W,
        "forward_dtype": forward_dtype,
        "energy_cell_activation": "linear",
        "attn_backend": "fused" if use_fused_triton else "math",
        "attn_nograd_backend": "fused" if use_fused_triton else "sdpa_auto",
        "cycles": cycles,
        "grad_cycles": grad_cycles,
        "randomize_min_cycles": max(grad_cycles, cycles - 4),
        "reset_cycles_low": grad_cycles,
        "reset_cycles_high": max(grad_cycles, cycles - 4),
        "halt_max_steps": halt_max_steps,
        "halt_exploration_prob": 0.1 if not is_ablated else 0.0,
        "convergence_threshold": 0.25,
        "convergence_temperature": 0.05,
        "convergence_window": 2,
        "step_size": 250.0,
        "step_size_low": 200.0,
        "step_size_high": 250.0,
        "init_std": 1.0,
        "noise_scale": 0.05,
        "noise_cosine": True,
        "noise_settle_hot": 0.4,
        "microstep_ce": 0.5,
        "microstep_ce_ramp": 1.0,
        "explore_k": 1 if is_ablated else 2,
        "noisy_solution_init": not is_ablated,
        "late_nearest_ce_steps": 0 if is_ablated else min(3, grad_cycles),
        "late_nearest_pool_coverage": 0.75,
        "explore_rank_max_completions": 64,
        "energy_compile": energy_compile,
        "descent_wrapper_compile": False,
        "rope_impl": "fused" if use_fused_triton else "broadcast",
        "explore_reuse_prefix": not is_ablated,
        "avoid_host_syncs": True,
    }
    conv_w = 0.0 if is_ablated else 0.75
    reasoner = EnergyReasoner(cfg_dict)
    if arm_name in ("ebr_native", "ebr_ablated"):
        return LossHead(reasoner, convergence_loss_weight=conv_w)
    if arm_name == "ebr_progress_sup":
        return build_verified_progress_head(reasoner, convergence_loss_weight=conv_w, progress_weight=0.5)
    raise ValueError(f"Unknown EBR arm: {arm_name}")


def build_verified_progress_head(
    reasoner: nn.Module, convergence_loss_weight: float = 0.75, progress_weight: float = 0.5
) -> nn.Module:
    """Arm 4 — Separate Experimental Arm: Native EBR + Independent Verifier-Labeled Progress Supervision.

    Subclasses official `LossHead` directly (zero module aliasing, clean `EMAHelper` & `state_dict`).
    During training ONLY, scores each batch row's decoded state with the independent Stagecraft
    verifier to compute exact normalized violation deficit V(x, y_hat) in [0, 1] and aligns
    scalar energy E_theta(z; x) via calibrated Huber regression + pairwise ranking margin.
    ZERO verifier calls occur during inference (`model.eval()`).
    """
    from models.attention import second_order_window
    from models.losses import LossHead

    class VerifiedProgressEBRLossHead(LossHead):
        def __init__(self) -> None:
            super().__init__(reasoner, convergence_loss_weight=convergence_loss_weight)
            self.progress_weight = float(progress_weight)
            # 2 scalar calibration params only (0.0001% param overhead) — zero inference verifier dependency
            self.energy_scale = nn.Parameter(torch.tensor(0.05))
            self.energy_bias = nn.Parameter(torch.tensor(0.0))
            self._spec_cache: dict[bytes, StagecraftSpec] = {}
            self.verifier_train_seconds: float = 0.0
            self.verifier_train_calls: int = 0

        def _get_spec(self, board_np: np.ndarray) -> StagecraftSpec:
            key = board_np.tobytes()
            sp = self._spec_cache.get(key)
            if sp is None:
                sp = decode_board_to_spec(board_np)
                if len(self._spec_cache) < 4096:
                    self._spec_cache[key] = sp
            return sp

        def forward(self, return_keys: Any, **model_kwargs: Any):
            carry, total_loss, metrics, detached, halted_all = super().forward(
                return_keys=list(set(return_keys) | {"preds"}), **model_kwargs
            )
            if not self.training:
                return carry, total_loss, metrics, {k: v for k, v in detached.items() if k in return_keys}, halted_all

            t_v0 = time.perf_counter()
            inputs_np = carry.current_data["inputs"].detach().cpu().numpy()
            labels_np = carry.current_data["labels"].detach().cpu().numpy()
            preds_np = detached["preds"].detach().cpu().numpy()
            B = inputs_np.shape[0]
            deficits = np.zeros(B, dtype=np.float32)
            for i in range(B):
                sp = self._get_spec(inputs_np[i])
                gt_is_sat = int(labels_np[i, 0]) != 5  # UNSAT_TOK == 5
                dec = decode_prediction_from_board(preds_np[i], sp.G)
                if not gt_is_sat:
                    deficits[i] = 0.0 if (not dec["pred_sat"] and dec["well_formed"]) else 1.0
                else:
                    if dec["pred_sat"] and dec["assignment"] is not None:
                        v = verify_stagecraft_assignment(sp, dec["assignment"])
                        deficits[i] = float(v["violation_deficit"])
                    else:
                        deficits[i] = 1.0
            self.verifier_train_seconds += time.perf_counter() - t_v0
            self.verifier_train_calls += B

            inner = self.model.inner
            z_norm = inner.level.normalize_descent_state(carry.inner_carry.z.detach())
            x = inner.input_embeddings(carry.current_data["inputs"])
            cos_sin = inner.cos_sin()
            with second_order_window(False):
                e_scalar = inner.level.energy(z_norm, x, cos_sin)  # [B] float32
            target_v = torch.from_numpy(deficits).to(device=e_scalar.device, dtype=torch.float32)
            pred_v = torch.sigmoid(self.energy_scale * (e_scalar / float(BOARD_SEQ_LEN)) + self.energy_bias)
            reg_loss = F.smooth_l1_loss(pred_v, target_v, reduction="sum")

            diff_v = target_v[:, None] - target_v[None, :]
            diff_e = (e_scalar[:, None] - e_scalar[None, :]) / float(BOARD_SEQ_LEN)
            valid_pairs = diff_v > 0.10
            if bool(valid_pairs.any()):
                rank_loss = F.softplus(0.25 - diff_e[valid_pairs]).mean() * float(B)
            else:
                rank_loss = torch.zeros((), device=e_scalar.device)

            prog_loss = self.progress_weight * (reg_loss + 0.5 * rank_loss)
            total_loss = total_loss + prog_loss
            metrics["progress_loss"] = prog_loss.detach()
            metrics["total_loss"] = total_loss.detach()
            return carry, total_loss, metrics, {k: v for k, v in detached.items() if k in return_keys}, halted_all

    return VerifiedProgressEBRLossHead()


def build_stagecraft_optimizers(
    model: nn.Module, *, lr: float = 3e-4, weight_decay: float = 0.05
) -> tuple[list[torch.optim.Optimizer], list[float], str]:
    """Exact Muon (hidden matrices) + AdamW (embeddings, heads, vectors) from `wwillchen/ebr@5036bda8`."""
    from types import SimpleNamespace

    from utils.optim import build_optimizers

    cfg = SimpleNamespace(lr=lr, weight_decay=weight_decay, beta1=0.9, beta2=0.95, muon_split_fused=False)
    return build_optimizers(model, cfg)
