"""Parallel Inter-Pass Graft Incumbents for Frozen Nanbeige/Nanbeige4.3-3B (22 x 2 Shared Loop).

Evaluates the two CE-only parallel incumbents qualified in BPD PR #454 (`NB-EBR-GRAFT-01`)
against unmodified frozen `Nanbeige/Nanbeige4.3-3B`:
  - `arm0_frozen_base`: E_in . (L_22 . N)^2 . H_lm (0 trainable params)
  - `arm1_ordinary_interpass_mlp`: E_in . (L_22 . N) . G_MLP(h_1, h_mid) . (L_22 . N) . H_lm (2.51M params)
  - `arm2b_ebr_lm_only`: E_in . (L_22 . N) . G_EBR^(3)(h_1, h_mid) . (L_22 . N) . H_lm (2.51M params)

Supports full multi-token autoregressive SFT Cross-Entropy over structured JSON completions
using Loop-0 `torch.no_grad()` + Loop-1 non-reentrant gradient checkpointing + `logits_to_keep`,
fitting unquantized BF16 `Nanbeige4.3-3B` cleanly on a local 16 GiB RTX 5080 with 0 host-RAM spill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

RMS_EPS = 1e-6


def rms_normalize(x: torch.Tensor, eps: float = RMS_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms, rms


def project_tangent_rms_sphere(vec: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
    inner = (vec * z_hat).mean(dim=-1, keepdim=True)
    return vec - inner * z_hat


def retract_rms_sphere(z_hat: torch.Tensor, step_vec: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    z_new = z_hat + step_vec
    rms = torch.sqrt(z_new.pow(2).mean(dim=-1, keepdim=True) + eps)
    return z_new / rms


def _silu_prime(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


class CausalScalarEnergyNet(nn.Module):
    """Smooth C^inf scalar energy E_phi(z_hat; u_hat) with exact closed-form analytic dE/dz_hat."""

    def __init__(self, d_model: int, d_energy: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_energy = d_energy
        self.proj_z = nn.Linear(d_model, d_energy, bias=True)
        self.proj_u = nn.Linear(d_model, d_energy, bias=False)
        self.hidden = nn.Linear(d_energy, d_energy, bias=True)
        self.out_head = nn.Linear(d_energy, 1, bias=False)
        self._scale = 1.0 / math.sqrt(float(d_energy))

        nn.init.xavier_uniform_(self.proj_z.weight, gain=0.8)
        nn.init.zeros_(self.proj_z.bias)
        nn.init.xavier_uniform_(self.proj_u.weight, gain=0.8)
        nn.init.xavier_uniform_(self.hidden.weight, gain=0.8)
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.out_head.weight, gain=0.8)

    def forward_energy(self, z_hat: torch.Tensor, u_hat: torch.Tensor) -> torch.Tensor:
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        b = self.hidden(F.silu(a))
        return self.out_head(F.silu(b)).squeeze(-1) * self._scale

    def energy_and_grad_analytic(
        self, z_hat: torch.Tensor, u_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.proj_z(z_hat) + self.proj_u(u_hat)
        ha = F.silu(a)
        b = self.hidden(ha)
        hb = F.silu(b)
        e = self.out_head(hb).squeeze(-1) * self._scale

        w_out = self.out_head.weight.squeeze(0) * self._scale
        d_e_db = w_out * _silu_prime(b)
        d_e_da = torch.matmul(d_e_db, self.hidden.weight) * _silu_prime(a)
        grad_z = torch.matmul(d_e_da, self.proj_z.weight)
        return e, grad_z


class IdentityInterPassGraft(nn.Module):
    """Arm 0: Unmodified frozen Nanbeige 4.3-3B baseline (0 trainable params)."""

    arm_id = "arm0_frozen_base"

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del h_mid, disable_gate
        zeros = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        return h_1, {
            "e0": zeros,
            "e_final": zeros,
            "delta_e": zeros,
            "theta_graft": zeros,
            "rel_delta_h": zeros,
        }

    def exact_param_count(self) -> int:
        return 0


class OrdinaryInterPassMLP(nn.Module):
    """Incumbent 1: CE-only ordinary residual MLP at the Loop-0 -> Loop-1 boundary."""

    arm_id = "arm1_ordinary_interpass_mlp"

    def __init__(self, d_model: int, d_bottleneck: int = 264) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_bottleneck = d_bottleneck
        self.down_z = nn.Linear(d_model, d_bottleneck, bias=True)
        self.down_u = nn.Linear(d_model, d_bottleneck, bias=False)
        self.mid = nn.Linear(d_bottleneck, d_bottleneck, bias=True)
        self.up = nn.Linear(d_bottleneck, d_model, bias=True)
        self.gamma_gate = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

        nn.init.xavier_uniform_(self.down_z.weight, gain=0.8)
        nn.init.zeros_(self.down_z.bias)
        nn.init.xavier_uniform_(self.down_u.weight, gain=0.8)
        nn.init.xavier_uniform_(self.mid.weight, gain=0.8)
        nn.init.zeros_(self.mid.bias)
        nn.init.xavier_uniform_(self.up.weight, gain=0.5)
        nn.init.zeros_(self.up.bias)

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        x = F.silu(self.down_z(z0) + self.down_u(u_hat))
        x = F.silu(self.mid(x))
        delta_dir = self.up(x)
        dir_rms = torch.sqrt(delta_dir.pow(2).mean(dim=-1, keepdim=True) + 1.0)
        delta_dir = delta_dir / dir_rms

        delta_h = torch.zeros_like(h1_f) if disable_gate else torch.tanh(self.gamma_gate) * r1 * delta_dir
        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)
        zeros = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        return h1_prime, {
            "e0": zeros,
            "e_final": zeros,
            "delta_e": zeros,
            "theta_graft": zeros,
            "rel_delta_h": rel_dh,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class InterPassEBRModule(nn.Module):
    """Incumbent 2: CE-only Riemannian K-step spherical EBR module at the Loop-0 -> Loop-1 boundary."""

    arm_id = "arm2b_ebr_lm_only"

    def __init__(
        self,
        d_model: int,
        d_energy: int = 384,
        num_steps: int = 3,
        step_size_init: float = 0.25,
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        self.d_model = d_model
        self.d_energy = d_energy
        self.num_steps = num_steps
        self.energy_net = CausalScalarEnergyNet(d_model=d_model, d_energy=d_energy)
        init_raw = math.log(math.expm1(max(step_size_init, 1e-4)))
        self.raw_step_sizes = nn.Parameter(torch.full((num_steps,), init_raw, dtype=torch.float32))
        self.gamma_gate = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        z = z0
        e0: torch.Tensor | None = None
        alphas = F.softplus(self.raw_step_sizes)
        for k in range(self.num_steps):
            e_k, grad_eucl = self.energy_net.energy_and_grad_analytic(z, u_hat)
            if k == 0:
                e0 = e_k
            # Exact Riemannian gradient on unit-RMS sphere (metric g(u,v) = (1/d) u^T v)
            grad_riem = float(self.d_model) * grad_eucl
            g_tan = project_tangent_rms_sphere(grad_riem, z)
            g_scale = torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            z = retract_rms_sphere(z, -alphas[k] * (g_tan / g_scale))

        assert e0 is not None
        e_final = self.energy_net.forward_energy(z, u_hat)
        delta_e = e_final - e0
        cos_shift = (z * z0).mean(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta_graft = torch.acos(cos_shift)

        delta_h = torch.zeros_like(h1_f) if disable_gate else torch.tanh(self.gamma_gate) * r1 * (z - z0)
        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)
        return h1_prime, {
            "e0": e0,
            "e_final": e_final,
            "delta_e": delta_e,
            "theta_graft": theta_graft,
            "rel_delta_h": rel_dh,
        }

    def exact_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _match_mlp_bottleneck(d_model: int, d_energy: int) -> int:
    target = InterPassEBRModule(d_model=d_model, d_energy=d_energy).exact_param_count()
    best_b = max(8, round(d_energy * 2.0 / 3.0))
    best_err = float("inf")
    for cand in range(max(4, best_b - 32), best_b + 33):
        err = abs(OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=cand).exact_param_count() - target)
        if err < best_err:
            best_err = err
            best_b = cand
    return best_b


def build_incumbent_graft(
    arm: str,
    *,
    d_model: int,
    d_energy: int = 384,
    num_steps: int = 3,
) -> nn.Module:
    if arm == "arm0_frozen_base":
        return IdentityInterPassGraft(d_model=d_model)
    if arm == "arm1_ordinary_interpass_mlp":
        return OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=_match_mlp_bottleneck(d_model, d_energy))
    if arm == "arm2b_ebr_lm_only":
        return InterPassEBRModule(d_model=d_model, d_energy=d_energy, num_steps=num_steps)
    raise ValueError(f"Unknown incumbent arm: {arm}")


@dataclass
class CoupledGraftOutput:
    logits: torch.Tensor
    past_key_values: Any
    graft_stats: dict[str, torch.Tensor]


class CoupledNanbeige43Graft(nn.Module):
    """Coupled Inter-Pass Graft wrapper around frozen NanbeigeForCausalLM (num_loops == 2)."""

    def __init__(
        self,
        base_model: nn.Module,
        graft_module: nn.Module,
        *,
        freeze_backbone: bool = True,
        checkpoint_loop1: bool = True,
        mid_layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.graft_module = graft_module
        self.freeze_backbone = freeze_backbone
        self.checkpoint_loop1 = checkpoint_loop1

        cfg = base_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_loops = int(getattr(cfg, "num_loops", 2))
        if self.num_loops != 2:
            raise ValueError(f"Expected num_loops=2, got {self.num_loops}")
        self.skip_loop_final_norm = bool(getattr(cfg, "skip_loop_final_norm", False))
        self.mid_layer_idx = mid_layer_idx if mid_layer_idx is not None else max(0, (self.num_layers // 2) - 1)

        if freeze_backbone:
            for p in self.base_model.parameters():
                p.requires_grad_(False)
            self.base_model.eval()

    def _prepare_cache_and_mask(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        past_key_values: Any,
        cache_position: torch.Tensor | None,
        use_cache: bool,
    ) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        core = self.base_model.model
        past_seen_tokens = 0
        if use_cache:
            if past_key_values is None:
                from transformers.cache_utils import DynamicCache

                past_key_values = DynamicCache()
            if (
                hasattr(past_key_values, "layers")
                and getattr(past_key_values, "layer_class_to_replicate", None) is None
            ):
                try:
                    from transformers.cache_utils import DynamicLayer
                except ImportError:
                    DynamicLayer = None
                total_slots = self.num_loops * self.num_layers
                if DynamicLayer is not None and len(past_key_values.layers) < total_slots:
                    past_key_values.layers.extend(
                        DynamicLayer() for _ in range(total_slots - len(past_key_values.layers))
                    )
            past_seen_tokens = past_key_values.get_seq_length()

        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = core._update_causal_mask(attention_mask, inputs_embeds, cache_position, past_seen_tokens)
        return past_key_values, position_ids, cache_position, causal_mask

    def _run_decoder_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: Any,
        use_cache: bool,
        cache_position: torch.Tensor,
        cache_layer_idx: int,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, Any]:
        if use_ckpt:

            def _fn(h: torch.Tensor) -> torch.Tensor:
                out = layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=cache_position,
                )
                return out[0]

            return torch_checkpoint(_fn, hidden_states, use_reentrant=False), None

        layer_kwargs: dict[str, Any] = {"cache_layer_idx": cache_layer_idx} if use_cache else {}
        out = layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
            output_attentions=False,
            use_cache=use_cache,
            cache_position=cache_position,
            **layer_kwargs,
        )
        return out[0], (out[1] if use_cache else None)

    def _project_lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        lm_head = self.base_model.lm_head
        if hidden_states.dtype != lm_head.weight.dtype:
            hidden_states = hidden_states.to(lm_head.weight.dtype)
        return lm_head(hidden_states).float()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 1,
        disable_gate: bool = False,
    ) -> CoupledGraftOutput:
        core = self.base_model.model
        use_ckpt_loop1 = bool(self.training and self.checkpoint_loop1 and not use_cache)
        if use_ckpt_loop1 and use_cache:
            use_cache = False

        loop0_no_grad = bool(self.freeze_backbone)
        with torch.set_grad_enabled(not loop0_no_grad):
            if inputs_embeds is None:
                inputs_embeds = core.embed_tokens(input_ids)
            past_key_values, position_ids, cache_position, causal_mask = self._prepare_cache_and_mask(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=use_cache,
            )

            hidden_states = inputs_embeds
            h_mid: torch.Tensor | None = None
            next_cache = past_key_values
            for layer_idx, decoder_layer in enumerate(core.layers):
                hidden_states, step_cache = self._run_decoder_layer(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    use_cache,
                    cache_position,
                    cache_layer_idx=layer_idx,
                    use_ckpt=False,
                )
                if use_cache:
                    next_cache = step_cache
                if layer_idx == self.mid_layer_idx:
                    h_mid = hidden_states

            if not self.skip_loop_final_norm:
                hidden_states = core.norm(hidden_states)
            h_pass1 = hidden_states
            assert h_mid is not None

        if loop0_no_grad:
            h_pass1 = h_pass1.detach()
            h_mid = h_mid.detach()

        h_pass1_prime, graft_stats = self.graft_module(h_pass1, h_mid, disable_gate=disable_gate)

        hidden_states = h_pass1_prime
        for layer_idx, decoder_layer in enumerate(core.layers):
            hidden_states, step_cache = self._run_decoder_layer(
                decoder_layer,
                hidden_states,
                causal_mask,
                position_ids,
                next_cache if use_cache else None,
                use_cache,
                cache_position,
                cache_layer_idx=self.num_layers + layer_idx,
                use_ckpt=use_ckpt_loop1,
            )
            if use_cache:
                next_cache = step_cache

        hidden_states = core.norm(hidden_states)
        if isinstance(logits_to_keep, int):
            slice_idx: slice | torch.Tensor = slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
        else:
            slice_idx = logits_to_keep
        logits = self._project_lm_head(hidden_states[:, slice_idx, :])
        return CoupledGraftOutput(
            logits=logits,
            past_key_values=next_cache if use_cache else None,
            graft_stats=graft_stats,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())


def compute_multitoken_sft_ce_loss(
    wrapped: CoupledNanbeige43Graft,
    prompt_ids: list[int],
    target_ids: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact autoregressive CE loss strictly over `target_ids` (assistant JSON + EOS).

    Only materializes `len(target_ids)` logit positions via `logits_to_keep`, keeping peak VRAM
    below ~9 GiB even on unquantized BF16 `Nanbeige/Nanbeige4.3-3B` with 166,144 vocab.
    """
    if not target_ids:
        raise ValueError("target_ids must be non-empty")
    full_ids = prompt_ids + target_ids
    # Next-token prediction: logits at indices [len(prompt_ids)-1 .. len(full_ids)-2] predict target_ids!
    x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(target_ids, dtype=torch.long, device=device)
    n_tgt = len(target_ids)
    out = wrapped(x, use_cache=False, logits_to_keep=n_tgt)
    logits_tgt = out.logits[0]  # [n_tgt, vocab]
    loss = F.cross_entropy(logits_tgt, y)
    with torch.no_grad():
        tok_acc = float((logits_tgt.argmax(dim=-1) == y).float().mean().item())
        exact_seq = float(bool((logits_tgt.argmax(dim=-1) == y).all().item()))
        rel_dh = float(out.graft_stats["rel_delta_h"][0, -n_tgt:].mean().item())
        theta = float(out.graft_stats["theta_graft"][0, -n_tgt:].mean().item())
        delta_e = float(out.graft_stats["delta_e"][0, -n_tgt:].mean().item())
    return loss, {
        "loss_ce": float(loss.detach().item()),
        "tok_acc": tok_acc,
        "exact_seq": exact_seq,
        "rel_dh": rel_dh,
        "theta_graft": theta,
        "delta_e": delta_e,
    }


@torch.no_grad()
def greedy_generate_json(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    prompt_ids: list[int],
    device: torch.device,
    *,
    max_new_tokens: int = 48,
    disable_gate: bool = False,
) -> tuple[str, list[int], dict[str, float]]:
    """Run greedy multi-token generation using live per-loop KV cache (`use_cache=True`)."""
    wrapped.eval()
    eos_id = int(getattr(wrapped.base_model.config, "eos_token_id", 166101) or 166101)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = wrapped(x, use_cache=True, logits_to_keep=1, disable_gate=disable_gate)
    kv = out.past_key_values
    next_tok = int(out.logits[0, -1].argmax().item())
    stats = {
        "rel_dh": float(out.graft_stats["rel_delta_h"][0, -1].item()),
        "theta_graft": float(out.graft_stats["theta_graft"][0, -1].item()),
        "e_final": float(out.graft_stats["e_final"][0, -1].item()),
        "delta_e": float(out.graft_stats["delta_e"][0, -1].item()),
    }
    gen_ids: list[int] = []
    for _ in range(max_new_tokens):
        if next_tok == eos_id:
            break
        gen_ids.append(next_tok)
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Early stop once a balanced top-level JSON object closes (saves decode latency)
        stripped = txt.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            break
        step_x = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        step_out = wrapped(
            step_x,
            past_key_values=kv,
            use_cache=True,
            logits_to_keep=1,
            disable_gate=disable_gate,
        )
        kv = step_out.past_key_values
        next_tok = int(step_out.logits[0, -1].argmax().item())
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), gen_ids, stats
