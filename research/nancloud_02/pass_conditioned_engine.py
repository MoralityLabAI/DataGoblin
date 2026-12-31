#!/usr/bin/env python3
"""NANCLOUD-02 Pass-Conditioned Multi-Adapter LoRA Engine on Frozen Nanbeige4.3-3B.

Directly addresses NANCLOUD-01's empirical finding that Nanbeige4.3-3B's `InterLoopRMSNorm`
introduces a ~7.2x exit RMS jump and ~38.6 deg polar rotation between Pass 0 (`loop_idx == 0`)
and Pass 1 (`loop_idx == 1`):
  - Each named adapter owns UNTIED pass-indexed LoRA branches `(A_p0, B_p0)` and `(A_p1, B_p1)`
    at half-rank (`rank_per_pass = 4`, `alpha = 8.0`), achieving EXACT parameter parity with
    NANCLOUD-01 (`2,555,904` total params / `4.875 MiB` FP16 per adapter) while halving active
    adapter parameters per recurrent pass (`1,277,952` per pass).
  - Supports **interface-alignment training** (`interface_align_prob = 0.25`): during cultivation,
    randomly pairs `(adapter_p0, base_p1)` and `(base_p0, adapter_p1)` alongside `(adapter_p0, adapter_p1)`
    so both branches stay calibrated to the frozen `InterLoopRMSNorm` interface and compose cleanly
    across distinct Pass-0 -> Pass-1 specialist pairs.
  - Supports non-destructive warm-start cloning (`add_adapter(..., init_from=...)`) so Cycle 1/2/3
    sleep checkpoints remain bit-exact and allow instant `0.0`-diff rollback across ALL cycle boundaries.
"""

from __future__ import annotations

import gc
import hashlib
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from research.nancloud_01.nanbeige43_rei_engine import (
    TARGET_LAYER_INDICES,
    TARGET_PROJECTIONS,
    DynamicCache,
    _build_causal_mask_nb43,
    _get_six_coda_layer_indices,
    _init_dynamic_cache_nb43,
    _json_balanced_complete,
)

DEFAULT_PC_RANK_PER_PASS: int = 4
DEFAULT_PC_ALPHA_PER_PASS: float = 8.0


class PassConditionedLoRALinear(nn.Module):
    """Frozen `nn.Linear` with untied Pass-0 (`loop_idx=0`) and Pass-1 (`loop_idx=1`) LoRA banks."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank_per_pass: int = DEFAULT_PC_RANK_PER_PASS,
        alpha_per_pass: float = DEFAULT_PC_ALPHA_PER_PASS,
    ) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank_per_pass = int(rank_per_pass)
        self.alpha_per_pass = float(alpha_per_pass)
        self.scaling = self.alpha_per_pass / float(self.rank_per_pass)

        self.lora_A_p0 = nn.ParameterDict()
        self.lora_B_p0 = nn.ParameterDict()
        self.lora_A_p1 = nn.ParameterDict()
        self.lora_B_p1 = nn.ParameterDict()
        self.active_loop_idx: int = 0
        self.active_weights: dict[str, float] = {}

    def add_adapter(self, name: str, *, seed: int | None = None) -> None:
        dev = self.base.weight.device
        for loop_idx, (a_dict, b_dict) in enumerate(
            ((self.lora_A_p0, self.lora_B_p0), (self.lora_A_p1, self.lora_B_p1))
        ):
            gen = torch.Generator(device="cpu")
            if seed is not None:
                gen.manual_seed(seed + loop_idx * 997)
            a_init = torch.empty((self.rank_per_pass, self.in_features), dtype=torch.float32)
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
            b_init = torch.zeros((self.out_features, self.rank_per_pass), dtype=torch.float32)
            a_dict[name] = nn.Parameter(a_init.to(dev))
            b_dict[name] = nn.Parameter(b_init.to(dev))

    def set_trainable(self, adapter_name: str | None) -> None:
        for p in self.base.parameters():
            p.requires_grad_(False)
        for d in (self.lora_A_p0, self.lora_B_p0, self.lora_A_p1, self.lora_B_p1):
            for k, p in d.items():
                p.requires_grad_(k == adapter_name)

    def set_loop_weights(self, loop_idx: int, weights: dict[str, float]) -> None:
        self.active_loop_idx = int(loop_idx)
        self.active_weights = {k: float(v) for k, v in weights.items() if abs(float(v)) > 1e-9}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active_weights:
            return out
        a_dict = self.lora_A_p0 if self.active_loop_idx == 0 else self.lora_A_p1
        b_dict = self.lora_B_p0 if self.active_loop_idx == 0 else self.lora_B_p1
        x_f = x.float()
        delta = torch.zeros_like(out, dtype=torch.float32)
        for name, w in self.active_weights.items():
            if name not in a_dict:
                raise KeyError(f"Pass-conditioned adapter {name!r} missing on loop {self.active_loop_idx}")
            delta = delta + (w * self.scaling) * ((x_f @ a_dict[name].t()) @ b_dict[name].t())
        return out + delta.to(out.dtype)


class PassConditionedAdapterBank:
    """Manages pass-conditioned Rei adapters on frozen Nanbeige4.3-3B (exact 2.56M parity)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_indices: tuple[int, ...] | None = None,
        projections: tuple[str, ...] = TARGET_PROJECTIONS,
        rank_per_pass: int = DEFAULT_PC_RANK_PER_PASS,
        alpha_per_pass: float = DEFAULT_PC_ALPHA_PER_PASS,
    ) -> None:
        self.model = model
        layers = model.model.layers  # type: ignore[union-attr]
        n_layers = len(layers)
        if layer_indices is None:
            layer_indices = TARGET_LAYER_INDICES if n_layers >= 22 else tuple(range(n_layers // 2, n_layers))
        self.layer_indices = tuple(layer_indices)
        self.projections = tuple(projections)
        self.rank_per_pass = int(rank_per_pass)
        self.alpha_per_pass = float(alpha_per_pass)
        self.wrappers: dict[str, PassConditionedLoRALinear] = {}
        self.adapter_names: list[str] = []
        self._install_wrappers()

    def _install_wrappers(self) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)
        layers = self.model.model.layers  # type: ignore[union-attr]
        for li in self.layer_indices:
            attn = layers[li].self_attn
            for proj_name in self.projections:
                orig_mod = getattr(attn, proj_name)
                if isinstance(orig_mod, PassConditionedLoRALinear):
                    wrap = orig_mod
                else:
                    wrap = PassConditionedLoRALinear(
                        orig_mod, rank_per_pass=self.rank_per_pass, alpha_per_pass=self.alpha_per_pass
                    )
                    setattr(attn, proj_name, wrap)
                self.wrappers[f"L{li}.{proj_name}"] = wrap

    def add_adapter(self, name: str, *, seed: int = 42, init_from: str | None = None) -> int:
        if name in self.adapter_names:
            raise ValueError(f"Adapter {name!r} already exists")
        total_params = 0
        for idx, (_key, w) in enumerate(sorted(self.wrappers.items())):
            w.add_adapter(name, seed=seed + idx * 17)
            if init_from is not None:
                with torch.no_grad():
                    w.lora_A_p0[name].copy_(w.lora_A_p0[init_from])
                    w.lora_B_p0[name].copy_(w.lora_B_p0[init_from])
                    w.lora_A_p1[name].copy_(w.lora_A_p1[init_from])
                    w.lora_B_p1[name].copy_(w.lora_B_p1[init_from])
            total_params += (
                w.lora_A_p0[name].numel()
                + w.lora_B_p0[name].numel()
                + w.lora_A_p1[name].numel()
                + w.lora_B_p1[name].numel()
            )
        self.adapter_names.append(name)
        return int(total_params)

    def remove_adapter(self, name: str) -> None:
        self.freeze_all_adapters()
        self.rollback_to_base()
        for w in self.wrappers.values():
            for d in (w.lora_A_p0, w.lora_B_p0, w.lora_A_p1, w.lora_B_p1):
                if name in d:
                    del d[name]
        if name in self.adapter_names:
            self.adapter_names.remove(name)

    def set_loop_weights(self, loop_idx: int, weights: dict[str, float]) -> None:
        for w in self.wrappers.values():
            w.set_loop_weights(loop_idx, weights)

    def rollback_to_base(self) -> None:
        self.set_loop_weights(0, {})
        self.set_loop_weights(1, {})

    def trainable_parameters(self, adapter_name: str) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for _k, w in sorted(self.wrappers.items()):
            w.set_trainable(adapter_name)
            params.extend(
                [
                    w.lora_A_p0[adapter_name],
                    w.lora_B_p0[adapter_name],
                    w.lora_A_p1[adapter_name],
                    w.lora_B_p1[adapter_name],
                ]
            )
        return params

    def freeze_all_adapters(self) -> None:
        for w in self.wrappers.values():
            w.set_trainable(None)

    def load_adapter_state_fp16(self, adapter_name: str, state: dict[str, torch.Tensor]) -> None:
        if adapter_name not in self.adapter_names:
            self.add_adapter(adapter_name)
        with torch.no_grad():
            for key, w in sorted(self.wrappers.items()):
                dev = w.lora_A_p0[adapter_name].device
                w.lora_A_p0[adapter_name].copy_(state[f"{key}.p0.A"].to(device=dev, dtype=torch.float32))
                w.lora_B_p0[adapter_name].copy_(state[f"{key}.p0.B"].to(device=dev, dtype=torch.float32))
                w.lora_A_p1[adapter_name].copy_(state[f"{key}.p1.A"].to(device=dev, dtype=torch.float32))
                w.lora_B_p1[adapter_name].copy_(state[f"{key}.p1.B"].to(device=dev, dtype=torch.float32))
        self.freeze_all_adapters()

    def export_adapter_state_fp16(self, adapter_name: str) -> tuple[dict[str, torch.Tensor], str, int]:
        state: dict[str, torch.Tensor] = {}
        h = hashlib.sha256()
        nbytes = 0
        for key, w in sorted(self.wrappers.items()):
            pairs = (
                ("p0.A", w.lora_A_p0[adapter_name]),
                ("p0.B", w.lora_B_p0[adapter_name]),
                ("p1.A", w.lora_A_p1[adapter_name]),
                ("p1.B", w.lora_B_p1[adapter_name]),
            )
            for tag, p in pairs:
                t = p.detach().cpu().to(torch.float16).contiguous()
                k = f"{key}.{tag}"
                state[k] = t
                raw = t.view(torch.uint8).numpy().tobytes()
                h.update(k.encode("utf-8"))
                h.update(raw)
                nbytes += len(raw)
        return state, h.hexdigest(), nbytes

    def hash_frozen_base_weights(self) -> str:
        h = hashlib.sha256()
        for name, p in sorted(self.model.named_parameters(), key=lambda kv: kv[0]):
            if ".lora_A_" in name or ".lora_B_" in name:
                continue
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def params_per_pass_branch(self) -> int:
        return sum(self.rank_per_pass * (w.in_features + w.out_features) for w in self.wrappers.values())

    def params_per_adapter(self) -> int:
        return 2 * self.params_per_pass_branch()

    def active_adapter_params(self, pass_weights: tuple[dict[str, float], dict[str, float]]) -> dict[str, int]:
        p_branch = self.params_per_pass_branch()
        p0_names = {k for k, v in pass_weights[0].items() if abs(v) > 1e-9}
        p1_names = {k for k, v in pass_weights[1].items() if abs(v) > 1e-9}
        return {
            "pass0_active_branches": len(p0_names),
            "pass1_active_branches": len(p1_names),
            "active_adapter_params_per_pass_mean": round(0.5 * (len(p0_names) + len(p1_names)) * p_branch),
            "total_active_branch_params_2passes": (len(p0_names) + len(p1_names)) * p_branch,
        }

    def cost_summary(self) -> dict[str, Any]:
        p_branch = self.params_per_pass_branch()
        p_tot = 2 * p_branch
        return {
            "pass_conditioned": True,
            "wrapped_modules": len(self.wrappers),
            "layer_indices": list(self.layer_indices),
            "projections": list(self.projections),
            "rank_per_pass": self.rank_per_pass,
            "alpha_per_pass": self.alpha_per_pass,
            "params_per_pass_branch": p_branch,
            "total_params_per_adapter": p_tot,
            "fp16_mb_per_adapter": round(p_tot * 2 / (1024**2), 4),
        }


def forward_two_pass_pc(
    model: Any,
    input_ids: torch.Tensor,
    *,
    bank: PassConditionedAdapterBank | None = None,
    pass_weights: tuple[dict[str, float], dict[str, float]] | None = None,
    capture_six_coda: bool = False,
    use_checkpoint: bool = False,
    logits_to_keep: int = 1,
    past_key_values: Any = None,
    use_cache: bool = False,
) -> tuple[torch.Tensor, np.ndarray | None, Any]:
    """Exact 2-pass Nanbeige4.3-3B forward routing loop_idx=0 -> p0 and loop_idx=1 -> p1."""
    inner = model.model
    bsz, seq_len = input_ids.shape
    assert bsz == 1
    device = input_ids.device
    n_layers = len(inner.layers)
    num_loops = 2
    hook_a, hook_b, _ = _get_six_coda_layer_indices(n_layers)
    target_set = set(bank.layer_indices) if bank is not None else set(TARGET_LAYER_INDICES)

    past_seen = 0
    if use_cache:
        if past_key_values is None:
            past_key_values = _init_dynamic_cache_nb43(num_loops, n_layers)
        past_seen = int(past_key_values.get_seq_length())

    inputs_embeds = inner.embed_tokens(input_ids)
    cache_position = torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)
    position_ids = cache_position.unsqueeze(0)
    causal_mask = _build_causal_mask_nb43(inner, inputs_embeds, cache_position, past_seen)

    hs = inputs_embeds
    visit_vecs: list[np.ndarray] = []
    next_cache = past_key_values

    for loop_idx in range(num_loops):
        if bank is not None and pass_weights is not None:
            bank.set_loop_weights(loop_idx, pass_weights[loop_idx])

        for li, layer in enumerate(inner.layers):
            if use_checkpoint and torch.is_grad_enabled() and (hs.requires_grad or li in target_set):

                def _run_layer(
                    x: torch.Tensor,
                    _layer: Any = layer,
                    _lidx: int = loop_idx,
                    _pw: dict[str, float] | None = (pass_weights[loop_idx] if pass_weights is not None else None),
                ) -> torch.Tensor:
                    # Re-apply active loop index cleanly during checkpoint recomputation!
                    if bank is not None and _pw is not None:
                        bank.set_loop_weights(_lidx, _pw)
                    out = _layer(
                        x,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        past_key_value=None,
                        output_attentions=False,
                        use_cache=False,
                        cache_position=cache_position,
                    )
                    return out[0]

                hs = checkpoint(_run_layer, hs, use_reentrant=False)
            else:
                l_kwargs: dict[str, Any] = {}
                if use_cache:
                    l_kwargs["cache_layer_idx"] = loop_idx * n_layers + li
                layer_out = layer(
                    hs,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values if use_cache else None,
                    output_attentions=False,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **l_kwargs,
                )
                hs = layer_out[0]
                if use_cache and len(layer_out) > 1:
                    next_cache = layer_out[1]

            if capture_six_coda and li in (hook_a, hook_b):
                visit_vecs.append(hs[0, -1, :].detach().float().cpu().numpy())

        if not getattr(model.config, "skip_loop_final_norm", False):
            hs = inner.norm(hs)
        if capture_six_coda:
            visit_vecs.append(hs[0, -1, :].detach().float().cpu().numpy())

    if getattr(model.config, "skip_loop_final_norm", False):
        hs = inner.norm(hs)
        if capture_six_coda and visit_vecs:
            visit_vecs[-1] = hs[0, -1, :].detach().float().cpu().numpy()

    logits = model.lm_head(hs[:, -1, :]) if logits_to_keep == 1 else model.lm_head(hs[:, -logits_to_keep:, :])
    six_coda = np.stack(visit_vecs, axis=0) if capture_six_coda else None
    return logits, six_coda, (next_cache if use_cache else None)


@torch.no_grad()
def generate_greedy_pc(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    prompt_ids: torch.Tensor,
    *,
    pass_weights: tuple[dict[str, float], dict[str, float]],
    max_new_tokens: int = 80,
    stop_on_json_close: bool = True,
    stop_on_newline: bool = False,
    capture_six_coda: bool = False,
) -> dict[str, Any]:
    """Deterministic greedy decode with KV cache and pass-conditioned (p0, p1) adapters."""
    model.eval()
    device = prompt_ids.device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", None)

    use_kv = DynamicCache is not None and not getattr(model, "_disable_kv_cache", False)
    t0 = time.perf_counter()

    logits_first, six_coda, pkv = forward_two_pass_pc(
        model,
        prompt_ids,
        bank=bank,
        pass_weights=pass_weights,
        capture_six_coda=capture_six_coda,
        use_checkpoint=False,
        logits_to_keep=1,
        past_key_values=None,
        use_cache=use_kv,
    )
    first_logits_cpu = logits_first[0].detach().float().cpu()
    gen_ids: list[int] = []
    cur_ids = prompt_ids
    next_tok = int(torch.argmax(logits_first[0]).item())

    for _step in range(max_new_tokens):
        if eos_id is not None and next_tok == int(eos_id):
            break
        gen_ids.append(next_tok)
        decoded_so_far = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if stop_on_json_close and _json_balanced_complete(decoded_so_far):
            break
        if stop_on_newline and "\n" in decoded_so_far.lstrip():
            break
        if len(gen_ids) >= max_new_tokens:
            break

        next_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        if use_kv:
            logits_step, _, pkv = forward_two_pass_pc(
                model,
                next_t,
                bank=bank,
                pass_weights=pass_weights,
                capture_six_coda=False,
                use_checkpoint=False,
                logits_to_keep=1,
                past_key_values=pkv,
                use_cache=True,
            )
        else:
            cur_ids = torch.cat([cur_ids, next_t], dim=1)
            logits_step, _, _ = forward_two_pass_pc(
                model,
                cur_ids,
                bank=bank,
                pass_weights=pass_weights,
                capture_six_coda=False,
                use_checkpoint=False,
                logits_to_keep=1,
                past_key_values=None,
                use_cache=False,
            )
        next_tok = int(torch.argmax(logits_step[0]).item())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return {
        "text": text,
        "generated_token_ids": gen_ids,
        "n_prompt_tokens": int(prompt_ids.shape[1]),
        "n_generated_tokens": len(gen_ids),
        "total_tokens": int(prompt_ids.shape[1]) + len(gen_ids),
        "latency_ms": round(elapsed_ms, 2),
        "six_coda": six_coda,
        "first_token_logits": first_logits_cpu,
    }


def train_pass_conditioned_adapter_sft(
    model: Any,
    tokenizer: Any,
    bank: PassConditionedAdapterBank,
    adapter_name: str,
    examples: list[tuple[str, str]],
    *,
    active_frozen_base_adapters: dict[str, float] | None = None,
    epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    interface_align_prob: float = 0.25,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train ONE pass-conditioned Rei adapter with interface-alignment dropout & cosine LR.

    IMPORTANT: Because `_run_layer` re-applies `bank.set_loop_weights(_lidx, _pw)` inside the
    non-reentrant checkpoint closure, Pass-0 and Pass-1 gradients stay 100% segregated during
    recomputation — never bleeding `p1` weights into `p0` backward passes!
    """
    t0 = time.perf_counter()
    if device is None:
        device = next(model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", None)

    base_frozen = dict(active_frozen_base_adapters or {})
    full_w = {**base_frozen, adapter_name: 1.0}
    params = bank.trainable_parameters(adapter_name)
    for p in params:
        p.grad = None

    encoded: list[tuple[torch.Tensor, int]] = []
    total_target_tokens = 0
    for prompt_txt, target_txt in examples:
        add_sp = not prompt_txt.startswith("<|im_start|>")
        p_ids = tokenizer.encode(prompt_txt, add_special_tokens=add_sp)
        t_ids = tokenizer.encode(target_txt, add_special_tokens=False)
        if eos_id is not None:
            t_ids = [*t_ids, int(eos_id)]
        if not t_ids:
            continue
        full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
        encoded.append((full_ids, len(t_ids)))
        total_target_tokens += len(t_ids)

    n_ex = len(encoded)
    assert n_ex > 0, f"Zero valid SFT examples for {adapter_name!r}"
    total_micro = n_ex * epochs
    total_opt_steps = max(1, math.ceil(total_micro / grad_accum))
    warmup_steps = max(1, total_opt_steps // 10)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    rng = random.Random(seed)
    model.eval()

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    losses_all: list[float] = []
    mode_counts = {"joint": 0, "p0_only": 0, "p1_only": 0}
    opt_steps_done = 0
    micro_done = 0
    opt.zero_grad(set_to_none=True)

    for _ep in range(epochs):
        order = list(range(n_ex))
        rng.shuffle(order)
        for idx in order:
            full_ids, tgt_len = encoded[idx]
            u = rng.random()
            if interface_align_prob > 0.0 and u < interface_align_prob:
                pw = (base_frozen, full_w)
                mode_counts["p1_only"] += 1
            elif interface_align_prob > 0.0 and u < 2.0 * interface_align_prob:
                pw = (full_w, base_frozen)
                mode_counts["p0_only"] += 1
            else:
                pw = (full_w, full_w)
                mode_counts["joint"] += 1

            logits, _, _ = forward_two_pass_pc(
                model,
                full_ids,
                bank=bank,
                pass_weights=pw,
                capture_six_coda=False,
                use_checkpoint=True,
                logits_to_keep=tgt_len + 1,
                use_cache=False,
            )
            shift_logits = logits[:, :-1, :].contiguous().float().view(-1, logits.shape[-1])
            shift_labels = full_ids[:, -tgt_len:].contiguous().view(-1)
            loss = F.cross_entropy(shift_logits, shift_labels)
            losses_all.append(float(loss.detach().item()))
            (loss / float(grad_accum)).backward()
            micro_done += 1

            if micro_done % grad_accum == 0 or micro_done == total_micro:
                step_next = opt_steps_done + 1
                if step_next <= warmup_steps:
                    cur_lr = lr * float(step_next) / float(warmup_steps)
                else:
                    prog = (step_next - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps_done += 1

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    n_tail = max(1, min(16, len(losses_all)))
    return {
        "adapter_name": adapter_name,
        "pass_conditioned": True,
        "interface_align_prob": interface_align_prob,
        "pass_mode_counts": mode_counts,
        "n_examples": n_ex,
        "epochs": epochs,
        "grad_accum": grad_accum,
        "lr": lr,
        "optimizer_steps": opt_steps_done,
        "total_target_tokens_per_epoch": total_target_tokens,
        "loss_initial_mean": round(float(np.mean(losses_all[:n_tail])), 5),
        "loss_final_mean": round(float(np.mean(losses_all[-n_tail:])), 5),
        "peak_vram_allocated_mib": peak_vram_mib,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
