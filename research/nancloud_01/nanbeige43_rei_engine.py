#!/usr/bin/env python3
"""NANCLOUD-01 Frozen-Base Multi-Adapter LoRA Engine & Visit-Aware Recurrent Forward for Nanbeige4.3-3B.

Ports REI-META-01 (`0d0cf38b`) from Nanbeige4.2-3B to Nanbeige4.3-3B (`1839e48b`) with:
  - Exact 4-argument `_update_causal_mask` & `rope_theta = 120,000,000` float32 RoPE parity
  - Zero base-weight mutation (`requires_grad=False`, full base SHA-256 lock before & after)
  - Bit-exact `0.0`-diff rollback (`pass_weights = ({}, {})`)
  - Visit-aware per-loop adapter routing: `pass_weights = (w_pass0, w_pass1)` applied cleanly
    across Nanbeige4.3's 2 recurrent loops (`loop_share_kv = False`, separate KV cache layers
    `0..21` for Pass 0 and `22..43` for Pass 1!)
  - Native 6-coda CentiBeige activation capture (`p0_B07, p0_B14, p0_B22_norm, p1_B07, p1_B14, p1_B22_norm`)
  - Multi-token completion SFT with non-reentrant gradient checkpointing & `logits_to_keep`
  - Fast `use_cache=True` visit-aware greedy generation with real token & latency telemetry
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

try:
    from transformers.cache_utils import DynamicCache
except Exception:  # pragma: no cover
    DynamicCache = None  # type: ignore[assignment,misc]

try:
    from transformers.cache_utils import DynamicLayer
except Exception:  # pragma: no cover
    DynamicLayer = None  # type: ignore[assignment,misc]

TARGET_LAYER_INDICES: tuple[int, ...] = tuple(range(10, 22))
TARGET_PROJECTIONS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
DEFAULT_LORA_RANK: int = 8
DEFAULT_LORA_ALPHA: float = 16.0
SIX_CODA_HOOK_LAYERS: tuple[int, int, int] = (6, 13, 21)


class MultiAdapterLoRALinear(nn.Module):
    """Frozen `nn.Linear` base with named LoRA adapters and instant per-pass weight switching."""

    def __init__(self, base_linear: nn.Linear, rank: int = DEFAULT_LORA_RANK, alpha: float = DEFAULT_LORA_ALPHA):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.active_weights: dict[str, float] = {}

    def add_adapter(self, name: str, *, seed: int | None = None) -> None:
        dev = self.base.weight.device
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        a_init = torch.empty((self.rank, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        b_init = torch.zeros((self.out_features, self.rank), dtype=torch.float32)
        self.lora_A[name] = nn.Parameter(a_init.to(dev))
        self.lora_B[name] = nn.Parameter(b_init.to(dev))

    def set_trainable(self, adapter_name: str | None) -> None:
        for p in self.base.parameters():
            p.requires_grad_(False)
        for k, p in self.lora_A.items():
            p.requires_grad_(k == adapter_name)
        for k, p in self.lora_B.items():
            p.requires_grad_(k == adapter_name)

    def set_active_weights(self, weights: dict[str, float]) -> None:
        self.active_weights = {k: float(v) for k, v in weights.items() if abs(float(v)) > 1e-9}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active_weights:
            return out
        x_f = x.float()
        delta = torch.zeros_like(out, dtype=torch.float32)
        for name, w in self.active_weights.items():
            if name not in self.lora_A:
                raise KeyError(f"Adapter {name!r} not registered on MultiAdapterLoRALinear")
            A = self.lora_A[name]
            B = self.lora_B[name]
            delta = delta + (w * self.scaling) * ((x_f @ A.t()) @ B.t())
        return out + delta.to(out.dtype)


class NanCloudAdapterBank:
    """Manages named Rei LoRA specialist adapters on frozen Nanbeige4.3-3B (or MockNanbeige43)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_indices: tuple[int, ...] | None = None,
        projections: tuple[str, ...] = TARGET_PROJECTIONS,
        rank: int = DEFAULT_LORA_RANK,
        alpha: float = DEFAULT_LORA_ALPHA,
    ) -> None:
        self.model = model
        layers = model.model.layers  # type: ignore[union-attr]
        n_layers = len(layers)
        if layer_indices is None:
            layer_indices = TARGET_LAYER_INDICES if n_layers >= 22 else tuple(range(n_layers // 2, n_layers))
        self.layer_indices = tuple(layer_indices)
        self.projections = tuple(projections)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.wrappers: dict[str, MultiAdapterLoRALinear] = {}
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
                if isinstance(orig_mod, MultiAdapterLoRALinear):
                    wrap = orig_mod
                else:
                    wrap = MultiAdapterLoRALinear(orig_mod, rank=self.rank, alpha=self.alpha)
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
                    w.lora_A[name].copy_(w.lora_A[init_from])
                    w.lora_B[name].copy_(w.lora_B[init_from])
            total_params += w.lora_A[name].numel() + w.lora_B[name].numel()
        self.adapter_names.append(name)
        return int(total_params)

    def remove_adapter(self, name: str) -> None:
        self.freeze_all_adapters()
        self.rollback_to_base()
        for w in self.wrappers.values():
            if name in w.lora_A:
                del w.lora_A[name]
            if name in w.lora_B:
                del w.lora_B[name]
        if name in self.adapter_names:
            self.adapter_names.remove(name)

    def set_active_weights(self, weights: dict[str, float]) -> None:
        for w in self.wrappers.values():
            w.set_active_weights(weights)

    def rollback_to_base(self) -> None:
        self.set_active_weights({})

    def trainable_parameters(self, adapter_name: str) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for _k, w in sorted(self.wrappers.items()):
            w.set_trainable(adapter_name)
            params.append(w.lora_A[adapter_name])
            params.append(w.lora_B[adapter_name])
        return params

    def freeze_all_adapters(self) -> None:
        for w in self.wrappers.values():
            w.set_trainable(None)

    def load_adapter_state_fp16(self, adapter_name: str, state: dict[str, torch.Tensor]) -> None:
        if adapter_name not in self.adapter_names:
            self.add_adapter(adapter_name)
        with torch.no_grad():
            for key, w in sorted(self.wrappers.items()):
                dev_a = w.lora_A[adapter_name].device
                w.lora_A[adapter_name].copy_(state[f"{key}.A"].to(device=dev_a, dtype=torch.float32))
                w.lora_B[adapter_name].copy_(state[f"{key}.B"].to(device=dev_a, dtype=torch.float32))
        self.freeze_all_adapters()

    def export_adapter_state_fp16(self, adapter_name: str) -> tuple[dict[str, torch.Tensor], str, int]:
        state: dict[str, torch.Tensor] = {}
        h = hashlib.sha256()
        nbytes = 0
        for key, w in sorted(self.wrappers.items()):
            for tag, p in (("A", w.lora_A[adapter_name]), ("B", w.lora_B[adapter_name])):
                t = p.detach().cpu().to(torch.float16).contiguous()
                k = f"{key}.{tag}"
                state[k] = t
                raw = t.view(torch.uint8).numpy().tobytes()
                h.update(k.encode("utf-8"))
                h.update(raw)
                nbytes += len(raw)
        return state, h.hexdigest(), nbytes

    def hash_frozen_base_weights(self) -> str:
        """SHA-256 over ALL non-LoRA frozen base model parameters."""
        h = hashlib.sha256()
        for name, p in sorted(self.model.named_parameters(), key=lambda kv: kv[0]):
            if ".lora_A." in name or ".lora_B." in name:
                continue
            h.update(name.encode("utf-8"))
            t_cpu = p.detach().cpu().contiguous().view(torch.uint8)
            h.update(t_cpu.numpy().tobytes())
        return h.hexdigest()

    def params_per_adapter(self) -> int:
        return int(sum(self.rank * (w.in_features + w.out_features) for w in self.wrappers.values()))

    def active_adapter_params(self, pass_weights: tuple[dict[str, float], dict[str, float]]) -> dict[str, int]:
        p_one = self.params_per_adapter()
        p0_names = {k for k, v in pass_weights[0].items() if abs(v) > 1e-9}
        p1_names = {k for k, v in pass_weights[1].items() if abs(v) > 1e-9}
        union_names = p0_names | p1_names
        return {
            "pass0_active_adapters": len(p0_names),
            "pass1_active_adapters": len(p1_names),
            "unique_active_adapters": len(union_names),
            "active_adapter_params_per_pass_mean": round(0.5 * (len(p0_names) + len(p1_names)) * p_one),
            "unique_active_adapter_params": int(len(union_names) * p_one),
        }

    def cost_summary(self) -> dict[str, Any]:
        p_one = self.params_per_adapter()
        per_tok_macs = sum(2 * self.rank * (w.in_features + w.out_features) for w in self.wrappers.values())
        return {
            "wrapped_modules": len(self.wrappers),
            "layer_indices": list(self.layer_indices),
            "projections": list(self.projections),
            "lora_rank": self.rank,
            "lora_alpha": self.alpha,
            "params_per_adapter": p_one,
            "fp16_mb_per_adapter": round(p_one * 2 / (1024**2), 4),
            "overhead_mflops_per_token_per_loop": round(per_tok_macs / 1e6, 4),
            "overhead_mflops_per_token_2loops": round(2 * per_tok_macs / 1e6, 4),
        }


def reinit_rope_float32_nb43(model: Any, device: torch.device) -> None:
    """Restore exact float32 RoPE inv_freq (`rope_theta = 120,000,000` on Nanbeige4.3-3B)."""
    for layer in model.model.layers:
        attn = layer.self_attn
        if hasattr(attn, "_init_rope"):
            attn._init_rope()
        if hasattr(attn, "rotary_emb"):
            attn.rotary_emb.to(device)


def _get_six_coda_layer_indices(n_layers: int) -> tuple[int, int, int]:
    if n_layers >= 22:
        return SIX_CODA_HOOK_LAYERS
    return (max(0, n_layers // 3 - 1), max(0, (2 * n_layers) // 3 - 1), n_layers - 1)


def _build_causal_mask_nb43(
    inner: Any,
    inputs_embeds: torch.Tensor,
    cache_position: torch.Tensor,
    past_seen_tokens: int,
) -> torch.Tensor | None:
    if not hasattr(inner, "_update_causal_mask"):
        return None
    try:
        # Nanbeige4.3-3B signature: (attention_mask, input_tensor, cache_position, past_seen_tokens)
        return inner._update_causal_mask(None, inputs_embeds, cache_position, past_seen_tokens)
    except TypeError:
        # Fallback for 4.2 or mock signature
        return inner._update_causal_mask(None, inputs_embeds, cache_position, None, False)


def _init_dynamic_cache_nb43(num_loops: int, n_layers: int) -> Any:
    cache = DynamicCache()
    if (
        hasattr(cache, "layers")
        and getattr(cache, "layer_class_to_replicate", None) is None
        and DynamicLayer is not None
    ):
        total = num_loops * n_layers
        if len(cache.layers) < total:
            cache.layers.extend(DynamicLayer() for _ in range(total - len(cache.layers)))
    return cache


def forward_two_pass_nanbeige43(
    model: Any,
    input_ids: torch.Tensor,
    *,
    bank: NanCloudAdapterBank | None = None,
    pass_weights: tuple[dict[str, float], dict[str, float]] | None = None,
    capture_six_coda: bool = False,
    use_checkpoint: bool = False,
    logits_to_keep: int = 1,
    past_key_values: Any = None,
    use_cache: bool = False,
) -> tuple[torch.Tensor, np.ndarray | None, Any]:
    """Exact 2-pass Nanbeige4.3-3B forward supporting visit-aware per-loop adapter switching.

    When `pass_weights = (w_p0, w_p1)` is given:
      - Pass 0 (`loop_idx == 0`) executes with `bank.set_active_weights(w_p0)`
      - Inter-loop `inner.norm(hs)` runs identically to `NanbeigeModel.forward`
      - Pass 1 (`loop_idx == 1`) executes with `bank.set_active_weights(w_p1)`
      - Final `inner.norm(hs)` runs identically to `NanbeigeModel.forward`

    Returns:
      - `logits`: `[1, K, V]` for last `logits_to_keep` positions (or `[1, V]` if `logits_to_keep == 1`)
      - `six_coda`: optional float32 `[6, D]` for `(p0_B07, p0_B14, p0_B22_norm, p1_B07, p1_B14, p1_B22_norm)`
      - `next_cache`: updated `DynamicCache` if `use_cache=True` else `None`
    """
    inner = model.model
    bsz, seq_len = input_ids.shape
    assert bsz == 1, "NANCLOUD-01 uses batch_size=1 for exact BF16 parity & bounded VRAM."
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
            bank.set_active_weights(pass_weights[loop_idx])

        for li, layer in enumerate(inner.layers):
            if use_checkpoint and torch.is_grad_enabled() and (hs.requires_grad or li in target_set):

                def _run_layer(
                    x: torch.Tensor,
                    _layer: Any = layer,
                ) -> torch.Tensor:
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


def _json_balanced_complete(text: str) -> bool:
    s = text.strip()
    start = s.find("{")
    if start < 0:
        return False
    depth = 0
    in_str = False
    esc = False
    for ch in s[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return True
    return False


@torch.no_grad()
def generate_greedy_visit_aware(
    model: Any,
    tokenizer: Any,
    bank: NanCloudAdapterBank,
    prompt_ids: torch.Tensor,
    *,
    pass_weights: tuple[dict[str, float], dict[str, float]],
    max_new_tokens: int = 48,
    stop_on_json_close: bool = True,
    stop_on_newline: bool = False,
    capture_six_coda: bool = False,
) -> dict[str, Any]:
    """Deterministic greedy decode with native `use_cache=True` and visit-aware per-loop adapters."""
    model.eval()
    device = prompt_ids.device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", None)

    use_kv = DynamicCache is not None and not getattr(model, "_disable_kv_cache", False)
    t0 = time.perf_counter()

    # Prefill prompt once (captures 6-coda activations on prompt tail if requested!)
    logits_first, six_coda, pkv = forward_two_pass_nanbeige43(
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
            logits_step, _, pkv = forward_two_pass_nanbeige43(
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
            logits_step, _, _ = forward_two_pass_nanbeige43(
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


def train_rei_adapter_sft(
    model: Any,
    tokenizer: Any,
    bank: NanCloudAdapterBank,
    adapter_name: str,
    examples: list[tuple[str, str]],
    *,
    active_frozen_base_adapters: dict[str, float] | None = None,
    epochs: int = 4,
    grad_accum: int = 6,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train ONE named Rei LoRA adapter via multi-token completion SFT on frozen Nanbeige4.3-3B."""
    t0 = time.perf_counter()
    if device is None:
        device = next(model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", None)

    active_w = dict(active_frozen_base_adapters or {})
    active_w[adapter_name] = 1.0
    pass_w = (active_w, active_w)
    bank.set_active_weights(active_w)
    params = bank.trainable_parameters(adapter_name)
    for p in params:
        p.grad = None

    # Pre-tokenize prompt + target completion + EOS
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
    assert n_ex > 0, f"Zero valid SFT examples for adapter {adapter_name!r}"
    total_micro = n_ex * epochs
    total_opt_steps = max(1, math.ceil(total_micro / grad_accum))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    rng = random.Random(seed)
    model.eval()

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    losses_all: list[float] = []
    opt_steps_done = 0
    micro_done = 0
    opt.zero_grad(set_to_none=True)

    for _ep in range(epochs):
        order = list(range(n_ex))
        rng.shuffle(order)
        for idx in order:
            full_ids, tgt_len = encoded[idx]
            # Need logits for positions [prompt_len - 1 .. full_len - 2] -> last (tgt_len + 1) positions sliced [:-1]
            keep = tgt_len + 1
            logits, _, _ = forward_two_pass_nanbeige43(
                model,
                full_ids,
                bank=bank,
                pass_weights=pass_w,
                capture_six_coda=False,
                use_checkpoint=True,
                logits_to_keep=keep,
                use_cache=False,
            )
            shift_logits = logits[:, :-1, :].contiguous().float().view(-1, logits.shape[-1])
            shift_labels = full_ids[:, -tgt_len:].contiguous().view(-1)
            loss = F.cross_entropy(shift_logits, shift_labels)
            losses_all.append(float(loss.detach().item()))
            (loss / float(grad_accum)).backward()
            micro_done += 1

            if micro_done % grad_accum == 0 or micro_done == total_micro:
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                frac = opt_steps_done / max(total_opt_steps, 1)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps_done += 1

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if is_cuda else 0.0
    bank.freeze_all_adapters()
    bank.rollback_to_base()
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    first_slice = losses_all[: min(16, len(losses_all))]
    last_slice = losses_all[-min(16, len(losses_all)) :]
    return {
        "adapter_name": adapter_name,
        "n_examples": n_ex,
        "total_target_tokens_per_epoch": total_target_tokens,
        "epochs": epochs,
        "grad_accum": grad_accum,
        "total_micro_steps": micro_done,
        "optimizer_steps": opt_steps_done,
        "lr_peak": lr,
        "active_frozen_composition": dict(active_frozen_base_adapters or {}),
        "loss_initial_mean": round(float(np.mean(first_slice)), 5),
        "loss_final_mean": round(float(np.mean(last_slice)), 5),
        "peak_vram_allocated_mib": peak_vram_mib,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Lightweight Mock Nanbeige4.3-3B for Deterministic CPU Dry-Run & Unit Tests
# =============================================================================


class _MockAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor]:
        del kwargs
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        seq = q.shape[1]
        mask = torch.triu(torch.ones((seq, seq), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -1e4)
        ctx = torch.matmul(F.softmax(scores, dim=-1), v)
        return (self.o_proj(ctx),)


class _MockDecoderLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _MockAttn(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor]:
        h = hidden_states + self.self_attn(hidden_states, **kwargs)[0]
        h = h + self.mlp(h)
        return (h,)


class _MockRMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        return (x.float() / rms).to(x.dtype) * self.weight


class _MockInnerModel(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([_MockDecoderLayer(d) for _ in range(n_layers)])
        self.norm = _MockRMSNorm(d)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
        del use_cache
        hs = self.embed_tokens(input_ids)
        for _ in range(2):
            for layer in self.layers:
                hs = layer(hs)[0]
            hs = self.norm(hs)
        return type("MockOut", (), {"last_hidden_state": hs})()


class MockNanbeige43Config:
    skip_loop_final_norm = False
    eos_token_id = 3
    num_loops = 2


class MockNanbeige43(nn.Module):
    """Tiny 2-loop Nanbeige4.3-shaped model for offline CPU verification (0 GPU VRAM)."""

    _disable_kv_cache = True

    def __init__(self, vocab_size: int = 128, d: int = 32, n_layers: int = 6) -> None:
        super().__init__()
        self.config = MockNanbeige43Config()
        self.model = _MockInnerModel(vocab_size, d, n_layers)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)


class MockCharTokenizer:
    eos_token_id = 3

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [4 + (ord(c) % 120) for c in text[:96]]
        return [1, *ids] if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i < 4:
                continue
            out.append(chr(32 + ((i - 4) % 95)))
        return "".join(out)
