"""Recurrent Qwen3.5 text-backbone wrapper for QWEN-GIMME-01 (Q0 / Q1 / Q2).

Supports BOTH `Qwen/Qwen3.5-0.8B` (24 physical blocks, primary Colab TPU v5e-1 target)
and `Qwen/Qwen3.5-4B` (32 physical blocks, scale-up profile) without copying any
physical decoder blocks or mutating physical `layer_idx` attributes.

TPU v5e / XLA features:
  - Uses static-shape sequence-axis chunked cross-entropy (`compute_static_chunked_causal_lm_loss`)
    so training never recompiles XLA graphs or triggers per-step `.item()` host syncs.
  - Supports `use_xla_delta_rule=True` (exact 6-step nilpotent MXU matrix-squaring inverse
    for GatedDeltaNet, zero `solve_triangular` / CUDA Triton dependencies).
  - Supports `StaticVisitIndexedHybridCache` for zero-recompilation autoregressive decode.
  - Preserves non-persistent FP32 `rotary_emb.inv_freq` buffers across BF16 casts & reloads.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep

from .bpd_observer import ReadOnlyVisitBPDObserver
from .schedules import ExecutionSchedule, build_schedule, verify_qwen35_hybrid_config
from .visit_cache import StaticVisitIndexedHybridCache, VisitIndexedHybridCache, validate_cache_for_schedule
from .xla_delta_rule import compute_static_chunked_causal_lm_loss, use_xla_delta_rule

PINNED_QWEN35_08B_REPO = "Qwen/Qwen3.5-0.8B"
PINNED_QWEN35_08B_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
PINNED_QWEN35_4B_REPO = "Qwen/Qwen3.5-4B"
PINNED_QWEN35_4B_REVISION = "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97"

UNSUPPORTED_MULTIMODAL_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "mm_token_type_ids",
    "mm_encoder_outputs",
)


def compute_chunked_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape sequence-axis chunked cross-entropy (XLA/TPU and CUDA safe)."""
    return compute_static_chunked_causal_lm_loss(
        hidden_states,
        lm_head_weight,
        labels,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )


class RecurrentQwen35ForCausalLM(nn.Module):
    """Text-only Qwen3.5 CausalLM executing any verified QWEN-GIMME-01 LSA schedule."""

    def __init__(
        self,
        backbone: Qwen3_5ForCausalLM,
        schedule: ExecutionSchedule,
        *,
        gradient_checkpointing: bool = False,
        bpd_observer: ReadOnlyVisitBPDObserver | None = None,
        xla_delta_rule: bool = False,
        use_xla_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(backbone, Qwen3_5ForCausalLM):
            raise TypeError(f"Expected Qwen3_5ForCausalLM backbone, got {type(backbone).__name__}")
        self.hybrid_audit = verify_qwen35_hybrid_config(
            backbone.config,
            expected_num_layers=schedule.num_physical_layers,
        )
        if len(backbone.model.layers) != schedule.num_physical_layers:
            raise ValueError(
                f"Backbone has {len(backbone.model.layers)} physical layers, "
                f"schedule expects {schedule.num_physical_layers}"
            )
        self.backbone = backbone
        self.config: Qwen3_5TextConfig = backbone.config
        self.schedule = schedule
        self.bpd_observer = bpd_observer
        self.xla_delta_rule = bool(xla_delta_rule)
        self._use_xla_checkpoint = bool(use_xla_checkpoint)
        self._gradient_checkpointing = bool(gradient_checkpointing)
        self.set_gradient_checkpointing(self._gradient_checkpointing)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._gradient_checkpointing = bool(enabled)
        if self._gradient_checkpointing:
            base_ckpt: Any = None
            ckpt_kwargs: dict[str, Any] = {}
            if self._use_xla_checkpoint:
                try:
                    from torch_xla.utils.checkpoint import checkpoint as xla_ckpt

                    base_ckpt = xla_ckpt
                except Exception:
                    base_ckpt = None

            if base_ckpt is None:
                if hasattr(self.backbone, "activation_checkpointing_enable"):
                    self.backbone.activation_checkpointing_enable(
                        activation_checkpointing_kwargs={"use_reentrant": False}
                    )
                else:
                    self.backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                base_ckpt = torch.utils.checkpoint.checkpoint
                ckpt_kwargs = {"use_reentrant": False}
            else:
                self.backbone.model.gradient_checkpointing = True

            # Wrap checkpoint recomputation so `xla_delta_rule` stays active identically
            # during BOTH forward and backward activation-checkpoint recomputation.
            use_xla_rule = self.xla_delta_rule

            def _xla_aware_ckpt(func: Any, *args: Any, **kwargs: Any) -> Any:
                def _wrapped(*inner_args: Any, **inner_kwargs: Any) -> Any:
                    with use_xla_delta_rule(use_xla_rule):
                        return func(*inner_args, **inner_kwargs)

                call_kw = dict(ckpt_kwargs)
                call_kw.update(kwargs)
                return base_ckpt(_wrapped, *args, **call_kw)

            for layer in self.backbone.model.layers:
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = _xla_aware_ckpt
        else:
            if hasattr(self.backbone, "activation_checkpointing_disable"):
                self.backbone.activation_checkpointing_disable()
            else:
                self.backbone.gradient_checkpointing_disable()

    def set_schedule(self, schedule: ExecutionSchedule) -> None:
        if schedule.num_physical_layers != len(self.backbone.model.layers):
            raise ValueError("Schedule physical layer count mismatch")
        self.schedule = schedule
        if self.bpd_observer is not None:
            self.bpd_observer = ReadOnlyVisitBPDObserver(
                schedule=schedule,
                capture_vectors_cpu=self.bpd_observer.capture_vectors_cpu,
            )

    def allocate_cache(self, *, static_max_cache_len: int | None = None) -> VisitIndexedHybridCache:
        if static_max_cache_len is not None:
            return StaticVisitIndexedHybridCache(self.schedule, max_cache_len=static_max_cache_len)
        return VisitIndexedHybridCache(self.schedule)

    def shared_weight_audit(self) -> dict[str, Any]:
        """Verify zero weight duplication across visits and exact tied lexical weights."""
        unique_params = list(set(self.backbone.parameters()))
        unique_count = sum(p.numel() for p in unique_params)
        embed_ptr = int(self.backbone.model.embed_tokens.weight.data_ptr())
        head_ptr = int(self.backbone.lm_head.weight.data_ptr())

        visit_ptrs: dict[int, set[int]] = {}
        activated_layer_params = 0
        for visit in self.schedule.visits:
            layer = self.backbone.model.layers[visit.physical_layer_idx]
            first_param = next(layer.parameters())
            visit_ptrs.setdefault(visit.physical_layer_idx, set()).add(int(first_param.data_ptr()))
            activated_layer_params += sum(p.numel() for p in layer.parameters())

        all_shared_identical = all(len(ptrs) == 1 for ptrs in visit_ptrs.values())
        embed_plus_norm = self.backbone.model.embed_tokens.weight.numel() + self.backbone.model.norm.weight.numel()
        return {
            "arm": self.schedule.arm,
            "profile": self.schedule.profile,
            "lsa_word": self.schedule.lsa_word,
            "unique_parameters": unique_count,
            "activated_visit_parameters": embed_plus_norm + activated_layer_params,
            "physical_blocks": len(self.backbone.model.layers),
            "logical_visits": self.schedule.num_visits,
            "tied_embed_lm_head": embed_ptr == head_ptr,
            "all_repeated_visits_share_exact_data_ptr": all_shared_identical,
            "physical_visit_counts": self.schedule.physical_visit_counts,
        }

    def forward_hidden(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Cache | None]:
        for bad_key in UNSUPPORTED_MULTIMODAL_KEYS:
            if kwargs.get(bad_key) is not None:
                raise NotImplementedError(
                    f"QWEN-GIMME-01 is text-only; multimodal argument {bad_key!r} is explicitly unsupported."
                )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

        text_model = self.backbone.model
        if inputs_embeds is None:
            inputs_embeds = text_model.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = bool(self.config.use_cache) and not self.training
        if self._gradient_checkpointing and self.training and use_cache:
            raise ValueError("use_cache=True is unsupported during gradient-checkpointed training.")

        if cache is not None:
            validate_cache_for_schedule(cache, self.schedule)
        elif use_cache:
            cache = self.allocate_cache()

        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            rope_position_ids = position_ids

        raw_2d_mask = (
            attention_mask if (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2) else None
        )
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            if isinstance(cache, VisitIndexedHybridCache) and cache.is_static_xla:
                full_mask = cache.build_static_causal_mask(
                    query_len=int(inputs_embeds.shape[1]),
                    past_seen=past_seen_tokens,
                    dtype=inputs_embeds.dtype,
                    device=inputs_embeds.device,
                )
                lin_mask = create_recurrent_attention_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=cache,
                    position_ids=text_position_ids,
                )
                causal_mask_mapping = {
                    "full_attention": full_mask,
                    "linear_attention": lin_mask,
                }
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": text_position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": create_causal_mask(**mask_kwargs),
                    "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
                }

        hidden_states = inputs_embeds
        position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)

        observer = self.bpd_observer
        if observer is not None:
            observer.reset()

        use_visit_cache = isinstance(cache, VisitIndexedHybridCache)
        with use_xla_delta_rule(self.xla_delta_rule):
            for visit in self.schedule.visits:
                decoder_layer = text_model.layers[visit.physical_layer_idx]
                layer_mask = causal_mask_mapping[visit.layer_type]
                h_in = hidden_states if observer is not None else None

                if use_visit_cache:
                    with cache.visit_scope(visit.visit_idx, visit.physical_layer_idx):
                        hidden_states = decoder_layer(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=layer_mask,
                            position_ids=text_position_ids,
                            cache=cache,
                            use_cache=use_cache,
                            **kwargs,
                        )
                else:
                    hidden_states = decoder_layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=layer_mask,
                        position_ids=text_position_ids,
                        cache=cache,
                        use_cache=use_cache,
                        **kwargs,
                    )

                if observer is not None and h_in is not None:
                    observer.observe_visit(visit, h_in, hidden_states, attention_mask=raw_2d_mask)

        hidden_states = text_model.norm(hidden_states)
        return hidden_states, cache

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        chunked_loss: bool = False,
        loss_chunk_size: int = 128,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        hidden_states, out_cache = self.forward_hidden(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        if chunked_loss and labels is not None:
            loss, _ = compute_static_chunked_causal_lm_loss(
                hidden_states,
                self.backbone.lm_head.weight,
                labels,
                chunk_size=loss_chunk_size,
            )
            return CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                cache=out_cache,
            )

        sliced = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.backbone.lm_head(sliced)

        loss = None
        if labels is not None:
            loss = self.backbone.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out_cache,
        )

    @torch.no_grad()
    def greedy_generate(
        self,
        input_ids: torch.LongTensor,
        *,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 64,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
        use_cache: bool = True,
        static_cache_len: int | None = None,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        """Deterministic greedy decode using VisitIndexedHybridCache (dynamic or static XLA)."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids, got shape {tuple(input_ids.shape)}")
        if input_ids.shape[0] != 1:
            raise NotImplementedError("greedy_generate supports batch_size=1 for exact per-item evaluation.")

        generated = input_ids
        cur_mask = attention_mask
        cache = self.allocate_cache(static_max_cache_len=static_cache_len) if use_cache else None
        eos_set = set(eos_token_ids)
        first_token_margin = 0.0
        first_token_entropy = 0.0
        steps = 0

        for step in range(max_new_tokens):
            if use_cache:
                step_ids = generated if step == 0 else generated[:, -1:]
                step_mask = cur_mask if step == 0 else None
                out = self.forward(
                    input_ids=step_ids,
                    attention_mask=step_mask,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.cache
            else:
                out = self.forward(
                    input_ids=generated,
                    attention_mask=cur_mask,
                    cache=None,
                    use_cache=False,
                    logits_to_keep=1,
                )

            next_logits = out.logits[:, -1, :].float()
            if step == 0:
                top2 = torch.topk(next_logits[0], k=2).values
                first_token_margin = float((top2[0] - top2[1]).item())
                probs = torch.softmax(next_logits[0], dim=-1)
                first_token_entropy = float((-(probs * torch.log(probs.clamp_min(1e-12))).sum()).item())

            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones_like(next_token, dtype=cur_mask.dtype)], dim=1)
            steps += 1
            if int(next_token[0, 0].item()) in eos_set:
                break

        meta: dict[str, Any] = {
            "generated_tokens": steps,
            "first_token_margin": first_token_margin,
            "first_token_entropy": first_token_entropy,
            "used_visit_cache": use_cache,
            "used_static_xla_cache": bool(isinstance(cache, VisitIndexedHybridCache) and cache.is_static_xla),
        }
        if isinstance(cache, VisitIndexedHybridCache):
            meta["cache_consistency"] = cache.assert_step_consistency()
        return generated, meta

    def export_checkpoint(self, out_dir: str | Path, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Export text-backbone weights + schedule manifest cleanly without modifying original weights."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        raw_sd = self.backbone.state_dict()
        tied = self.backbone.lm_head.weight.data_ptr() == self.backbone.model.embed_tokens.weight.data_ptr()
        save_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if tied and k == "lm_head.weight":
                continue
            save_sd[k] = v.detach().cpu().contiguous()

        weights_path = out_path / "model.safetensors"
        safetensors_save_file(save_sd, str(weights_path))
        weights_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

        config_path = out_path / "config.json"
        config_path.write_text(
            json.dumps(self.config.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        base_repo = PINNED_QWEN35_08B_REPO if self.schedule.profile == "0.8b_24l" else PINNED_QWEN35_4B_REPO
        base_rev = PINNED_QWEN35_08B_REVISION if self.schedule.profile == "0.8b_24l" else PINNED_QWEN35_4B_REVISION
        manifest = {
            "schema": "QWEN-GIMME-01/checkpoint_manifest/v1",
            "base_model_repo": base_repo,
            "base_model_revision": base_rev,
            "schedule": self.schedule.to_summary(),
            "tied_word_embeddings": tied,
            "weights_file": "model.safetensors",
            "weights_bytes": weights_path.stat().st_size,
            "weights_sha256": weights_sha,
            "num_tensors": len(save_sd),
            "metadata": metadata or {},
        }
        manifest_path = out_path / "checkpoint_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest

    @classmethod
    def load_exported_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        dtype: torch.dtype | None = None,
        device: str | torch.device = "cpu",
        bpd_observer: ReadOnlyVisitBPDObserver | None = None,
        xla_delta_rule: bool = False,
    ) -> RecurrentQwen35ForCausalLM:
        """Reload an exported QWEN-GIMME-01 checkpoint with exact SHA-256 verification and tied weights."""
        ckpt = Path(checkpoint_dir)
        manifest = json.loads((ckpt / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        weights_path = ckpt / manifest["weights_file"]
        actual_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if actual_sha != manifest["weights_sha256"]:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {weights_path}: "
                f"expected={manifest['weights_sha256']} actual={actual_sha}"
            )
        cfg_dict = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        text_cfg = Qwen3_5TextConfig(**cfg_dict)
        with torch.device("meta"):
            backbone = Qwen3_5ForCausalLM(text_cfg)
        raw_sd = safetensors_load_file(str(weights_path), device="cpu")
        sd = {k: v.clone() for k, v in raw_sd.items()}
        del raw_sd
        missing, unexpected = backbone.load_state_dict(sd, strict=False, assign=True)
        allowed_missing = {"lm_head.weight"} if manifest.get("tied_word_embeddings", True) else set()
        if set(missing) - allowed_missing or unexpected:
            raise RuntimeError(f"State dict mismatch on load: missing={missing}, unexpected={unexpected}")
        if manifest.get("tied_word_embeddings", True):
            backbone.lm_head.weight = backbone.model.embed_tokens.weight
            backbone.tie_weights()
        if dtype is not None:
            for name, p in backbone.named_parameters():
                keep_fp32 = name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight")
                target = torch.float32 if keep_fp32 else dtype
                if p.dtype != target and p.dtype.is_floating_point:
                    p.data = p.data.to(dtype=target)
        if hasattr(backbone.model, "rotary_emb"):
            rot = backbone.model.rotary_emb
            inv_freq, attn_scale = rot.compute_default_rope_parameters(text_cfg, device="cpu")
            rot.inv_freq = nn.Buffer(inv_freq.to(device=device, dtype=torch.float32), persistent=False)
            rot.original_inv_freq = nn.Buffer(inv_freq.clone().to(device=device, dtype=torch.float32), persistent=False)
            rot.attention_scaling = attn_scale
        backbone = backbone.to(device=device)

        sched_info = manifest["schedule"]
        schedule = build_schedule(
            sched_info["arm"],
            d_in=sched_info["d_in"],
            d_out=sched_info["d_out"],
            layer_types=text_cfg.layer_types,
            num_layers=text_cfg.num_hidden_layers,
            profile=sched_info.get("profile") or sched_info.get("fixture_mode"),
        )
        return cls(backbone=backbone, schedule=schedule, bpd_observer=bpd_observer, xla_delta_rule=xla_delta_rule)

    @classmethod
    def from_pretrained_text_backbone(
        cls,
        model_name_or_path: str | Path = PINNED_QWEN35_08B_REPO,
        *,
        arm: str = "Q0",
        d_in: int | None = None,
        d_out: int | None = None,
        revision: str | None = PINNED_QWEN35_08B_REVISION,
        dtype: torch.dtype = torch.bfloat16,
        device_map: Any = None,
        attn_implementation: str = "sdpa",
        profile: str | None = None,
        gradient_checkpointing: bool = False,
        xla_delta_rule: bool = False,
        local_files_only: bool = False,
    ) -> RecurrentQwen35ForCausalLM:
        """Load unmodified Qwen3.5 text backbone cleanly (ignoring vision & mtp weights)."""
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "attn_implementation": attn_implementation,
            "local_files_only": local_files_only,
        }
        if revision is not None and not Path(str(model_name_or_path)).exists():
            load_kwargs["revision"] = revision
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        backbone = Qwen3_5ForCausalLM.from_pretrained(str(model_name_or_path), **load_kwargs)
        if getattr(backbone.config, "tie_word_embeddings", True):
            backbone.tie_weights()
        schedule = build_schedule(
            arm,
            d_in=d_in,
            d_out=d_out,
            layer_types=backbone.config.layer_types,
            num_layers=backbone.config.num_hidden_layers,
            profile=profile,
        )
        return cls(
            backbone=backbone,
            schedule=schedule,
            gradient_checkpointing=gradient_checkpointing,
            xla_delta_rule=xla_delta_rule,
        )
