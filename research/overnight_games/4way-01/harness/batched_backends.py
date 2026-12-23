"""Batched frozen native BF16 backends for overnight multi-agent game rollouts.

All four models are loaded strictly sequentially in exact native torch.bfloat16
(ZERO quantization, ZERO hosted APIs, ZERO silent checkpoint substitution),
reusing exact SHA-256 verification and checkpoint pins from STORYWORLD-4WAY-01.

Batched generation unlocks 4x-30x higher token throughput across concurrent game
seats/tables while staying comfortably inside a 3,000 MiB VRAMorama lease on
the local RTX 3050 Laptop GPU (4,096 MiB).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

STORYWORLD_CODE_DIR = Path(r"E:\storyworld-4way-01\DataGoblin\research\storyworld\4way-01")
if str(STORYWORLD_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(STORYWORLD_CODE_DIR))

import model_backends as mb  # noqa: E402

MODELS_ROOT = Path(r"E:\storyworld-4way-01\models")
BASIL_REPO_SRC = Path(r"E:\storyworld-4way-01\basil-repo\src")
PINS_PATH = Path(r"E:\storyworld-4way-01\artifacts\model_pins_verified.json")

MODEL_IDS = mb.MODEL_IDS


@dataclass
class BatchRequestItem:
    messages: list[dict[str, str]]
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 42


@dataclass
class BatchItemResult:
    text: str
    prompt_tokens: int
    raw_content_tokens: int
    template_overhead_tokens: int
    generated_tokens: int
    stop_reason: str
    batch_size: int
    batch_wall_s: float
    effective_batch_tps: float
    peak_vram_allocated_mib: float
    peak_vram_reserved_mib: float
    gpu_temp_c: float | None
    extra: dict[str, Any] = field(default_factory=dict)


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
    recent_tokens: list[list[int]] | None = None,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Sample next token IDs from (B, V) float logits with temperature, top-p, and optional rep penalty."""
    work = logits.float().clone()
    if repetition_penalty > 1.0 and recent_tokens is not None:
        for i, toks in enumerate(recent_tokens):
            if not toks:
                continue
            uniq = torch.tensor(list(set(toks[-48:])), dtype=torch.long, device=work.device)
            vals = work[i, uniq]
            work[i, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 1e-5:
        return work.argmax(dim=-1)
    scaled = work / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = probs.cumsum(dim=-1)
        remove = cumprobs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_pos = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return sorted_idx.gather(-1, sampled_pos.unsqueeze(-1)).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


# ============================================================================
# 1. Batched Aleph-A-1B (Exact Left-Padded RoPE + Causal Masked KV Cache)
# ============================================================================


def _aleph_rope_with_positions(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Exact interleaved RoPE matching AlephBlock.rope for arbitrary (B, T) positions."""
    # x: (B, H, T, K), positions: (B, T)
    k = x.shape[-1]
    freq = 10000.0 ** (-torch.arange(0, k, 2, device=x.device, dtype=torch.float32) / k)
    phase = positions.to(torch.float32).unsqueeze(-1) * freq  # (B, T, K/2)
    c = phase.cos().to(x.dtype).unsqueeze(1)  # (B, 1, T, K/2)
    s = phase.sin().to(x.dtype).unsqueeze(1)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


def _aleph_block_forward_batched(
    block: mb.AlephBlock,
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    b, t, d = x.shape
    z = block.n1(x)
    q = _aleph_rope_with_positions(block.q(z).view(b, t, block.h, block.k).transpose(1, 2), positions)
    k = _aleph_rope_with_positions(block.kp(z).view(b, t, block.kv, block.k).transpose(1, 2), positions)
    v = block.v(z).view(b, t, block.kv, block.k).transpose(1, 2)
    if past_kv is not None:
        k = torch.cat((past_kv[0], k), dim=2)
        v = torch.cat((past_kv[1], v), dim=2)
    present = (k, v)
    k_rep = k.repeat_interleave(block.h // block.kv, dim=1)
    v_rep = v.repeat_interleave(block.h // block.kv, dim=1)
    attn = F.scaled_dot_product_attention(
        q,
        k_rep,
        v_rep,
        attn_mask=attn_mask,
        is_causal=is_causal if attn_mask is None else False,
    )
    x = x + block.o(attn.transpose(1, 2).reshape(b, t, d))
    z = block.n2(x)
    return x + block.down(F.silu(block.gate(z)) * block.up(z)), present


def _load_aleph_v2_lowram(
    ckpt_dir: Path, *, device: str = "cuda", verify_shards: bool = False
) -> tuple[mb.AlephA1B, dict[str, Any]]:
    """Load exact Aleph-A-1B v2 directly to CUDA BF16 via meta-device init (saves ~4 GiB host RAM)."""
    manifest_path = ckpt_dir / "manifest.json"
    manifest_sha = mb.sha256_file(manifest_path)
    if manifest_sha != mb.ALEPH_EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Aleph manifest SHA-256 mismatch: {manifest_sha}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clocks = manifest.get("clocks", {})
    if (
        clocks.get("global_step") != mb.ALEPH_EXPECTED_GLOBAL_STEP
        or clocks.get("absolute_positions") != mb.ALEPH_EXPECTED_POSITIONS
    ):
        raise ValueError(f"Aleph clock mismatch: {clocks}")

    with torch.device("meta"):
        model = mb.AlephA1B(width=2048, vocab=49152, heads=16, kv=4, core_ff=8960, shell_ff=8192)

    target_device = torch.device(device)
    total_params = 0
    for entry in manifest["parameters"]:
        name = entry["name"]
        shard_path = ckpt_dir / entry["file"]
        if verify_shards and mb.sha256_file(shard_path) != entry["sha256"]:
            raise ValueError(f"Aleph shard SHA-256 mismatch: {name}")
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        w = payload["weight"]
        if tuple(w.shape) != tuple(entry["shape"]) or not bool(torch.isfinite(w).all()):
            raise ValueError(f"Invalid shard {name}")
        parts = name.split(".")
        parent: Any = model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        param = nn.Parameter(w.to(device=target_device, dtype=torch.bfloat16).contiguous(), requires_grad=False)
        setattr(parent, parts[-1], param)
        total_params += w.numel()
        del payload, w
    model.eval()
    gc.collect()
    info = {
        "manifest_sha256": manifest_sha,
        "state_sha256": manifest["state"]["sha256"],
        "parameter_shard_count": len(manifest["parameters"]),
        "total_parameters": total_params,
        "clocks": clocks,
        "identity": manifest.get("identity", {}),
    }
    return model, info


class BatchedAlephBackend:
    """Batched native BF16 wrapper for DataGoblin / Aleph-A-1B (shard_31, step 15,112)."""

    model_id = "datagoblin_aleph"

    def __init__(self, *, verify_weights: bool = True) -> None:
        from transformers import AutoTokenizer

        pins = json.loads(PINS_PATH.read_text(encoding="utf-8"))
        aleph_pin = pins["models"]["datagoblin_aleph"]
        ckpt_dir = Path(aleph_pin["local_dir"])
        tok_dir = Path(aleph_pin["tokenizer_dir"])

        self.device = torch.device("cuda")
        self.max_context_len = 2048
        self.core_passes = 2
        self.answer_passes = 1
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        self.tokenizer_sha256 = mb.sha256_file(tok_dir / "tokenizer.json")
        self.eos_id = int(self.tokenizer.eos_token_id)
        self.model, self.ckpt_info = _load_aleph_v2_lowram(ckpt_dir, device="cuda", verify_shards=verify_weights)
        self.schedule = mb.aleph_schedule(self.core_passes, self.answer_passes)
        self.base = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": "DataGoblin / Aleph-A-1B (shard_31, step 15,112)",
            "manifest_sha256": self.ckpt_info["manifest_sha256"],
            "state_sha256": self.ckpt_info["state_sha256"],
            "parameter_shard_count": self.ckpt_info["parameter_shard_count"],
            "total_parameters": self.ckpt_info["total_parameters"],
            "training_positions": self.ckpt_info["clocks"]["absolute_positions"],
            "global_step": self.ckpt_info["clocks"]["global_step"],
            "tokenizer_json_sha256": self.tokenizer_sha256,
            "backend": "batched_native_pytorch_aleph_v2_leftpad_kvcache_lowram",
            "dtype": "bfloat16",
            "quantization": "none",
        }

    def _fit_prompt(self, messages: list[dict[str, str]], max_new_tokens: int) -> tuple[list[int], mb.PromptTokenStats]:
        sys_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user_text = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
        raw_content = f"{sys_text}\n\n{user_text}" if sys_text else user_text
        templated = f"{raw_content}\n\nResponse:\n"
        raw_ids = self.tokenizer.encode(raw_content, add_special_tokens=False)
        prompt_ids = self.tokenizer.encode(templated, add_special_tokens=False)
        pstats = mb.PromptTokenStats(
            raw_content_tokens=len(raw_ids),
            templated_prompt_tokens=len(prompt_ids),
            template_overhead_tokens=len(prompt_ids) - len(raw_ids),
            block_align_pad_tokens=0,
            total_input_tokens=len(prompt_ids),
        )
        max_prompt = min(960, self.max_context_len - max_new_tokens - 4)
        if len(prompt_ids) > max_prompt:
            # Keep head (system/instructions) and tail (latest board/turn state + Response:\n)
            keep_head = min(384, max_prompt // 3)
            keep_tail = max_prompt - keep_head
            prompt_ids = prompt_ids[:keep_head] + prompt_ids[-keep_tail:]
            pstats = mb.PromptTokenStats(
                raw_content_tokens=pstats.raw_content_tokens,
                templated_prompt_tokens=len(prompt_ids),
                template_overhead_tokens=pstats.template_overhead_tokens,
                block_align_pad_tokens=0,
                total_input_tokens=len(prompt_ids),
            )
        return prompt_ids, pstats

    @torch.no_grad()
    def _forward_batched(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        *,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.model.embed(tokens)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for visit_idx, physical in enumerate(self.schedule):
            pkv = None if past_kvs is None else past_kvs[visit_idx]
            x, present = _aleph_block_forward_batched(
                self.model.blocks[physical],
                x,
                positions,
                past_kv=pkv,
                attn_mask=attn_mask,
                is_causal=is_causal,
            )
            new_kvs.append(present)
        logits = F.linear(self.model.norm(x), self.model.embed.weight)
        return logits, new_kvs

    @torch.no_grad()
    def generate_batch(self, items: list[BatchRequestItem]) -> list[BatchItemResult]:
        bsz = len(items)
        if bsz == 0:
            return []
        max_gen = max(int(it.max_new_tokens) for it in items)
        max_gen = min(max_gen, self.max_context_len - 128)
        temperature = float(items[0].temperature)
        top_p = float(items[0].top_p)
        seed = int(items[0].seed)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        encoded = [self._fit_prompt(it.messages, max_gen) for it in items]
        lens = [len(p) for p, _ in encoded]
        max_p = max(lens)
        if max_p + max_gen > self.max_context_len:
            max_gen = max(16, self.max_context_len - max_p)

        inp = torch.full((bsz, max_p), self.eos_id, dtype=torch.long, device=self.device)
        key_valid = torch.zeros((bsz, max_p), dtype=torch.bool, device=self.device)
        pos_prefill = torch.zeros((bsz, max_p), dtype=torch.long, device=self.device)
        for i, (pids, _) in enumerate(encoded):
            pl = len(pids)
            pad = max_p - pl
            inp[i, pad:] = torch.tensor(pids, dtype=torch.long, device=self.device)
            key_valid[i, pad:] = True
            pos_prefill[i, pad:] = torch.arange(pl, dtype=torch.long, device=self.device)

        causal = torch.tril(torch.ones((max_p, max_p), dtype=torch.bool, device=self.device))
        # (B, 1, max_p, max_p): query q can attend to key k iff k <= q and key k is valid
        # Keep diagonal True for pad queries so softmax never sees all -inf.
        eye = torch.eye(max_p, dtype=torch.bool, device=self.device)
        prefill_mask = (causal.unsqueeze(0) & key_valid.unsqueeze(1)) | eye.unsqueeze(0)
        prefill_mask = prefill_mask.unsqueeze(1)  # (B, 1, max_p, max_p)

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        logits, past_kvs = self._forward_batched(
            inp,
            pos_prefill,
            past_kvs=None,
            attn_mask=prefill_mask,
            is_causal=False,
        )
        rep_pen = 1.12 if temperature > 1e-5 else 1.0
        next_tok = _sample_next_token(
            logits[:, -1, :], temperature=temperature, top_p=top_p, generator=gen, repetition_penalty=rep_pen
        )

        per_item_budget = [min(int(it.max_new_tokens), max_gen) for it in items]
        finished = [False] * bsz
        stop_reasons = ["max_new_tokens"] * bsz
        generated: list[list[int]] = [[] for _ in range(bsz)]
        cur_pos = torch.tensor(lens, dtype=torch.long, device=self.device).unsqueeze(1)  # (B, 1)

        for step in range(max_gen):
            toks_cpu = next_tok.tolist()
            any_active = False
            for i in range(bsz):
                if finished[i]:
                    continue
                t_id = toks_cpu[i]
                if t_id == self.eos_id:
                    finished[i] = True
                    stop_reasons[i] = "eos"
                else:
                    generated[i].append(t_id)
                    if len(generated[i]) >= per_item_budget[i]:
                        finished[i] = True
                        stop_reasons[i] = "max_new_tokens"
                    else:
                        any_active = True
            if not any_active or step + 1 >= max_gen:
                break

            step_in = next_tok.unsqueeze(1)  # (B, 1)
            key_valid = torch.cat(
                (key_valid, torch.ones((bsz, 1), dtype=torch.bool, device=self.device)), dim=1
            )
            decode_mask = key_valid[:, None, None, :]  # (B, 1, 1, T_kv)
            logits, past_kvs = self._forward_batched(
                step_in,
                cur_pos,
                past_kvs=past_kvs,
                attn_mask=decode_mask,
                is_causal=False,
            )
            cur_pos = cur_pos + 1
            next_tok = _sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_p=top_p,
                generator=gen,
                recent_tokens=generated,
                repetition_penalty=rep_pen,
            )

        torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - t0
        peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        peak_res = torch.cuda.max_memory_reserved(self.device) / (1024**2)
        gpu = mb.query_gpu_telemetry()

        total_gen = sum(len(g) for g in generated)
        eff_tps = total_gen / max(wall, 1e-6)
        del past_kvs, inp, logits, prefill_mask, key_valid
        torch.cuda.empty_cache()

        results: list[BatchItemResult] = []
        for i, (_, pstats) in enumerate(encoded):
            txt = self.tokenizer.decode(generated[i], skip_special_tokens=True)
            results.append(
                BatchItemResult(
                    text=txt,
                    prompt_tokens=pstats.total_input_tokens,
                    raw_content_tokens=pstats.raw_content_tokens,
                    template_overhead_tokens=pstats.template_overhead_tokens,
                    generated_tokens=len(generated[i]),
                    stop_reason=stop_reasons[i],
                    batch_size=bsz,
                    batch_wall_s=round(wall, 4),
                    effective_batch_tps=round(eff_tps, 2),
                    peak_vram_allocated_mib=round(peak_alloc, 2),
                    peak_vram_reserved_mib=round(peak_res, 2),
                    gpu_temp_c=gpu["gpu_temp_c"],
                )
            )
        return results

    def unload(self) -> None:
        if hasattr(self, "base") and self.base is not None:
            self.base.unload()
        elif hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# 2. Batched Basil-1B Native DuoDiT (Pure-PyTorch BF16 Block-Diffusion)
# ============================================================================


class BatchedBasilBackend:
    """Batched native BF16 wrapper for Rhine-AI/basil-1b base DuoDiT.

    All items in a batch are left-padded with Basil's native pad_id to the same
    block_size=32 multiple so BasilInference.extend_x0_cache and block_hidden
    execute natively across the entire batch tensor (B, ...).
    """

    model_id = "basil"

    def __init__(self, *, verify_weights: bool = True, commit_k: int = 1) -> None:
        self.base: mb.BasilBackend = mb.create_backend(
            "basil",
            models_root=MODELS_ROOT,
            basil_repo_src=BASIL_REPO_SRC,
            pins_path=PINS_PATH,
            verify_weights=verify_weights,
        )
        self.inf = self.base.inf
        self.device = self.base.device
        self.commit_k = max(1, int(commit_k))
        self.max_context_len = self.base.max_context_len

    def metadata(self) -> dict[str, Any]:
        meta = self.base.metadata()
        meta["batched_backend"] = f"batched_basil_infer_pure_pytorch_bf16_commit_k={self.commit_k}"
        meta["native_loop_settings"]["commit_k"] = self.commit_k
        meta["native_loop_settings"]["steps_per_block"] = (
            self.inf.block_size + self.commit_k - 1
        ) // self.commit_k
        return meta

    def _encode_unaligned(self, messages: list[dict[str, str]]) -> tuple[list[int], int]:
        tok = self.inf.tokenizer
        ids = tok.ids
        raw_parts = [m["content"] for m in messages if m["role"] in ("system", "user")]
        raw_ids = tok.encode_text("\n\n".join(raw_parts))
        unaligned: list[int] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role in ("system", "user", "assistant"):
                unaligned.extend(
                    [ids["im_start"], *tok.encode_text(f"{role}\n{content}"), ids["im_end"], *tok.encode_text("\n")]
                )
        unaligned.extend([ids["im_start"], *tok.encode_text("assistant\n")])
        unaligned.extend(tok.no_think_prefill())
        return unaligned, len(raw_ids)

    @torch.no_grad()
    def generate_batch(self, items: list[BatchRequestItem]) -> list[BatchItemResult]:
        bsz = len(items)
        if bsz == 0:
            return []
        inf = self.inf
        b_sz = inf.block_size
        max_gen = max(int(it.max_new_tokens) for it in items)
        temperature = float(items[0].temperature)
        top_p = float(items[0].top_p)
        seed = int(items[0].seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        encoded = []
        max_prompt_cap = 928
        for it in items:
            u, raw_len = self._encode_unaligned(it.messages)
            if len(u) > max_prompt_cap:
                keep_h = 320
                keep_t = max_prompt_cap - keep_h
                u = u[:keep_h] + u[-keep_t:]
            encoded.append((u, raw_len))
        max_unaligned = max(len(u) for u, _ in encoded)
        p_len = ((max_unaligned + b_sz - 1) // b_sz) * b_sz
        budget = min(max_gen, inf.seq_len - p_len)
        end_pos = p_len + budget
        max_len = ((end_pos + b_sz - 1) // b_sz) * b_sz

        x0 = torch.full((bsz, max_len), inf.pad_id, dtype=torch.long, device=self.device)
        for i, (u, _) in enumerate(encoded):
            pad = p_len - len(u)
            x0[i, pad:p_len] = torch.tensor(u, dtype=torch.long, device=self.device)

        cache = self.base._X0KVCache()
        first_block = p_len // b_sz
        last_block = (end_pos - 1) // b_sz
        n_steps_block = (b_sz + self.commit_k - 1) // self.commit_k
        ts = torch.linspace(1.0, 0.0, n_steps_block + 1, device=self.device)
        alphas = inf.noise.alpha_t(ts)

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        stop_reasons = ["max_new_tokens"] * bsz
        per_item_budget = [min(int(it.max_new_tokens), budget) for it in items]
        forward_passes = 0
        blocks_denoised = 0
        batch_idx = torch.arange(bsz, device=self.device)

        for b in range(first_block, last_block + 1):
            if all(finished):
                break
            lo, hi = b * b_sz, (b + 1) * b_sz
            if cache.length < lo:
                inf.extend_x0_cache(x0, lo, cache)
                forward_passes += 1

            cols = torch.arange(lo, hi, device=self.device)
            valid = (cols >= p_len) & (cols < end_pos)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            noise = torch.randint(0, inf.vocab_size, (bsz, b_sz), device=self.device, generator=gen)
            xt = torch.where(valid.unsqueeze(0), noise, x0[:, lo:hi])
            frozen = torch.zeros((bsz, b_sz), dtype=torch.bool, device=self.device)
            latent_cur = None

            remaining = n_valid
            step_idx = 0
            while remaining > 0:
                open_pos = valid.unsqueeze(0) & ~frozen  # (B, b_sz)
                a_idx = min(step_idx, len(alphas) - 1)
                alpha_t = alphas[a_idx : a_idx + 1].reshape(1, 1)
                if inf.loophole:
                    hidden, lat_out = inf.block_hidden(xt, b, alpha_t, cache, latent=latent_cur, return_latent=True)
                    latent_cur = lat_out
                else:
                    hidden = inf.block_hidden(xt, b, alpha_t, cache)
                forward_passes += 1
                logits = inf.logits(hidden).float()  # (B, b_sz, V)

                if temperature <= 1e-5:
                    probs = F.softmax(logits, dim=-1)
                    scores, drawn = probs.max(dim=-1)
                else:
                    scaled = logits / temperature
                    probs = F.softmax(scaled, dim=-1)
                    # Sample per position, score by sampled token probability (confidence)
                    flat_probs = probs.reshape(-1, probs.shape[-1])
                    if 0.0 < top_p < 1.0:
                        s_logits, s_idx = torch.sort(scaled.reshape(-1, scaled.shape[-1]), dim=-1, descending=True)
                        s_probs = F.softmax(s_logits, dim=-1)
                        cum = s_probs.cumsum(dim=-1)
                        rem_mask = cum > top_p
                        rem_mask[:, 1:] = rem_mask[:, :-1].clone()
                        rem_mask[:, 0] = False
                        s_logits = s_logits.masked_fill(rem_mask, float("-inf"))
                        s_probs = F.softmax(s_logits, dim=-1)
                        pick_local = torch.multinomial(s_probs, num_samples=1, generator=gen)
                        drawn_flat = s_idx.gather(-1, pick_local).squeeze(-1)
                    else:
                        drawn_flat = torch.multinomial(flat_probs, num_samples=1, generator=gen).squeeze(-1)
                    drawn = drawn_flat.view(bsz, b_sz)
                    scores = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1)

                k_now = min(self.commit_k, remaining)
                masked_scores = scores.masked_fill(~open_pos, float("-inf"))
                if k_now == 1:
                    picks = masked_scores.argmax(dim=-1)  # (B,)
                    xt[batch_idx, picks] = drawn[batch_idx, picks]
                    frozen[batch_idx, picks] = True
                else:
                    _, topk_idx = torch.topk(masked_scores, k=k_now, dim=-1)  # (B, k_now)
                    xt.scatter_(1, topk_idx, drawn.gather(1, topk_idx))
                    frozen.scatter_(1, topk_idx, True)

                remaining -= k_now
                step_idx += 1

            blocks_denoised += 1
            x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
            start = max(p_len, lo) - lo
            stop = min(end_pos, hi) - lo
            block_toks = x0[:, lo + start : lo + stop].tolist()
            for i in range(bsz):
                if finished[i]:
                    continue
                toks = block_toks[i]
                if inf.stop_id in toks:
                    cut = toks[: toks.index(inf.stop_id)]
                    room = per_item_budget[i] - len(generated[i])
                    generated[i].extend(cut[:room])
                    finished[i] = True
                    stop_reasons[i] = "eos"
                else:
                    room = per_item_budget[i] - len(generated[i])
                    generated[i].extend(toks[:room])
                    if len(generated[i]) >= per_item_budget[i]:
                        finished[i] = True
                        stop_reasons[i] = "max_new_tokens"

        torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - t0
        peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        peak_res = torch.cuda.max_memory_reserved(self.device) / (1024**2)
        gpu = mb.query_gpu_telemetry()

        total_gen = sum(len(g) for g in generated)
        eff_tps = total_gen / max(wall, 1e-6)
        del cache, x0
        torch.cuda.empty_cache()

        results: list[BatchItemResult] = []
        for i, (u, raw_len) in enumerate(encoded):
            txt = inf.decode(generated[i], skip_special_tokens=True)
            results.append(
                BatchItemResult(
                    text=txt,
                    prompt_tokens=len(u),
                    raw_content_tokens=raw_len,
                    template_overhead_tokens=len(u) - raw_len,
                    generated_tokens=len(generated[i]),
                    stop_reason=stop_reasons[i],
                    batch_size=bsz,
                    batch_wall_s=round(wall, 4),
                    effective_batch_tps=round(eff_tps, 2),
                    peak_vram_allocated_mib=round(peak_alloc, 2),
                    peak_vram_reserved_mib=round(peak_res, 2),
                    gpu_temp_c=gpu["gpu_temp_c"],
                    extra={
                        "forward_passes": forward_passes,
                        "blocks_denoised": blocks_denoised,
                        "commit_k": self.commit_k,
                        "aligned_p_len": p_len,
                    },
                )
            )
        return results

    def unload(self) -> None:
        if hasattr(self, "base") and self.base is not None:
            self.base.unload()
        elif hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# 3 & 4. Batched Dory1.0-4B-BF16 and Nanbeige4.3-3B (accelerate_cpu_offload)
# ============================================================================


class BatchedHFOffloadBackend:
    """Batched native BF16 wrapper for Dory1.0-4B-BF16 and Nanbeige4.3-3B."""

    def __init__(
        self, model_id: str, *, exec_mode: str = "accelerate_cpu_offload", verify_weights: bool = True
    ) -> None:
        if model_id not in ("dory", "nanbeige"):
            raise ValueError(f"Expected dory or nanbeige, got {model_id}")
        self.model_id = model_id
        self.base = mb.create_backend(
            model_id,
            models_root=MODELS_ROOT,
            basil_repo_src=BASIL_REPO_SRC,
            pins_path=PINS_PATH,
            exec_mode=exec_mode,
            verify_weights=verify_weights,
        )
        self.model = self.base.model
        self.tokenizer = self.base.tokenizer
        self.input_device = self.base.input_device
        self.exec_mode = exec_mode
        if model_id == "nanbeige":
            self.eos_id = 166101
            self.pad_id = 0
        else:
            self.eos_id = int(self.tokenizer.eos_token_id)
            self.pad_id = int(self.tokenizer.eos_token_id)

    def metadata(self) -> dict[str, Any]:
        meta = self.base.metadata()
        meta["batched_backend"] = f"batched_transformers_{self.model_id}_{self.exec_mode}_bf16"
        return meta

    @torch.no_grad()
    def generate_batch(self, items: list[BatchRequestItem]) -> list[BatchItemResult]:
        bsz = len(items)
        if bsz == 0:
            return []
        max_gen = max(int(it.max_new_tokens) for it in items)
        temperature = float(items[0].temperature)
        top_p = float(items[0].top_p)
        seed = int(items[0].seed)

        torch.manual_seed(seed)
        use_cuda = torch.cuda.is_available() and self.exec_mode != "cpu_bf16"
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.synchronize(0)

        encoded = []
        max_prompt_cap = 960
        for it in items:
            pids, pstats = self.base.format_prompt(it.messages)
            if len(pids) > max_prompt_cap:
                keep_h = 320
                keep_t = max_prompt_cap - keep_h
                pids = pids[:keep_h] + pids[-keep_t:]
                pstats = mb.PromptTokenStats(
                    raw_content_tokens=pstats.raw_content_tokens,
                    templated_prompt_tokens=len(pids),
                    template_overhead_tokens=pstats.template_overhead_tokens,
                    block_align_pad_tokens=0,
                    total_input_tokens=len(pids),
                )
            encoded.append((pids, pstats))
        lens = [len(pids) for pids, _ in encoded]
        max_p = max(lens)

        input_ids = torch.full((bsz, max_p), self.pad_id, dtype=torch.long, device=self.input_device)
        attention_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=self.input_device)
        for i, (pids, _) in enumerate(encoded):
            pl = len(pids)
            pad = max_p - pl
            input_ids[i, pad:] = torch.tensor(pids, dtype=torch.long, device=self.input_device)
            attention_mask[i, pad:] = 1

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_gen,
            "use_cache": True,
            "eos_token_id": self.eos_id,
            "pad_token_id": self.pad_id,
        }
        if temperature <= 1e-5:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        t0 = time.perf_counter()
        out_ids = self.model.generate(**gen_kwargs)
        if use_cuda:
            torch.cuda.synchronize(0)
        wall = time.perf_counter() - t0

        peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if use_cuda else 0.0
        peak_res = torch.cuda.max_memory_reserved(0) / (1024**2) if use_cuda else 0.0
        gpu = mb.query_gpu_telemetry()

        gen_lists: list[list[int]] = []
        stop_reasons: list[str] = []
        for i in range(bsz):
            g = out_ids[i, max_p:].tolist()
            # Trim at first EOS or pad token
            stop_r = "max_new_tokens"
            if self.eos_id in g:
                g = g[: g.index(self.eos_id)]
                stop_r = "eos"
            while g and g[-1] == self.pad_id:
                g.pop()
            per_budget = int(items[i].max_new_tokens)
            if len(g) > per_budget:
                g = g[:per_budget]
                stop_r = "max_new_tokens"
            gen_lists.append(g)
            stop_reasons.append(stop_r)

        total_gen = sum(len(g) for g in gen_lists)
        eff_tps = total_gen / max(wall, 1e-6)
        del out_ids, input_ids, attention_mask
        if use_cuda:
            torch.cuda.empty_cache()

        results: list[BatchItemResult] = []
        for i, (_, pstats) in enumerate(encoded):
            txt = self.tokenizer.decode(gen_lists[i], skip_special_tokens=True)
            results.append(
                BatchItemResult(
                    text=txt,
                    prompt_tokens=pstats.total_input_tokens,
                    raw_content_tokens=pstats.raw_content_tokens,
                    template_overhead_tokens=pstats.template_overhead_tokens,
                    generated_tokens=len(gen_lists[i]),
                    stop_reason=stop_reasons[i],
                    batch_size=bsz,
                    batch_wall_s=round(wall, 4),
                    effective_batch_tps=round(eff_tps, 2),
                    peak_vram_allocated_mib=round(peak_alloc, 2),
                    peak_vram_reserved_mib=round(peak_res, 2),
                    gpu_temp_c=gpu["gpu_temp_c"],
                )
            )
        return results

    def unload(self) -> None:
        if hasattr(self, "base") and self.base is not None:
            self.base.unload()
        elif hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_batched_backend(
    model_id: str,
    *,
    verify_weights: bool = True,
    basil_commit_k: int = 1,
    hf_exec_mode: str = "accelerate_cpu_offload",
) -> Any:
    if model_id == "datagoblin_aleph":
        return BatchedAlephBackend(verify_weights=verify_weights)
    if model_id == "basil":
        return BatchedBasilBackend(verify_weights=verify_weights, commit_k=basil_commit_k)
    if model_id in ("dory", "nanbeige"):
        return BatchedHFOffloadBackend(model_id, exec_mode=hf_exec_mode, verify_weights=verify_weights)
    raise ValueError(f"Unknown model_id: {model_id}")
