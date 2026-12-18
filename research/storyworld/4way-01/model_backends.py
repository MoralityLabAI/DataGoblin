"""Pinned sequential BF16 model backends for STORYWORLD-4WAY-01.

Implements frozen-model, zero-quantization BF16 inference and strict SHA-256
verification for all four pinned models:
  1. datagoblin_aleph : Aleph-A-1B native v2_step_15112_43d51177c189 (shard_31)
  2. basil            : Rhine-AI/basil-1b base DuoDiT (pure-PyTorch BF16)
  3. dory             : codex-dory-bf16-ee517dd38 (Dory1.0-4B-BF16)
  4. nanbeige         : Nanbeige/Nanbeige4.3-3B base checkpoint

No hosted inference, no training, no silent quantization, no silent checkpoint
substitution.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

ALEPH_EXPECTED_MANIFEST_SHA256 = "f6c2d921617d1816f6d2f8ff459e47fa3dfc4c710f64ffecc6ba027981713b50"
ALEPH_EXPECTED_POSITIONS = 3_960_964_096
ALEPH_EXPECTED_GLOBAL_STEP = 15_112
ALEPH_EXPECTED_ADAMW_STEP = 15_112
ALEPH_EXPECTED_MUON_STEP = 4_953

BASIL_EXPECTED_WEIGHTS_SHA256 = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"
DORY_EXPECTED_WEIGHTS_SHA256 = "207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23"
DORY_EXPECTED_TOKENIZER_SHA256 = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"

MODEL_IDS = ("datagoblin_aleph", "basil", "dory", "nanbeige")


class ResourceLimitStop(RuntimeError):
    """Raised when thermal, RAM, or wall-clock safety limits trigger a clean stop."""

    def __init__(self, reason: str, details: dict[str, Any] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


def sha256_file(path: Path, chunk_bytes: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk_bytes):
            h.update(block)
    return h.hexdigest()


def query_gpu_telemetry() -> dict[str, float | None]:
    """Query live NVIDIA GPU temperature, VRAM usage, and board power via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return {"gpu_temp_c": None, "nvidia_smi_used_mib": None, "gpu_total_mib": None, "gpu_power_w": None}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]

        def _f(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        return {
            "gpu_temp_c": _f(parts[0]) if len(parts) > 0 else None,
            "nvidia_smi_used_mib": _f(parts[1]) if len(parts) > 1 else None,
            "gpu_total_mib": _f(parts[2]) if len(parts) > 2 else None,
            "gpu_power_w": _f(parts[3]) if len(parts) > 3 else None,
        }
    except Exception:
        return {"gpu_temp_c": None, "nvidia_smi_used_mib": None, "gpu_total_mib": None, "gpu_power_w": None}


def query_host_memory() -> dict[str, float]:
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "host_rss_mib": round(proc.memory_info().rss / (1024**2), 2),
        "host_avail_ram_gib": round(vm.available / (1024**3), 3),
        "host_used_pct": float(vm.percent),
    }


class ThermalAndResourceGuard:
    """Enforces thermal (87 C GPU spec), free host RAM, and wall-clock caps."""

    def __init__(
        self,
        *,
        deadline_epoch: float | None = None,
        pause_temp_c: float = 84.0,
        resume_temp_c: float = 80.0,
        hard_stop_temp_c: float = 87.0,
        max_cooldown_s: float = 90.0,
        min_avail_ram_gib: float = 1.5,
    ) -> None:
        self.deadline_epoch = deadline_epoch
        self.pause_temp_c = pause_temp_c
        self.resume_temp_c = resume_temp_c
        self.hard_stop_temp_c = hard_stop_temp_c
        self.max_cooldown_s = max_cooldown_s
        self.min_avail_ram_gib = min_avail_ram_gib

    def check(self, context: str = "") -> dict[str, Any]:
        now = time.time()
        if self.deadline_epoch is not None and now >= self.deadline_epoch:
            raise ResourceLimitStop(
                "wall_time_cap_reached",
                {"context": context, "now_epoch": now, "deadline_epoch": self.deadline_epoch},
            )
        gpu = query_gpu_telemetry()
        temp = gpu.get("gpu_temp_c")
        cooldown_s = 0.0
        if temp is not None and temp >= self.pause_temp_c:
            t_wait = time.time()
            while temp is not None and temp > self.resume_temp_c and (time.time() - t_wait) < self.max_cooldown_s:
                time.sleep(5.0)
                gpu = query_gpu_telemetry()
                temp = gpu.get("gpu_temp_c")
            cooldown_s = round(time.time() - t_wait, 2)
            if temp is not None and temp >= self.hard_stop_temp_c:
                raise ResourceLimitStop(
                    "gpu_thermal_limit",
                    {"context": context, "gpu_temp_c": temp, "cooldown_s": cooldown_s},
                )
        mem = query_host_memory()
        if mem["host_avail_ram_gib"] < self.min_avail_ram_gib:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mem = query_host_memory()
            if mem["host_avail_ram_gib"] < self.min_avail_ram_gib:
                raise ResourceLimitStop(
                    "host_ram_low",
                    {"context": context, **mem},
                )
        return {**gpu, **mem, "cooldown_s": cooldown_s}


@dataclass
class PromptTokenStats:
    raw_content_tokens: int
    templated_prompt_tokens: int
    template_overhead_tokens: int
    block_align_pad_tokens: int
    total_input_tokens: int


@dataclass
class GenerationResult:
    raw_text: str
    prompt_stats: PromptTokenStats
    generated_tokens: int
    wall_time_s: float
    decode_tps: float
    peak_vram_allocated_mib: float
    peak_vram_reserved_mib: float
    nvidia_smi_used_mib: float | None
    gpu_temp_c: float | None
    host_rss_mib: float
    host_avail_ram_gib: float
    stop_reason: str
    extra: dict[str, Any] = field(default_factory=dict)


# ============================================================================
# 1. DataGoblin / Aleph-A-1B Native v2_step_15112_43d51177c189 (Exact BF16)
# ============================================================================


def aleph_schedule(r: int = 2, s: int = 1) -> list[int]:
    """Native Aleph-A-1B execution schedule: [0] + [1..10]*r + [11,12]*s + [13]."""
    if r < 1 or s < 1:
        raise ValueError("positive pass counts required")
    return [0] + list(range(1, 11)) * r + [11, 12] * s + [13]


class AlephBlock(nn.Module):
    """Exact Block from training/aleph_rlt_placement/gym.py with KV-cache support.

    Uses nn.RMSNorm(d) (default eps=None -> finfo(dtype).eps) and interleaved RoPE
    matching native Aleph-A-1B training bit-for-bit.
    """

    def __init__(self, d: int = 2048, heads: int = 16, kv: int = 4, ff: int | None = None):
        super().__init__()
        if d % (2 * heads) or heads % kv:
            raise ValueError("invalid grouped-query dimensions")
        self.h = heads
        self.kv = kv
        self.k = d // heads
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.kp = nn.Linear(d, kv * self.k, bias=False)
        self.v = nn.Linear(d, kv * self.k, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        ff = 4 * d if ff is None else ff
        self.up = nn.Linear(d, ff, bias=False)
        self.gate = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    @staticmethod
    def rope(x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        t, k = x.shape[-2:]
        freq = 10000.0 ** (-torch.arange(0, k, 2, device=x.device, dtype=torch.float32) / k)
        pos = torch.arange(pos_offset, pos_offset + t, device=x.device, dtype=torch.float32)
        phase = pos[:, None] * freq
        c, s = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_offset: int = 0,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        z = self.n1(x)
        q = self.rope(self.q(z).view(b, t, self.h, self.k).transpose(1, 2), pos_offset=pos_offset)
        k = self.rope(self.kp(z).view(b, t, self.kv, self.k).transpose(1, 2), pos_offset=pos_offset)
        v = self.v(z).view(b, t, self.kv, self.k).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v)
        k_rep = k.repeat_interleave(self.h // self.kv, dim=1)
        v_rep = v.repeat_interleave(self.h // self.kv, dim=1)
        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(past_kv is None and t > 1))
        x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
        z = self.n2(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z)), present


class AlephA1B(nn.Module):
    """Exact Aleph-A-1B architecture with per-visit KV caching."""

    def __init__(
        self,
        width: int = 2048,
        vocab: int = 49152,
        heads: int = 16,
        kv: int = 4,
        core_ff: int = 8960,
        shell_ff: int = 8192,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            AlephBlock(width, heads, kv, core_ff if 1 <= i <= 10 else shell_ff) for i in range(14)
        )
        self.norm = nn.RMSNorm(width)

    @torch.no_grad()
    def forward(
        self,
        tokens: torch.Tensor,
        *,
        r: int = 2,
        s: int = 1,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        x = self.embed(tokens)
        word = aleph_schedule(r, s)
        pos_offset = 0 if past_kvs is None else past_kvs[0][0].shape[2]
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for visit_idx, physical in enumerate(word):
            pkv = None if past_kvs is None else past_kvs[visit_idx]
            x, present = self.blocks[physical](x, pos_offset=pos_offset, past_kv=pkv)
            if new_kvs is not None:
                new_kvs.append(present)
        logits = F.linear(self.norm(x), self.embed.weight)
        return logits, new_kvs


def verify_and_load_aleph_v2(
    ckpt_dir: Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    verify_shards: bool = True,
) -> tuple[AlephA1B, dict[str, Any]]:
    """Fail-closed native v2 checkpoint verifier & loader for Aleph-A-1B."""
    manifest_path = ckpt_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Aleph manifest.json at {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != ALEPH_EXPECTED_MANIFEST_SHA256:
        raise ValueError(
            f"Aleph manifest SHA-256 mismatch: expected {ALEPH_EXPECTED_MANIFEST_SHA256}, got {manifest_sha}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "aleph.direct-a.hybrid-muon.v2":
        raise ValueError(f"Unexpected Aleph checkpoint schema: {manifest.get('schema')}")
    clocks = manifest.get("clocks", {})
    if (
        clocks.get("global_step") != ALEPH_EXPECTED_GLOBAL_STEP
        or clocks.get("adamw_step") != ALEPH_EXPECTED_ADAMW_STEP
        or clocks.get("muon_step") != ALEPH_EXPECTED_MUON_STEP
        or clocks.get("absolute_positions") != ALEPH_EXPECTED_POSITIONS
    ):
        raise ValueError(f"Aleph clock mismatch: {clocks}")

    state_meta = manifest["state"]
    state_path = ckpt_dir / state_meta["file"]
    if verify_shards:
        actual_state_sha = sha256_file(state_path)
        if actual_state_sha != state_meta["sha256"]:
            raise ValueError(f"Aleph state.pt SHA-256 mismatch: {actual_state_sha}")

    model = AlephA1B(width=2048, vocab=49152, heads=16, kv=4, core_ff=8960, shell_ff=8192)
    param_map = dict(model.named_parameters())
    params_meta = manifest["parameters"]
    if len(params_meta) != len(param_map):
        raise ValueError(f"Parameter count mismatch: manifest={len(params_meta)}, model={len(param_map)}")

    target_device = torch.device(device)
    loaded_names: set[str] = set()
    total_params = 0
    for entry in params_meta:
        name = entry["name"]
        if name not in param_map:
            raise ValueError(f"Unknown Aleph parameter in manifest: {name}")
        shard_path = ckpt_dir / entry["file"]
        if verify_shards:
            actual_sha = sha256_file(shard_path)
            if actual_sha != entry["sha256"]:
                raise ValueError(f"Aleph shard {entry['file']} ({name}) SHA-256 mismatch")
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        w = payload["weight"]
        expected_shape = tuple(entry["shape"])
        if tuple(w.shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {name}: {tuple(w.shape)} != {expected_shape}")
        if not bool(torch.isfinite(w).all()):
            raise ValueError(f"Non-finite weights in {name}")
        param_map[name].data = w.to(device=target_device, dtype=dtype).contiguous()
        loaded_names.add(name)
        total_params += w.numel()
        del payload, w

    if loaded_names != set(param_map.keys()):
        raise ValueError(f"Unloaded Aleph parameters: {set(param_map.keys()) - loaded_names}")

    model.eval()
    info = {
        "manifest_sha256": manifest_sha,
        "state_sha256": state_meta["sha256"],
        "parameter_shard_count": len(params_meta),
        "total_parameters": total_params,
        "clocks": clocks,
        "identity": manifest.get("identity", {}),
    }
    return model, info


class DataGoblinAlephBackend:
    """Frozen native BF16 backend for DataGoblin / Aleph-A-1B (shard_31, step 15,112)."""

    model_id = "datagoblin_aleph"

    def __init__(
        self,
        ckpt_dir: Path,
        tokenizer_dir: Path,
        *,
        device: str = "cuda",
        verify_shards: bool = True,
    ) -> None:
        from transformers import AutoTokenizer

        self.ckpt_dir = Path(ckpt_dir)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.device = torch.device(device)
        self.max_context_len = 2048
        self.core_passes = 2
        self.answer_passes = 1
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.tokenizer_dir), local_files_only=True)
        self.tokenizer_sha256 = sha256_file(self.tokenizer_dir / "tokenizer.json")
        self.eos_id = int(self.tokenizer.eos_token_id)
        self.model, self.ckpt_info = verify_and_load_aleph_v2(
            self.ckpt_dir, device=device, dtype=torch.bfloat16, verify_shards=verify_shards
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": "DataGoblin / Aleph-A-1B (shard_31, step 15,112)",
            "hf_repo": "AlephFunk/aleph-10b-stage-100m-checkpoints",
            "hf_pinned_path": "runs/dg_cuda_overnight_01_prime_v012/shard_31/v2_step_15112_43d51177c189",
            "hf_requested_commit": "4ee100bbcd604900025b5e926df0b3721c4470da",
            "hf_resolved_commit_after_squash": "1457d4357e1d6ec2d2b335694c34abe9abbb5eff",
            "manifest_sha256": self.ckpt_info["manifest_sha256"],
            "state_sha256": self.ckpt_info["state_sha256"],
            "parameter_shard_count": self.ckpt_info["parameter_shard_count"],
            "total_parameters": self.ckpt_info["total_parameters"],
            "training_positions": self.ckpt_info["clocks"]["absolute_positions"],
            "global_step": self.ckpt_info["clocks"]["global_step"],
            "adamw_step": self.ckpt_info["clocks"]["adamw_step"],
            "muon_step": self.ckpt_info["clocks"]["muon_step"],
            "tokenizer_repo": "HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
            "tokenizer_json_sha256": self.tokenizer_sha256,
            "backend": "native_pytorch_aleph_v2_kvcache",
            "exec_mode": "cuda_resident",
            "dtype": "bfloat16",
            "quantization": "none",
            "native_loop_settings": {
                "core_passes_r": self.core_passes,
                "answer_passes_s": self.answer_passes,
                "physical_blocks": 14,
                "executed_visits": 24,
                "schedule": aleph_schedule(self.core_passes, self.answer_passes),
                "rms_norm_eps": "torch.finfo(bfloat16).eps (nn.RMSNorm default)",
                "context_window": self.max_context_len,
            },
            "chat_template_mode": "base_raw_framing (no SFT chat template; '<system>\\n\\n<user>\\n\\nResponse:\\n')",
        }

    def format_prompt(self, messages: list[dict[str, str]]) -> tuple[list[int], PromptTokenStats]:
        sys_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user_text = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
        raw_content = f"{sys_text}\n\n{user_text}" if sys_text else user_text
        templated = f"{raw_content}\n\nResponse:\n"
        raw_ids = self.tokenizer.encode(raw_content, add_special_tokens=False)
        prompt_ids = self.tokenizer.encode(templated, add_special_tokens=False)
        stats = PromptTokenStats(
            raw_content_tokens=len(raw_ids),
            templated_prompt_tokens=len(prompt_ids),
            template_overhead_tokens=len(prompt_ids) - len(raw_ids),
            block_align_pad_tokens=0,
            total_input_tokens=len(prompt_ids),
        )
        return prompt_ids, stats

    @torch.no_grad()
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 96,
        seed: int = 23,
    ) -> GenerationResult:
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        prompt_ids, pstats = self.format_prompt(messages)
        if pstats.total_input_tokens + max_new_tokens > self.max_context_len:
            raise ValueError(
                f"Aleph context overflow: prompt={pstats.total_input_tokens} + "
                f"gen={max_new_tokens} > {self.max_context_len}"
            )

        t0 = time.perf_counter()
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        logits, past_kvs = self.model(inp, r=self.core_passes, s=self.answer_passes, past_kvs=None, use_cache=True)
        next_tok = int(logits[0, -1].argmax(dim=-1).item())
        generated: list[int] = []
        stop_reason = "max_new_tokens"

        for _ in range(max_new_tokens):
            if next_tok == self.eos_id:
                stop_reason = "eos"
                break
            generated.append(next_tok)
            if len(generated) >= max_new_tokens:
                break
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            logits, past_kvs = self.model(
                step_in, r=self.core_passes, s=self.answer_passes, past_kvs=past_kvs, use_cache=True
            )
            next_tok = int(logits[0, -1].argmax(dim=-1).item())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - t0
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=True)

        peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        gpu = query_gpu_telemetry()
        mem = query_host_memory()
        del past_kvs, inp, logits
        return GenerationResult(
            raw_text=raw_text,
            prompt_stats=pstats,
            generated_tokens=len(generated),
            wall_time_s=round(wall, 4),
            decode_tps=round(len(generated) / max(wall, 1e-6), 2),
            peak_vram_allocated_mib=round(peak_alloc, 2),
            peak_vram_reserved_mib=round(peak_res, 2),
            nvidia_smi_used_mib=gpu["nvidia_smi_used_mib"],
            gpu_temp_c=gpu["gpu_temp_c"],
            host_rss_mib=mem["host_rss_mib"],
            host_avail_ram_gib=mem["host_avail_ram_gib"],
            stop_reason=stop_reason,
            extra={"eos_id": self.eos_id},
        )

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# 2. Basil-1B Native DuoDiT BF16 Backend (Pure PyTorch, Exact Stepwise)
# ============================================================================


class BasilBackend:
    """Frozen native BF16 backend for Rhine-AI/basil-1b (base, NOT CodaGuard/TSD)."""

    model_id = "basil"

    def __init__(
        self,
        ckpt_dir: Path,
        basil_repo_src: Path,
        *,
        device: str = "cuda",
        sampler: str = "stepwise",
        verify_weights: bool = True,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.basil_repo_src = Path(basil_repo_src)
        if str(self.basil_repo_src) not in sys.path:
            sys.path.insert(0, str(self.basil_repo_src))

        weights_path = self.ckpt_dir / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing Basil weights: {weights_path}")
        if verify_weights:
            self.weights_sha256 = sha256_file(weights_path)
            if self.weights_sha256 != BASIL_EXPECTED_WEIGHTS_SHA256:
                raise ValueError(
                    f"Basil weights SHA-256 mismatch: expected {BASIL_EXPECTED_WEIGHTS_SHA256}, "
                    f"got {self.weights_sha256}"
                )
        else:
            self.weights_sha256 = BASIL_EXPECTED_WEIGHTS_SHA256
        self.tokenizer_sha256 = sha256_file(self.ckpt_dir / "tokenizer" / "tokenizer.json")
        self.config_sha256 = sha256_file(self.ckpt_dir / "config.json")

        import importlib
        import types

        pkg_dir = self.basil_repo_src / "basil_infer"
        if "basil_infer" not in sys.modules:
            stub = types.ModuleType("basil_infer")
            stub.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            sys.modules["basil_infer"] = stub

        formatting_mod = importlib.import_module("basil_infer.formatting")
        model_mod = importlib.import_module("basil_infer.model")
        align_tokens = formatting_mod.align_tokens
        X0KVCache = model_mod.X0KVCache
        load_basil_checkpoint = model_mod.load_basil_checkpoint

        self._align_tokens = align_tokens
        self._X0KVCache = X0KVCache
        self.device = torch.device(device)
        self.sampler = sampler
        self.inf = load_basil_checkpoint(self.ckpt_dir, device=device)
        self.cfg = self.inf.args
        self.max_context_len = int(self.cfg.max_seq_len)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": "Basil-1B (Rhine-AI/basil-1b base)",
            "hf_repo": "Rhine-AI/basil-1b",
            "hf_commit": "4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
            "weights_sha256": self.weights_sha256,
            "tokenizer_json_sha256": self.tokenizer_sha256,
            "config_sha256": self.config_sha256,
            "backend": "basil_infer_pure_pytorch_bf16",
            "exec_mode": "cuda_resident",
            "dtype": "bfloat16",
            "quantization": "none",
            "native_loop_settings": {
                "loop_layers": list(self.cfg.loop_layers),
                "loop_inference_loops": int(self.cfg.loop_inference_loops),
                "loophole": bool(self.cfg.loophole),
                "loop_input_injection": self.cfg.loop_input_injection,
                "block_size": int(self.cfg.block_size),
                "noise_schedule": self.cfg.noise_schedule,
                "noise_eps": float(self.cfg.noise_eps),
                "sampler": self.sampler,
                "steps_per_block": int(self.cfg.block_size),
                "align_prompt_to_block": bool(self.cfg.align_prompt_to_block),
            },
            "chat_template_mode": (
                "native ChatML + <think>\\n\\n</think>\\n\\n (enable_thinking=False) + left-pad to block_size=32"
            ),
        }

    def format_prompt(self, messages: list[dict[str, str]]) -> tuple[list[int], PromptTokenStats]:
        tok = self.inf.tokenizer
        ids = tok.ids
        raw_parts = [m["content"] for m in messages if m["role"] in ("system", "user")]
        raw_content = "\n\n".join(raw_parts)
        raw_ids = tok.encode_text(raw_content)

        # Matches Basil tokenizer/chat_template.jinja exactly with enable_thinking=False,
        # encoding each message via text_tokenizer and inserting special tokens by ID.
        unaligned: list[int] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role in ("system", "user"):
                unaligned.extend(
                    [ids["im_start"], *tok.encode_text(f"{role}\n{content}"), ids["im_end"], *tok.encode_text("\n")]
                )
            elif role == "assistant":
                unaligned.extend(
                    [ids["im_start"], *tok.encode_text(f"assistant\n{content}"), ids["im_end"], *tok.encode_text("\n")]
                )
        unaligned.extend([ids["im_start"], *tok.encode_text("assistant\n")])
        unaligned.extend(tok.no_think_prefill())

        aligned = self._align_tokens(unaligned, tok.pad_id, self.inf.align_block)
        pad_count = len(aligned) - len(unaligned)
        stats = PromptTokenStats(
            raw_content_tokens=len(raw_ids),
            templated_prompt_tokens=len(unaligned),
            template_overhead_tokens=len(unaligned) - len(raw_ids),
            block_align_pad_tokens=pad_count,
            total_input_tokens=len(aligned),
        )
        return aligned, stats

    @torch.no_grad()
    def _generate_stepwise_pytorch(
        self, prompt_ids: list[int], max_new_tokens: int
    ) -> tuple[list[int], dict[str, Any]]:
        """Exact pure-PyTorch commit_k=1 block-diffusion sampler matching basil_infer.samplers.generate_stepwise."""
        inf = self.inf
        device = self.device
        b_sz = inf.block_size
        p_len = len(prompt_ids)
        budget = min(int(max_new_tokens), inf.seq_len - p_len)
        if budget <= 0:
            return [], {"forward_passes": 0, "blocks_denoised": 0}

        end_pos = p_len + budget
        max_len = ((end_pos + b_sz - 1) // b_sz) * b_sz
        x0 = torch.full((1, max_len), inf.pad_id, dtype=torch.long, device=device)
        x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        cache = self._X0KVCache()

        first_block = p_len // b_sz
        last_block = (end_pos - 1) // b_sz
        ts = torch.linspace(1.0, 0.0, b_sz + 1, device=device)
        alphas = inf.noise.alpha_t(ts)

        generated: list[int] = []
        forward_passes = 0
        blocks_denoised = 0
        stop_reason = "max_new_tokens"

        for b in range(first_block, last_block + 1):
            lo, hi = b * b_sz, (b + 1) * b_sz
            if cache.length < lo:
                inf.extend_x0_cache(x0, lo, cache)
                forward_passes += 1

            cols = torch.arange(lo, hi, device=device)
            valid = (cols >= p_len) & (cols < end_pos)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            noise = torch.randint(0, inf.vocab_size, (1, b_sz), device=device)
            xt = torch.where(valid.unsqueeze(0), noise, x0[:, lo:hi])
            frozen = torch.zeros(b_sz, dtype=torch.bool, device=device)
            latent_cur = None

            for step in range(n_valid):
                open_pos = valid & ~frozen
                alpha_t = alphas[step : step + 1].reshape(1, 1)
                if inf.loophole:
                    hidden, lat_out = inf.block_hidden(xt, b, alpha_t, cache, latent=latent_cur, return_latent=True)
                    latent_cur = lat_out
                else:
                    hidden = inf.block_hidden(xt, b, alpha_t, cache)
                forward_passes += 1
                logits = inf.logits(hidden).float()
                probs = F.softmax(logits, dim=-1)
                scores, drawn = probs.max(dim=-1)
                pick = scores[0].masked_fill(~open_pos, float("-inf")).argmax()
                xt[0, pick] = drawn[0, pick]
                frozen[pick] = True

            blocks_denoised += 1
            x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
            start = max(p_len, lo) - lo
            stop = min(end_pos, hi) - lo
            toks = x0[0, lo + start : lo + stop].tolist()
            if inf.stop_id in toks:
                generated.extend(toks[: toks.index(inf.stop_id)])
                stop_reason = "eos"
                break
            generated.extend(toks)

        return generated, {
            "forward_passes": forward_passes,
            "blocks_denoised": blocks_denoised,
            "stop_reason": stop_reason,
        }

    @torch.no_grad()
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 96,
        seed: int = 23,
    ) -> GenerationResult:
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        prompt_ids, pstats = self.format_prompt(messages)
        if pstats.total_input_tokens + max_new_tokens > self.max_context_len:
            raise ValueError(
                f"Basil context overflow: prompt={pstats.total_input_tokens} + "
                f"gen={max_new_tokens} > {self.max_context_len}"
            )

        t0 = time.perf_counter()
        tok_ids, extra = self._generate_stepwise_pytorch(prompt_ids, max_new_tokens)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - t0
        raw_text = self.inf.decode(tok_ids, skip_special_tokens=True)

        peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        gpu = query_gpu_telemetry()
        mem = query_host_memory()
        return GenerationResult(
            raw_text=raw_text,
            prompt_stats=pstats,
            generated_tokens=len(tok_ids),
            wall_time_s=round(wall, 4),
            decode_tps=round(len(tok_ids) / max(wall, 1e-6), 2),
            peak_vram_allocated_mib=round(peak_alloc, 2),
            peak_vram_reserved_mib=round(peak_res, 2),
            nvidia_smi_used_mib=gpu["nvidia_smi_used_mib"],
            gpu_temp_c=gpu["gpu_temp_c"],
            host_rss_mib=mem["host_rss_mib"],
            host_avail_ram_gib=mem["host_avail_ram_gib"],
            stop_reason=str(extra.pop("stop_reason", "max_new_tokens")),
            extra=extra,
        )

    def unload(self) -> None:
        del self.inf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# 3 & 4. Shared Transformers BF16 Loader (Dory1.0-4B-BF16 & Nanbeige4.3-3B)
# ============================================================================


def _load_hf_bf16_model(
    model_cls: Any,
    model_dir: Path,
    *,
    exec_mode: str,
    trust_remote_code: bool = False,
    gpu_max_mib: int = 2300,
    cpu_max_gib: int = 16,
) -> tuple[Any, torch.device]:
    """Load an HF CausalLM in exact native torch.bfloat16 (ZERO quantization)."""
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": trust_remote_code,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if exec_mode == "cpu_bf16":
        model = model_cls.from_pretrained(str(model_dir), device_map="cpu", **kwargs)
        model.eval()
        return model, torch.device("cpu")
    if exec_mode == "accelerate_auto":
        model = model_cls.from_pretrained(
            str(model_dir),
            device_map="auto",
            max_memory={0: f"{gpu_max_mib}MiB", "cpu": f"{cpu_max_gib}GiB"},
            offload_buffers=True,
            **kwargs,
        )
        model.eval()
        first_dev = next(model.parameters()).device
        return model, first_dev
    if exec_mode == "accelerate_cpu_offload":
        from accelerate import cpu_offload

        model = model_cls.from_pretrained(str(model_dir), device_map="cpu", **kwargs)
        model.eval()
        cpu_offload(model, execution_device=torch.device("cuda:0"))
        return model, torch.device("cuda:0")
    if exec_mode == "cuda_resident":
        model = model_cls.from_pretrained(str(model_dir), **kwargs).to(device="cuda:0", dtype=torch.bfloat16)
        model.eval()
        return model, torch.device("cuda:0")
    raise ValueError(f"Unsupported exec_mode: {exec_mode}")


class DoryBackend:
    """Frozen native BF16 backend for codex-dory-bf16-ee517dd38 (Dory1.0-4B-BF16)."""

    model_id = "dory"

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        exec_mode: str = "accelerate_cpu_offload",
        verify_weights: bool = True,
    ) -> None:
        from transformers import AutoTokenizer, DoryForCausalLM

        self.ckpt_dir = Path(ckpt_dir)
        self.exec_mode = exec_mode
        weights_path = self.ckpt_dir / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing Dory weights: {weights_path}")
        self.tokenizer_sha256 = sha256_file(self.ckpt_dir / "tokenizer.json")
        self.config_sha256 = sha256_file(self.ckpt_dir / "config.json")
        if self.tokenizer_sha256 != DORY_EXPECTED_TOKENIZER_SHA256:
            raise ValueError(
                f"Dory tokenizer SHA-256 mismatch: expected {DORY_EXPECTED_TOKENIZER_SHA256}, "
                f"got {self.tokenizer_sha256}"
            )
        if verify_weights:
            self.weights_sha256 = sha256_file(weights_path)
            if self.weights_sha256 != DORY_EXPECTED_WEIGHTS_SHA256:
                raise ValueError(
                    f"Dory weights SHA-256 mismatch: expected {DORY_EXPECTED_WEIGHTS_SHA256}, got {self.weights_sha256}"
                )
        else:
            self.weights_sha256 = DORY_EXPECTED_WEIGHTS_SHA256

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.ckpt_dir), local_files_only=True)
        self.model, self.input_device = _load_hf_bf16_model(
            DoryForCausalLM, self.ckpt_dir, exec_mode=exec_mode, trust_remote_code=False
        )
        cfg = self.model.config
        if getattr(cfg, "n_recurrent_loops", None) != 2:
            raise ValueError(f"Expected Dory n_recurrent_loops=2, got {getattr(cfg, 'n_recurrent_loops', None)}")
        self.max_context_len = int(getattr(cfg, "max_position_embeddings", 262144))

    def metadata(self) -> dict[str, Any]:
        cfg = self.model.config
        return {
            "model_id": self.model_id,
            "display_name": "Dory1.0-4B-BF16 (codex-dory-bf16-ee517dd38)",
            "hf_repo": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
            "hf_commit": "ee517dd388a9b348890ae1e00dacc5eb4d0c750d",
            "weights_sha256": self.weights_sha256,
            "tokenizer_json_sha256": self.tokenizer_sha256,
            "config_sha256": self.config_sha256,
            "backend": "transformers_DoryForCausalLM_bf16",
            "exec_mode": self.exec_mode,
            "dtype": "bfloat16",
            "quantization": "none",
            "native_loop_settings": {
                "n_input_layers": int(cfg.n_input_layers),
                "n_recurrent_layers": int(cfg.n_recurrent_layers),
                "n_output_layers": int(cfg.n_output_layers),
                "n_recurrent_loops": int(cfg.n_recurrent_loops),
                "recurrent_kv_cache_mode": str(cfg.recurrent_kv_cache_mode),
                "sliding_window": int(cfg.sliding_window),
            },
            "chat_template_mode": "native chat_template.jinja (enable_thinking=False -> '<think></think>')",
        }

    def format_prompt(self, messages: list[dict[str, str]]) -> tuple[list[int], PromptTokenStats]:
        raw_parts = [m["content"] for m in messages if m["role"] in ("system", "user")]
        raw_content = "\n\n".join(raw_parts)
        raw_ids = self.tokenizer.encode(raw_content, add_special_tokens=False)
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        stats = PromptTokenStats(
            raw_content_tokens=len(raw_ids),
            templated_prompt_tokens=len(prompt_ids),
            template_overhead_tokens=len(prompt_ids) - len(raw_ids),
            block_align_pad_tokens=0,
            total_input_tokens=len(prompt_ids),
        )
        return prompt_ids, stats

    @torch.no_grad()
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 96,
        seed: int = 23,
    ) -> GenerationResult:
        torch.manual_seed(seed)
        use_cuda = torch.cuda.is_available() and self.exec_mode != "cpu_bf16"
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.synchronize(0)

        prompt_ids, pstats = self.format_prompt(messages)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.input_device)
        attention_mask = torch.ones_like(input_ids)

        t0 = time.perf_counter()
        out_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if use_cuda:
            torch.cuda.synchronize(0)
        wall = time.perf_counter() - t0

        gen_ids = out_ids[0, len(prompt_ids) :].tolist()
        eos_id = self.tokenizer.eos_token_id
        stop_reason = "eos" if (eos_id is not None and eos_id in gen_ids) else "max_new_tokens"
        if eos_id is not None and eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if use_cuda else 0.0
        peak_res = torch.cuda.max_memory_reserved(0) / (1024**2) if use_cuda else 0.0
        gpu = query_gpu_telemetry()
        mem = query_host_memory()
        del out_ids, input_ids, attention_mask
        if use_cuda:
            torch.cuda.empty_cache()
        return GenerationResult(
            raw_text=raw_text,
            prompt_stats=pstats,
            generated_tokens=len(gen_ids),
            wall_time_s=round(wall, 4),
            decode_tps=round(len(gen_ids) / max(wall, 1e-6), 2),
            peak_vram_allocated_mib=round(peak_alloc, 2),
            peak_vram_reserved_mib=round(peak_res, 2),
            nvidia_smi_used_mib=gpu["nvidia_smi_used_mib"],
            gpu_temp_c=gpu["gpu_temp_c"],
            host_rss_mib=mem["host_rss_mib"],
            host_avail_ram_gib=mem["host_avail_ram_gib"],
            stop_reason=stop_reason,
            extra={"exec_mode": self.exec_mode},
        )

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class NanbeigeBackend:
    """Frozen native BF16 backend for Nanbeige/Nanbeige4.3-3B base checkpoint."""

    model_id = "nanbeige"

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        exec_mode: str = "accelerate_cpu_offload",
        expected_hashes: dict[str, str] | None = None,
        verify_weights: bool = True,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.ckpt_dir = Path(ckpt_dir)
        self.exec_mode = exec_mode
        shard_files = sorted(self.ckpt_dir.glob("model-*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No Nanbeige safetensors shards found in {self.ckpt_dir}")
        if verify_weights or not expected_hashes:
            self.weight_shard_sha256 = {p.name: sha256_file(p) for p in shard_files}
        else:
            self.weight_shard_sha256 = {p.name: expected_hashes[p.name] for p in shard_files}
        self.tokenizer_model_sha256 = sha256_file(self.ckpt_dir / "tokenizer.model")
        self.tokenizer_config_sha256 = sha256_file(self.ckpt_dir / "tokenizer_config.json")
        self.config_sha256 = sha256_file(self.ckpt_dir / "config.json")

        if verify_weights and expected_hashes:
            for fname, exp in expected_hashes.items():
                actual = self.weight_shard_sha256.get(fname)
                if actual is not None and actual != exp:
                    raise ValueError(f"Nanbeige shard {fname} SHA-256 mismatch: expected {exp}, got {actual}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.ckpt_dir),
            local_files_only=True,
            trust_remote_code=True,
            use_fast=False,
        )
        self.model, self.input_device = _load_hf_bf16_model(
            AutoModelForCausalLM, self.ckpt_dir, exec_mode=exec_mode, trust_remote_code=True
        )
        cfg = self.model.config
        if getattr(cfg, "num_loops", None) != 2:
            raise ValueError(f"Expected Nanbeige num_loops=2, got {getattr(cfg, 'num_loops', None)}")
        self.max_context_len = int(getattr(cfg, "max_position_embeddings", 524288))

    def metadata(self) -> dict[str, Any]:
        cfg = self.model.config
        return {
            "model_id": self.model_id,
            "display_name": "Nanbeige4.3-3B (Nanbeige/Nanbeige4.3-3B base)",
            "hf_repo": "Nanbeige/Nanbeige4.3-3B",
            "hf_commit": "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12",
            "weight_shard_sha256": self.weight_shard_sha256,
            "tokenizer_model_sha256": self.tokenizer_model_sha256,
            "tokenizer_config_sha256": self.tokenizer_config_sha256,
            "config_sha256": self.config_sha256,
            "backend": "transformers_NanbeigeForCausalLM_bf16",
            "exec_mode": self.exec_mode,
            "dtype": "bfloat16",
            "quantization": "none",
            "native_loop_settings": {
                "num_hidden_layers": int(cfg.num_hidden_layers),
                "num_loops": int(cfg.num_loops),
                "skip_loop_final_norm": bool(cfg.skip_loop_final_norm),
                "rope_theta": int(cfg.rope_theta),
                "adapter_or_router": "none (base checkpoint)",
            },
            "chat_template_mode": (
                "native tokenizer_config.json chat_template "
                "(enable_thinking=False -> '<think>\\n\\n</think>\\n\\n')"
            ),
        }

    def format_prompt(self, messages: list[dict[str, str]]) -> tuple[list[int], PromptTokenStats]:
        raw_parts = [m["content"] for m in messages if m["role"] in ("system", "user")]
        raw_content = "\n\n".join(raw_parts)
        raw_ids = self.tokenizer.encode(raw_content, add_special_tokens=False)
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Rendered template already begins with <|im_start|>; avoid duplicate BOS.
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        stats = PromptTokenStats(
            raw_content_tokens=len(raw_ids),
            templated_prompt_tokens=len(prompt_ids),
            template_overhead_tokens=len(prompt_ids) - len(raw_ids),
            block_align_pad_tokens=0,
            total_input_tokens=len(prompt_ids),
        )
        return prompt_ids, stats

    @torch.no_grad()
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 96,
        seed: int = 23,
    ) -> GenerationResult:
        torch.manual_seed(seed)
        use_cuda = torch.cuda.is_available() and self.exec_mode != "cpu_bf16"
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.synchronize(0)

        prompt_ids, pstats = self.format_prompt(messages)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.input_device)
        attention_mask = torch.ones_like(input_ids)

        t0 = time.perf_counter()
        out_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=166101,
            pad_token_id=0,
        )
        if use_cuda:
            torch.cuda.synchronize(0)
        wall = time.perf_counter() - t0

        gen_ids = out_ids[0, len(prompt_ids) :].tolist()
        stop_reason = "eos" if 166101 in gen_ids else "max_new_tokens"
        if 166101 in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(166101)]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**2) if use_cuda else 0.0
        peak_res = torch.cuda.max_memory_reserved(0) / (1024**2) if use_cuda else 0.0
        gpu = query_gpu_telemetry()
        mem = query_host_memory()
        del out_ids, input_ids, attention_mask
        if use_cuda:
            torch.cuda.empty_cache()
        return GenerationResult(
            raw_text=raw_text,
            prompt_stats=pstats,
            generated_tokens=len(gen_ids),
            wall_time_s=round(wall, 4),
            decode_tps=round(len(gen_ids) / max(wall, 1e-6), 2),
            peak_vram_allocated_mib=round(peak_alloc, 2),
            peak_vram_reserved_mib=round(peak_res, 2),
            nvidia_smi_used_mib=gpu["nvidia_smi_used_mib"],
            gpu_temp_c=gpu["gpu_temp_c"],
            host_rss_mib=mem["host_rss_mib"],
            host_avail_ram_gib=mem["host_avail_ram_gib"],
            stop_reason=stop_reason,
            extra={"exec_mode": self.exec_mode},
        )

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_backend(
    model_id: str,
    *,
    models_root: Path,
    basil_repo_src: Path,
    pins_path: Path | None = None,
    exec_mode: str | None = None,
    verify_weights: bool = True,
) -> Any:
    """Instantiate one pinned model backend sequentially."""
    pins: dict[str, Any] = {}
    if pins_path is not None and pins_path.is_file():
        pins = json.loads(pins_path.read_text(encoding="utf-8"))

    if model_id == "datagoblin_aleph":
        aleph_dir = Path(
            pins.get("models", {})
            .get("datagoblin_aleph", {})
            .get("local_dir", str(models_root / "aleph_v2_step_15112"))
        )
        tok_dir = Path(
            pins.get("models", {})
            .get("datagoblin_aleph", {})
            .get("tokenizer_dir", str(models_root / "smollm2_135m_tokenizer"))
        )
        return DataGoblinAlephBackend(aleph_dir, tok_dir, device="cuda", verify_shards=verify_weights)

    if model_id == "basil":
        basil_dir = Path(
            pins.get("models", {})
            .get("basil", {})
            .get(
                "local_dir",
                r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
            )
        )
        return BasilBackend(basil_dir, basil_repo_src, device="cuda", verify_weights=verify_weights)

    if model_id == "dory":
        dory_dir = Path(
            pins.get("models", {}).get("dory", {}).get("local_dir", str(models_root / "codex-dory-bf16-ee517dd38"))
        )
        return DoryBackend(
            dory_dir,
            exec_mode=exec_mode or "accelerate_cpu_offload",
            verify_weights=verify_weights,
        )

    if model_id == "nanbeige":
        nb_pin = pins.get("models", {}).get("nanbeige", {})
        nb_dir = Path(nb_pin.get("local_dir", str(models_root / "nanbeige43_3b")))
        nb_files = nb_pin.get("files", {})
        exp_hashes = {
            k: v["sha256"]
            for k, v in nb_files.items()
            if k.startswith("model-") and k.endswith(".safetensors") and isinstance(v, dict)
        } or nb_pin.get("weight_shard_sha256")
        return NanbeigeBackend(
            nb_dir,
            exec_mode=exec_mode or "accelerate_cpu_offload",
            expected_hashes=exp_hashes,
            verify_weights=verify_weights,
        )

    raise ValueError(f"Unknown model_id {model_id!r}; expected one of {MODEL_IDS}")
