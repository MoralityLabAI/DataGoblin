"""Memory-safe real-weight Aleph-400M PEFT helpers (Coda-LoRA, Core-LoRA with grad checkpointing, open-ended gen)."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from Agonist.cpu_runner.engine import AlephCPU, Config, rms, rope, rotary_table
from training.rlt_gym.rsi03.student_fit import (
    CodaPEFTStudent,
    LoRABlockWrapper,
    LoRALinear,
    _pack_response_logits_for_kl,
    _response_ce_loss,
    run_frozen_core_batch,
    run_frozen_core_h21,
)
from training.rlt_gym.rsi03.tasks_split import format_base_prompt, parse_json_candidate, verify_candidate_exact


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_load_aleph_bf16(native_path: Path, expected_sha256: str) -> AlephCPU:
    """Zero-mmap chunked streaming reader for FP32 safetensors -> BF16 (~2.5 GiB peak commit!)."""
    actual_sha = file_sha256(native_path)
    if actual_sha != expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA256 mismatch: {actual_sha} != {expected_sha256}")
    cfg = Config.aleph_1b()
    model = AlephCPU(cfg, device="meta")
    state: dict[str, torch.Tensor] = {}
    with native_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = list(meta["shape"])
            start, end = meta["data_offsets"]
            nbytes = end - start
            keep_fp32 = key.endswith(".n1.weight") or key.endswith(".n2.weight") or key == "norm.weight"
            f.seek(data_base + start)
            if dtype_str == "F32" and not keep_fp32 and nbytes > (64 << 20):
                # Stream large tensors (e.g. 1 GiB embed.weight) in 32 MiB row-chunks -> zero 1 GiB spike!
                out = torch.empty(shape, dtype=torch.bfloat16)
                flat_out = out.view(-1)
                elem_offset = 0
                chunk_elems = 8 << 20  # 32 MiB FP32 chunk
                total_elems = flat_out.numel()
                while elem_offset < total_elems:
                    take = min(chunk_elems, total_elems - elem_offset)
                    buf = bytearray(f.read(take * 4))
                    t_chunk = torch.frombuffer(buf, dtype=torch.float32)
                    flat_out[elem_offset : elem_offset + take].copy_(t_chunk.to(torch.bfloat16))
                    elem_offset += take
                state[key] = out
            else:
                buf = bytearray(f.read(nbytes))
                src_dtype = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}[dtype_str]
                t = torch.frombuffer(buf, dtype=src_dtype).reshape(shape)
                state[key] = t.float().clone() if keep_fp32 else t.to(dtype=torch.bfloat16).clone()
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval().requires_grad_(False)
    return model


class LightCoreLoRABlock(nn.Module):
    """Lightweight rank-r LoRA on core projections (q, o, down) for checkpointed core PEFT."""

    def __init__(self, block: nn.Module, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.h = block.h
        self.kv = block.kv
        self.k = block.k
        self.n1 = block.n1
        self.n2 = block.n2
        self.kp = block.kp
        self.v = block.v
        self.up = block.up
        self.gate = block.gate
        for m in (self.n1, self.n2, self.kp, self.v, self.up, self.gate):
            for p in m.parameters():
                p.requires_grad_(False)
        self.q = LoRALinear(block.q, rank=rank, alpha=alpha)
        self.o = LoRALinear(block.o, rank=rank, alpha=alpha)
        self.down = LoRALinear(block.down, rank=rank, alpha=alpha)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        table = (cos, sin)
        z = rms(x, self.n1)
        q = rope(self.q(z).view(b, t, self.h, self.k).transpose(1, 2), table)
        k = rope(
            F.linear(z.to(self.kp.weight.dtype), self.kp.weight).view(b, t, self.kv, self.k).transpose(1, 2), table
        )
        v = F.linear(z.to(self.v.weight.dtype), self.v.weight).view(b, t, self.kv, self.k).transpose(1, 2)
        k_exp = k.repeat_interleave(self.h // self.kv, dim=1)
        v_exp = v.repeat_interleave(self.h // self.kv, dim=1)
        a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d)).float()
        z = rms(x, self.n2)
        g = F.linear(z.to(self.gate.weight.dtype), self.gate.weight)
        u = F.linear(z.to(self.up.weight.dtype), self.up.weight)
        return x + self.down(F.silu(g) * u).float()


class CoreAndCodaLoRAStudent(nn.Module):
    """Recurrent-core + coda LoRA wrapper over frozen BF16 Aleph-1B using gradient checkpointing (<4.5 GiB RAM)."""

    def __init__(self, base_model: AlephCPU, *, core_rank: int = 4, coda_rank: int = 4) -> None:
        super().__init__()
        self.cfg = base_model.cfg
        self.embed = base_model.embed
        self.block0 = base_model.blocks[0]
        self.core_blocks = nn.ModuleList(
            [LightCoreLoRABlock(base_model.blocks[i], rank=core_rank, alpha=float(2 * core_rank)) for i in range(1, 11)]
        )
        self.coda_blocks = nn.ModuleList(
            [LoRABlockWrapper(base_model.blocks[i], rank=coda_rank, alpha=float(2 * coda_rank)) for i in (11, 12, 13)]
        )
        self.norm = nn.RMSNorm(self.cfg.width, device="cpu")
        self.norm.weight.data.copy_(base_model.norm.weight.data.float())
        self.norm.weight.requires_grad_(True)

    def forward_logits(
        self,
        ids: torch.Tensor,
        *,
        reasoning: int = 2,
        positions: torch.Tensor | None = None,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        t = ids.shape[1]
        cos, sin = rotary_table(self.cfg.width // self.cfg.heads, 0, t)
        with torch.no_grad():
            x = self.embed(ids).float()
            x = self.block0(x, 0, (cos, sin))
        if use_checkpoint and self.training:
            x = x.requires_grad_(True)
        for _loop in range(reasoning):
            for blk in self.core_blocks:
                if use_checkpoint and self.training:
                    x = grad_checkpoint(blk, x, cos, sin, use_reentrant=False)
                else:
                    x = blk(x, cos, sin)
        for blk in self.coda_blocks:
            if use_checkpoint and self.training:
                x = grad_checkpoint(lambda h_in, b=blk: b(h_in, (cos, sin)), x, use_reentrant=False)
            else:
                x = blk(x, (cos, sin))
        h_out = rms(x, self.norm)
        if positions is not None:
            h_out = h_out[:, positions, :]
        return F.linear(h_out.to(self.embed.weight.dtype), self.embed.weight).float()

    def trainable_params(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


def encode_pair(tok: Tokenizer, prompt: str, response: str, max_prompt: int = 64) -> tuple[list[int], int]:
    p_ids = tok.encode(prompt).ids
    if len(p_ids) > max_prompt:
        p_ids = p_ids[-max_prompt:]
    r_ids = tok.encode(response).ids
    if not r_ids:
        r_ids = [0]
    return p_ids + r_ids, len(p_ids)


@torch.inference_mode()
def eval_coda_general_text_nll(coda: CodaPEFTStudent, text_caches: list[dict[str, Any]]) -> dict[str, float]:
    """Evaluate exact next-token NLL (nats) of a CodaPEFTStudent on cached held-out general text passages."""
    coda.eval()
    total_nll = 0.0
    total_toks = 0
    for item in text_caches:
        seq = item["seq_ids"]
        pos = torch.arange(0, len(seq) - 1, dtype=torch.long)
        logits = coda.forward_from_h21(item["h21"], positions=pos)
        lsm = F.log_softmax(logits[0].float(), dim=-1)
        tgt = torch.tensor(seq[1:], dtype=torch.long)
        total_nll += float(-lsm.gather(1, tgt[:, None]).squeeze(1).sum().item())
        total_toks += int(tgt.numel())
    mean_nll = total_nll / max(1, total_toks)
    return {
        "tokens": total_toks,
        "mean_nll_nats": round(mean_nll, 6),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
    }


@torch.inference_mode()
def eval_coda_open_ended_json(
    base_model: AlephCPU,
    coda: CodaPEFTStudent,
    tok: Tokenizer,
    tasks: list[dict[str, Any]],
    *,
    max_new_tokens: int = 20,
) -> dict[str, Any]:
    """Measure actual greedy open-ended JSON generation from a fitted CodaPEFTStudent (only when core blocks live)."""
    coda.eval()
    parsed = 0
    verified = 0
    t0 = time.perf_counter()
    for task in tasks:
        ids = tok.encode(format_base_prompt(task)).ids[-64:]
        emitted: list[int] = []
        for _ in range(max_new_tokens):
            ids_t = torch.tensor([ids], dtype=torch.long)
            h21 = run_frozen_core_h21(base_model, ids_t)
            pos = torch.tensor([len(ids) - 1], dtype=torch.long)
            lg = coda.forward_from_h21(h21, positions=pos)[0, 0]
            nxt = int(torch.argmax(lg).item())
            emitted.append(nxt)
            ids.append(nxt)
            if nxt == 0:
                break
        text = tok.decode(emitted)
        obj, _ = parse_json_candidate(text)
        if obj is not None:
            parsed += 1
            if verify_candidate_exact(task, obj)[0]:
                verified += 1
    return {
        "roots": len(tasks),
        "schema_valid_json_parsed": parsed,
        "exact_verified": verified,
        "wall_s": round(time.perf_counter() - t0, 4),
    }


@torch.inference_mode()
def eval_coda_on_split(coda: CodaPEFTStudent, split_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Score a CodaPEFTStudent across a cached split, returning exact metrics, calibration, and actual runtime."""
    coda.eval()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    greedy_hits: list[int] = []
    expected_vals: list[float] = []
    brier_sum = 0.0
    per_root_probs: list[list[float]] = []

    for item in split_items:
        scores = []
        for cc in item["candidates"]:
            logits_p, labels = _pack_response_logits_for_kl(coda, cc["h21"], cc["seq_ids"], cc["p_len"])
            lsm = F.log_softmax(logits_p[0, :-1].float(), dim=-1)
            tgt = labels[0, 1:]
            scores.append(float(lsm.gather(1, tgt[:, None]).squeeze(1).mean().item()))
        st = torch.tensor(scores, dtype=torch.float32)
        probs = F.softmax(st, dim=0)
        g = item["gold_idx"]
        pred = int(torch.argmax(st).item())
        greedy_hits.append(int(pred == g))
        expected_vals.append(float(probs[g].item()))
        brier_sum += sum((float(probs[i].item()) - (1.0 if i == g else 0.0)) ** 2 for i in range(len(scores)))
        per_root_probs.append([round(float(x), 6) for x in probs.tolist()])

    wall_s = time.perf_counter() - t_w0
    cpu_s = time.process_time() - t_c0
    n = max(1, len(split_items))
    return {
        "roots": len(split_items),
        "greedy_acc": round(sum(greedy_hits) / n, 6),
        "expected_acc": round(sum(expected_vals) / n, 6),
        "brier": round(brier_sum / n, 6),
        "measured_eval_wall_s": round(wall_s, 4),
        "measured_eval_cpu_s": round(cpu_s, 4),
        "verified_solutions_per_cpu_s": round(sum(greedy_hits) / max(1e-9, cpu_s), 6),
        "per_root_greedy": greedy_hits,
        "per_root_expected": [round(x, 6) for x in expected_vals],
        "per_root_probs": per_root_probs,
    }


__all__ = [
    "CodaPEFTStudent",
    "CoreAndCodaLoRAStudent",
    "LightCoreLoRABlock",
    "_pack_response_logits_for_kl",
    "_response_ce_loss",
    "encode_pair",
    "eval_coda_general_text_nll",
    "eval_coda_on_split",
    "eval_coda_open_ended_json",
    "file_sha256",
    "run_frozen_core_batch",
    "run_frozen_core_h21",
    "stream_load_aleph_bf16",
]
