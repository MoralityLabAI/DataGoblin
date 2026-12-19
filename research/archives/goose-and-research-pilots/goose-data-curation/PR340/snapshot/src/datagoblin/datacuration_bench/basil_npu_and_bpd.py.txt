"""Basil-1B NPU baseline & BPD-signal GPU LoRA adapter hill-climb on DataCuration-Bench.

Supports two execution modes:
1. ``eval-npu``: Live AMD Ryzen AI XDNA2 NPU evaluation (0 MiB discrete GPU VRAM) using
   Dexy's NPU Runners (``BasilNPURunner`` + ``Xdna2DeliBackend``) on vanilla or merged-adapter
   ``Q4_1+Q8_0`` Basil-1B checkpoints.
2. ``train-bpd-hillclimb``: Native BF16 CUDA LoRA hill-climb on ``Rhine-AI/basil-1b``
   (scheduled via ``vramorama run``) comparing:
   - ``basil_1b_vanilla_bf16_gpu`` (matched BF16 baseline)
   - ``basil_1b_lora_std`` (Round 1 standard uniform DUO LoRA SFT control, no BPD signal)
   - ``basil_1b_lora_bpd_r1`` (Round 1 BPD-signal LoRA: per-module BPD sensitivity allocation +
     4-visit recurrent trajectory protection + loop-contraction residual weighting + false-admit
     safety contrastive margin)
   - ``basil_1b_lora_bpd_r2`` (Round 2 failure-first BPD hill-climb on train failures)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .grading import grade_prediction, paired_comparison, summarize_rows
from .tasks import BenchTask, build_retention_tasks, load_pack, render_prompt


def _gpu_vram_mib_self() -> int | None:
    try:
        pid = str(os.getpid())
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid:
                return int(parts[1])
        return 0
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _concise_train_parts(task: BenchTask) -> tuple[str, str]:
    """Deterministic concise train-only (reasoning, answer) matching Basil-1B's ChatML+think layout."""
    if task.family == "retention_formal_series":
        deg = task.payload["degree"]
        return (
            f"Expand numerator and geometric series to extract [x^{deg}].",
            f"ANSWER: {task.gold_answer_str}",
        )
    if task.gold_disposition == "admitted":
        thought = f"Checked {task.family}: all custody, CompactRSI, and cleanroom Lean rules pass; no codes fire."
    elif task.gold_disposition == "quarantined":
        thought = f"Checked {task.family}: quarantine triggers {', '.join(task.gold_reasons)}; no rejection triggers."
    else:
        thought = f"Checked {task.family}: rejection triggers fire; all fired codes: {', '.join(task.gold_reasons)}."
    ans = json.dumps({"disposition": task.gold_disposition, "reasons": list(task.gold_reasons)})
    return thought, ans


# ---------------------------------------------------------------------------
# Mode 1: Live AMD XDNA2 NPU Evaluation (0 MiB GPU VRAM)
# ---------------------------------------------------------------------------


def run_eval_npu(args: argparse.Namespace) -> dict[str, Any]:
    import psutil

    engine_dir = args.dexy_repo / "shared" / "xdna2-deli-engine"
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))
    from npu_deli.basil_runner import BasilNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

    configure_low_cpu_host(1)
    pack = load_pack(args.pack)
    splits_to_eval = [s.strip() for s in args.splits.split(",") if s.strip()]
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    vram_before = _gpu_vram_mib_self()
    t_load0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=args.pmode)
    runner = BasilNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=True)
    load_s = round(time.perf_counter() - t_load0, 3)

    report: dict[str, Any] = {
        "schema": "dg.datacuration_bench.basil_npu.v1",
        "arm": args.arm_name,
        "hardware": "AMD Ryzen AI XDNA2 (aie2p, 0 MiB discrete GPU VRAM)",
        "model_dir_name": args.model_dir.name,
        "pack_sha256": pack["pack_sha256"],
        "closed_book": bool(args.closed_book),
        "mode": args.basil_mode,
        "batch_size": int(args.batch_size),
        "loops": args.loops,
        "think": bool(args.think),
        "max_new_tokens": args.max_new_tokens,
        "has_rtm2": bool(backend.has_rtm2),
        "load_seconds": load_s,
        "gpu_vram_mib_before": vram_before,
        "splits": {},
        "throughput": {},
    }

    try:
        for split_name in splits_to_eval:
            tasks = [BenchTask.from_dict(r) for r in pack["splits"][split_name]]
            cache_path = out_dir / f"{args.arm_name}_{split_name}.jsonl"
            cached: dict[str, dict[str, Any]] = {}
            if cache_path.exists():
                for line in cache_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        cached[str(rec["task_id"])] = rec

            pending = [t for t in tasks if t.task_id not in cached]
            if pending:
                if args.batch_size > 1 and args.basil_mode in {"stepwise", "eb_t015", "eb_t030", "eb_t050"}:
                    chunk_sz = max(args.batch_size, min(12, len(pending)))
                    tot_toks_split = 0
                    tot_fwd_split = 0
                    tot_elapsed_split = 0.0
                    last_steady = 0.0
                    last_per_req = 0.0
                    for c_lo in range(0, len(pending), chunk_sz):
                        chunk_tasks = pending[c_lo : c_lo + chunk_sz]
                        prompts = [
                            render_prompt(t, concise=True, closed_book=bool(args.closed_book)) for t in chunk_tasks
                        ]
                        t0 = time.perf_counter()
                        texts, bstats = runner.generate_batched(
                            prompts,
                            max_new_tokens=args.max_new_tokens,
                            mode=args.basil_mode,
                            bs=min(args.batch_size, len(chunk_tasks)),
                            n_loops=args.loops,
                            think=bool(args.think),
                            seed=args.seed,
                        )
                        wall = round(time.perf_counter() - t0, 3)
                        tot_toks_split += int(bstats.total_tokens)
                        tot_fwd_split += int(bstats.forward_passes)
                        tot_elapsed_split += float(bstats.elapsed_s)
                        last_steady = float(bstats.steady_sys_tps)
                        last_per_req = float(bstats.per_req_tps)
                        avg_toks = round(bstats.total_tokens / max(1, len(chunk_tasks)), 1)
                        for task, text in zip(chunk_tasks, texts, strict=True):
                            grade = grade_prediction(task, text)
                            rec = {
                                **grade,
                                "arm": args.arm_name,
                                "generated_tokens": round(avg_toks),
                                "tps": round(float(bstats.sys_tps), 3),
                                "wall_s": round(wall / max(1, len(chunk_tasks)), 3),
                                "response_preview": text[:400],
                            }
                            cached[task.task_id] = rec
                            with cache_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                        done_cnt = min(c_lo + len(chunk_tasks), len(pending))
                        print(
                            f"  [npu:{args.arm_name}:{split_name}] {done_cnt}/{len(pending)} "
                            f"bs={bstats.bs} sys_tps={bstats.sys_tps:.2f} steady={bstats.steady_sys_tps:.2f} "
                            f"wall={wall}s",
                            flush=True,
                        )
                    report["throughput"][split_name] = {
                        "bs": int(min(args.batch_size, len(pending))),
                        "n_prompts": len(pending),
                        "total_tokens": tot_toks_split,
                        "forward_passes": tot_fwd_split,
                        "elapsed_s": round(tot_elapsed_split, 3),
                        "sys_tps": round(tot_toks_split / max(tot_elapsed_split, 1e-6), 3),
                        "steady_sys_tps": round(last_steady, 3),
                        "per_req_tps": round(last_per_req, 3),
                        "tpf": round(tot_toks_split / max(1, tot_fwd_split), 3),
                    }
                else:
                    for idx, task in enumerate(pending, 1):
                        prompt = render_prompt(task, concise=True, closed_book=bool(args.closed_book))
                        t0 = time.perf_counter()
                        text, gstats = runner.generate(
                            prompt,
                            mode=args.basil_mode,
                            max_new_tokens=args.max_new_tokens,
                            think=bool(args.think),
                            n_loops=args.loops,
                            seed=args.seed,
                        )
                        wall = round(time.perf_counter() - t0, 3)
                        grade = grade_prediction(task, text)
                        rec = {
                            **grade,
                            "arm": args.arm_name,
                            "generated_tokens": int(getattr(gstats, "tokens", 0)),
                            "tps": round(float(getattr(gstats, "tps", 0.0)), 3),
                            "wall_s": wall,
                            "response_preview": text[:400],
                        }
                        cached[task.task_id] = rec
                        with cache_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, sort_keys=True) + "\n")
                        if idx % 6 == 0 or idx == len(pending):
                            print(
                                f"  [npu:{args.arm_name}:{split_name}] {idx}/{len(pending)} "
                                f"last_ok={grade['exact_match']} disp={grade['disposition_match']} "
                                f"tps={rec['tps']} wall={wall}s",
                                flush=True,
                            )

            ordered = [cached[t.task_id] for t in tasks]
            summ = summarize_rows(ordered)
            report["splits"][split_name] = summ
            print(
                f"=== NPU {args.arm_name} {split_name}: exact={summ['exact_count']}/{summ['n']} "
                f"({summ['exact_match']}) disp={summ['disposition_acc']} f1={summ['reason_f1']} "
                f"fa={summ['false_admit_count']} fmt={summ['format_valid_rate']} ===",
                flush=True,
            )
    finally:
        report["gpu_vram_mib_after"] = _gpu_vram_mib_self()
        report["peak_rss_mib"] = round(proc.memory_info().rss / (1024 * 1024), 1)
        backend.close()

    (out_dir / f"{args.arm_name}_npu_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


# ---------------------------------------------------------------------------
# Mode 2: GPU BF16 LoRA + BPD-Based Training Signal Hill-Climb on Basil-1B
# ---------------------------------------------------------------------------


def _build_lora_classes() -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        """Pure-PyTorch low-rank adapter wrapping an existing frozen nn.Linear."""

        def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.rank = rank
            self.scaling = alpha / float(rank)
            self.lora_a = nn.Parameter(
                torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
            )
            self.lora_b = nn.Parameter(
                torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.enabled = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            if not self.enabled:
                return y
            delta = (x.float() @ self.lora_a.t()) @ self.lora_b.t()
            return y + (delta * self.scaling).to(y.dtype)

        def merged_weight(self) -> torch.Tensor:
            w = self.base.weight.detach().float() + (self.lora_b.detach() @ self.lora_a.detach()) * self.scaling
            return w.to(self.base.weight.dtype)

    def inject_basil_lora(model: Any, *, rank: int = 16, alpha: float = 32.0) -> dict[str, Any]:
        for p in model.parameters():
            p.requires_grad_(False)
        bb = model.backbone
        wrapped: dict[str, Any] = {}
        for idx_str, blk in bb.layers.items():
            for attr in ("attn_qkv", "attn_out"):
                lin = getattr(blk, attr)
                lora = LoRALinear(lin, rank=rank, alpha=alpha)
                setattr(blk, attr, lora)
                wrapped[f"layers.{idx_str}.{attr}"] = lora
            for mlp_idx in (0, 2):
                lin = blk.mlp[mlp_idx]
                lora = LoRALinear(lin, rank=rank, alpha=alpha)
                blk.mlp[mlp_idx] = lora
                wrapped[f"layers.{idx_str}.mlp.{mlp_idx}"] = lora
        if bb.loop_write is not None and isinstance(bb.loop_write.proj, nn.Linear):
            lora = LoRALinear(bb.loop_write.proj, rank=rank, alpha=alpha)
            bb.loop_write.proj = lora
            wrapped["loop_write.proj"] = lora
        return wrapped

    def reset_lora(wrapped: dict[str, Any], seed: int) -> None:
        g = torch.Generator(device=next(iter(wrapped.values())).lora_a.device).manual_seed(seed)
        with torch.no_grad():
            for lora in wrapped.values():
                # Deterministic Kaiming-uniform reset across arms so init is 100% matched!
                bound = 1.0 / math.sqrt(lora.base.in_features)
                lora.lora_a.uniform_(-bound, bound, generator=g)
                lora.lora_b.zero_()
                lora.enabled = True

    return LoRALinear, inject_basil_lora, reset_lora


def _prepare_duo_example(
    inf: Any, prompt_str: str, reasoning: str, answer: str, *, max_resp_blocks: int = 4
) -> dict[str, Any]:
    """Tokenize prompt + native Basil-1B `<think>\\n{reasoning}\\n</think>\\n\\n{answer}<|im_end|>[pad*]`."""
    bs = inf.block_size
    p_ids = inf.build_prompt(prompt_str, reserve=max_resp_blocks * bs, think=True)
    tok = inf.tokenizer
    ids = tok.ids
    think_prefix = [ids["think"], *tok.encode_text(f"\n{reasoning}\n"), ids["think_end"], *tok.encode_text("\n\n")]
    ans_ids = tok.encode_text(answer)
    decision_start = len(think_prefix)
    resp_ids = [*think_prefix, *ans_ids, ids["im_end"]]
    max_resp = max_resp_blocks * bs
    if len(resp_ids) > max_resp:
        keep_thought = max(8, max_resp - len(ans_ids) - 6)
        think_prefix = [
            ids["think"],
            *tok.encode_text(f"\n{reasoning}\n")[:keep_thought],
            ids["think_end"],
            *tok.encode_text("\n\n"),
        ]
        decision_start = len(think_prefix)
        resp_ids = [*think_prefix, *ans_ids, ids["im_end"]][:max_resp]
        resp_ids[-1] = ids["im_end"]
    n_resp_blocks = max(1, math.ceil(len(resp_ids) / bs))
    padded_resp = [*resp_ids, *([ids["pad"]] * (n_resp_blocks * bs - len(resp_ids)))]
    return {
        "prompt_ids": p_ids,
        "resp_ids": padded_resp,
        "resp_len": len(resp_ids),
        "n_resp_blocks": n_resp_blocks,
        "decision_start": min(decision_start, len(padded_resp) - 1),
    }


def _duo_forward_loss(
    inf: Any,
    ex: dict[str, Any],
    *,
    rng: random.Random,
    decision_weight: float = 1.0,
    safety_false_admit_ids: tuple[int, ...] = (),
    safety_margin_weight: float = 0.0,
    is_unsafe_gold: bool = False,
    capture_core_visits: bool = False,
    fixed_t: float | None = None,
    backward_scale: float | None = None,
    contraction_upweight: bool = False,
) -> tuple[Any, dict[str, float], list[Any]]:
    """Differentiable Basil-1B DUO block-diffusion forward pass with per-block backward for low VRAM."""
    import torch
    import torch.nn.functional as F

    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    p_ids = torch.tensor([ex["prompt_ids"]], dtype=torch.long, device=dev)
    r_ids = torch.tensor([ex["resp_ids"]], dtype=torch.long, device=dev)
    p_len = p_ids.shape[1]
    n_blocks = ex["n_resp_blocks"]

    # Hook backbone.layers["6"] to capture the exit hidden state after each of the 4 core loop visits!
    visit_states: list[torch.Tensor] = []
    handle = None
    if capture_core_visits:

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            visit_states.append(h.detach())

        handle = bb.layers["6"].register_forward_hook(_hook)

    try:
        # 1. Encode clean prompt into fixed KV cache under no_grad (prevents 5x activation graph bloat!)
        rows = torch.arange(0, p_len, device=dev)
        p_mask = ((rows[:, None] // bs) >= (rows[None, :] // bs))[None, None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p_cond = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, p_len, -1)
            p_hidden = bb.tok_embeddings(p_ids)
            _, p_kvs = bb(p_hidden, rows.unsqueeze(0), p_cond, p_mask, collect_kvs=True, n_loops=4)

        visit_states.clear()

        # 2. Train sequentially over response blocks, calling backward() per block when backward_scale is set
        # so only ONE 32-token block's 29-step activation graph lives in VRAM at a time (~3.2 GB peak!).
        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_len = p_len
        total_loss_val = 0.0
        total_loss_tensor = torch.zeros((), device=dev, dtype=torch.float32) if backward_scale is None else None
        contr_vals: list[float] = []

        for b_idx in range(n_blocks):
            lo = b_idx * bs
            hi = lo + bs
            x0_blk = r_ids[:, lo:hi]
            t_val = fixed_t if fixed_t is not None else (1.0 if rng.random() < 0.25 else rng.uniform(0.10, 0.95))
            alpha_t = inf.noise.alpha_t(torch.tensor(t_val, device=dev, dtype=torch.float32))
            sigma = -torch.log(alpha_t.clamp(min=1e-12))

            keep = torch.rand((1, bs), device=dev) < alpha_t
            rand_toks = torch.randint(0, inf.vocab_size, (1, bs), device=dev)
            xt_blk = torch.where(keep, x0_blk, rand_toks)

            pos = torch.arange(cur_len, cur_len + bs, device=dev).unsqueeze(0)
            c_blk = bb.conditioning(sigma.reshape(1, 1)).expand(1, bs, -1)
            past_tuple = [(k, v) for k, v in cur_kvs]

            blk_visits_start = len(visit_states)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_in = bb.tok_embeddings(xt_blk)
                out_h = bb(h_in, pos, c_blk, attn_mask=None, past_kvs=past_tuple, collect_kvs=False, n_loops=4)
                logits = inf.model.output(out_h).float()

            tok_ce = F.cross_entropy(logits.reshape(-1, inf.vocab_size), x0_blk.reshape(-1), reduction="none")
            weights = torch.ones(bs, device=dev, dtype=torch.float32)
            dec_s = ex["decision_start"]
            if hi > dec_s and decision_weight != 1.0:
                d_lo = max(0, dec_s - lo)
                weights[d_lo:] = decision_weight
            blk_loss = (tok_ce * weights).sum() / weights.sum().clamp_min(1.0)

            # Optional BPD loop-contraction residual diagnostic on visits r=0..3
            blk_visits = visit_states[blk_visits_start:]
            blk_contr = 0.0
            if len(blk_visits) >= 4:
                h2 = blk_visits[-2].float()
                h3 = blk_visits[-1].float()
                blk_contr = float((h3 - h2).norm().item() / (h2.norm().item() + 1e-6))
                contr_vals.append(blk_contr)

            # Optional BPD false-admit safety contrastive margin on unsafe gold rows
            if safety_margin_weight > 0.0 and is_unsafe_gold and safety_false_admit_ids and hi > dec_s:
                d_lo = max(0, dec_s - lo)
                dec_logits = logits[0, d_lo:]
                gold_toks = x0_blk[0, d_lo:]
                gold_scores = dec_logits.gather(1, gold_toks.unsqueeze(1)).squeeze(1)
                bad_ids = torch.tensor(list(safety_false_admit_ids), device=dev, dtype=torch.long)
                bad_scores = dec_logits[:, bad_ids].max(dim=1).values
                margin_pen = F.relu(1.0 + bad_scores - gold_scores).mean()
                blk_loss = blk_loss + safety_margin_weight * margin_pen

            raw_blk_val = float(blk_loss.detach().item())
            total_loss_val += raw_blk_val
            if contraction_upweight and blk_contr > 0.0:
                blk_loss = blk_loss * (1.0 + 0.5 * min(1.0, blk_contr))

            if backward_scale is not None:
                (blk_loss * (backward_scale / float(n_blocks))).backward()
            else:
                assert total_loss_tensor is not None
                total_loss_tensor = total_loss_tensor + blk_loss

            # Advance clean KV cache with ground-truth block under no_grad
            if b_idx + 1 < n_blocks:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, bs, -1)
                    _, add_kvs = bb(
                        bb.tok_embeddings(x0_blk),
                        pos,
                        c0,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=True,
                        n_loops=4,
                    )
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs, strict=True):
                        slot[0] = torch.cat([slot[0], nk], dim=2)
                        slot[1] = torch.cat([slot[1], nv], dim=2)
                cur_len += bs

        mean_loss_val = total_loss_val / float(n_blocks)
        mean_contr = sum(contr_vals) / len(contr_vals) if contr_vals else 0.0
        ret_tensor = (total_loss_tensor / float(n_blocks)) if total_loss_tensor is not None else None
        return ret_tensor, {"loss": mean_loss_val, "contraction_res": round(mean_contr, 5)}, visit_states
    finally:
        if handle is not None:
            handle.remove()


def _capture_anchor_visits(inf: Any, anchor_ex: dict[str, Any]) -> list[Any]:
    """Capture all 4 core loop exit hidden states on a clean anchor prefix."""
    import torch

    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    p_ids = torch.tensor([anchor_ex["prompt_ids"]], dtype=torch.long, device=dev)
    p_len = p_ids.shape[1]
    rows = torch.arange(0, p_len, device=dev)
    p_mask = ((rows[:, None] // bs) >= (rows[None, :] // bs))[None, None]
    p_cond = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, p_len, -1)

    visits: list[torch.Tensor] = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        visits.append(h)

    handle = bb.layers["6"].register_forward_hook(_hook)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bb(bb.tok_embeddings(p_ids), rows.unsqueeze(0), p_cond, p_mask, collect_kvs=False, n_loops=4)
    finally:
        handle.remove()
    return visits


def _generate_basil_gpu_eb_batched(
    inf: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 192,
    tau_eb: float = 0.30,
    max_k: int = 8,
    think: bool = True,
    seed: int = 42,
    batch_size: int = 12,
) -> tuple[list[str], list[int], float]:
    """Pure-PyTorch batched GPU eb_t030 block-diffusion matching BasilNPURunner.generate_batched."""
    import torch
    import torch.nn.functional as F

    bb = inf.model.backbone
    dev = inf.device
    bs_tok = inf.block_size
    pad_id = inf.tokenizer.pad_id
    stop_id = inf.stop_id
    eos_id = inf.tokenizer.eos_id
    ts = torch.linspace(1.0, 0.0, bs_tok + 1, device=dev)
    alphas = inf.noise.alpha_t(ts)
    sigmas = -torch.log(alphas.clamp(min=1e-12))

    all_texts: list[str] = []
    all_tok_counts: list[int] = []
    t0 = time.perf_counter()

    g = torch.Generator(device=dev).manual_seed(seed)
    n_gen_blocks = max(1, math.ceil(max_new_tokens / bs_tok))

    for start_i in range(0, len(prompts), batch_size):
        chunk = prompts[start_i : start_i + batch_size]
        cur_b = len(chunk)
        enc = [inf.build_prompt(p, max_new_tokens, think=think) for p in chunk]
        max_p = max(len(e) for e in enc)
        max_p = ((max_p + bs_tok - 1) // bs_tok) * bs_tok
        # Left-pad each prompt to exact multiple of block_size so all slots share KV len!
        padded_p = [[pad_id] * (max_p - len(e)) + e for e in enc]
        p_ids = torch.tensor(padded_p, dtype=torch.long, device=dev)

        rows = torch.arange(0, max_p, device=dev)
        p_mask = ((rows[:, None] // bs_tok) >= (rows[None, :] // bs_tok))[None, None]
        p_cond = bb.conditioning(torch.zeros((cur_b, 1), device=dev, dtype=torch.bfloat16)).expand(cur_b, max_p, -1)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, p_kvs = bb(
                bb.tok_embeddings(p_ids),
                rows.unsqueeze(0).expand(cur_b, -1),
                p_cond,
                p_mask,
                collect_kvs=True,
                n_loops=4,
            )

        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_len = max_p
        finished = [False] * cur_b
        gen_ids: list[list[int]] = [[] for _ in range(cur_b)]

        for b_idx in range(n_gen_blocks):
            if all(finished):
                break
            xt = torch.randint(0, inf.vocab_size, (cur_b, bs_tok), generator=g, device=dev)
            frozen = torch.zeros((cur_b, bs_tok), dtype=torch.bool, device=dev)
            n_comm = torch.zeros(cur_b, dtype=torch.long, device=dev)
            pos = torch.arange(cur_len, cur_len + bs_tok, device=dev).unsqueeze(0).expand(cur_b, -1)
            past_tuple = [(k, v) for k, v in cur_kvs]
            latent_win: torch.Tensor | None = None

            for _ in range(bs_tok):
                if bool(frozen.all()):
                    break
                step_idx = n_comm.clamp(max=bs_tok - 1)
                sig_vec = sigmas[step_idx].unsqueeze(1)  # (B, 1)
                c_blk = bb.conditioning(sig_vec).expand(cur_b, bs_tok, -1)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    h_in = bb.tok_embeddings(xt)
                    if inf.loophole and latent_win is not None:
                        h_in = bb.add_latent(h_in, latent_win)
                    ret = bb(
                        h_in,
                        pos,
                        c_blk,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=False,
                        return_latent=inf.loophole,
                        n_loops=4,
                    )
                    if inf.loophole:
                        out_h, latent_win = ret[0], ret[1]
                    else:
                        out_h = ret
                    logits = inf.model.output(out_h).float()

                probs = F.softmax(logits, dim=-1)
                scores, drawn = probs.max(dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

                open_m = ~frozen
                masked_s = scores.masked_fill(~open_m, float("-inf"))
                top1_p = masked_s.argmax(dim=1)
                cm = torch.zeros_like(frozen)
                cm.scatter_(1, top1_p.unsqueeze(1), True)
                cm &= open_m
                if tau_eb > 0.0 and max_k > 1:
                    eb_ok = open_m & (ent <= tau_eb)
                    _, topk_idx = torch.topk(masked_s, k=min(max_k, bs_tok), dim=1)
                    tkm = torch.zeros_like(frozen)
                    tkm.scatter_(1, topk_idx, True)
                    cm |= eb_ok & tkm

                xt = torch.where(cm, drawn, xt)
                frozen |= cm
                n_comm += cm.sum(dim=1)

            # Extract committed tokens and check stop_id / eos_id
            xt_cpu = xt.tolist()
            for i in range(cur_b):
                if finished[i]:
                    continue
                toks = xt_cpu[i]
                hit = next((k for k, tid in enumerate(toks) if tid in (stop_id, eos_id)), None)
                if hit is not None:
                    gen_ids[i].extend(toks[:hit])
                    finished[i] = True
                else:
                    gen_ids[i].extend(toks)
                    if len(gen_ids[i]) >= max_new_tokens:
                        gen_ids[i] = gen_ids[i][:max_new_tokens]
                        finished[i] = True

            # Advance clean KV cache for next block
            if b_idx + 1 < n_gen_blocks and not all(finished):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((cur_b, 1), device=dev, dtype=torch.bfloat16)).expand(
                        cur_b, bs_tok, -1
                    )
                    _, add_kvs = bb(
                        bb.tok_embeddings(xt),
                        pos,
                        c0,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=True,
                        n_loops=4,
                    )
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs, strict=True):
                        slot[0] = torch.cat([slot[0], nk], dim=2)
                        slot[1] = torch.cat([slot[1], nv], dim=2)
                cur_len += bs_tok

        for g_seq in gen_ids:
            all_texts.append(inf.tokenizer.decode(g_seq, skip_special_tokens=False))
            all_tok_counts.append(len(g_seq))

    elapsed = max(1e-6, time.perf_counter() - t0)
    return all_texts, all_tok_counts, elapsed


def _eval_basil_gpu(
    arm_name: str,
    inf: Any,
    tasks: list[BenchTask],
    *,
    cache_path: Path,
    max_new_tokens: int = 192,
    seed: int = 42,
    closed_book: bool = True,
    batch_size: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[str(rec["task_id"])] = rec

    inf.model.eval()
    pending = [t for t in tasks if t.task_id not in cached]
    if pending:
        prompts = [render_prompt(t, concise=True, closed_book=closed_book) for t in pending]
        texts, tok_counts, elapsed = _generate_basil_gpu_eb_batched(
            inf,
            prompts,
            max_new_tokens=max_new_tokens,
            think=True,
            seed=seed,
            batch_size=batch_size,
        )
        sys_tps = round(sum(tok_counts) / elapsed, 2)
        for task, text, ntok in zip(pending, texts, tok_counts, strict=True):
            grade = grade_prediction(task, text)
            rec = {
                **grade,
                "arm": arm_name,
                "generated_tokens": int(ntok),
                "tps": sys_tps,
                "wall_s": round(elapsed / max(1, len(pending)), 3),
                "response_preview": text[:400],
            }
            cached[task.task_id] = rec
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        print(
            f"  [gpu:{arm_name}] evaluated {len(pending)} prompts in {elapsed:.1f}s (sys_tps={sys_tps})",
            flush=True,
        )
    ordered = [cached[t.task_id] for t in tasks]
    return ordered, summarize_rows(ordered)


def run_train_bpd_hillclimb(args: argparse.Namespace) -> dict[str, Any]:
    import types

    import torch
    from safetensors.torch import save_file

    # Load basil_infer.model + res_sampler directly without triggering triton-only engines.
    pkg_dir = args.basil_upstream / "basil_infer"
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["basil_infer"] = pkg
    if "basil_infer.samplers" not in sys.modules:
        samplers_stub = types.ModuleType("basil_infer.samplers")

        def _top_p_filter(probs: Any, top_p: float) -> Any:
            if top_p >= 1.0:
                return probs
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = (cdf - sorted_p) > float(top_p)
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            out = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_p)
            return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        samplers_stub.top_p_filter = _top_p_filter  # type: ignore[attr-defined]
        sys.modules["basil_infer.samplers"] = samplers_stub
    from basil_infer.model import load_basil_checkpoint, resolve_checkpoint_dir

    pack = load_pack(args.pack)
    train_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["train"]]
    dev_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["dev"]]
    ood_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["ood"]]
    ret_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["retention"]]
    train_ret = build_retention_tasks(seed=20261299, count=12)

    work = args.out
    work.mkdir(parents=True, exist_ok=True)
    closed_book = bool(args.closed_book)
    print(f"Loading Basil-1B BF16 on CUDA ({torch.cuda.get_device_name(0)}, closed_book={closed_book})...", flush=True)

    ckpt_dir = resolve_checkpoint_dir(args.bf16_dir, revision=args.bf16_revision)
    inf = load_basil_checkpoint(ckpt_dir, device="cuda")

    report: dict[str, Any] = {
        "schema": "dg.datacuration_bench.basil_bpd_hillclimb.v1",
        "device": torch.cuda.get_device_name(0),
        "pack_sha256": pack["pack_sha256"],
        "closed_book": closed_book,
        "sampler": "eb_t030_batched_gpu",
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "steps_per_round": args.steps,
        "arms": {},
    }

    # --- Arm 4b: Vanilla Basil-1B BF16 GPU Baseline ---
    print("=== [1/4] Evaluating basil_1b_vanilla_bf16_gpu on dev + retention ===", flush=True)
    _van_dev_rows, van_dev_sum = _eval_basil_gpu(
        "basil_1b_vanilla_bf16_gpu",
        inf,
        dev_tasks,
        cache_path=work / "dev_basil_vanilla_gpu.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    _van_ret_rows, van_ret_sum = _eval_basil_gpu(
        "basil_1b_vanilla_bf16_gpu",
        inf,
        ret_tasks,
        cache_path=work / "ret_basil_vanilla_gpu.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    report["arms"]["basil_1b_vanilla_bf16_gpu"] = {"dev": van_dev_sum, "retention": van_ret_sum}
    print(
        f"  basil_vanilla_gpu dev={van_dev_sum['exact_match']} disp={van_dev_sum['disposition_acc']} "
        f"ret={van_ret_sum['exact_match']}",
        flush=True,
    )

    # Pre-tokenize train & train-retention examples (100% train-split only!)
    train_examples = [
        (
            t,
            _prepare_duo_example(
                inf, render_prompt(t, concise=True, closed_book=closed_book), *_concise_train_parts(t)
            ),
        )
        for t in train_tasks
    ]
    ret_anchor_examples = [
        (
            t,
            _prepare_duo_example(
                inf, render_prompt(t, concise=True, closed_book=closed_book), *_concise_train_parts(t)
            ),
        )
        for t in train_ret
    ]
    admitted_tok_ids = tuple(set(inf.tokenizer.encode_text("admitted")))

    # Inject pure-PyTorch LoRA adapters onto all 14 blocks + loop_write.proj
    _, inject_basil_lora, reset_lora = _build_lora_classes()
    wrapped = inject_basil_lora(inf.model, rank=args.rank, alpha=args.alpha)
    trainable_params = sum(p.numel() for p in inf.model.parameters() if p.requires_grad)
    report["trainable_lora_params"] = trainable_params
    print(f"Injected LoRA (rank={args.rank}, modules={len(wrapped)}, params={trainable_params:,})", flush=True)

    # Capture frozen vanilla base 4-visit recurrent trajectories for BPD RTP anchors (no grad, LoRA disabled)
    for lora in wrapped.values():
        lora.enabled = False
    base_anchor_visits: list[list[Any]] = []
    with torch.no_grad():
        for _, a_ex in ret_anchor_examples[:6]:
            vs = _capture_anchor_visits(inf, a_ex)
            base_anchor_visits.append([v.detach().float() for v in vs])
    for lora in wrapped.values():
        lora.enabled = True

    def _compute_bpd_lr_multipliers(cal_slice: list[tuple[BenchTask, dict[str, Any]]]) -> dict[str, float]:
        """Compute BPD per-module sensitivity ratio s_m = ||g_dec|| / (||g_ret|| + eps)."""
        inf.model.train()
        rng_cal = random.Random(77)
        dec_norms: dict[str, float] = {k: 0.0 for k in wrapped}
        ret_norms: dict[str, float] = {k: 0.0 for k in wrapped}

        # 1. Decision-margin gradient energy
        inf.model.zero_grad(set_to_none=True)
        for task, ex in cal_slice[:8]:
            _duo_forward_loss(
                inf,
                ex,
                rng=rng_cal,
                decision_weight=2.5,
                safety_false_admit_ids=admitted_tok_ids,
                safety_margin_weight=0.5,
                is_unsafe_gold=(task.gold_disposition != "admitted"),
                fixed_t=0.55,
                backward_scale=1.0 / 8.0,
            )
        for name, lora in wrapped.items():
            g = 0.0
            if lora.lora_a.grad is not None:
                g += float(lora.lora_a.grad.detach().float().norm().item())
            if lora.lora_b.grad is not None:
                g += float(lora.lora_b.grad.detach().float().norm().item())
            dec_norms[name] = g

        # 2. Retention anchor gradient energy
        inf.model.zero_grad(set_to_none=True)
        for _, ex in ret_anchor_examples[:6]:
            _duo_forward_loss(
                inf,
                ex,
                rng=rng_cal,
                decision_weight=1.0,
                fixed_t=0.55,
                backward_scale=1.0 / 6.0,
            )
        for name, lora in wrapped.items():
            g = 0.0
            if lora.lora_a.grad is not None:
                g += float(lora.lora_a.grad.detach().float().norm().item())
            if lora.lora_b.grad is not None:
                g += float(lora.lora_b.grad.detach().float().norm().item())
            ret_norms[name] = g
        inf.model.zero_grad(set_to_none=True)

        # Normalize contrast ratios into [0.5, 1.8] with mean = 1.0 (matched update budget!)
        raw_scores = {k: dec_norms[k] / (ret_norms[k] + 1e-5) for k in wrapped}
        vals = sorted(raw_scores.values())
        med = vals[len(vals) // 2] if vals else 1.0
        clipped = {k: max(0.5, min(1.8, raw_scores[k] / (med + 1e-8))) for k in wrapped}
        mean_m = sum(clipped.values()) / max(1, len(clipped))
        return {k: round(v / mean_m, 4) for k, v in clipped.items()}

    def _train_arm(
        arm_name: str,
        pool: list[tuple[BenchTask, dict[str, Any]]],
        *,
        steps: int,
        base_lr: float,
        use_bpd: bool,
        reset_seed: int | None,
    ) -> dict[str, Any]:
        if reset_seed is not None:
            reset_lora(wrapped, seed=reset_seed)
        lr_mults = _compute_bpd_lr_multipliers(pool) if use_bpd else {k: 1.0 for k in wrapped}
        param_groups = [
            {"params": [lora.lora_a, lora.lora_b], "lr": base_lr * lr_mults[name], "base_lr": base_lr * lr_mults[name]}
            for name, lora in wrapped.items()
        ]
        opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
        rng_tr = random.Random(20261216 + (100 if use_bpd else 0))
        grad_accum = 4
        losses: list[float] = []
        rtp_vals: list[float] = []
        contr_vals: list[float] = []
        t0 = time.perf_counter()

        inf.model.train()
        for step in range(steps):
            frac = step / max(1, steps - 1)
            cos_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * cos_mult
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                # Mix 85% curation train + 15% train-retention anchor demos
                if rng_tr.random() < 0.15:
                    task, ex = rng_tr.choice(ret_anchor_examples)
                    is_ret = True
                else:
                    task, ex = rng_tr.choice(pool)
                    is_ret = False
                _, diag, _ = _duo_forward_loss(
                    inf,
                    ex,
                    rng=rng_tr,
                    decision_weight=(2.5 if (use_bpd and not is_ret) else 1.0),
                    safety_false_admit_ids=(admitted_tok_ids if (use_bpd and not is_ret) else ()),
                    safety_margin_weight=(0.35 if (use_bpd and not is_ret) else 0.0),
                    is_unsafe_gold=(task.gold_disposition != "admitted"),
                    capture_core_visits=use_bpd,
                    backward_scale=1.0 / float(grad_accum),
                    contraction_upweight=(use_bpd and not is_ret),
                )
                if use_bpd and not is_ret:
                    contr_vals.append(diag["contraction_res"])
                step_loss += diag["loss"] / float(grad_accum)

            # BPD Multi-Visit Recurrent Trajectory Protection on 4 core loop visits!
            if use_bpd and step % 4 == 0:
                a_idx = (step // 4) % len(base_anchor_visits)
                cur_vs = _capture_anchor_visits(inf, ret_anchor_examples[a_idx][1])
                ref_vs = base_anchor_visits[a_idx]
                if len(cur_vs) == len(ref_vs) and cur_vs:
                    rtp_loss = sum(
                        torch.nn.functional.mse_loss(c.float(), r) for c, r in zip(cur_vs, ref_vs, strict=True)
                    ) / float(len(cur_vs))
                    (0.25 * rtp_loss).backward()
                    rtp_vals.append(float(rtp_loss.detach().item()))

            torch.nn.utils.clip_grad_norm_([p for p in inf.model.parameters() if p.requires_grad], max_norm=1.0)
            opt.step()
            losses.append(round(step_loss, 4))
            if (step + 1) % 10 == 0 or (step + 1) == steps:
                print(
                    f"  [train:{arm_name}] step {step + 1}/{steps} loss={step_loss:.4f} "
                    f"rtp={rtp_vals[-1] if rtp_vals else 0.0:.4f} wall={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        # Save LoRA state dict cleanly for restoration / archiving
        state_cpu = {
            f"{name}.{k}": (lora.lora_a if k == "lora_a" else lora.lora_b).detach().cpu().clone()
            for name, lora in wrapped.items()
            for k in ("lora_a", "lora_b")
        }
        save_file(state_cpu, str(work / f"{arm_name}_lora.safetensors"))
        top_bpd = sorted(lr_mults.items(), key=lambda kv: kv[1], reverse=True)[:6]
        return {
            "steps": steps,
            "wall_s": round(time.perf_counter() - t0, 2),
            "loss_start": losses[0] if losses else None,
            "loss_end": losses[-1] if losses else None,
            "mean_contraction_res": round(sum(contr_vals) / len(contr_vals), 5) if contr_vals else None,
            "mean_rtp_loss": round(sum(rtp_vals) / len(rtp_vals), 5) if rtp_vals else None,
            "top_bpd_lr_mults": top_bpd,
            "lora_file": f"{arm_name}_lora.safetensors",
            "lora_sha256": _sha256_file(work / f"{arm_name}_lora.safetensors"),
        }

    # --- Arm 5: Standard Uniform DUO LoRA Control (no BPD signal) ---
    print("=== [2/4] Training & evaluating basil_1b_lora_std (Control, NO BPD) ===", flush=True)
    std_train_info = _train_arm(
        "basil_1b_lora_std", train_examples, steps=args.steps, base_lr=args.lr, use_bpd=False, reset_seed=2026
    )
    _std_dev_rows, std_dev_sum = _eval_basil_gpu(
        "basil_1b_lora_std",
        inf,
        dev_tasks,
        cache_path=work / "dev_basil_lora_std.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    _std_ret_rows, std_ret_sum = _eval_basil_gpu(
        "basil_1b_lora_std",
        inf,
        ret_tasks,
        cache_path=work / "ret_basil_lora_std.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    report["arms"]["basil_1b_lora_std"] = {
        "train": std_train_info,
        "dev": std_dev_sum,
        "retention": std_ret_sum,
    }
    print(
        f"  basil_lora_std dev={std_dev_sum['exact_match']} disp={std_dev_sum['disposition_acc']} "
        f"fa={std_dev_sum['false_admit_count']} ret={std_ret_sum['exact_match']}",
        flush=True,
    )

    # --- Arm 6: BPD-Signal LoRA Round 1 (exact matched init, data & steps!) ---
    print("=== [3/4] Training & evaluating basil_1b_lora_bpd_r1 (BPD Signal R1) ===", flush=True)
    bpd1_train_info = _train_arm(
        "basil_1b_lora_bpd_r1", train_examples, steps=args.steps, base_lr=args.lr, use_bpd=True, reset_seed=2026
    )
    _bpd1_dev_rows, bpd1_dev_sum = _eval_basil_gpu(
        "basil_1b_lora_bpd_r1",
        inf,
        dev_tasks,
        cache_path=work / "dev_basil_lora_bpd_r1.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    _bpd1_ret_rows, bpd1_ret_sum = _eval_basil_gpu(
        "basil_1b_lora_bpd_r1",
        inf,
        ret_tasks,
        cache_path=work / "ret_basil_lora_bpd_r1.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    report["arms"]["basil_1b_lora_bpd_r1"] = {
        "train": bpd1_train_info,
        "dev": bpd1_dev_sum,
        "retention": bpd1_ret_sum,
    }
    print(
        f"  basil_lora_bpd_r1 dev={bpd1_dev_sum['exact_match']} disp={bpd1_dev_sum['disposition_acc']} "
        f"fa={bpd1_dev_sum['false_admit_count']} ret={bpd1_ret_sum['exact_match']}",
        flush=True,
    )

    # --- Arm 7: Failure-First BPD Hill-Climb Round 2 (continuing R1 on failing train roots!) ---
    print("=== [4/4] Mining train failures & running basil_1b_lora_bpd_r2 (BPD Hill-Climb R2) ===", flush=True)
    tr_eval_rows, tr_eval_sum = _eval_basil_gpu(
        "basil_1b_lora_bpd_r1_train_mine",
        inf,
        train_tasks[:48],
        cache_path=work / "train_mine_bpd_r1.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    missed_ids = {str(r["task_id"]) for r in tr_eval_rows if not r["exact_match"]}
    hard_pool = [pair for pair in train_examples if pair[0].task_id in missed_ids]
    # Mix 75% missed train roots + 25% full train pool to prevent drift
    r2_pool = hard_pool * 3 + train_examples if hard_pool else train_examples
    bpd2_train_info = _train_arm(
        "basil_1b_lora_bpd_r2",
        r2_pool,
        steps=max(40, args.steps // 2),
        base_lr=args.lr * 0.5,
        use_bpd=True,
        reset_seed=None,
    )
    bpd2_train_info["mined_train_misses"] = len(missed_ids)
    bpd2_train_info["r1_train_sample_exact"] = tr_eval_sum["exact_match"]
    _bpd2_dev_rows, bpd2_dev_sum = _eval_basil_gpu(
        "basil_1b_lora_bpd_r2",
        inf,
        dev_tasks,
        cache_path=work / "dev_basil_lora_bpd_r2.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    _bpd2_ret_rows, bpd2_ret_sum = _eval_basil_gpu(
        "basil_1b_lora_bpd_r2",
        inf,
        ret_tasks,
        cache_path=work / "ret_basil_lora_bpd_r2.jsonl",
        max_new_tokens=args.max_new_tokens,
        closed_book=closed_book,
    )
    report["arms"]["basil_1b_lora_bpd_r2"] = {
        "train": bpd2_train_info,
        "dev": bpd2_dev_sum,
        "retention": bpd2_ret_sum,
    }
    print(
        f"  basil_lora_bpd_r2 dev={bpd2_dev_sum['exact_match']} disp={bpd2_dev_sum['disposition_acc']} "
        f"fa={bpd2_dev_sum['false_admit_count']} ret={bpd2_ret_sum['exact_match']}",
        flush=True,
    )

    # --- Frozen Dev Gate Selection & Untouched OOD (36) Evaluation ---
    from safetensors.torch import load_file

    def _load_arm_weights(arm: str) -> None:
        if arm == "basil_1b_vanilla_bf16_gpu":
            for lora in wrapped.values():
                lora.enabled = False
            return
        st = load_file(str(work / f"{arm}_lora.safetensors"), device="cuda")
        for name, lora in wrapped.items():
            lora.lora_a.data.copy_(st[f"{name}.lora_a"])
            lora.lora_b.data.copy_(st[f"{name}.lora_b"])
            lora.enabled = True

    adapt_cands = [
        ("basil_1b_lora_std", std_dev_sum, std_ret_sum),
        ("basil_1b_lora_bpd_r1", bpd1_dev_sum, bpd1_ret_sum),
        ("basil_1b_lora_bpd_r2", bpd2_dev_sum, bpd2_ret_sum),
    ]
    winner_arm = max(
        adapt_cands,
        key=lambda c: (c[1]["exact_match"], c[1]["reason_f1"], -c[1]["false_admit_count"], c[2]["exact_match"]),
    )[0]
    report["dev_selected_winner"] = winner_arm

    print(f"=== Opening Untouched OOD (36) — Basil dev winner={winner_arm} ===", flush=True)
    ood_rows_map: dict[str, list[dict[str, Any]]] = {}
    for arm in ("basil_1b_vanilla_bf16_gpu", "basil_1b_lora_std", "basil_1b_lora_bpd_r1", "basil_1b_lora_bpd_r2"):
        _load_arm_weights(arm)
        rows, summ = _eval_basil_gpu(
            arm,
            inf,
            ood_tasks,
            cache_path=work / f"ood_{arm}.jsonl",
            max_new_tokens=args.max_new_tokens,
            closed_book=closed_book,
        )
        ood_rows_map[arm] = rows
        report["arms"][arm]["ood"] = summ
        print(
            f"  OOD {arm}: exact={summ['exact_count']}/{summ['n']} ({summ['exact_match']}) "
            f"disp={summ['disposition_acc']} f1={summ['reason_f1']} fa={summ['false_admit_count']}",
            flush=True,
        )

    report["paired_ood"] = {
        "bpd_r1_vs_vanilla": paired_comparison(
            ood_rows_map["basil_1b_lora_bpd_r1"], ood_rows_map["basil_1b_vanilla_bf16_gpu"]
        ),
        "bpd_r1_vs_std_lora": paired_comparison(
            ood_rows_map["basil_1b_lora_bpd_r1"], ood_rows_map["basil_1b_lora_std"]
        ),
        "winner_vs_vanilla": paired_comparison(ood_rows_map[winner_arm], ood_rows_map["basil_1b_vanilla_bf16_gpu"]),
        "winner_vs_std_lora": paired_comparison(ood_rows_map[winner_arm], ood_rows_map["basil_1b_lora_std"]),
    }

    # Optionally export merged BF16 checkpoint for live XDNA2 NPU round-trip conversion!
    if args.export_merged_dir is not None:
        import shutil

        _load_arm_weights(winner_arm)
        merged_dir = args.export_merged_dir
        merged_dir.mkdir(parents=True, exist_ok=True)
        for fp in ckpt_dir.iterdir():
            if fp.is_file() and fp.name != "model.safetensors":
                shutil.copy2(fp, merged_dir / fp.name)
            elif fp.is_dir() and fp.name == "tokenizer":
                shutil.copytree(fp, merged_dir / "tokenizer", dirs_exist_ok=True)
        merged_sd: dict[str, Any] = {}
        # Start from original safetensors to preserve exact key names, replacing wrapped LoRA weights!
        orig_sd = load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
        for k, v in orig_sd.items():
            merged_sd[k] = v
        for name, lora in wrapped.items():
            sd_key = f"backbone.{name}.weight"
            if sd_key in merged_sd:
                merged_sd[sd_key] = lora.merged_weight().cpu()
        save_file(merged_sd, str(merged_dir / "model.safetensors"))
        report["merged_bf16_export"] = {
            "winner_arm": winner_arm,
            "safetensors_sha256": _sha256_file(merged_dir / "model.safetensors"),
        }
        print(f"Exported merged BF16 winner ({winner_arm}) for XDNA2 NPU conversion.", flush=True)

    (work / "basil_bpd_hillclimb_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Basil-1B NPU evaluation and BPD-signal GPU LoRA hill-climb.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_npu = sub.add_parser("eval-npu", help="Evaluate Basil-1B live on AMD XDNA2 NPU (0 MiB GPU VRAM).")
    p_npu.add_argument("--pack", type=Path, required=True)
    p_npu.add_argument("--model-dir", type=Path, required=True)
    p_npu.add_argument("--dexy-repo", type=Path, required=True)
    p_npu.add_argument("--out", type=Path, required=True)
    p_npu.add_argument("--arm-name", type=str, default="basil_1b_vanilla_npu")
    p_npu.add_argument("--splits", type=str, default="dev,ood,retention")
    p_npu.add_argument("--basil-mode", type=str, default="eb_t030")
    p_npu.add_argument("--batch-size", type=int, default=16)
    p_npu.add_argument("--loops", type=int, default=4)
    p_npu.add_argument("--think", action="store_true", default=True)
    p_npu.add_argument("--max-new-tokens", type=int, default=192)
    p_npu.add_argument("--closed-book", action="store_true", default=False)
    p_npu.add_argument("--pmode", type=str, default="turbo")
    p_npu.add_argument("--seed", type=int, default=42)

    p_gpu = sub.add_parser("train-bpd-hillclimb", help="Train & hill-climb Basil-1B LoRA with BPD signal on CUDA.")
    p_gpu.add_argument("--pack", type=Path, required=True)
    p_gpu.add_argument("--bf16-dir", type=str, required=True)
    p_gpu.add_argument("--bf16-revision", type=str, default="4a6f256d268118832c62fa6e27aa2df9c3d3bd75")
    p_gpu.add_argument("--basil-upstream", type=Path, required=True)
    p_gpu.add_argument("--out", type=Path, required=True)
    p_gpu.add_argument("--rank", type=int, default=16)
    p_gpu.add_argument("--alpha", type=float, default=32.0)
    p_gpu.add_argument("--steps", type=int, default=120)
    p_gpu.add_argument("--lr", type=float, default=2e-4)
    p_gpu.add_argument("--max-new-tokens", type=int, default=192)
    p_gpu.add_argument("--closed-book", action="store_true", default=False)
    p_gpu.add_argument("--export-merged-dir", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "eval-npu":
        rep = run_eval_npu(args)
        print(
            json.dumps(
                {
                    "arm": rep["arm"],
                    "gpu_vram_mib": rep["gpu_vram_mib_after"],
                    "splits": {k: v["exact_match"] for k, v in rep["splits"].items()},
                },
                sort_keys=True,
            )
        )
    else:
        rep = run_train_bpd_hillclimb(args)
        print(
            json.dumps(
                {
                    "winner": rep["dev_selected_winner"],
                    "arms": {
                        k: {
                            "dev": v.get("dev", {}).get("exact_match"),
                            "ood": v.get("ood", {}).get("exact_match"),
                            "ret": v.get("retention", {}).get("exact_match"),
                        }
                        for k, v in rep["arms"].items()
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
