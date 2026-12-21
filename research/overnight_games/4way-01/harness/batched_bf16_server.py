"""Local OpenAI-compatible dynamic micro-batching BF16 inference server.

Serves ONE pinned model at a time strictly sequentially under a VRAMorama lease.
Exposes:
  - GET  /health
  - GET  /stats
  - POST /v1/chat/completions  (OpenAI chat-completions compatible, batched on GPU)
  - POST /shutdown             (graceful drain + unload)

All four models run in exact native torch.bfloat16 (ZERO quantization, ZERO hosted APIs).
Includes ThermalAndResourceGuard between GPU batches to protect laptop GPU thermals.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from aiohttp import web

HARNESS_DIR = Path(r"E:\overnight-games-01\harness")
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from batched_backends import BatchItemResult, BatchRequestItem, create_batched_backend, mb  # noqa: E402


@dataclass
class PendingJob:
    req_id: str
    item: BatchRequestItem
    meta: dict[str, Any]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future


class BatchedInferenceEngine:
    def __init__(
        self,
        *,
        model_id: str,
        max_batch_size: int,
        batch_wait_ms: int,
        basil_commit_k: int,
        hf_exec_mode: str,
        verify_weights: bool,
        pause_temp_c: float,
        resume_temp_c: float,
        hard_stop_temp_c: float,
        deadline_epoch: float | None,
        stats_file: Path | None,
    ) -> None:
        self.model_id = model_id
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_s = max(0.01, batch_wait_ms / 1000.0)
        self.stats_file = stats_file
        self.guard = mb.ThermalAndResourceGuard(
            deadline_epoch=deadline_epoch,
            pause_temp_c=pause_temp_c,
            resume_temp_c=resume_temp_c,
            hard_stop_temp_c=hard_stop_temp_c,
            max_cooldown_s=120.0,
            min_avail_ram_gib=0.9,
        )

        t0 = time.perf_counter()
        self.backend = create_batched_backend(
            model_id,
            verify_weights=verify_weights,
            basil_commit_k=basil_commit_k,
            hf_exec_mode=hf_exec_mode,
        )
        self.load_time_s = round(time.perf_counter() - t0, 2)
        self.model_metadata = self.backend.metadata()

        self.job_queue: queue.Queue[PendingJob | None] = queue.Queue()
        self.stop_event = threading.Event()
        self.resource_stop_reason: str | None = None
        self.start_time = time.time()

        self.lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "model_id": model_id,
            "max_batch_size": self.max_batch_size,
            "load_time_s": self.load_time_s,
            "requests_completed": 0,
            "requests_failed": 0,
            "batches_executed": 0,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "total_rollout_tokens": 0,
            "total_gpu_batch_s": 0.0,
            "peak_vram_alloc_mib": 0.0,
            "peak_vram_res_mib": 0.0,
            "max_gpu_temp_c": 0.0,
            "last_gpu_temp_c": None,
            "cooldown_events": 0,
            "cooldown_total_s": 0.0,
            "by_game": {},
            "resource_stop_reason": None,
        }

        self.worker = threading.Thread(target=self._worker_loop, name="bf16-batch-worker", daemon=True)
        self.worker.start()

    def snapshot_stats(self) -> dict[str, Any]:
        with self.lock:
            s = json.loads(json.dumps(self.stats))
        elapsed = max(time.time() - self.start_time, 1e-6)
        s["uptime_s"] = round(elapsed, 2)
        s["overall_gen_tps"] = round(s["generated_tokens"] / elapsed, 2)
        s["overall_total_tps"] = round(s["total_rollout_tokens"] / elapsed, 2)
        s["gpu_active_gen_tps"] = round(s["generated_tokens"] / max(s["total_gpu_batch_s"], 1e-6), 2)
        s["queue_depth"] = self.job_queue.qsize()
        return s

    def _flush_stats(self) -> None:
        if self.stats_file is None:
            return
        try:
            self.stats_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.snapshot_stats(), indent=2), encoding="utf-8")
            tmp.replace(self.stats_file)
        except Exception:
            pass

    def enqueue(self, item: BatchRequestItem, meta: dict[str, Any]) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        if self.resource_stop_reason is not None:
            fut.set_exception(RuntimeError(f"ResourceLimitStop: {self.resource_stop_reason}"))
            return fut
        self.job_queue.put(PendingJob(req_id=uuid.uuid4().hex[:12], item=item, meta=meta, loop=loop, future=fut))
        return fut

    def _collect_batch(self) -> list[PendingJob]:
        first = self.job_queue.get()
        if first is None:
            return []
        batch = [first]
        deadline = time.perf_counter() + self.batch_wait_s
        while len(batch) < self.max_batch_size:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            try:
                nxt = self.job_queue.get(timeout=min(rem, 0.05))
                if nxt is None:
                    self.stop_event.set()
                    break
                batch.append(nxt)
            except queue.Empty:
                break
        return batch

    def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            batch = self._collect_batch()
            if not batch:
                break

            # Thermal & RAM safety guard before every GPU batch
            try:
                guard_info = self.guard.check(context=f"{self.model_id}:batch_{self.stats['batches_executed']}")
                cd = float(guard_info.get("cooldown_s", 0.0) or 0.0)
                if cd > 0:
                    with self.lock:
                        self.stats["cooldown_events"] += 1
                        self.stats["cooldown_total_s"] = round(self.stats["cooldown_total_s"] + cd, 2)
            except mb.ResourceLimitStop as exc:
                self.resource_stop_reason = exc.reason
                with self.lock:
                    self.stats["resource_stop_reason"] = exc.reason
                self._flush_stats()
                for job in batch:
                    if not job.future.done():
                        job.loop.call_soon_threadsafe(job.future.set_exception, exc)
                # Drain any remaining queued jobs so no HTTP clients hang waiting
                while True:
                    try:
                        extra_job = self.job_queue.get_nowait()
                    except queue.Empty:
                        break
                    if extra_job is not None and not extra_job.future.done():
                        extra_job.loop.call_soon_threadsafe(extra_job.future.set_exception, exc)
                break

            try:
                results = self.backend.generate_batch([j.item for j in batch])
            except torch.cuda.OutOfMemoryError as oom:
                # Graceful OOM recovery: split batch in half and run sequentially!
                torch.cuda.empty_cache()
                gc.collect()
                if len(batch) == 1:
                    with self.lock:
                        self.stats["requests_failed"] += 1
                    batch[0].loop.call_soon_threadsafe(batch[0].future.set_exception, oom)
                    continue
                mid = len(batch) // 2
                results = []
                for sub in (batch[:mid], batch[mid:]):
                    try:
                        results.extend(self.backend.generate_batch([j.item for j in sub]))
                    except Exception as sub_exc:
                        torch.cuda.empty_cache()
                        for j in sub:
                            with self.lock:
                                self.stats["requests_failed"] += 1
                            if not j.future.done():
                                j.loop.call_soon_threadsafe(j.future.set_exception, sub_exc)
                        results = []
                        break
                if not results:
                    continue
            except Exception as exc:
                torch.cuda.empty_cache()
                with self.lock:
                    self.stats["requests_failed"] += len(batch)
                for job in batch:
                    if not job.future.done():
                        job.loop.call_soon_threadsafe(job.future.set_exception, exc)
                continue

            # Update accounting and resolve futures
            with self.lock:
                self.stats["batches_executed"] += 1
                if results:
                    self.stats["total_gpu_batch_s"] = round(
                        self.stats["total_gpu_batch_s"] + results[0].batch_wall_s, 4
                    )
                    self.stats["peak_vram_alloc_mib"] = max(
                        self.stats["peak_vram_alloc_mib"], results[0].peak_vram_allocated_mib
                    )
                    self.stats["peak_vram_res_mib"] = max(
                        self.stats["peak_vram_res_mib"], results[0].peak_vram_reserved_mib
                    )
                    if results[0].gpu_temp_c is not None:
                        self.stats["last_gpu_temp_c"] = results[0].gpu_temp_c
                        self.stats["max_gpu_temp_c"] = max(self.stats["max_gpu_temp_c"], results[0].gpu_temp_c)

                for job, res in zip(batch, results, strict=False):
                    self.stats["requests_completed"] += 1
                    self.stats["prompt_tokens"] += res.prompt_tokens
                    self.stats["generated_tokens"] += res.generated_tokens
                    self.stats["total_rollout_tokens"] += res.prompt_tokens + res.generated_tokens
                    gname = str(job.meta.get("game", "unknown"))
                    grow = self.stats["by_game"].setdefault(
                        gname, {"requests": 0, "prompt_tokens": 0, "generated_tokens": 0, "total_tokens": 0}
                    )
                    grow["requests"] += 1
                    grow["prompt_tokens"] += res.prompt_tokens
                    grow["generated_tokens"] += res.generated_tokens
                    grow["total_tokens"] += res.prompt_tokens + res.generated_tokens

            for job, res in zip(batch, results, strict=False):
                if not job.future.done():
                    job.loop.call_soon_threadsafe(job.future.set_result, res)

            if self.stats["batches_executed"] % 3 == 0:
                self._flush_stats()

        self._flush_stats()

    def shutdown(self) -> None:
        self.stop_event.set()
        self.job_queue.put(None)
        self.worker.join(timeout=15.0)
        self._flush_stats()
        self.backend.unload()


def build_app(engine: BatchedInferenceEngine) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok" if engine.resource_stop_reason is None else "resource_stopped",
                "model_id": engine.model_id,
                "metadata": engine.model_metadata,
                "stats": engine.snapshot_stats(),
            }
        )

    async def handle_stats(_request: web.Request) -> web.Response:
        return web.json_response(engine.snapshot_stats())

    async def handle_chat(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception as exc:
            return web.json_response({"error": f"Invalid JSON: {exc}"}, status=400)

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return web.json_response({"error": "Missing non-empty messages array"}, status=400)

        clean_msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in messages
            if isinstance(m, dict)
        ]
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
        max_tokens = max(16, min(max_tokens, 512))
        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.95))
        seed = int(body.get("seed", int(time.time() * 1000) & 0x7FFFFFFF))
        game_tag = str(body.get("game") or request.headers.get("X-Game", "unknown"))

        item = BatchRequestItem(
            messages=clean_msgs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        try:
            res: BatchItemResult = await engine.enqueue(item, {"game": game_tag})
        except mb.ResourceLimitStop as exc:
            return web.json_response({"error": f"ResourceLimitStop: {exc.reason}", "details": exc.details}, status=503)
        except Exception as exc:
            return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        return web.json_response(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": engine.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": res.text},
                        "finish_reason": "stop" if res.stop_reason == "eos" else "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.generated_tokens,
                    "total_tokens": res.prompt_tokens + res.generated_tokens,
                },
                "telemetry": {
                    "raw_content_tokens": res.raw_content_tokens,
                    "template_overhead_tokens": res.template_overhead_tokens,
                    "batch_size": res.batch_size,
                    "batch_wall_s": res.batch_wall_s,
                    "effective_batch_tps": res.effective_batch_tps,
                    "peak_vram_allocated_mib": res.peak_vram_allocated_mib,
                    "peak_vram_reserved_mib": res.peak_vram_reserved_mib,
                    "gpu_temp_c": res.gpu_temp_c,
                    "stop_reason": res.stop_reason,
                    "extra": res.extra,
                },
            }
        )

    shutdown_tasks: set[asyncio.Task[None]] = set()

    async def handle_shutdown(_request: web.Request) -> web.Response:
        async def _stop_soon() -> None:
            await asyncio.sleep(0.25)
            raise SystemExit(0)

        task = asyncio.create_task(_stop_soon())
        shutdown_tasks.add(task)
        task.add_done_callback(shutdown_tasks.discard)
        return web.json_response({"status": "shutting_down", "stats": engine.snapshot_stats()})

    app.router.add_get("/health", handle_health)
    app.router.add_get("/stats", handle_stats)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/shutdown", handle_shutdown)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(mb.MODEL_IDS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--batch-wait-ms", type=int, default=200)
    ap.add_argument("--basil-commit-k", type=int, default=1)
    ap.add_argument("--hf-exec-mode", default="accelerate_cpu_offload")
    ap.add_argument("--verify-weights", action="store_true")
    ap.add_argument("--pause-temp-c", type=float, default=84.0)
    ap.add_argument("--resume-temp-c", type=float, default=80.0)
    ap.add_argument("--hard-stop-temp-c", type=float, default=87.0)
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="0 = no deadline")
    ap.add_argument("--stats-file", default="")
    args = ap.parse_args()

    deadline = (time.time() + args.max_wall_s) if args.max_wall_s > 0 else None
    stats_path = Path(args.stats_file) if args.stats_file else None

    print(
        f"[server] loading model={args.model} max_batch={args.max_batch_size} "
        f"wait_ms={args.batch_wait_ms} verify_weights={args.verify_weights}...",
        flush=True,
    )
    engine = BatchedInferenceEngine(
        model_id=args.model,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        basil_commit_k=args.basil_commit_k,
        hf_exec_mode=args.hf_exec_mode,
        verify_weights=args.verify_weights,
        pause_temp_c=args.pause_temp_c,
        resume_temp_c=args.resume_temp_c,
        hard_stop_temp_c=args.hard_stop_temp_c,
        deadline_epoch=deadline,
        stats_file=stats_path,
    )
    print(
        f"[server] READY model={args.model} load_s={engine.load_time_s} "
        f"url=http://{args.host}:{args.port}/v1/chat/completions",
        flush=True,
    )
    app = build_app(engine)
    try:
        web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)
    except SystemExit:
        pass
    finally:
        print(f"[server] unloading model={args.model} stats={json.dumps(engine.snapshot_stats())}", flush=True)
        engine.shutdown()


if __name__ == "__main__":
    main()
