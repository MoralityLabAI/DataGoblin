"""Bounded localhost soak for the native Aleph completion service."""

from __future__ import annotations

import argparse
import http.client
import itertools
import json
import os
import random
import time
from pathlib import Path
from threading import Event, Thread

import psutil

from .serve import MODEL_SHA


def request(port, path, timeout, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        headers = {} if body is None else {"Content-Type": "application/json"}
        conn.request("GET" if body is None else "POST", path, body=body, headers=headers)
        response = conn.getresponse()
        data = response.read(1 << 20)
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        return json.loads(data)
    finally:
        conn.close()


def workload(health):
    """Use full-context single rows and compatible explicit batches at short context."""
    context = int(health["context"])
    new = min(32, int(health["max_tokens"]), context - 1)
    if new < 1:
        raise ValueError("server context too small")
    positions = int(health["prefill_positions"])
    cases = []
    for total in (128, 512, 1024, 2048):
        prefix = min(total - new, context - new, positions)
        if prefix > 0:
            cases.append((1, prefix, new))
    for batch in (8, 16):
        if batch <= int(health["max_batch"]):
            prefix = min(128 - new, context - new, positions // batch)
            kv_bytes = 2 * int(health["logical_visits"]) * 512 * 4
            if prefix > 0 and batch * (prefix + new - 1) * kv_bytes <= health["kv_cache_bytes_limit"]:
                cases.append((batch, prefix, new))
    return list(dict.fromkeys(cases))


def sample(proc):
    mem = proc.memory_info()
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    freq = psutil.cpu_freq()
    sensors = getattr(psutil, "sensors_temperatures", None)
    temps = [s.current for group in sensors().values() for s in group] if sensors else []
    return {
        "rss_mib": mem.rss / 2**20,
        "peak_wset_mib": getattr(mem, "peak_wset", mem.rss) / 2**20,
        "available_mib": vm.available / 2**20,
        "swap_in": swap.sin,
        "swap_out": swap.sout,
        "cpu_mhz": None if freq is None else freq.current,
        "max_sensor_c": max(temps, default=None),
    }


def run(args):
    health = request(args.port, "/health", 10)
    if (
        health["device"] != "cpu"
        or health["model"] != args.expect_model
        or health["logical_visits"] != 24
        or health["precision"] != "q4"
    ):
        raise RuntimeError("unexpected deployment identity")
    proc = psutil.Process(int(health["pid"]))
    identity = proc.create_time()
    cases = workload(health)
    if not cases:
        raise RuntimeError("no admitted workload")
    done = Event()
    trip = Event()
    samples = []
    violations = []
    rng = random.Random(137)
    totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    start = time.monotonic()

    def monitor():
        while not done.is_set():
            try:
                if proc.create_time() != identity:
                    raise RuntimeError("server process changed")
                row = sample(proc)
                samples.append(row)
                if row["rss_mib"] > args.max_rss_mib:
                    violations.append("RSS limit exceeded")
                if row["available_mib"] < args.min_free_mib:
                    violations.append("host available RAM below floor")
                if row["max_sensor_c"] is not None and row["max_sensor_c"] > args.max_temp_c:
                    violations.append("thermal threshold exceeded")
            except (psutil.Error, OSError, RuntimeError):
                violations.append("server process or telemetry unavailable")
            if violations:
                trip.set()
                return
            done.wait(2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as receipt:
        def record(obj):
            receipt.write(json.dumps(obj, allow_nan=False) + "\n")
            receipt.flush()
            os.fsync(receipt.fileno())

        record({"event": "start", "health": health, "cases": cases, "seconds": args.seconds})
        worker = Thread(target=monitor, daemon=True)
        worker.start()
        try:
            for batch, prefix, new in itertools.cycle(cases):
                remaining = args.seconds - (time.monotonic() - start)
                if remaining < min(args.timeout, 30) or trip.is_set():
                    break
                if args.max_requests and totals["requests"] >= args.max_requests:
                    break
                prompts = [[rng.randrange(1, health["vocab"]) for _ in range(prefix)] for _ in range(batch)]
                before = time.monotonic()
                response = request(args.port, "/v1/completions", min(args.timeout, remaining), {
                    "model": health["model"], "prompt": prompts, "max_tokens": new,
                    "temperature": 0, "stream": False,
                })
                elapsed = time.monotonic() - before
                usage = response["usage"]
                if response["model"] != health["model"] or len(response["choices"]) != batch:
                    raise RuntimeError("completion identity or row count mismatch")
                if usage["prompt_tokens"] != batch * prefix:
                    raise RuntimeError("prompt token accounting mismatch")
                if not 0 <= usage["completion_tokens"] <= batch * new:
                    raise RuntimeError("completion token accounting mismatch")
                totals["requests"] += 1
                for key in ("prompt_tokens", "completion_tokens"):
                    totals[key] += usage[key]
                record({
                    "event": "completion", "batch": batch, "prefix": prefix,
                    "max_new": new, "seconds": elapsed, "usage": usage,
                })
        except (OSError, RuntimeError, ValueError, KeyError, http.client.HTTPException) as exc:
            violations.append(f"request failed: {type(exc).__name__}: {exc}")
        finally:
            done.set()
            worker.join()
        elapsed = time.monotonic() - start
        summary = {
            "event": "summary", "elapsed_seconds": elapsed, **totals,
            "returned_tokens_per_second": totals["completion_tokens"] / max(elapsed, 1e-6),
            "peak_sampled_rss_mib": max((s["rss_mib"] for s in samples), default=None),
            "min_available_mib": min((s["available_mib"] for s in samples), default=None),
            "samples": samples, "violations": violations,
            "status": "fail" if violations or not totals["requests"] else "pass",
        }
        record(summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
        return 1 if summary["status"] == "fail" else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--seconds", type=int, default=7200)
    p.add_argument("--max-requests", type=int, default=0, help="0 = time limit only")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--max-rss-mib", type=int, default=4096)
    p.add_argument("--min-free-mib", type=int, default=2048)
    p.add_argument("--max-temp-c", type=float, default=90)
    p.add_argument("--expect-model", default=f"aleph-{MODEL_SHA}")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.seconds <= 7200:
        p.error("invalid port or duration")
    if args.max_requests < 0 or min(args.timeout, args.max_rss_mib, args.min_free_mib) < 1:
        p.error("invalid request or memory limit")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
