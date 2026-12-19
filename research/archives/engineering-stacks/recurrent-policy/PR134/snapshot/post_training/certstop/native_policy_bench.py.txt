#!/usr/bin/env python3
"""DG-CERTSTOP-06: actual native cold/shared policy execution, paired by root.

Cold and shared arms use identical tokenization, model, precision, schedule,
greedy decoding and independent certificate checks. No oracle optimum is used
to decide when to stop. Offline exact correctness is scored separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from depth_bench import ambiguous, parse, prompt, score, tasks
from export_100m import PIN, TOKENIZER, sha
from gym import verify

CHECKPOINT = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"
DEPTHS = (1, 2, 3, 4)
EXTRAPOLATION = (1, 2, 4, 8, 10)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def generate_answer(z, advance, decode, max_new, eos):
    emitted = []
    fed = 0
    trace = []
    for i in range(max_new):
        token = int(z.argmax(-1).item())
        trace.append(token)
        if token in eos:
            break
        emitted.append(token)
        raw = decode(emitted)
        if parse(raw) is not None or i + 1 == max_new:
            break
        z = advance(token)
        fed += 1
    return {"raw": decode(emitted), "tokens": emitted, "greedy_trace": trace, "fed_suffix": fed}


def route(task, result):
    x = parse(result["raw"])
    start = time.perf_counter()
    check = verify(task, x["candidate"]) if x is not None else None
    checker_s = time.perf_counter() - start
    return {
        "response": x,
        "check": check,
        "checker_s": checker_s,
        "checker_calls": int(check is not None),
    }


def run_policy(adapter, task, ids, depths, *, shared=False, preflight=True, fixed=False):
    """Execute only attempted depths; charge allocations, prefill, decode, checker."""
    if preflight and ambiguous(task):
        return {
            "status": "clarify", "certified": False, "correct": True, "attempts": [],
            "visits": 0, "model_s": 0.0, "checker_s": 0.0, "checker_calls": 0,
            "wall_s": 0.0, "persistent_bytes": 0,
        }
    require(bool(depths) and tuple(sorted(set(depths))) == tuple(depths), "invalid depth sequence")
    require(all(type(d) is int and 1 <= d <= 10 for d in depths), "depth bounds")
    start_all = time.perf_counter()
    previous = 0
    p = ids.shape[1]
    sh = None
    attempts = []
    peak_persistent = 0
    status, correct, certified = "unresolved", False, False
    pending_offline = None
    try:
        for depth in depths:
            start = time.perf_counter()
            if shared:
                prior = sh.stats["visits"] if sh is not None else 0
                if sh is None:
                    sh = adapter.shared(ids, max(depths))
                z = sh.open(depth)
                result = generate_answer(
                    z, lambda token: sh.advance(adapter.token(token)), adapter.decode, adapter.max_new, adapter.eos
                )
                stats = sh.stats
                visits = stats["visits"] - prior
                expected = p * (10 * (depth - previous) + 3 + int(previous == 0))
                expected += result["fed_suffix"] * (10 * depth + 4)
                require(visits == expected, "native shared visit counter drift")
                require(stats["fed_tokens"] == p + result["fed_suffix"], "shared token counter drift")
                peak_persistent = max(peak_persistent, stats["persistent_bytes"])
            else:
                cold = adapter.cold(ids, depth)
                try:
                    require(cold.cache_bytes <= adapter.persistent_cap, "cold cache cap exceeded")
                    z = cold.advance(ids)
                    require(cold.last_executed_visits == 10 * depth + 4, "cold prefill depth drift")

                    def advance(token):
                        out = cold.advance(adapter.token(token))
                        require(cold.last_executed_visits == 10 * depth + 4, "cold decode depth drift")
                        return out

                    result = generate_answer(z, advance, adapter.decode, adapter.max_new, adapter.eos)
                    visits = (p + result["fed_suffix"]) * (10 * depth + 4)
                    peak_persistent = max(peak_persistent, cold.cache_bytes)
                finally:
                    cold.close()
            model_s = time.perf_counter() - start
            checked = route(task, result)
            attempt = {"depth": depth, **result, **checked, "visits": visits, "model_s": model_s}
            attempts.append(attempt)
            if checked["check"] and checked["check"]["action"] == "halt":
                status, correct, certified = "answer", True, True
                break
            if fixed:
                x = checked["response"]
                if x and x["action"] in ("halt", "clarify"):
                    status = "answer" if x["action"] == "halt" else "clarify"
                    pending_offline = x
                break
            previous = depth
    finally:
        if sh is not None:
            sh.close()
    wall_s = time.perf_counter() - start_all
    # Offline oracle scoring is deliberately excluded from online policy wall time.
    offline_start = time.perf_counter()
    if pending_offline is not None:
        correct = bool(score(task, pending_offline)["correct"])
    offline_s = time.perf_counter() - offline_start
    return {
        "status": status, "correct": correct, "certified": certified, "attempts": attempts,
        "visits": sum(a["visits"] for a in attempts),
        "model_s": sum(a["model_s"] for a in attempts),
        "checker_s": sum(a["checker_s"] for a in attempts),
        "checker_calls": sum(a["checker_calls"] for a in attempts),
        "wall_s": wall_s, "offline_s": offline_s,
        "persistent_bytes": peak_persistent,
    }


def compare(cold, shared):
    """Require identical greedy histories and mathematical routing before comparing compute."""
    fields = ("status", "correct", "certified")
    equal = all(cold[k] == shared[k] for k in fields)
    a, b = cold["attempts"], shared["attempts"]
    equal &= len(a) == len(b)
    for x, y in zip(a, b, strict=False):
        equal &= all(x[k] == y[k] for k in ("depth", "tokens", "greedy_trace", "raw", "check"))
    return bool(equal)


class Adapter:
    def __init__(self, args):
        import torch
        engine_root = args.engine_root.resolve()
        head = subprocess.check_output(["git", "-C", str(engine_root), "rev-parse", "HEAD"], text=True).strip()
        require(head == args.engine_sha, "engine commit mismatch")
        dirty = subprocess.check_output(
            ["git", "-C", str(engine_root), "status", "--porcelain", "--untracked-files=no"], text=True
        )
        require(not dirty.strip(), "engine tracked files changed")
        sys.path.insert(0, str(engine_root))
        from Agonist.cpu_runner import native_backend as nb
        from Agonist.cpu_runner.engine import AlephCPU, Config, schedule
        from Agonist.cpu_runner.native_shared_prefill import NativeSharedPrompt

        self.torch, self.nb, self.schedule = torch, nb, schedule
        self.shared_cls = NativeSharedPrompt
        self.max_new, self.kv_dtype = args.max_new, args.kv_dtype
        self.persistent_cap = args.persistent_cap
        self.fixture = args.fixture
        torch.set_num_threads(args.threads)
        self.pool = nb.NativePool(args.threads, "os_default")
        if self.fixture:
            torch.manual_seed(2911)
            cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
            self.model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False), dtype=args.dtype)
            self.eos = set()
            self.tok = None
        else:
            from tokenizers import Tokenizer

            require(args.checkpoint is not None and args.tokenizer is not None, "checkpoint and tokenizer required")
            # Exact already-qualified 100M native export. No 10M substitution.
            require(sha(args.checkpoint) == CHECKPOINT, "wrong trained checkpoint")
            require(sha(args.tokenizer) == TOKENIZER, "tokenizer hash mismatch")
            self.tok = Tokenizer.from_file(str(args.tokenizer))
            cfg = Config.aleph_1b()
            require(self.tok.get_vocab_size() == cfg.vocab, "wrong tokenizer geometry")
            self.model = nb.NativeModelHandle.from_safetensors_streaming(args.checkpoint, cfg, dtype=args.dtype)
            self.eos = {self.tok.token_to_id(x) for x in ("<|endoftext|>", "<|im_end|>")} - {None}
        self.cfg = cfg

    def token(self, token):
        return self.torch.tensor([[token]], dtype=self.torch.long)

    def encode(self, task):
        text = prompt(task)
        if self.fixture:
            # Fixture only: deterministic nonlanguage tokens drive real native kernels.
            tokens = [x % 128 for x in hashlib.sha256(text.encode()).digest()[:16]]
        else:
            tokens = self.tok.encode(text, add_special_tokens=False).ids
        require(0 < len(tokens) and len(tokens) + self.max_new <= self.cfg.context, "context budget")
        return self.torch.tensor([tokens], dtype=self.torch.long)

    def decode(self, tokens):
        if self.fixture:
            return " ".join(map(str, tokens))
        return self.tok.decode(tokens, skip_special_tokens=False)

    def cold(self, ids, depth):
        cap = ids.shape[1] + self.max_new
        # Cold fixed-depth native session uses exactly the same KV precision.
        return self.nb.NativeSessionHandle(
            self.model, 1, cap, self.schedule(depth, 1), pool=self.pool,
            kv_dtype=self.kv_dtype, adaptive_kv_mode="fixed", isa="auto",
        )

    def shared(self, ids, max_depth):
        cap = ids.shape[1] + self.max_new
        return self.shared_cls(
            self.model, self.pool, ids, cap, max_depth,
            kv_dtype=self.kv_dtype, persistent_cap=self.persistent_cap, isa="auto",
        )

    def close(self):
        self.model.close()
        self.pool.close()


def aggregate(results):
    n = len(results)
    certified = sum(r["certified"] for r in results)
    correct = sum(r["correct"] for r in results)
    visits = sum(r["visits"] for r in results)
    return {
        "n": n, "certified": certified, "correct": correct,
        "unresolved": sum(r["status"] == "unresolved" for r in results),
        "clarifications": sum(r["status"] == "clarify" for r in results),
        "incorrect_outputs": sum(not r["correct"] and r["status"] != "unresolved" for r in results),
        "visits": visits, "visits_per_certified": visits / certified if certified else None,
        "model_s": sum(r["model_s"] for r in results),
        "checker_s": sum(r["checker_s"] for r in results),
        "checker_calls": sum(r["checker_calls"] for r in results),
        "wall_s": sum(r["wall_s"] for r in results),
        "offline_s": sum(r.get("offline_s", 0.0) for r in results),
        "peak_persistent_cache_bytes": max((r["persistent_bytes"] for r in results), default=0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine-root", type=Path, required=True)
    p.add_argument("--engine-sha", required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--dtype", choices=["fp32", "bf16", "q8", "q4"], default="q8")
    p.add_argument("--kv-dtype", choices=["fp32", "bf16", "q8"], default="bf16")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--roots", type=int, default=5)
    p.add_argument("--seed", type=int, default=6029)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--max-visits", type=int, default=20_000_000)
    p.add_argument("--persistent-cap", type=int, default=2 << 30)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists() and 5 <= args.roots <= 1000 and 1 <= args.max_new <= 512, "output/budget")
    require(1 <= args.threads <= 32 and args.persistent_cap > 0, "invalid resources")
    depths = EXTRAPOLATION if args.extrapolate else DEPTHS
    rows = {s: list(tasks(args.seed, args.roots, s)) for s in ("calibration", "test")}
    require(not ({r["root"] for r in rows["calibration"]} & {r["root"] for r in rows["test"]}), "root overlap")
    # Calibration tests every static depth. Test executes two adaptive arms
    # plus the chosen static baseline. Bound includes all possible retries.
    visits = sum(10 * d + 4 for d in depths)
    bound = 2048 * (len(rows["calibration"]) * visits
                    + len(rows["test"]) * (2 * visits + 10 * max(depths) + 4))
    require(bound <= args.max_visits, f"worst-case visits {bound} exceed cap")
    adapter = Adapter(args)
    try:
        calib = {d: [] for d in depths}
        for r in rows["calibration"]:
            t = r["task"]
            ids = adapter.encode(t)
            for d in depths:
                calib[d].append(run_policy(adapter, t, ids, (d,), fixed=True))
        cs = {d: aggregate(v) for d, v in calib.items()}
        # Choose solely from calibration; maximize correctness, then
        # certification, then minimize total work. Tie-break shallow.
        selected = min(depths, key=lambda d: (-cs[d]["correct"], -cs[d]["certified"], cs[d]["visits"], d))
        details = []
        for i, r in enumerate(rows["test"]):
            t = r["task"]
            ids = adapter.encode(t)
            # Alternate execution order to reduce systematic warm-cache bias.
            order = ("cold", "shared") if i % 2 == 0 else ("shared", "cold")
            pair = {arm: run_policy(adapter, t, ids, depths, shared=arm == "shared") for arm in order}
            pair["fixed"] = run_policy(adapter, t, ids, (selected,), fixed=True)
            details.append({**r, **pair, "parity": compare(pair["cold"], pair["shared"])})
        summaries = {arm: aggregate([r[arm] for r in details]) for arm in ("cold", "shared", "fixed")}
        matches = sum(r["parity"] for r in details)
        all_match = matches == len(details)
        actual = sum(r["visits"] for rs in calib.values() for r in rs) + sum(x["visits"] for x in summaries.values())
        require(actual <= bound, "actual visit bound violated")
        receipt = {
            "schema": "dg-certstop-06-native-policy-v1", "mode": "random_weight_fixture" if args.fixture else "100m",
            "engine_sha": args.engine_sha, "checkpoint_sha256": None if args.fixture else CHECKPOINT,
            "manifest_sha256": None if args.fixture else PIN, "dtype": args.dtype, "kv_dtype": args.kv_dtype,
            "depths": depths, "calibrated_fixed_depth": selected, "calibration": cs,
            "test": summaries, "matched_test_tasks": matches, "all_match": all_match,
            "worst_case_visits": bound, "actual_visits": actual, "details": details,
            "claim": "paired policy parity and measured block visits; speed claims require hardware repeats",
        }
        with args.out.open("x") as f:
            json.dump(receipt, f, indent=2)
        print(json.dumps({k: v for k, v in receipt.items() if k != "details"}, indent=2))
        if not all_match:
            raise SystemExit("cold/shared output or policy mismatch")
        if args.fixture:
            assert summaries["cold"]["visits"] > summaries["shared"]["visits"]
            assert summaries["cold"]["unresolved"] > 0
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
