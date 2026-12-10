"""RSI-RUNTIME-01: controlled resident-weight CPU dispatch evaluation.

Trusted, precompiled dispatch profiles only; never imports candidate Python or
changes model weights. This is a qualification gym, not a live server API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

MAX_PROFILES = 16
AFFINITIES = ("os_default", "physical_p_first", "p_cores_only", "compact_smt")
ISAS = ("auto", "scalar", "avx2", "avx512")


@dataclass(frozen=True)
class Profile:
    isa: str
    threads: int
    affinity: str = "os_default"

    def __post_init__(self):
        if self.isa not in ISAS or self.affinity not in AFFINITIES or not 1 <= self.threads <= 16:
            raise ValueError("unsupported dispatch profile")


def parse_profile(value: str) -> Profile:
    isa, threads, affinity = value.split(":")
    return Profile(isa, int(threads), affinity)


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def verify_checkpoint(path, expected, cfg):
    """Reject malformed geometry before passing trusted FP32 weights to native FFI."""
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected or "") or file_sha256(path) != expected.lower():
        raise ValueError("checkpoint SHA-256 mismatch")
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("truncated safetensors")
        size = struct.unpack("<Q", raw)[0]
        if not 1 <= size <= 4 << 20:
            raise ValueError("invalid safetensors header size")
        header = json.loads(f.read(size))
    d, k = cfg.width, cfg.kv * (cfg.width // cfg.heads)
    shapes = {"embed.weight": [cfg.vocab, d], "norm.weight": [d]}
    for i in range(cfg.num_physical_blocks):
        ff = cfg.block_ff(i)
        prefix = f"blocks.{i}."
        for name, shape in {
            "n1": [d], "n2": [d], "q": [d, d], "kp": [k, d], "v": [k, d],
            "o": [d, d], "gate": [ff, d], "up": [ff, d], "down": [d, ff],
        }.items():
            shapes[prefix + name + ".weight"] = shape
    if set(header) - {"__metadata__"} != set(shapes):
        raise ValueError("checkpoint tensor set mismatch")
    intervals = []
    for name, shape in shapes.items():
        entry = header[name]
        lo, hi = entry["data_offsets"]
        if (entry["dtype"] != "F32" or entry["shape"] != shape
                or type(lo) is not int or type(hi) is not int
                or lo < 0 or hi - lo != 4 * math.prod(shape)):
            raise ValueError(f"invalid tensor {name}")
        intervals.append((lo, hi))
    cursor = 0
    for lo, hi in sorted(intervals):
        if lo != cursor:
            raise ValueError("overlapping or noncontiguous tensors")
        cursor = hi
    if cursor + size + 8 != path.stat().st_size:
        raise ValueError("checkpoint payload size mismatch")


def validate_cases(cases, cfg):
    if not isinstance(cases, list) or not 2 <= len(cases) <= 32:
        raise ValueError("provide 2..32 cases")
    for case in cases:
        prompt, continuation = case["prompt"], case["continuation"]
        if not 1 <= len(prompt) <= 8 or len(continuation) != len(prompt):
            raise ValueError("invalid batch")
        p, s = len(prompt[0]), len(continuation[0])
        if not 1 <= p <= 256 or not 2 <= s <= 64 or p + s > cfg.context:
            raise ValueError("invalid prompt/decode length")
        for matrix, n in ((prompt, p), (continuation, s)):
            for row in matrix:
                if len(row) != n or any(type(x) is not int or not 0 <= x < cfg.vocab for x in row):
                    raise ValueError("invalid tokens")
    return cases


def oracle_bytes(cases, vocab):
    """Reference logits are retained; bound their memory before loading a model."""
    return sum(
        len(c["prompt"]) * (len(c["continuation"][0]) + 1) * (vocab * 4 + 8)
        for c in cases
    )


def case_digest(cases):
    return hashlib.sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def decide(ratios, *, parity, restored, min_gain=0.03):
    """A conservative observed-pair gate, not a statistical confidence interval."""
    if not parity or not restored:
        return "reject_correctness"
    if len(ratios) < 3 or any(not math.isfinite(x) or x <= 0 for x in ratios):
        return "incomplete"
    return "eligible_confirmation" if min(ratios) >= 1 + min_gain else "reject_speed"


class Evaluator:
    def __init__(self, model, cases, word, *, atol, rtol, cache_limit):
        import torch

        from . import native_backend as nb

        self.torch, self.nb = torch, nb
        self.model, self.word = model, word
        self.cases = [
            (torch.tensor(c["prompt"], dtype=torch.long), torch.tensor(c["continuation"], dtype=torch.long))
            for c in cases
        ]
        self.atol, self.rtol, self.cache_limit = atol, rtol, cache_limit
        self.pointer = model.ptr

    @contextmanager
    def pool(self, profile):
        if self.model.ptr != self.pointer:
            raise RuntimeError("resident model identity changed")
        started = time.perf_counter()
        pool = self.nb.NativePool(profile.threads, profile.affinity)
        setup = time.perf_counter() - started
        try:
            yield pool, setup
        finally:
            pool.close()

    @contextmanager
    def session(self, pool, profile, prompt, follow):
        b, p = prompt.shape
        capacity = p + follow.shape[1]
        cfg = self.model.cfg
        estimate = 2 * len(self.word) * b * cfg.kv * capacity * (cfg.width // cfg.heads) * 4
        if estimate > self.cache_limit:
            raise MemoryError("KV allocation exceeds cap")
        session = self.nb.NativeSessionHandle(
            self.model, b, capacity, self.word, pool=pool, isa=profile.isa,
            kv_dtype="fp32", shared_kv_by_block=False, adaptive_kv_mode="fixed",
        )
        try:
            if session.cache_bytes > self.cache_limit:
                raise MemoryError("native KV allocation exceeds cap")
            yield session
        finally:
            session.close()

    def outputs(self, pool, profile):
        torch = self.torch
        with torch.inference_mode():
            for prompt, follow in self.cases:
                with self.session(pool, profile, prompt, follow) as s:
                    yield s.advance(prompt)
                    for token in follow.unbind(1):
                        yield s.advance(token[:, None])
                with self.session(pool, profile, prompt, follow) as s:
                    first = s.advance(prompt).argmax(-1)
                    rest, visits = s.decode_loop(first, follow.shape[1])
                    if visits != follow.shape[1] * len(self.word):
                        raise RuntimeError("unexpected native visit count")
                    yield torch.cat([first[:, None], rest], dim=1)

    def oracle(self, profile):
        with self.pool(profile) as (pool, _):
            out = tuple(self.outputs(pool, profile))
        if any(not self.torch.isfinite(x).all() for x in out):
            raise RuntimeError("nonfinite baseline")
        return out

    def check(self, pool, profile, oracle):
        torch = self.torch
        max_error = 0.0
        ok = True
        for actual, expected in zip(self.outputs(pool, profile), oracle, strict=True):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                return False, None
            if not torch.isfinite(actual).all():
                return False, None
            if actual.is_floating_point():
                max_error = max(max_error, float((actual - expected).abs().max()))
                ok = (ok and torch.allclose(actual, expected, atol=self.atol, rtol=self.rtol)
                      and torch.equal(actual.argmax(-1), expected.argmax(-1)))
            else:
                ok = ok and torch.equal(actual, expected)
        return bool(ok), max_error

    def trial(self, profile, oracle):
        """Fresh private sessions, warmup/verification outside the timing window."""
        elapsed, prefill, tokens = 0.0, 0.0, 0
        with self.pool(profile) as (pool, setup):
            verification_start = time.perf_counter()
            parity, error = self.check(pool, profile, oracle)
            verification_s = time.perf_counter() - verification_start
            if not parity:
                return {"parity": False, "max_abs_error": error, "setup_s": setup,
                        "verification_s": verification_s}
            oracle_index = 0
            for prompt, follow in self.cases:
                oracle_index += follow.shape[1] + 1
                expected_greedy = oracle[oracle_index]
                oracle_index += 1
                with self.session(pool, profile, prompt, follow) as s:
                    start = time.perf_counter()
                    first = s.advance(prompt).argmax(-1)
                    middle = time.perf_counter()
                    rest, visits = s.decode_loop(first, follow.shape[1])
                    end = time.perf_counter()
                    if visits != follow.shape[1] * len(self.word):
                        raise RuntimeError("unexpected timed visit count")
                    if not self.torch.equal(self.torch.cat([first[:, None], rest], dim=1), expected_greedy):
                        return {"parity": False, "max_abs_error": error, "setup_s": setup,
                        "verification_s": verification_s}
                    prefill += middle - start
                    elapsed += end - middle
                    tokens += follow.numel()
        return {"parity": True, "max_abs_error": error, "setup_s": setup,
                "decode_s": elapsed, "prefill_s": prefill, "decode_tokens": tokens,
                "verification_s": verification_s}


def evaluate(evaluator, baseline, candidates, *, repeats, budget_s, min_gain, oracle=None):
    started = time.monotonic()
    if oracle is None:
        oracle = evaluator.oracle(baseline)
    rows = []
    for candidate in candidates:
        trials, ratios = [], []
        parity, restored = True, True
        failure = None
        for repeat in range(repeats):
            if time.monotonic() - started >= budget_s:
                break
            # Alternate pair order, and independently check the restored baseline
            # after each pair. Every profile gets exactly the same cases.
            order = (("A", baseline), ("B", candidate))
            if repeat % 2:
                order = tuple(reversed(order))
            pair = {}
            try:
                for label, profile in order:
                    pair[label] = evaluator.trial(profile, oracle)
                    if not pair[label]["parity"]:
                        if label == "A":
                            raise RuntimeError("baseline drift")
                        parity = False
                        break
            except Exception as exc:
                failure = type(exc).__name__
                parity = False
            finally:
                try:
                    with evaluator.pool(baseline) as (pool, _):
                        restored, _ = evaluator.check(pool, baseline, oracle)
                except Exception:
                    restored = False
            trials.append(pair)
            if not restored or not parity:
                break
            ratios.append(pair["A"]["decode_s"] / pair["B"]["decode_s"])
        verdict = decide(ratios, parity=parity, restored=restored, min_gain=min_gain)
        if len(ratios) != repeats and verdict == "eligible_confirmation":
            verdict = "incomplete"
        rows.append({"profile": asdict(candidate), "verdict": verdict, "paired_speedups": ratios,
                     "median_speedup": median(ratios) if ratios else None,
                     "restored": restored, "failure_type": failure, "trials": trials})
        if not restored or failure is not None:
            break
        if time.monotonic() - started >= budget_s:
            break
    return rows, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "q8", "q4"), default="q4")
    parser.add_argument("--baseline", default="auto:2:os_default")
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget-s", type=float, default=600)
    parser.add_argument("--thread-cap", type=int, default=4)
    parser.add_argument("--min-gain", type=float, default=0.03)
    parser.add_argument("--atol", type=float, default=3e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument("--oracle-mib", type=int, default=128)
    parser.add_argument("--split", choices=("train", "dev", "confirm"), default="dev")
    parser.add_argument("--deployment-study", action="store_true", help="matched cold-model vs resident episodes")
    parser.add_argument("--search-study", action="store_true")
    parser.add_argument("--search-arm", action="append")
    parser.add_argument("--max-proposals", type=int, default=3)
    parser.add_argument("--search-seed", type=int, default=137)
    parser.add_argument("--agent-port", type=int, default=8080)
    parser.add_argument("--agent-model")
    parser.add_argument("--student-model")
    parser.add_argument("--student-port", type=int, default=8080)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--memory-sha256")
    parser.add_argument("--train-roots", type=Path)
    parser.add_argument("--train-roots-sha256")
    args = parser.parse_args()
    if args.deployment_study and args.search_study:
        parser.error("select a single experiment mode")
    baseline = parse_profile(args.baseline)
    candidates = [parse_profile(x) for x in args.candidate]
    if not 1 <= len(candidates) <= MAX_PROFILES or len(set([*candidates, baseline])) != len(candidates) + 1:
        parser.error("profiles must be unique and bounded")
    if not 1 <= args.thread_cap <= min(16, os.cpu_count() or 1):
        parser.error("invalid thread cap")
    if any(x.threads > args.thread_cap for x in [baseline, *candidates]):
        parser.error("profile exceeds thread cap")
    if (not 3 <= args.repeats <= 10 or not 1 <= args.cache_mib <= 512 or not 1 <= args.oracle_mib <= 256
            or not math.isfinite(args.budget_s) or args.budget_s <= 0
            or not 0.03 <= args.min_gain <= 1 or not 0 <= args.atol <= 3e-5 or not 0 <= args.rtol <= 1e-5):
        parser.error("invalid or weakened gate/resource bounds")
    if args.out.exists():
        parser.error("receipt already exists; use a fresh path")
    if args.fixture and (args.cases or args.sha256 or args.split != "dev"):
        parser.error("fixture uses only public dev cases")
    if args.checkpoint and (not args.cases or not args.sha256):
        parser.error("real run requires checkpoint digest and operator-owned cases")

    import torch

    from . import native_backend as nb
    from .engine import AlephCPU, Config, schedule

    torch.set_num_threads(1)
    torch.manual_seed(137)
    cfg = (Config.baby_goblin_3l(width=64, heads=4, kv=2, core_ff=128, vocab=128, context=64)
           if args.fixture else Config.aleph_1b())
    if args.fixture:
        cases = [
            {"prompt": torch.randint(0, cfg.vocab, (b, p)).tolist(),
             "continuation": torch.randint(0, cfg.vocab, (b, 4)).tolist()}
            for b, p in ((1, 4), (2, 7), (4, 8))
        ]
    else:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        verify_checkpoint(args.checkpoint, args.sha256, cfg)
    validate_cases(cases, cfg)
    reference_bytes = oracle_bytes(cases, cfg.vocab)
    if reference_bytes > args.oracle_mib << 20:
        parser.error("reference-logit estimate exceeds oracle cap; reduce cases or batch/decode length")
    caps = nb.cpu_caps()
    for profile in [baseline, *candidates]:
        if profile.isa not in ("auto", "scalar") and not caps.get(
            "avx512f" if profile.isa == "avx512" else "avx2", False
        ):
            parser.error(f"unsupported hardware ISA: {profile.isa}")
    word = schedule(2, 0 if args.fixture else 1, num_physical_blocks=cfg.num_physical_blocks,
                    core_start=cfg.core_start, core_end=cfg.core_end)
    def make_model():
        if args.fixture:
            # Each reconstructed fixture must have bit-identical weights.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(137)
                return nb.NativeModelHandle(AlephCPU(cfg).eval(), dtype=args.dtype, pack_mode="prepacked16")
        return nb.NativeModelHandle.from_safetensors_streaming(
            args.checkpoint, cfg, dtype=args.dtype, pack_mode="prepacked16")

    def make_evaluator(model):
        return Evaluator(model, cases, word, atol=args.atol, rtol=args.rtol, cache_limit=args.cache_mib << 20)

    receipt = {"schema": ("rsi-runtime-search-v1" if args.search_study else
                          "rsi-runtime-02-v1" if args.deployment_study else "rsi-runtime-01-v1"),
               "fixture": args.fixture, "split": args.split,
               "checkpoint_sha256": args.sha256.lower() if args.sha256 else None,
               "cases_sha256": case_digest(cases),
               "root_hashes": [case_digest([{"prompt": c["prompt"]}]) for c in cases],
               "dtype": args.dtype, "pack_mode": "prepacked16",
               "config": asdict(cfg), "word": word, "kv_dtype": "fp32",
               "baseline": asdict(baseline), "requested_profiles": [asdict(x) for x in candidates],
               "repeats": args.repeats, "atol": args.atol, "rtol": args.rtol, "min_gain": args.min_gain,
               "thread_cap": args.thread_cap, "cache_limit_mib": args.cache_mib,
               "oracle_limit_mib": args.oracle_mib, "oracle_estimated_bytes": reference_bytes,
               "cpu_caps": caps, "platform": platform.platform(), "torch_version": torch.__version__,
               "native_library_sha256": file_sha256(nb._find_library()), "soft_budget_s": args.budget_s}
    if args.deployment_study:
        from .rsi_deployment import run_deployment

        receipt["deployment"] = run_deployment(
            make_model, make_evaluator, baseline, candidates, repeats=args.repeats, budget_s=args.budget_s,
        )
    elif args.search_study:
        from .rsi_search import local_completion, search

        arms = args.search_arm or ["autotune", "uniform"]
        if "student" in arms and (not args.student_model or "retrieval" not in arms):
            parser.error("student comparison requires a student model and retrieval teacher arm")
        if any(a not in ("autotune", "uniform", "student") for a in arms) and not args.agent_model:
            parser.error("agent arms require an operator-specified local model")
        memory = []
        roots = set()
        if args.memory:
            if (not args.train_roots or file_sha256(args.memory) != args.memory_sha256
                    or file_sha256(args.train_roots) != args.train_roots_sha256):
                parser.error("memory requires pinned file and operator train-root ledger")
            memory = [json.loads(line) for line in args.memory.read_text().splitlines() if line.strip()]
            custody = json.loads(args.train_roots.read_text())
            roots = set(custody["train"])
            if roots.intersection(custody["heldout"]):
                parser.error("overlapping custody ledger")
            if args.split != "train" and roots.intersection(receipt["root_hashes"]):
                parser.error("evaluation roots overlap retrieval train roots")
        context = {"config": asdict(cfg), "word": list(word), "dtype": args.dtype, "cpu_caps": caps,
                   "mechanism": "cyclic fixed-depth recurrence; per-visit FP32 KV; resident packed weights"}

        def complete(arm, messages, timeout_s):
            student = arm == "student"
            return local_completion(args.student_port if student else args.agent_port,
                                    args.student_model if student else args.agent_model, messages, timeout_s)

        model = make_model()
        try:
            receipt["agent_model"] = args.agent_model
            receipt["student_model"] = args.student_model
            receipt["memory_sha256"] = args.memory_sha256
            receipt["custody_sha256"] = args.train_roots_sha256
            receipt["search"] = search(
                make_evaluator(model), baseline, candidates, repeats=args.repeats, budget_s=args.budget_s,
                min_gain=args.min_gain, max_proposals=min(args.max_proposals, len(candidates)), seed=args.search_seed,
                arms=arms, context=context, complete=complete, memory=memory, allowed_roots=roots, fixture=args.fixture,
            )
        finally:
            model.close()
    else:
        started = time.perf_counter()
        model = make_model()
        load_s = time.perf_counter() - started
        try:
            evaluator = make_evaluator(model)
            rows, elapsed = evaluate(evaluator, baseline, candidates, repeats=args.repeats,
                                     budget_s=args.budget_s, min_gain=args.min_gain)
            receipt.update({"model_load_s": load_s, "resident_weight_bytes": model.total_bytes,
                            "evaluation_s": elapsed, "completed_profiles": len(rows), "rows": rows})
        finally:
            model.close()
    # Exclusive creation preserves evaluated receipts. No raw prompts or logits.
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out)


if __name__ == "__main__":
    main()
