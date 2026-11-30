"""RSI-03: trusted native binary qualification and real process deployment study.

Use only operator-reviewed binaries and packed checkpoints. A subprocess
contains accidental crashes, not malicious code. An external RSS/CPU sandbox
is required for real weights. No candidate-supplied code runs in the supervisor.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .rsi_runtime import (
    Evaluator,
    Profile,
    case_digest,
    file_sha256,
    oracle_bytes,
    validate_cases,
)

ABI_VERSION = 1
MAX_LOGITS = 128 << 20
HEX = re.compile(r"[0-9a-f]{64}")


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("expected lowercase SHA256")
    return value


def checked_file(spec):
    path = Path(spec["path"]).resolve(strict=True)
    if not path.is_file() or file_sha256(path) != digest(spec["sha256"]):
        raise ValueError("file digest mismatch")
    return path


def check_packed_header(path, cfg, source, dtype, pack):
    with path.open("rb") as handle:
        header = handle.read(256)
    expected = (cfg.width, cfg.vocab, cfg.heads, cfg.kv, cfg.context,
                cfg.num_physical_blocks, dtype, pack)
    if (len(header) != 256 or header[:8] != b"ALEPHP03"
            or struct.unpack_from("<I", header, 8)[0] != 1
            or header[12:28] != b"cpu-loop-03.v1\0\0"
            or header[28:60].hex() != digest(source)
            or struct.unpack_from("<8I", header, 60) != expected
            or struct.unpack_from("<Q", header, 96)[0] + 256 != path.stat().st_size):
        raise ValueError("packed header identity/geometry mismatch")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)
        f.write("\n")


def worker(job_path, result_path):
    started, cpu = time.perf_counter(), time.process_time()
    job = json.loads(job_path.read_text())
    import numpy as np
    import torch

    from . import native_backend as nb
    from .engine import AlephCPU, Config, schedule

    torch.set_num_threads(1)
    variant = job.get("fixture_variant", "tiny")
    if job["fixture"]:
        if variant == "tiny":
            cfg = Config.baby_goblin_3l(width=64, heads=4, kv=2, core_ff=128, vocab=128, context=64)
        elif variant == "q4-medium":
            cfg = Config.baby_goblin_3l(width=256, heads=8, kv=2, core_ff=512, vocab=512, context=128)
        elif variant == "q4-wide":
            cfg = Config.baby_goblin_3l(width=512, heads=8, kv=2, core_ff=1024, vocab=512, context=128)
        else:
            raise ValueError("unknown fixture geometry")
    else:
        cfg = Config.aleph_1b()
    cases = validate_cases(job["cases"], cfg)
    if oracle_bytes(cases, cfg.vocab) > MAX_LOGITS:
        raise MemoryError("oracle cap")
    baseline = Profile(**job["baseline"])
    profiles = [Profile(**p) for p in job["profiles"]]
    if any(p.threads > job["thread_cap"] for p in [baseline, *profiles]):
        raise ValueError("thread cap")
    if nb._LIB is not None:
        raise RuntimeError("library already loaded")
    lib_path = checked_file(job["library"])
    # This override is local to this single-use worker process.
    nb._find_library = lambda: lib_path
    lib = nb.load_lib()
    version = lib.aleph_runtime_abi_version
    version.argtypes = []
    version.restype = ctypes.c_uint32
    if version() != ABI_VERSION:
        raise RuntimeError("native ABI mismatch")
    caps = nb.cpu_caps()
    if not all(caps.get(key, False) for key in job.get("required_caps", [])):
        raise RuntimeError("required hardware capabilities unavailable")
    for profile in [baseline, *profiles]:
        if profile.isa in ("avx2", "avx512") and not caps.get(
            "avx512f" if profile.isa == "avx512" else "avx2", False
        ):
            raise RuntimeError("unsupported ISA")
    word = schedule(2, 0 if job["fixture"] else 1, num_physical_blocks=cfg.num_physical_blocks,
                    core_start=cfg.core_start, core_end=cfg.core_end)
    path = Path(job["packed"])
    source = digest(job["source_sha256"])
    t = time.perf_counter()
    if job["kind"] == "reference" and job["fixture"]:
        torch.manual_seed(137)
        original = nb.NativeModelHandle(AlephCPU(cfg).eval(), dtype=job["dtype"], pack_mode="prepacked16")
        try:
            original.save_packed(path, source)
        finally:
            original.close()
    check_packed_header(path, cfg, source, nb.DTYPE_MAP[job["dtype"]], nb.PACK_MAP["prepacked16"])
    model = nb.NativeModelHandle.load_packed(path, cfg, expected_source_sha256=source,
                                             dtype=job["dtype"], pack_mode="prepacked16")
    load_s = time.perf_counter() - t
    rows = []
    oracle_path = Path(job["oracle"])
    try:
        evaluator = Evaluator(model, cases, word, atol=3e-5, rtol=1e-5, cache_limit=128 << 20)
        if job["kind"] == "reference":
            oracle = evaluator.oracle(baseline)
            with oracle_path.open("xb") as f:
                np.savez(f, *(x.numpy() for x in oracle))
            oracle_sha = file_sha256(oracle_path)
        else:
            oracle_sha = digest(job["oracle_sha256"])
            if file_sha256(oracle_path) != oracle_sha:
                raise ValueError("reference oracle digest mismatch")
            if oracle_path.stat().st_size > MAX_LOGITS + (4 << 20):
                raise MemoryError("oracle archive cap")
            with np.load(oracle_path, allow_pickle=False) as data:
                oracle = tuple(torch.from_numpy(data[f"arr_{i}"]) for i in range(len(data.files)))
            for profile in profiles:
                trial = evaluator.trial(profile, oracle)
                restore_start = time.perf_counter()
                with evaluator.pool(baseline) as (pool, _):
                    restored, error = evaluator.check(pool, baseline, oracle)
                row = {"profile": vars(profile), "trial": trial, "restored": restored,
                       "restore_error": error, "restore_s": time.perf_counter() - restore_start}
                rows.append(row)
                if not trial["parity"] or not restored:
                    break
                if job.get("phase_probe", False):
                    from .rsi_search import phase_profile

                    probe_start = time.perf_counter()
                    row["phase_probe"] = phase_profile(evaluator, profile)
                    row["phase_probe_s"] = time.perf_counter() - probe_start
                    with evaluator.pool(baseline) as (pool, _):
                        row["restored_after_probe"], _ = evaluator.check(pool, baseline, oracle)
                    if not row["restored_after_probe"]:
                        row["restored"] = False
                        break
        weight_bytes = model.total_bytes
    finally:
        model.close()
    write_json(result_path, {
        "abi": ABI_VERSION, "library_sha256": job["library"]["sha256"], "oracle_sha256": oracle_sha,
        "cases_sha256": case_digest(cases), "load_s": load_s, "worker_wall_s": time.perf_counter() - started,
        "worker_cpu_s": time.process_time() - cpu, "resident_weight_bytes": weight_bytes,
        "rows": rows, "cpu_caps": caps,
        "complete": len(rows) == len(profiles) and all(r["restored"] and r["trial"]["parity"] for r in rows),
    })


def invoke(job, directory, timeout_s, index):
    request, output = directory / f"job-{index}.json", directory / f"result-{index}.json"
    write_json(request, job)
    env_keys = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LD_LIBRARY_PATH")
    env = {k: os.environ[k] for k in env_keys if k in os.environ}
    env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "Agonist.cpu_runner.rsi_worker", "--worker", str(request), str(output)],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"complete": False, "failure": "timeout", "process_wall_s": time.perf_counter() - start}
    elapsed = time.perf_counter() - start
    if proc.returncode != 0 or not output.is_file():
        return {"complete": False, "failure": "worker_exit", "returncode": proc.returncode,
                "process_wall_s": elapsed}
    result = json.loads(output.read_text())
    result["process_wall_s"] = elapsed
    if (result.get("abi") != ABI_VERSION or result.get("library_sha256") != job["library"]["sha256"]
            or result.get("cases_sha256") != case_digest(job["cases"])
            or (job["kind"] != "reference" and result.get("oracle_sha256") != job["oracle_sha256"])):
        result["complete"] = False
        result["failure"] = "receipt_identity"
    return result


def matched_ratio(resident, cold):
    if not resident.get("complete") or not cold or not all(x.get("complete") for x in cold):
        return None
    rr = resident["rows"]
    cr = [r for worker_result in cold for r in worker_result["rows"]]
    if [r["profile"] for r in rr] != [r["profile"] for r in cr]:
        return None
    if sum(r["trial"]["decode_tokens"] for r in rr) != sum(r["trial"]["decode_tokens"] for r in cr):
        return None
    denominator = resident["process_wall_s"]
    return sum(w["process_wall_s"] for w in cold) / denominator if denominator > 0 else None


def study(spec, directory, *, call=invoke):
    start = time.perf_counter()
    if type(spec["fixture"]) is not bool or not 3 <= spec["rounds"] <= 10 or not 1 <= len(spec["profiles"]) <= 16:
        raise ValueError("invalid rounds or profiles")
    timeout = spec["timeout_s"]
    budget = spec["budget_s"]
    if not all(math.isfinite(t) and t > 0 for t in (timeout, budget)):
        raise ValueError("invalid time budget")
    if not 1 <= spec["thread_cap"] <= min(16, os.cpu_count() or 1):
        raise ValueError("invalid thread cap")
    baseline = Profile(**spec["baseline"])
    profiles = [Profile(**p) for p in spec["profiles"]]
    if len(set(profiles)) != len(profiles) or any(p.threads > spec["thread_cap"] for p in [baseline, *profiles]):
        raise ValueError("invalid profile catalog")
    if spec["dtype"] not in ("fp32", "bf16", "q8", "q4"):
        raise ValueError("invalid precision")
    library = dict(spec["baseline_library"])
    library["path"] = str(checked_file(library))
    candidate = dict(spec.get("candidate_library", library))
    candidate["path"] = str(checked_file(candidate))
    packed = directory / "fixture.alephp" if spec["fixture"] else checked_file(spec["packed"])
    common = {"fixture": spec["fixture"], "dtype": spec["dtype"], "cases": spec["cases"],
              "baseline": vars(baseline), "source_sha256": digest(spec["source_sha256"]),
              "thread_cap": spec["thread_cap"], "packed": str(packed),
              "fixture_variant": spec.get("fixture_variant", "tiny"),
              "phase_probe": bool(spec.get("phase_probe", False)),
              "oracle": str(directory / "oracle.npz")}
    preflight_s, index = time.perf_counter() - start, 0

    def run(kind, binary, batch):
        nonlocal index
        index += 1
        remaining = budget - (time.perf_counter() - start)
        if remaining <= 0:
            return {"complete": False, "failure": "budget"}
        return call({**common, "kind": kind, "library": binary, "profiles": batch},
                    directory, min(timeout, remaining), index)

    reference = run("reference", library, [])
    receipt = {"schema": "rsi-runtime-03-v1", "fixture": spec["fixture"], "reference": reference,
               "baseline_binary": library["sha256"], "candidate_binary": candidate["sha256"],
               "source_sha256": common["source_sha256"], "cases_sha256": case_digest(spec["cases"]),
               "requested_rounds": spec["rounds"], "rounds": [], "preflight_s": preflight_s,
               "fixture_variant": common["fixture_variant"], "dtype": spec["dtype"],
               "phase_probe": common["phase_probe"],
               "fully_matched": False, "completed_rounds": 0}
    if not reference.get("complete"):
        receipt["wall_s"] = time.perf_counter() - start
        return receipt
    common["oracle_sha256"] = digest(reference["oracle_sha256"])
    receipt["packed_sha256"] = file_sha256(packed)
    for i in range(spec["rounds"]):
        shift = i % len(profiles)
        ordered = [vars(p) for p in [*profiles[shift:], *profiles[:shift]]]
        hot, cold, original = None, [], None
        distinct = candidate["sha256"] != library["sha256"]
        modes = ["baseline", "resident", "cold"] if distinct else ["resident", "cold"]
        for mode in (modes if i % 2 == 0 else reversed(modes)):
            if mode == "baseline":
                original = run("evaluate", library, ordered)
                if not original.get("complete"):
                    break
                continue
            if mode == "resident":
                hot = run("evaluate", candidate, ordered)
                if not hot.get("complete"):
                    break
            else:
                for profile in ordered:
                    cold.append(run("evaluate", candidate, [profile]))
                    if not cold[-1].get("complete"):
                        break
                if len(cold) != len(ordered) or not all(x.get("complete") for x in cold):
                    break
        ratio = matched_ratio(hot or {}, cold)
        binary_ratio = None
        if distinct and original and original.get("complete") and hot and hot.get("complete"):
            before = sum(r["trial"]["decode_s"] for r in original["rows"])
            after = sum(r["trial"]["decode_s"] for r in hot["rows"])
            before_tokens = sum(r["trial"]["decode_tokens"] for r in original["rows"])
            after_tokens = sum(r["trial"]["decode_tokens"] for r in hot["rows"])
            if (math.isfinite(before) and math.isfinite(after) and before > 0 and after > 0
                    and before_tokens == after_tokens and before_tokens > 0
                    and [r["profile"] for r in original["rows"]] == [r["profile"] for r in hot["rows"]]):
                binary_ratio = before / after
        receipt["rounds"].append({"index": i, "resident": hot, "cold": cold, "ratio": ratio,
                                  "baseline_binary_worker": original, "binary_decode_ratio": binary_ratio})
        if ratio is None or (distinct and binary_ratio is None):
            break
    receipt["completed_rounds"] = sum(
        r["ratio"] is not None and (candidate["sha256"] == library["sha256"] or r["binary_decode_ratio"] is not None)
        for r in receipt["rounds"]
    )
    receipt["fully_matched"] = receipt["completed_rounds"] == spec["rounds"]
    receipt["wall_s"] = time.perf_counter() - start
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if args.manifest is None or args.out is None or args.out.exists():
        parser.error("provide a manifest and fresh receipt path")
    spec = json.loads(args.manifest.read_text())
    with tempfile.TemporaryDirectory(prefix="rsi-worker-") as tmp:
        result = study(spec, Path(tmp))
    write_json(args.out, result)


if __name__ == "__main__":
    main()
