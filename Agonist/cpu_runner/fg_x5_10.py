"""FG-X5.10 operator entry point. Local CPU only, immutable model inputs.

Example:
  python -m Agonist.cpu_runner.fg_x5_10 --tokenizer PATH --out NEW_DIR \
      --model 100m SHA SOURCE PACKED --model step1179 SHA SOURCE PACKED
Use "-" for an absent source (verified packed cache required) or absent
packed path (build a new cache inside NEW_DIR). No downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import psutil

MODULE = "Agonist.cpu_runner.fg_x5_10"
HERE = Path(__file__).resolve().parent
KNOWN_SHA = {
    "100m": "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991",
    "step1179": "a4b9e997b934c2fbc6e929830dcf61aed01163cd35076c9127e6653c57de4afb",
}
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def dump(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def native_library():
    name = ("aleph_cpu_kernels.dll" if sys.platform == "win32" else
            "libaleph_cpu_kernels.dylib" if sys.platform == "darwin" else "libaleph_cpu_kernels.so")
    return HERE/"native_kernels"/"target"/"release"/name


def validate_models(models):
    seen = set()
    normalized = []
    for label, sha, source, packed in models:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", label) or label in seen or label in ("kernel", "build", "fixture"):
            raise ValueError(f"invalid or duplicate model label {label}")
        seen.add(label)
        if sha == "known":
            sha = KNOWN_SHA.get(label, "")
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"{label}: provide trusted full source SHA-256")
        if label in KNOWN_SHA and sha != KNOWN_SHA[label]:
            raise ValueError(f"{label}: mismatch with previously pinned checkpoint")
        if source == packed == "-":
            raise ValueError(f"{label}: source or packed cache required")
        source = str(Path(source).resolve()) if source != "-" else "-"
        packed = str(Path(packed).resolve()) if packed != "-" else "-"
        if source == packed:
            raise ValueError("source and packed paths must differ")
        normalized.append([label, sha, source, packed])
    return normalized


def child_rss(proc):
    try:
        p = psutil.Process(proc.pid)
        return sum(x.memory_info().rss for x in [p, *p.children(recursive=True)] if x.is_running())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0


def terminate_tree(proc):
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    for p in reversed(children):
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            p.terminate()
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    _, alive = psutil.wait_procs(children, timeout=2)
    for p in alive:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            p.kill()


def supervised(command, log, env, deadline, min_free_mib, max_rss_gib):
    """External watchdog can stop even a blocked native call; only our children."""
    start = time.monotonic()
    peak = 0
    reason = None
    if start >= deadline:
        return {"status": "blocked", "reason": "total wall budget exhausted"}
    if psutil.virtual_memory().available < min_free_mib*2**20:
        return {"status": "blocked", "reason": "host RAM floor before launch"}
    with log.open("x", encoding="utf-8") as f:
        try:
            proc = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env)
        except OSError as exc:
            return {"status": "blocked", "reason": str(exc)}
        try:
            while proc.poll() is None:
                peak = max(peak, child_rss(proc))
                if time.monotonic() >= deadline:
                    reason = "total wall budget exhausted"
                elif psutil.virtual_memory().available < min_free_mib*2**20:
                    reason = "host RAM floor breached"
                elif peak > max_rss_gib*2**30:
                    reason = "child RSS cap breached"
                if reason:
                    terminate_tree(proc)
                    break
                time.sleep(.5)
        except BaseException:
            terminate_tree(proc)
            raise
    return {"status": "complete" if proc.returncode == 0 and reason is None else
            "blocked" if reason else "error", "reason": reason, "returncode": proc.returncode,
            "peak_child_rss_gib": peak/2**30, "wall_s": time.monotonic()-start, "log": str(log)}


def read_json(path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return default


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            # A process killed mid-write can leave an incomplete final row.
            break
    return rows


def report(out, manifest):
    """Generate final report even when an operation failed or was resource-blocked."""
    lines = ["# FG-X5.10 real-checkpoint qualification", "",
             f"Preset: {manifest['preset']}; native threads: {manifest['threads']}.",
             f"Source commit: {manifest.get('source_commit', 'unknown')}.",
             "CPU-only; fixed 24-visit K=2 target; Q4 P16. Same-ISA greedy parity required.",
             "Fixture, oracle and kernel microbenchmarks are separate from real model speed.",
             "", "## Operations", "", "| Stage | Status | Reason / log |", "|---|---|---|"]
    for job in manifest["jobs"]:
        lines.append(f"| {job['label']} | {job['status']} | {job.get('reason') or job.get('log', '')} |")
    lines.extend(["", "## Kernel projections", "",
                  "Synthetic weights. Throughput does not establish full-model acceleration.", "",
                  "| N x K | Batch | ISA | us/call | Effective weight GB/s |", "|---|---:|---|---:|---:|"])
    for r in read_rows(out/"kernel"/"kernels.jsonl"):
        n, k = r["shape"]
        lines.append(f"| {n} x {k} | {r['batch']} | {r['isa']} | {r['us_per_call']:.2f} | {r['eff_gb_s']:.2f} |")
    ks = read_json(out/"kernel"/"kernel_summary.json")
    if ks:
        lines.extend(["", "Synthetic memory-read bandwidth: "+", ".join(
            f"{r['working_set_mib']} MiB: {r['gb_s']:.2f} GB/s" for r in ks["bandwidth"])+"."])
    any_real = False
    for job in manifest["jobs"]:
        if job["label"] in ("build", "kernel"):
            continue
        directory = out/job["label"]
        identity = read_json(directory/"identity.json")
        if not identity:
            continue
        any_real |= not identity["fixture"]
        lines.extend(["", f"## {job['label']}", "",
                      f"Identity: `{identity.get('source_sha256', 'synthetic')}`.",
                      f"Primary ISA: {identity['primary_isa']}; source bytes rehashed: "
                      f"{identity.get('source_bytes_verified', False)}.",
                      f"Packed identity: `{identity.get('packed_sha256', 'synthetic')}`.",
                      f"Panel SHA: `{(read_json(directory/'panel.json', {}) or {}).get('sha256', 'unavailable')}`."])
        fit = read_json(directory/"fit.json")
        if fit:
            lines.append(f"Fit/calibration teacher collection and head fitting: {fit['seconds']:.2f} s. "
                         f"Neural block: {fit['neural_blocked'] or 'none'}.")
        profiles = read_json(directory/"target_profiles.json", [])
        if profiles:
            phase = profiles[0]["profile"]["pct_of_total"]
            major = sorted(((k, v) for k, v in phase.items() if not k.endswith("_subset")),
                           key=lambda x: -x[1])
            lines.extend(["", "### Native serial profiling (instrumented)", "",
                          "| Phase | Share of decode |", "|---|---:|"])
            lines.extend(f"| {k} | {v:.2f}% |" for k, v in major)
            lines.append("Quantization and barrier waits are overlapping subsets, not additional phases.")
        suffix = read_json(directory/"suffix_profiles.json", [])
        if suffix:
            lines.extend(["", "### Instrumented verifier phases", "",
                          "| Block | Rejected | Fused | KV scan ms | Core ms | Readout ms | Argmax ms | Rollback ms |",
                          "|---:|---|---|---:|---:|---:|---:|---:|"])
            for r in suffix:
                ns = r["phase_ns"]
                values = [ns[k]/1e6 for k in ("validity_scan", "recurrent_and_norm", "readout",
                                              "separate_argmax", "commit_rollback")]
                lines.append(f"| {r['block']} | {r['forced_reject']} | {r['fused']} | "
                             +" | ".join(f"{v:.3f}" for v in values)+" |")
            lines.append("Instrumented control includes scratch allocation; these are diagnostic phase times.")
        audit = read_json(directory/"isa_audit.json", [])
        if audit:
            lines.extend(["", "### Same-ISA qualification", "",
                          "| ISA | Serial decode TPS | Same-ISA parity | Match to auto |",
                          "|---|---:|---|---|"])
            for r in audit:
                lines.append(f"| {r['isa']} | {r['ordinary']['decode_tps']:.2f} | "
                             f"{r['same_isa_parity']} | {r['cross_isa_auto_match']} |")
        for p in sorted(directory.glob("plan-*.json"), key=lambda x: int(x.stem.split("-")[-1])):
            steps = int(p.stem.split("-")[-1])
            planned = read_json(p, {})
            data = read_json(directory/f"summary-{steps}.json")
            route = read_json(directory/f"route-{steps}.json", {})
            lines.extend(["", f"### {steps} output tokens", "",
                          f"Calibration-selected route: {route.get('route', 'unavailable')}."])
            if not data:
                observed = [r for r in read_rows(directory/"held.jsonl") if r["steps"] == steps]
                lines.append(f"Partial: {len(observed)} / {sum(planned.get('expected', {}).values())} "
                             "planned observations; no aggregate speed claim.")
                continue
            lines.extend(["", "| Arm | Parity / planned | Request TPS | Speedup | Lower 95% | Acceptance |",
                          "|---|---:|---:|---:|---:|---:|"])
            def fmt(v):
                return "-" if v is None else f"{v:.3f}"
            for arm, r in data["summary"].items():
                lines.append(f"| {arm} | {r['parity_runs']}/{r['planned']} | {fmt(r['request_tps'])} | "
                             f"{fmt(r['speedup'])} | {fmt(r['lower_95_speedup'])} | {fmt(r['acceptance'])} |")
            lines.append("Pareto candidates (diagnostic, held set): "+", ".join(data["pareto"])+".")
            lines.append(f"Fused verifier accounting parity: {data.get('fused_accounting_parity', {})}.")
            gate = data["summary"].get("host_gate", {})
            base = data["summary"].get("ordinary", {})
            if gate.get("eligible") and gate.get("lower_95_speedup", 0) >= 1.03:
                lines.append("Host-gate promotion criterion passed for this engineering panel only; "
                             "service deployment still requires independent broader validation.")
            elif base.get("eligible"):
                lines.append("Keep ordinary fused decoding as the default; the conservative host gate did not pass.")
            else:
                lines.append("No valid baseline; no performance conclusion.")
            if data["summary"].get("neural_bpd", {}).get("eligible"):
                b = data["summary"]["neural_bpd"]
                logit = data["summary"]["neural_logit"]
                lines.append(f"Geometry proxy vs logit-only: speedup {fmt(b['speedup'])} vs {fmt(logit['speedup'])}. "
                             "This is not a causal BPD intervention.")
    lines.extend(["", "## Scope", "",
                  "Real checkpoint identity was loaded in at least one worker." if any_real else
                  "No real checkpoint identity was loaded; any measurements are fixture-only or kernel-only.",
                  "The workload measures greedy engineering performance, not factual or mathematical accuracy. "
                  "Perfect-draft arms use future reference IDs and are ineligible for deployment.",
                  "No model training, production service changes or sampled decoding qualification is implied "
                  "by real checkpoint runs. Missing and failed cells remain visible in raw receipts.",
                  "Fresh host measurements are required before changing default dispatch."])
    (out/"FG_X5_10_RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def report_x6(out, manifest):
    """Separate X6 report; existing X5 report and deployment remain unchanged."""
    lines = ["# FG-X6 confirmation and CPU scaling", "",
             f"Preset: {manifest['preset']}; source commit: {manifest.get('source_commit', 'unknown')}.",
             "Frozen Q4 P16 target; per-thread calibration and held-root comparisons.",
             "Oracle is diagnostic only. Thread counts are sequential, not concurrent.", "",
             "| Operation | Status |", "|---|---|"]
    lines.extend(f"| {j['label']} | {j['status']} |" for j in manifest["jobs"])
    for job in manifest["jobs"]:
        directory = out/job["label"]
        identity = read_json(directory/"identity.json")
        if not identity:
            continue
        lines.extend(["", f"## {job['label']}", "",
                      f"Checkpoint: {identity.get('source_sha256', 'fixture')}; ISA: {identity['primary_isa']}.",
                      f"Fixture: {identity['fixture']}."])
        fit = read_json(directory/"x6-fit.json")
        if fit:
            lines.append(f"Fit: {fit['seconds']:.2f} s; context keys: {fit['context_keys']}.")
            lines.append(f"Token adapter: {fit['token']}; frontier adapter: {fit['frontier']}.")
        for plan in sorted(directory.glob("x6-plan-t*.json")):
            threads = int(plan.stem.rsplit("t", 1)[1])
            data = read_json(directory/f"x6-summary-t{threads}.json")
            lines.extend(["", f"### {threads} native threads", ""])
            if not data:
                planned = read_json(plan, {}) or {}
                observed = [r for r in read_rows(directory/"x6-held.jsonl") if r["threads"] == threads]
                lines.append(f"Partial: {len(observed)}/{sum(planned.get('expected', {}).values())}; no speed claim.")
                continue
            lines.extend([f"Route: {data['route']}; held parity: {data['held_parity']}.", "",
                          "| Arm | Parity/planned | Request TPS | Speedup | Lower 95% | Acceptance |",
                          "|---|---:|---:|---:|---:|---:|"])

            def fmt(value):
                return "-" if value is None else f"{value:.3f}"

            for arm, r in data["summary"].items():
                lines.append(f"| {arm} | {r['parity_runs']}/{r['planned']} | {fmt(r['request_tps'])} | "
                             f"{fmt(r['speedup'])} | {fmt(r['lower_95_speedup'])} | {fmt(r['acceptance'])} |")
            lines.append(f"Blocked: {data['blocked']}.")
            if data.get("timing_audit"):
                lines.extend(["", "### Local ordinary-baseline sensitivity", "",
                              "| Arm | Estimated gain | Lower 95% | Median bracket spread | Warnings |",
                              "|---|---:|---:|---:|---:|"])
                for arm, r in data["anchored_summary"].items():
                    lines.append(f"| {arm} | {fmt(r.get('estimated_speedup'))} | "
                                 f"{fmt(r.get('lower_95_speedup'))} | {fmt(r.get('median_anchor_spread'))} | "
                                 f"{r.get('drift_warning_cells', '-')} |")
                lines.append(f"Host-gate paired and bracketed criterion: {data['host_gate_panel_pass']}. "
                             "Local interpolation is a sensitivity estimate; every trial remains included.")
    lines.extend(["", "Promotion remains independent-panel and host-specific. No production settings changed."])
    (out/"FG_X6_RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(args):
    models = validate_models(args.model)
    if (args.fixture and models) or (not args.fixture and not models):
        raise ValueError("choose fixture or one or more real models")
    if not args.fixture and (args.tokenizer is None or sha256(args.tokenizer) != TOKENIZER_SHA):
        raise ValueError("missing or incorrect pinned tokenizer")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CARGO_BUILD_JOBS=str(args.threads), CARGO_TARGET_DIR=str(
                   HERE/"native_kernels"/"target"), PYTHONUNBUFFERED="1")
    env["ALEPH_NATIVE_LIBRARY"] = str(native_library())
    deadline = time.monotonic()+args.max_wall_seconds
    try:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        source_commit = "unknown"
    manifest = {"schema": "fg-x5.10.operation.v1", "fixture": args.fixture, "preset": args.preset,
                "experiment": args.experiment, "thread_sweep": args.thread_sweep,
                "timing_audit": args.timing_audit, "threads": args.threads,
                "min_free_mib": args.min_free_mib, "max_rss_gib": args.max_rss_gib,
                "max_wall_seconds": args.max_wall_seconds, "source_commit": source_commit, "jobs": []}
    dump(out/"operation.json", manifest)
    def record(label, result):
        manifest["jobs"].append({"label": label, **result})
        dump(out/"operation.json", manifest)
        report(out, manifest)
        if args.experiment == "x6":
            report_x6(out, manifest)
        print(f"{label}: {result['status']} {result.get('reason') or ''}", flush=True)
    def supervise(cmd, log):
        return supervised(cmd, log, env, deadline, args.min_free_mib, args.max_rss_gib)
    try:
        if args.skip_build:
            if not native_library().is_file():
                raise FileNotFoundError("release native library missing")
            record("build", {"status": "complete", "library_sha256": sha256(native_library()),
                             "reason": "operator supplied prebuilt release library"})
        else:
            cargo = shutil.which("cargo")
            if cargo is None:
                raise FileNotFoundError("cargo missing")
            result = supervise([cargo, "build", "--release", "--manifest-path",
                                str(HERE/"native_kernels"/"Cargo.toml")], out/"build.log")
            if result["status"] == "complete":
                result["library_sha256"] = sha256(native_library())
            record("build", result)
            if result["status"] != "complete":
                return 2
        jobs = [] if args.skip_kernels else [("kernel", None)]
        jobs.extend([("fixture", None)] if args.fixture else [(m[0], m) for m in models])
        for label, model in jobs:
            directory = out/label
            directory.mkdir()
            config = {"directory": str(directory), "label": label, "kind": "kernel" if label == "kernel" else "model",
                      "fixture": args.fixture, "preset": args.preset, "threads": args.threads,
                      "experiment": args.experiment, "thread_sweep": args.thread_sweep, "isa": args.isa,
                      "timing_audit": args.timing_audit,
                      "tokenizer": str(args.tokenizer.resolve()) if args.tokenizer else None,
                      "model": model, "min_free_mib": args.min_free_mib, "max_rss_gib": args.max_rss_gib}
            request = directory/"request.json"
            dump(request, config)
            result = supervise([sys.executable, "-m", MODULE, "--worker", str(request)], directory/"worker.log")
            record(label, result)
            if result["reason"] in ("total wall budget exhausted", "host RAM floor breached", "child RSS cap breached"):
                # The current budget is exhausted. Remaining inputs are explicitly blocked.
                for later, _ in jobs[jobs.index((label, model))+1:]:
                    record(later, {"status": "blocked", "reason": "earlier worker exhausted resource budget"})
                break
    except (OSError, ValueError) as exc:
        record("operation", {"status": "error", "reason": str(exc)})
    finally:
        report(out, manifest)
        if args.experiment == "x6":
            report_x6(out, manifest)
    return 0 if all(j["status"] == "complete" for j in manifest["jobs"]) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--model", nargs=4, action="append", default=[], metavar=("LABEL", "SHA", "SOURCE", "PACKED"))
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--preset", choices=("smoke", "standard", "full"), default="smoke")
    p.add_argument("--experiment", choices=("x5.10", "x6"), default="x5.10")
    p.add_argument("--thread-sweep", type=int, nargs="*", default=[])
    p.add_argument("--timing-audit", action="store_true", help="X6 only: interleave same-root ordinary anchors")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--min-free-mib", type=int, default=2048)
    p.add_argument("--max-rss-gib", type=float, default=8.)
    p.add_argument("--max-wall-seconds", type=int, default=7200)
    p.add_argument("--isa", choices=("best_available", "auto", "scalar", "avx2", "avx512"), default="best_available")
    p.add_argument("--skip-kernels", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--fixture", action="store_true")
    a = p.parse_args()
    if a.worker:
        # Environment is established by the parent before importing torch.
        from .fg_x5_10_worker import kernel_worker, model_worker

        config = json.loads(a.worker.read_text(encoding="utf-8"))
        if config["kind"] == "kernel":
            kernel_worker(config)
        elif config.get("experiment") == "x6":
            from .fg_x6_worker import model_worker as x6_worker

            x6_worker(config)
        else:
            model_worker(config)
        return
    if (a.out is None or not 1 <= a.threads <= 16 or a.min_free_mib < 512
            or a.max_rss_gib < 1 or a.max_wall_seconds < 30):
        p.error("invalid resource limits or missing --out")
    if any(not 1 <= n <= 16 for n in a.thread_sweep):
        p.error("invalid thread sweep")
    if a.experiment != "x6" and (a.thread_sweep or a.timing_audit):
        p.error("thread sweep and timing audit require x6")
    if a.experiment == "x6" and a.fixture and a.preset != "smoke":
        p.error("X6 fixture supports smoke only")
    raise SystemExit(execute(a))


if __name__ == "__main__":
    main()
