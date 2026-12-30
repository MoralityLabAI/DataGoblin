"""Export a compact, scrubbed empirical audit of the live AGONIST stream logs.

Reads `D:\\tmp\\agonist_stream` (or `--stream-dir`) read-only and produces:
  - `AgonistBench/reports/ag11_empirical_host_trace.jsonl` (compact scrubbed 1-row-per-heartbeat trace)
  - `AgonistBench/reports/ag11_empirical_host_trace_audit.json` (aggregate stats + SHA-256 manifest)

Strictly read-only on live logs; never prints or exports credentials or `C:\\Users\\...` paths.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402

REDACT_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
SECRET_RE = re.compile(r"(tinker-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{10,}|OneDrive\\Desktop|tinker\.txt)")


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    bad = 0
    if not path.exists():
        return rows, bad
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def _redact(text: str | None) -> str | None:
    if text is None:
        return None
    out = REDACT_PATH_RE.sub("<USER_HOME>", str(text))
    return SECRET_RE.sub("<REDACTED>", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-dir", type=Path, default=Path(r"D:\tmp\agonist_stream"))
    ap.add_argument("--out-dir", type=Path, default=BENCH_ROOT / "reports")
    args = ap.parse_args()

    hb_rows, hb_bad = _load_jsonl(args.stream_dir / "heartbeat.jsonl")
    ik_rows, ik_bad = _load_jsonl(args.stream_dir / "inky_decisions.jsonl")
    npu_rows, npu_bad = _load_jsonl(args.stream_dir / "npu_rollouts" / "runs.jsonl")

    # Map Inky decision by exact `(ts_utc[:16], tick)` so each heartbeat links cleanly when present.
    ik_by_tick_ts: dict[tuple[str, int | None], dict[str, Any]] = {}
    for r in ik_rows:
        ts_min = str(r.get("ts_utc") or "")[:16]
        ik_by_tick_ts[(ts_min, r.get("tick"))] = r

    trace_rows: list[dict[str, Any]] = []
    by_day: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    rams: list[int] = []
    commits: list[float] = []
    ds: list[float] = []
    cs: list[float] = []
    exec_reasons: collections.Counter[str] = collections.Counter()
    dory_all_reasons: collections.Counter[str] = collections.Counter()

    for r in hb_rows:
        ts = str(r.get("ts_utc") or "")
        day = ts[:10]
        h = r.get("host") or {}
        vr = ((r.get("vramorama") or {}).get("leases_json") or {})
        pw = vr.get("power") or {}
        ex = r.get("npu_executor") or {}
        nb = r.get("npu_ram_budget") or {}
        ram = h.get("ram_free_mib")
        com = h.get("commit_pct")
        d_gb = h.get("disk_d_free_gb")
        c_gb = h.get("disk_c_free_gb")
        if isinstance(ram, (int, float)):
            rams.append(int(ram))
        if isinstance(com, (int, float)):
            commits.append(float(com))
        if isinstance(d_gb, (int, float)):
            ds.append(float(d_gb))
        if isinstance(c_gb, (int, float)):
            cs.append(float(c_gb))

        ok_ram_b = isinstance(ram, (int, float)) and ram >= 9564
        ok_ram_d = isinstance(ram, (int, float)) and ram >= 13251
        ok_d = isinstance(d_gb, (int, float)) and d_gb >= 20.0
        ok_c = isinstance(com, (int, float)) and com < 92.0
        by_day[day]["ticks"] += 1
        if ok_ram_b:
            by_day[day]["ram_basil_ok"] += 1
        if ok_d:
            by_day[day]["disk_d_ok"] += 1
        if ok_ram_b and ok_d and ok_c:
            by_day[day]["basil_all_ok"] += 1
        if ok_ram_d and ok_d and ok_c:
            by_day[day]["dory_all_ok"] += 1
            dory_all_reasons[str(ex.get("reason") or ex.get("enabled"))] += 1
        exec_reasons[str(ex.get("reason"))] += 1

        ik = ik_by_tick_ts.get((ts[:16], r.get("tick")))
        pj = (ik or {}).get("parsed_json") or {}
        npu_rec = pj.get("npu_recommendation") or {}
        trace_rows.append(
            {
                "ts_utc": ts,
                "tick": r.get("tick"),
                "ram_free_mib": ram,
                "commit_pct": com,
                "disk_d_free_gb": d_gb,
                "disk_c_free_gb": c_gb,
                "npu_ram_budget_gib": nb.get("npu_ram_budget_gib"),
                "gpu_avail_mib": vr.get("available_mib"),
                "gpu_util_pct": pw.get("util_pct"),
                "gpu_power_capped": pw.get("power_capped"),
                "gpu_lease_count": vr.get("lease_count"),
                "npu_exec_reason": _redact(str(ex.get("reason"))) if ex.get("reason") is not None else None,
                "inky_decision": pj.get("decision"),
                "inky_npu_model": npu_rec.get("model"),
                "inky_npu_lane": npu_rec.get("work_lane"),
                "inky_fits_budget": npu_rec.get("fits_budget"),
            }
        )

    # Inky aggregate stats & host RAM agreement.
    ik_status = collections.Counter(str(r.get("status")) for r in ik_rows)
    ik_dec = collections.Counter(str((r.get("parsed_json") or {}).get("decision")) for r in ik_rows)
    ik_model = collections.Counter(
        str(((r.get("parsed_json") or {}).get("npu_recommendation") or {}).get("model")) for r in ik_rows
    )
    ik_lane = collections.Counter(
        str(((r.get("parsed_json") or {}).get("npu_recommendation") or {}).get("work_lane")) for r in ik_rows
    )
    ik_gpu = collections.Counter(
        str(((r.get("parsed_json") or {}).get("gpu_recommendation") or {}).get("action")) for r in ik_rows
    )
    lats = [float(r["latency_s"]) for r in ik_rows if isinstance(r.get("latency_s"), (int, float))]
    agree: collections.Counter[str] = collections.Counter()
    for r in ik_rows:
        pj = r.get("parsed_json") or {}
        dec = pj.get("decision")
        if dec is None:
            continue
        try:
            pu = json.loads(r.get("prompt_user") or "{}")
        except json.JSONDecodeError:
            continue
        fit_models = (pu.get("npu_ram_budget") or {}).get("fitting_npu_models") or []
        large_npu = (
            "dory-1.0-4b-npu",
            "basil-1b-npu",
            "hrm-text-1b-npu",
            "nanbeige-4.3-3b-npu",
            "huginn-0125-npu",
        )
        fits_1b = any(m.get("name") in large_npu for m in fit_models)
        agree[f"{dec}|{'ram_fits_1b_plus' if fits_1b else 'ram_blocked'}"] += 1

    trace_path = args.out_dir / "ag11_empirical_host_trace.jsonl"
    trace_bytes = ("\n".join(json.dumps(t, ensure_ascii=False) for t in trace_rows) + "\n").encode("utf-8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_path.write_bytes(trace_bytes)
    trace_sha = hashlib.sha256(trace_bytes).hexdigest()

    # Verify zero sensitive strings in exported JSONL.
    decoded = trace_bytes.decode("utf-8")
    if REDACT_PATH_RE.search(decoded) or SECRET_RE.search(decoded):
        raise RuntimeError("scrub_failed_on_exported_trace")

    def _stats(vals: list[int | float]) -> dict[str, Any]:
        if not vals:
            return {"min": None, "p50": None, "p95": None, "max": None}
        sv = sorted(vals)
        return {
            "min": sv[0],
            "p50": round(statistics.median(sv), 2),
            "p95": sv[int(0.95 * (len(sv) - 1))],
            "max": sv[-1],
        }

    audit: dict[str, Any] = {
        "schema": "datagoblin.agonist_11.empirical_host_trace_audit.v1",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "trace_path": "AgonistBench/reports/ag11_empirical_host_trace.jsonl",
        "trace_sha256": trace_sha,
        "trace_bytes": len(trace_bytes),
        "scrubbed": True,
        "heartbeats": {
            "valid_rows": len(hb_rows),
            "corrupt_lines_skipped": hb_bad,
            "first_ts_utc": hb_rows[0].get("ts_utc") if hb_rows else None,
            "last_ts_utc": hb_rows[-1].get("ts_utc") if hb_rows else None,
            "ram_free_mib": _stats(rams),
            "commit_pct": _stats(commits),
            "disk_d_free_gb": _stats(ds),
            "disk_c_free_gb": _stats(cs),
            "by_day": {d: dict(c) for d, c in sorted(by_day.items())},
            "top_executor_reasons": dict(exec_reasons.most_common(12)),
            "dory_all_ok_executor_reasons": dict(dory_all_reasons.most_common(10)),
        },
        "inky_decisions": {
            "valid_rows": len(ik_rows),
            "corrupt_lines_skipped": ik_bad,
            "first_ts_utc": ik_rows[0].get("ts_utc") if ik_rows else None,
            "last_ts_utc": ik_rows[-1].get("ts_utc") if ik_rows else None,
            "adapter_uri": ik_rows[0].get("adapter_uri") if ik_rows else None,
            "status_counts": dict(sorted(ik_status.items())),
            "decision_counts": dict(sorted(ik_dec.items())),
            "npu_model_counts": dict(sorted(ik_model.items())),
            "npu_lane_counts": dict(sorted(ik_lane.items())),
            "gpu_action_counts": dict(sorted(ik_gpu.items())),
            "decision_vs_host_ram": dict(sorted(agree.items())),
            "prompt_tokens_total": sum(int(r.get("prompt_tokens") or 0) for r in ik_rows),
            "completion_tokens_total": sum(int(r.get("completion_tokens") or 0) for r in ik_rows),
            "usd_total": round(sum(float(r.get("usd_delta") or 0.0) for r in ik_rows), 4),
            "latency_s": _stats(lats),
        },
        "npu_rollouts": {
            "valid_rows": len(npu_rows),
            "corrupt_lines_skipped": npu_bad,
            "states": dict(collections.Counter(str(r.get("state")) for r in npu_rows)),
            "models": dict(collections.Counter(str(r.get("model")) for r in npu_rows)),
        },
        "raw_stream_prompt_blobs_committed": False,
        "promoted_policy": None,
    }
    audit["audit_sha256"] = sha256_canonical(audit)
    (args.out_dir / "ag11_empirical_host_trace_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"EXPORT_OK rows={len(trace_rows)} bytes={len(trace_bytes)} sha={trace_sha[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
