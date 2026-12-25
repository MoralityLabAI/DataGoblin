"""AGONIST-08 100-second VRAMorama streaming check-in & two-way instruction supervisor.

Every `--interval` seconds (default `100`):
  1. Queries live `vramorama leases --json` (and `power --json` fallback + `nvidia-smi` single read)
     with strict timeouts (`UNKNOWN` on timeout — never hangs, never crashes, never kills jobs).
  2. Captures separate host CPU/RAM/disk (`C:` vs `D:`) telemetry and highlights disk-floor breaches.
  3. Reads live model statuses (`inky_tinker_sft` status JSON, sanitized VRAMorama GPU leases,
     local AMD XDNA2 NPU listener probe on `127.0.0.1:52625`).
  4. Computes an `AGONIST-07` routing recommendation (what to prompt which pool/model, or `IDLE`).
  5. Reads pending routing instructions from `instructions_inbox.jsonl`, acknowledges them in
     `instructions_ack.jsonl`, and writes `heartbeat.jsonl` + atomic `latest_status.json`.
  6. Optional localhost-only (`127.0.0.1`) HTTP API: `GET /status` and `POST /instruct`.

All runtime state defaults to `D:\\tmp\\agonist_stream` (avoiding low-space `C:`).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag07_vramorama_adapter import (  # noqa: E402
    DEFAULT_DISK_FLOOR_GB,
    DEFAULT_VRAM_HEADROOM_MIB,
    parse_vramorama_leases_json,
    parse_vramorama_power_json,
)

DEFAULT_STREAM_DIR = Path(os.environ.get("AGONIST_STREAM_DIR", r"D:\tmp\agonist_stream"))
DEFAULT_INTERVAL_S = 100.0
DEFAULT_NPU_PORT = 52625


def _ram_status_mib() -> dict[str, Any]:
    """Instant Windows/cross-platform RAM check without external dependencies."""
    if os.name == "nt":
        class _MemStat(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MemStat()
        st.dwLength = ctypes.sizeof(_MemStat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total_pf = max(1, st.ullTotalPageFile)
            commit_pct = round((total_pf - st.ullAvailPageFile) * 100.0 / total_pf, 1)
            return {
                "ram_total_mib": int(st.ullTotalPhys // (1024 * 1024)),
                "ram_free_mib": int(st.ullAvailPhys // (1024 * 1024)),
                "ram_load_pct": int(st.dwMemoryLoad),
                "commit_pct": commit_pct,
            }
    return {"ram_total_mib": None, "ram_free_mib": None, "ram_load_pct": None, "commit_pct": None}


def _disk_status_gb() -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for label, path in (("disk_c_free_gb", "C:\\"), ("disk_d_free_gb", "D:\\")):
        if os.path.exists(path):
            u = shutil.disk_usage(path)
            out[label] = round(u.free / 1e9, 2)
        else:
            out[label] = None
    return out


def _probe_tcp_port(port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _query_nvidia_smi(timeout_s: float = 6.0) -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free,power.draw,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 7:
                return {
                    "name": parts[0],
                    "memory_total_mib": int(float(parts[1])),
                    "memory_used_mib": int(float(parts[2])),
                    "memory_free_mib": int(float(parts[3])),
                    "power_draw_w": float(parts[4]),
                    "gpu_temp_c": float(parts[5]),
                    "util_pct": int(float(parts[6])),
                }
    except (subprocess.TimeoutExpired, OSError, ValueError):
        pass
    return {"error": "unavailable_or_timeout"}


def _query_vramorama(timeout_s: float = 20.0) -> dict[str, Any]:
    out: dict[str, Any] = {"leases_json": None, "power_json": None, "errors": [], "sanitized_holders": []}
    try:
        p = subprocess.run(
            ["vramorama", "leases", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            raw = json.loads(p.stdout)
            out["leases_json"] = parse_vramorama_leases_json(raw)
            out["power_json"] = out["leases_json"].get("power") or None
            # Strip full command lines/local usernames from heartbeat summaries!
            for lease in raw.get("leases") or []:
                if isinstance(lease, dict):
                    out["sanitized_holders"].append(
                        {
                            "id": lease.get("id"),
                            "owner": lease.get("owner"),
                            "state": lease.get("state"),
                            "vram_mib": lease.get("vram_mib"),
                            "using_mib": lease.get("using_mib"),
                            "reservation": lease.get("reservation"),
                        }
                    )
        else:
            out["errors"].append(f"leases:rc={p.returncode}")
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, ValueError) as exc:
        out["errors"].append(f"leases:{type(exc).__name__}")

    if out["power_json"] is None:
        try:
            p2 = subprocess.run(
                ["vramorama", "power", "--json"],
                capture_output=True,
                text=True,
                timeout=min(8.0, timeout_s),
                check=False,
            )
            if p2.returncode == 0 and p2.stdout.strip():
                raw_p = json.loads(p2.stdout)
                if isinstance(raw_p, list):
                    raw_p = raw_p[0] if raw_p else None
                if isinstance(raw_p, dict):
                    out["power_json"] = parse_vramorama_power_json(raw_p)
            else:
                out["errors"].append(f"power:rc={p2.returncode}")
        except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, ValueError) as exc:
            out["errors"].append(f"power:{type(exc).__name__}")
    return out


def _read_model_status(status_path: Path) -> dict[str, Any]:
    if not status_path.is_file():
        return {"state": "not_started"}
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"state": "unreadable", "error": type(exc).__name__}


def _consume_inbox(stream_dir: Path, ack_offset_path: Path) -> list[dict[str, Any]]:
    inbox = stream_dir / "instructions_inbox.jsonl"
    ack_log = stream_dir / "instructions_ack.jsonl"
    if not inbox.is_file():
        return []
    processed_count = 0
    if ack_offset_path.is_file():
        try:
            processed_count = int(ack_offset_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            processed_count = 0
    lines = [ln for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    new_items: list[dict[str, Any]] = []
    ts = datetime.datetime.now(datetime.UTC).isoformat()
    for idx in range(processed_count, len(lines)):
        try:
            msg = json.loads(lines[idx])
        except json.JSONDecodeError:
            msg = {"raw": lines[idx], "parse_error": True}
        ack = {"ack_ts_utc": ts, "inbox_index": idx, "instruction": msg, "status": "received"}
        new_items.append(ack)
        with ack_log.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(ack) + "\n")
    ack_offset_path.write_text(str(len(lines)), encoding="utf-8")
    return new_items


def _compute_recommendation(
    vr: dict[str, Any],
    smi: dict[str, Any],
    ram: dict[str, Any],
    disk: dict[str, float | None],
    inky_sft: dict[str, Any],
    npu_serving: bool,
) -> dict[str, Any]:
    alerts: list[str] = []
    actions: list[dict[str, str]] = []

    c_free = disk.get("disk_c_free_gb")
    if c_free is not None and c_free < DEFAULT_DISK_FLOOR_GB:
        alerts.append(f"disk_c_below_floor:{c_free}GB<{DEFAULT_DISK_FLOOR_GB}GB_route_writes_to_D")

    leases = vr.get("leases_json")
    power = vr.get("power_json") or {}
    if leases is None:
        alerts.append("vramorama_leases_unknown")
    elif power.get("power_capped") is True:
        alerts.append("gpu_power_capped_hold_gpu")
    elif leases.get("spill_mib", 0) and leases["spill_mib"] > 0:
        alerts.append(f"gpu_spill_detected:{leases['spill_mib']}MiB")
    else:
        avail = int(leases.get("available_mib") or 0)
        util = int(smi.get("util_pct") or power.get("util_pct") or 0)
        if avail >= 4096 and util < 85:
            actions.append(
                {
                    "pool": "gpu",
                    "target": "dataorc_or_eval",
                    "action": f"eligible_gpu_slot:{avail}MiB_avail_headroom_{DEFAULT_VRAM_HEADROOM_MIB}",
                }
            )
        else:
            alerts.append(f"gpu_busy_or_tight:{avail}MiB_avail_{util}pct_util")

    commit = ram.get("commit_pct")
    if commit is not None and commit >= 92.0:
        alerts.append(f"commit_charge_high:{commit}pct")

    sft_state = str(inky_sft.get("state") or "not_started")
    if sft_state == "running":
        actions.append(
            {
                "pool": "tinker_remote_free",
                "target": "inky_agonist_v3",
                "action": f"monitor_sft_step_{inky_sft.get('step', '?')}/{inky_sft.get('total_steps', '?')}",
            }
        )
    elif sft_state == "completed":
        actions.append(
            {
                "pool": "tinker_remote_free",
                "target": "inky_agonist_v3",
                "action": "ready_for_heldout_eval_prompt",
            }
        )

    if npu_serving:
        actions.append(
            {"pool": "npu", "target": "xdna2_flm_server", "action": "npu_busy_exclusive_lease_respect"}
        )
    else:
        actions.append(
            {
                "pool": "npu",
                "target": "xdna2_idle",
                "action": "eligible_0vram_teacher_or_basil_prompt",
            }
        )

    decision = "IDLE" if not actions else "DISPATCH_OR_MONITOR"
    return {"decision": decision, "alerts": alerts, "recommended_actions": actions}


def collect_tick(
    stream_dir: Path,
    tick: int,
    interval_s: float,
    npu_port: int,
) -> dict[str, Any]:
    stream_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.UTC).isoformat()
    vr = _query_vramorama()
    smi = _query_nvidia_smi()
    ram = _ram_status_mib()
    disk = _disk_status_gb()
    npu_serving = _probe_tcp_port(npu_port)
    inky_sft = _read_model_status(stream_dir / "inky_sft_status.json")
    inbox_acks = _consume_inbox(stream_dir, stream_dir / "instructions_offset.txt")
    rec = _compute_recommendation(vr, smi, ram, disk, inky_sft, npu_serving)

    payload: dict[str, Any] = {
        "schema": "datagoblin.agonist_08.stream_heartbeat.v1",
        "ts_utc": ts,
        "tick": tick,
        "interval_s": interval_s,
        "vramorama": vr,
        "nvidia_smi": smi,
        "host": {**ram, **disk},
        "models": {
            "inky_tinker_sft": inky_sft,
            "gpu_active_holders": vr["sanitized_holders"],
            "npu_xdna2": {"port": npu_port, "serving": npu_serving, "exclusive_free": not npu_serving},
        },
        "routing": rec,
        "instructions_acked": inbox_acks,
    }
    hb = stream_dir / "heartbeat.jsonl"
    with hb.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload) + "\n")
    tmp = stream_dir / "latest_status.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(stream_dir / "latest_status.json")
    return payload


def _start_loopback_server(stream_dir: Path, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path != "/status":
                self.send_response(404)
                self.end_headers()
                return
            st_file = stream_dir / "latest_status.json"
            data = st_file.read_bytes() if st_file.is_file() else b'{"state":"initializing"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            if self.path != "/instruct":
                self.send_response(404)
                self.end_headers()
                return
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln).decode("utf-8", errors="replace")
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"invalid_json"}')
                return
            inbox = stream_dir / "instructions_inbox.jsonl"
            with inbox.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(obj) + "\n")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"queued":true}')

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-dir", type=Path, default=DEFAULT_STREAM_DIR)
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S)
    ap.add_argument("--npu-port", type=int, default=DEFAULT_NPU_PORT)
    ap.add_argument("--serve-port", type=int, default=0, help="Optional 127.0.0.1 HTTP port (0 disables)")
    ap.add_argument("--max-ticks", type=int, default=0, help="0 = run until stopped")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    srv = _start_loopback_server(args.stream_dir, args.serve_port) if args.serve_port > 0 else None
    if srv is not None:
        print(f"STREAM_HTTP=http://127.0.0.1:{args.serve_port} (/status, /instruct)", flush=True)

    tick = 0
    try:
        while True:
            tick += 1
            snap = collect_tick(args.stream_dir, tick, args.interval, args.npu_port)
            vr = snap["vramorama"]["leases_json"] or {}
            smi = snap["nvidia_smi"]
            sft = snap["models"]["inky_tinker_sft"]
            print(
                f"[tick={tick} {snap['ts_utc']}] "
                f"vram_avail={vr.get('available_mib', '?')}MiB "
                f"gpu_util={smi.get('util_pct', '?')}% temp={smi.get('gpu_temp_c', '?')}C "
                f"C_free={snap['host']['disk_c_free_gb']}GB D_free={snap['host']['disk_d_free_gb']}GB "
                f"sft={sft.get('state')} step={sft.get('step', '-')}/{sft.get('total_steps', '-')} "
                f"loss={sft.get('loss', '-')} npu_srv={snap['models']['npu_xdna2']['serving']} "
                f"alerts={snap['routing']['alerts']} acked={len(snap['instructions_acked'])}",
                flush=True,
            )
            if args.once or (args.max_ticks > 0 and tick >= args.max_ticks):
                break
            time.sleep(args.interval)
    finally:
        if srv is not None:
            srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
