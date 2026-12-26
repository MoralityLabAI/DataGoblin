"""AGONIST-08 100-second VRAMorama streaming check-in & two-way Inky advisory supervisor.

Every `--interval` seconds (default `100`):
  1. Queries live `vramorama leases --json` (and `power --json` fallback + `nvidia-smi` single read)
     with strict timeouts (`UNKNOWN` on timeout — never hangs, never crashes, never kills jobs).
  2. Captures separate host CPU/RAM/disk (`C:` vs `D:`) telemetry, computes the safe NPU RAM budget
     after reserving an OS/misc/browser/games buffer (default `8 GiB` = `8192 MiB`), and filters
     local NPU checkpoints in the Research Program Digest by estimated runtime RAM.
  3. Reads live model statuses (`inky_tinker_sft` status JSON, sanitized VRAMorama GPU leases,
     local AMD XDNA2 NPU listener probe on `127.0.0.1:52625`) plus `configs/research_program_digest.json`.
  4. Computes deterministic `AGONIST-07` routing recommendations locally.
  5. When `--ask-inky` is enabled, sends the sanitized VRAMorama JSON + NPU RAM budget + Research
     Program Digest + recent human inbox notes to the pinned Tinker Inky adapter and logs the exact
     prompt, raw reply, parsed instruction JSON, latency, tokens, and `usd_delta` to
     `inky_decisions.jsonl` (strictly `advisory_only=True`; never auto-executes commands).
  6. Reads pending routing instructions from `instructions_inbox.jsonl`, acknowledges them in
     `instructions_ack.jsonl`, and writes `heartbeat.jsonl` + atomic `latest_status.json`.
  7. Optional localhost-only (`127.0.0.1`) HTTP API: `GET /status` and `POST /instruct`.

All runtime state defaults to `D:\\tmp\\agonist_stream` (avoiding low-space `C:`).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import os
import re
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
from agonist_bench.npu_executor import (  # noqa: E402
    DEFAULT_EXEC_PORT,
    DEFAULT_OS_BUFFER_MIB,
    NpuBatchExecutor,
    can_execute_npu,
)
from agonist_bench.pockettl0n_digest import (  # noqa: E402
    DEFAULT_POCKETTL0N_DB,
    PocketTl0nDigestCache,
)

DEFAULT_STREAM_DIR = Path(os.environ.get("AGONIST_STREAM_DIR", r"D:\tmp\agonist_stream"))
DEFAULT_DIGEST_PATH = BENCH_ROOT / "configs" / "research_program_digest.json"
DEFAULT_INKY_URI = (
    "tinker://01a22109-555e-539e-a7ec-ed08408cb396:train:0/"
    "sampler_weights/agonist-v3-expdesign-raw-inky-r16-s20261225"
)
DEFAULT_TOK_DIR = Path(os.environ.get("INKY_TOK_DIR", r"D:\models\inkling-2-mini-data-ogre"))
DEFAULT_KEY_FILE = Path(
    os.environ.get("TINKER_KEY_FILE", str(Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"))
)
DEFAULT_INTERVAL_S = 100.0
DEFAULT_NPU_PORT = 52625
DEFAULT_NPU_OVERHEAD_FACTOR = 2.0

INKY_SYSTEM_PROMPT = (
    "You are the AgonistBench Multi-Pool Research Director (advisory only; never execute commands). "
    "Given live sanitized VRAMorama telemetry, free RAM minus the 8 GiB OS/misc/browser/games buffer "
    "(giving the safe NPU weight budget), active GPU leases, the Research Program Digest, and the "
    "read-only pocketTl0n `portfolio_graph_ptl02` tension counts (proposed_exp, conjecture, disputed, "
    "contradicts, reproduces, benchmarks — structured counts only, no raw prose), choose the single "
    "highest-value next action per pool (Storyworld rollouts, MAS games, post-train judgments, "
    "AGONIST-06b paraphrase adjudication, held-out eval, Distillfall, or IDLE). Favor lanes whose "
    "tracked repos carry high open tension while avoiding settled/falsified work. Respect all hard "
    "gates: NEVER recommend RL on un-adjudicated AGONIST-06 rewards, NEVER kill unrelated GPU leases, "
    "keep the 8 GiB OS RAM buffer, keep one exclusive NPU model, and route large writes to D: if "
    "C: < 20 GB. Output ONLY one raw valid JSON object with keys: "
    "decision ('DISPATCH'|'MONITOR'|'IDLE'), "
    "npu_recommendation ({model, work_lane, prompt_focus, est_ram_gib, fits_budget}), "
    "gpu_recommendation ({action, work_lane, note}), "
    "tinker_recommendation ({action, work_lane, note}), "
    "program_priority_rationale (concise 1-2 sentences referencing tension counts and resource state), "
    "hard_gate_checks ({rl_gate_respected, disk_c_ok, os_buffer_kept}), "
    "abstention_or_alert (null or string)."
)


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


def load_program_digest(digest_path: Path) -> tuple[dict[str, Any], str]:
    if not digest_path.is_file():
        return {"schema": "missing", "rollout_backlog": [], "local_npu_models": []}, ""
    raw = digest_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
        return (data if isinstance(data, dict) else {}), sha
    except json.JSONDecodeError:
        return {"schema": "invalid_json", "rollout_backlog": [], "local_npu_models": []}, sha


def compute_npu_ram_budget(
    ram: dict[str, Any],
    digest: dict[str, Any],
    os_buffer_mib_override: int | None = None,
) -> dict[str, Any]:
    os_buf = (
        int(os_buffer_mib_override)
        if os_buffer_mib_override is not None
        else int(digest.get("npu_os_buffer_mib") or DEFAULT_OS_BUFFER_MIB)
    )
    overhead = float(digest.get("npu_runtime_overhead_factor") or DEFAULT_NPU_OVERHEAD_FACTOR)
    ram_free = ram.get("ram_free_mib")
    if ram_free is None:
        budget_mib: int | None = None
        budget_gib: float | None = None
    else:
        budget_mib = max(0, int(ram_free) - os_buf)
        budget_gib = round(budget_mib / 1024.0, 2)

    fitting: list[dict[str, Any]] = []
    over_budget: list[dict[str, Any]] = []
    for m in digest.get("local_npu_models") or []:
        if not isinstance(m, dict) or "name" not in m or "disk_gib" not in m:
            continue
        disk_gib = float(m["disk_gib"])
        est_ram_gib = round(disk_gib * overhead, 2)
        entry = {
            "name": str(m["name"]),
            "disk_gib": disk_gib,
            "est_ram_gib": est_ram_gib,
            "role": str(m.get("role") or ""),
        }
        if budget_gib is not None and est_ram_gib <= budget_gib:
            fitting.append(entry)
        else:
            over_budget.append(entry)

    enforce_gib = int(budget_gib) if (budget_gib is not None and budget_gib >= 2.0) else 0
    return {
        "ram_free_mib": ram_free,
        "os_buffer_mib": os_buf,
        "os_buffer_gib": round(os_buf / 1024.0, 2),
        "npu_ram_budget_mib": budget_mib,
        "npu_ram_budget_gib": budget_gib,
        "overhead_factor": overhead,
        "fitting_npu_models": fitting,
        "over_budget_npu_models": over_budget,
        "vramorama_npu_guard_hint": (
            f"vramorama run --vram 512M --min-free-ram-gib {max(4, os_buf // 1024)} "
            f"--min-avail-commit-gib 8 --max-commit 92 --guard-ram 30 "
            f"--enforce-ram {enforce_gib}G --restart 3 -- <NPU_CMD>"
            if budget_gib is not None and enforce_gib >= 2
            else None
        ),
    }


def parse_inky_json(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    txt = raw_text.strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        obj = json.loads(txt)
        return (obj, True) if isinstance(obj, dict) else (None, False)
    except json.JSONDecodeError:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            return (obj, True) if isinstance(obj, dict) else (None, False)
        except json.JSONDecodeError:
            pass
    return None, False


def _load_tinker_key(key_file: Path) -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    if key_file.is_file():
        for line in key_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                os.environ["TINKER_API_KEY"] = s
                break
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY not found in env or default key file")


def _tinker_billing_usd(admin: Any) -> float | None:
    try:
        today = datetime.date.today()
        s0 = (today - datetime.timedelta(days=1)).isoformat()
        s1 = (today + datetime.timedelta(days=1)).isoformat()
        bill = admin.get_billing_usage(s0, s1).result(timeout=15)
        evs = getattr(bill, "data", []) or []
        return round(sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in evs), 6)
    except Exception:
        return None


def _recent_human_notes(stream_dir: Path, limit: int = 3) -> list[Any]:
    inbox = stream_dir / "instructions_inbox.jsonl"
    if not inbox.is_file():
        return []
    out: list[Any] = []
    for ln in inbox.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out[-limit:]


def _compact_graph_for_prompt(graph: dict[str, Any]) -> dict[str, Any]:
    if not graph.get("db_available"):
        return {"db_available": False, "reason": graph.get("reason")}
    meta = graph.get("metadata") or {}
    compact_repos = [
        {
            "repo": r["repo"],
            "cluster": r["cluster"],
            "lanes": r["lanes"],
            "prop": r["prop_exp"],
            "conj": r["conjecture"],
            "disp": r["disputed"],
            "fals": r["falsified"],
            "contra": r["contradicts"],
            "repro": r["reproduces"],
            "bench": r["benchmarks"],
            "tension": r["tension_score"],
        }
        for r in (graph.get("repos") or [])[:12]
    ]
    return {
        "db_available": True,
        "snapshot": str(meta.get("snapshot") or "")[:12],
        "repos_total": meta.get("repos_count"),
        "unique_tokens": meta.get("unique_bonsai_tokens"),
        "top_repos": compact_repos,
        "clusters": {
            k: {"prop": v["prop_exp"], "disp": v["disputed"], "contra": v["contradicts"], "tension": v["tension_score"]}
            for k, v in (graph.get("cluster_totals") or {}).items()
        },
    }


def _build_inky_prompt_payload(
    tick: int,
    ts: str,
    vr: dict[str, Any],
    smi: dict[str, Any],
    ram: dict[str, Any],
    disk: dict[str, float | None],
    npu_budget: dict[str, Any],
    npu_serving: bool,
    npu_port: int,
    digest: dict[str, Any],
    portfolio_graph: dict[str, Any],
    local_rec: dict[str, Any],
    human_notes: list[Any],
) -> dict[str, Any]:
    return {
        "tick": tick,
        "ts_utc": ts,
        "vramorama_summary": vr.get("leases_json"),
        "nvidia_smi": smi,
        "host_ram": ram,
        "host_disk_gb": disk,
        "npu_xdna2": {"port": npu_port, "serving": npu_serving, "exclusive_free": not npu_serving},
        "npu_ram_budget": npu_budget,
        "gpu_active_holders": vr.get("sanitized_holders") or [],
        "local_ag07_alerts": local_rec.get("alerts") or [],
        "research_program_digest": {
            "mission": digest.get("mission"),
            "hard_gates": digest.get("hard_gates"),
            "current_program_state": digest.get("current_program_state"),
            "rollout_backlog": digest.get("rollout_backlog"),
        },
        "portfolio_graph_ptl02": _compact_graph_for_prompt(portfolio_graph),
        "recent_human_notes": human_notes,
    }


class _InkyAdvisoryClient:
    def __init__(
        self,
        model_uri: str,
        tok_dir: Path,
        key_file: Path,
        max_tokens: int = 600,
    ) -> None:
        self.model_uri = model_uri
        self.tok_dir = tok_dir
        self.key_file = key_file
        self.max_tokens = max_tokens
        self._tok: Any | None = None
        self._client: Any | None = None
        self._admin: Any | None = None
        self._types: Any | None = None

    def _ensure_ready(self) -> None:
        if self._client is not None:
            return
        _load_tinker_key(self.key_file)
        import tinker
        from tinker import types
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(str(self.tok_dir), local_files_only=True)
        sc = tinker.ServiceClient()
        cli = sc.create_sampling_client(model_path=self.model_uri)
        self._client = cli.result(timeout=60) if hasattr(cli, "result") else cli
        self._admin = tinker.AdminClient()
        self._types = types

    def ask(
        self,
        tick: int,
        digest_sha: str,
        prompt_user_obj: dict[str, Any],
        timeout_s: float = 85.0,
    ) -> dict[str, Any]:
        ts = datetime.datetime.now(datetime.UTC).isoformat()
        prompt_user = json.dumps(prompt_user_obj, ensure_ascii=False)
        prompt_sha = hashlib.sha256((INKY_SYSTEM_PROMPT + "\n" + prompt_user).encode("utf-8")).hexdigest()
        t0 = time.perf_counter()
        try:
            self._ensure_ready()
            assert self._tok is not None and self._client is not None and self._types is not None
            usd_before = _tinker_billing_usd(self._admin)
            msgs = [
                {"role": "system", "content": INKY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_user},
            ]
            p_str = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p_ids = self._tok.encode(p_str, add_special_tokens=False)
            sp = self._types.SamplingParams(max_tokens=self.max_tokens, temperature=0.0)
            fut = self._client.sample(
                prompt=self._types.ModelInput.from_ints(p_ids),
                num_samples=1,
                sampling_params=sp,
            )
            res = fut.result(timeout=timeout_s)
            seqs = getattr(res, "sequences", None) or []
            out_ids = list(seqs[0].tokens) if seqs else []
            raw_reply = self._tok.decode(out_ids, skip_special_tokens=True).strip()
            parsed, parse_ok = parse_inky_json(raw_reply)
            usd_after = _tinker_billing_usd(self._admin)
            usd_delta = (
                round(usd_after - usd_before, 6)
                if (usd_before is not None and usd_after is not None)
                else None
            )
            return {
                "schema": "datagoblin.agonist_08.inky_decision.v1",
                "ts_utc": ts,
                "tick": tick,
                "adapter_uri": self.model_uri,
                "digest_sha256": digest_sha,
                "prompt_sha256": prompt_sha,
                "prompt_system": INKY_SYSTEM_PROMPT,
                "prompt_user": prompt_user,
                "raw_reply": raw_reply,
                "parsed_json": parsed,
                "parse_ok": parse_ok,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(out_ids),
                "latency_s": round(time.perf_counter() - t0, 3),
                "usd_delta": usd_delta,
                "advisory_only": True,
                "status": "ok",
            }
        except Exception as exc:
            return {
                "schema": "datagoblin.agonist_08.inky_decision.v1",
                "ts_utc": ts,
                "tick": tick,
                "adapter_uri": self.model_uri,
                "digest_sha256": digest_sha,
                "prompt_sha256": prompt_sha,
                "prompt_system": INKY_SYSTEM_PROMPT,
                "prompt_user": prompt_user,
                "raw_reply": "",
                "parsed_json": None,
                "parse_ok": False,
                "prompt_tokens": None,
                "completion_tokens": None,
                "latency_s": round(time.perf_counter() - t0, 3),
                "usd_delta": None,
                "advisory_only": True,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }


def _compact_inky_summary(rec: dict[str, Any] | None) -> dict[str, Any] | None:
    if not rec:
        return None
    return {
        "ts_utc": rec.get("ts_utc"),
        "tick": rec.get("tick"),
        "status": rec.get("status"),
        "parse_ok": rec.get("parse_ok"),
        "latency_s": rec.get("latency_s"),
        "prompt_tokens": rec.get("prompt_tokens"),
        "completion_tokens": rec.get("completion_tokens"),
        "usd_delta": rec.get("usd_delta"),
        "parsed_json": rec.get("parsed_json"),
        "error": rec.get("error"),
        "advisory_only": True,
    }


def _append_inky_decision(stream_dir: Path, rec: dict[str, Any]) -> None:
    log_path = stream_dir / "inky_decisions.jsonl"
    with log_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp = stream_dir / "latest_inky_decision.json.tmp"
    tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(stream_dir / "latest_inky_decision.json")


def _update_inky_pause(acked: list[dict[str, Any]], paused: bool) -> bool:
    for item in acked:
        inst = item.get("instruction")
        if isinstance(inst, dict) and inst.get("target") in ("inky_director", "all"):
            act = inst.get("action")
            if act == "pause_inky":
                paused = True
            elif act == "resume_inky":
                paused = False
    return paused


def collect_tick(
    stream_dir: Path,
    tick: int,
    interval_s: float,
    npu_port: int,
    *,
    digest_path: Path = DEFAULT_DIGEST_PATH,
    os_buffer_mib: int | None = None,
    ptl_cache: PocketTl0nDigestCache | None = None,
    inky_client: _InkyAdvisoryClient | None = None,
    inky_every: int = 1,
    inky_paused: bool = False,
    npu_executor: NpuBatchExecutor | None = None,
    npu_exec_port: int = DEFAULT_EXEC_PORT,
) -> tuple[dict[str, Any], bool]:
    stream_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.UTC).isoformat()
    vr = _query_vramorama()
    smi = _query_nvidia_smi()
    ram = _ram_status_mib()
    disk = _disk_status_gb()
    npu_busy_port = _probe_tcp_port(npu_port) or _probe_tcp_port(npu_exec_port)
    npu_running_ours = npu_executor is not None and npu_executor.is_running()
    npu_serving = npu_busy_port or npu_running_ours
    inky_sft = _read_model_status(stream_dir / "inky_sft_status.json")
    inbox_acks = _consume_inbox(stream_dir, stream_dir / "instructions_offset.txt")
    inky_paused = _update_inky_pause(inbox_acks, inky_paused)
    digest, digest_sha = load_program_digest(digest_path)
    tracked_repos = digest.get("pockettl0n_tracked_repos")
    portfolio_graph = (
        ptl_cache.get(tracked_repos if isinstance(tracked_repos, dict) else None)
        if ptl_cache is not None
        else {"db_available": False, "reason": "disabled", "repos": [], "cluster_totals": {}}
    )
    npu_budget = compute_npu_ram_budget(ram, digest, os_buffer_mib_override=os_buffer_mib)
    rec = _compute_recommendation(vr, smi, ram, disk, inky_sft, npu_serving)

    inky_decision: dict[str, Any] | None = None
    if inky_client is not None and not inky_paused and (tick == 1 or tick % max(1, inky_every) == 0):
        human_notes = _recent_human_notes(stream_dir, limit=3)
        user_payload = _build_inky_prompt_payload(
            tick,
            ts,
            vr,
            smi,
            ram,
            disk,
            npu_budget,
            npu_serving,
            npu_port,
            digest,
            portfolio_graph,
            rec,
            human_notes,
        )
        inky_decision = inky_client.ask(tick, digest_sha, user_payload)
        _append_inky_decision(stream_dir, inky_decision)
    elif inky_client is not None:
        prev = stream_dir / "latest_inky_decision.json"
        if prev.is_file():
            try:
                inky_decision = json.loads(prev.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                inky_decision = None

    npu_dispatch_note: dict[str, Any] | None = None
    if npu_executor is not None:
        parsed_ink = inky_decision.get("parsed_json") if isinstance(inky_decision, dict) else None
        ok_exec, why_exec, plan = can_execute_npu(
            parsed_ink,
            ram_free_mib=ram.get("ram_free_mib"),
            commit_pct=ram.get("commit_pct"),
            disk_d_free_gb=disk.get("disk_d_free_gb"),
            npu_busy=npu_serving,
            os_buffer_mib=int(npu_budget["os_buffer_mib"]),
            overhead_factor=float(npu_budget["overhead_factor"]),
            models_dir=npu_executor.models_dir,
        )
        dispatched = False
        if ok_exec:
            dispatched = npu_executor.maybe_dispatch(plan)
            why_exec = "dispatched" if dispatched else "busy_or_cooldown"
        npu_dispatch_note = {
            "enabled": True,
            "eligible": ok_exec,
            "dispatched": dispatched,
            "reason": why_exec,
            "executor": npu_executor.last_status,
        }
        exec_tmp = stream_dir / "latest_npu_executor.json.tmp"
        exec_tmp.write_text(json.dumps(npu_dispatch_note, indent=2) + "\n", encoding="utf-8", newline="\n")
        exec_tmp.replace(stream_dir / "latest_npu_executor.json")

    payload: dict[str, Any] = {
        "schema": "datagoblin.agonist_08.stream_heartbeat.v1",
        "ts_utc": ts,
        "tick": tick,
        "interval_s": interval_s,
        "vramorama": vr,
        "nvidia_smi": smi,
        "host": {**ram, **disk},
        "npu_ram_budget": npu_budget,
        "program_digest_sha256": digest_sha,
        "portfolio_graph_ptl02": portfolio_graph,
        "models": {
            "inky_tinker_sft": inky_sft,
            "gpu_active_holders": vr["sanitized_holders"],
            "npu_xdna2": {
                "ports_probed": [npu_port, npu_exec_port],
                "serving": npu_serving,
                "exclusive_free": not npu_serving,
            },
        },
        "routing": rec,
        "inky_paused": inky_paused,
        "latest_inky_decision": _compact_inky_summary(inky_decision),
        "npu_executor": npu_dispatch_note,
        "instructions_acked": inbox_acks,
    }
    hb = stream_dir / "heartbeat.jsonl"
    with hb.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload) + "\n")
    tmp = stream_dir / "latest_status.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(stream_dir / "latest_status.json")
    graph_tmp = stream_dir / "latest_portfolio_graph.json.tmp"
    graph_tmp.write_text(json.dumps(portfolio_graph, indent=2) + "\n", encoding="utf-8", newline="\n")
    graph_tmp.replace(stream_dir / "latest_portfolio_graph.json")
    return payload, inky_paused


def _start_loopback_server(stream_dir: Path, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/status":
                st_file = stream_dir / "latest_status.json"
                data = st_file.read_bytes() if st_file.is_file() else b'{"state":"initializing"}'
            elif self.path == "/inky":
                st_file = stream_dir / "latest_inky_decision.json"
                data = st_file.read_bytes() if st_file.is_file() else b'{"status":"none"}'
            elif self.path == "/graph":
                st_file = stream_dir / "latest_portfolio_graph.json"
                data = st_file.read_bytes() if st_file.is_file() else b'{"db_available":false}'
            elif self.path == "/npu":
                st_file = stream_dir / "latest_npu_executor.json"
                data = st_file.read_bytes() if st_file.is_file() else b'{"enabled":false}'
            else:
                self.send_response(404)
                self.end_headers()
                return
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
    ap.add_argument("--npu-exec-port", type=int, default=DEFAULT_EXEC_PORT)
    ap.add_argument("--execute-npu", action="store_true", help="Run allowlisted RAM-guarded NPU rollout batches")
    ap.add_argument("--npu-cooldown-s", type=float, default=120.0)
    ap.add_argument("--serve-port", type=int, default=0, help="Optional 127.0.0.1 HTTP port (0 disables)")
    ap.add_argument("--digest-path", type=Path, default=DEFAULT_DIGEST_PATH)
    ap.add_argument("--pockettl0n-db", type=Path, default=DEFAULT_POCKETTL0N_DB)
    ap.add_argument(
        "--os-buffer-gib",
        type=float,
        default=None,
        help="Override OS/misc/games free-RAM buffer in GiB (e.g. 6; env: AGONIST_OS_BUFFER_GIB)",
    )
    ap.add_argument("--os-buffer-mib", type=int, default=None, help="Override OS/misc/games RAM buffer MiB")
    ap.add_argument(
        "--ask-inky", action="store_true", help="Send sanitized status + digest to Tinker Inky every N ticks"
    )
    ap.add_argument("--inky-uri", type=str, default=DEFAULT_INKY_URI)
    ap.add_argument("--inky-tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    ap.add_argument("--inky-key-file", type=Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--inky-every", type=int, default=1, help="Query Inky every N ticks (1 = every check-in)")
    ap.add_argument("--inky-max-tokens", type=int, default=600)
    ap.add_argument("--max-ticks", type=int, default=0, help="0 = run until stopped")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    ptl_cache = PocketTl0nDigestCache(args.pockettl0n_db)
    npu_executor = (
        NpuBatchExecutor(
            args.stream_dir,
            exec_port=args.npu_exec_port,
            cooldown_s=args.npu_cooldown_s,
            ptl_db=args.pockettl0n_db,
        )
        if args.execute_npu
        else None
    )
    inky_client = (
        _InkyAdvisoryClient(
            model_uri=args.inky_uri,
            tok_dir=args.inky_tok_dir,
            key_file=args.inky_key_file,
            max_tokens=args.inky_max_tokens,
        )
        if args.ask_inky
        else None
    )

    srv = _start_loopback_server(args.stream_dir, args.serve_port) if args.serve_port > 0 else None
    if srv is not None:
        print(f"STREAM_HTTP=http://127.0.0.1:{args.serve_port} (/status, /inky, /graph, /npu, /instruct)", flush=True)

    resolved_os_buf_mib: int | None = args.os_buffer_mib
    if args.os_buffer_gib is not None:
        resolved_os_buf_mib = max(0, round(args.os_buffer_gib * 1024.0))
    elif resolved_os_buf_mib is None and (
        os.environ.get("AGONIST_OS_BUFFER_GIB") or os.environ.get("AGONIST_OS_BUFFER_MIB")
    ):
        resolved_os_buf_mib = DEFAULT_OS_BUFFER_MIB

    tick = 0
    inky_paused = False
    try:
        while True:
            tick += 1
            snap, inky_paused = collect_tick(
                args.stream_dir,
                tick,
                args.interval,
                args.npu_port,
                digest_path=args.digest_path,
                os_buffer_mib=resolved_os_buf_mib,
                ptl_cache=ptl_cache,
                inky_client=inky_client,
                inky_every=args.inky_every,
                inky_paused=inky_paused,
                npu_executor=npu_executor,
                npu_exec_port=args.npu_exec_port,
            )
            vr = snap["vramorama"]["leases_json"] or {}
            smi = snap["nvidia_smi"]
            sft = snap["models"]["inky_tinker_sft"]
            nb = snap["npu_ram_budget"]
            ink = snap.get("latest_inky_decision") or {}
            if ink:
                pj = ink.get("parsed_json") or {}
                npu_rec = pj.get("npu_recommendation") or {}
                ink_str = (
                    f"{ink.get('status')}(ok={ink.get('parse_ok')},"
                    f"{ink.get('latency_s')}s,usd={ink.get('usd_delta')},"
                    f"dec={pj.get('decision')},npu={npu_rec.get('model')}/{npu_rec.get('work_lane')})"
                )
            else:
                ink_str = "off"
            npu_ex = snap.get("npu_executor") or {}
            exec_str = (
                f"{npu_ex.get('reason')}/{((npu_ex.get('executor') or {}).get('state'))}"
                if npu_ex.get("enabled")
                else "off"
            )
            print(
                f"[tick={tick} {snap['ts_utc']}] "
                f"vram_avail={vr.get('available_mib', '?')}MiB "
                f"npu_budget={nb.get('npu_ram_budget_gib', '?')}GiB "
                f"gpu_util={smi.get('util_pct', '?')}% temp={smi.get('gpu_temp_c', '?')}C "
                f"C_free={snap['host']['disk_c_free_gb']}GB D_free={snap['host']['disk_d_free_gb']}GB "
                f"sft={sft.get('state')} npu_srv={snap['models']['npu_xdna2']['serving']} "
                f"exec={exec_str} inky={ink_str} alerts={snap['routing']['alerts']} "
                f"acked={len(snap['instructions_acked'])}",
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
