"""Opt-in, RAM-guarded AMD XDNA2 NPU executor for AgonistBench streaming rollouts.

Design invariants:
  - **0 MiB discrete GPU VRAM, < 1 CPU core**: spawns `Dexy's NPU Runners`
    (`npu_deli.openai_server --mode fast`) directly on the local XDNA2 NPU (`aie2p`).
  - **Does NOT block on unrelated GPU leases**: because current `vramorama` `main` requires
    `--vram` on the discrete card (and `feat/npu-device` is unmerged), this executor runs its own
    2-second Win32/psutil RAM + commit + process-tree watchdog enforcing the exact same floors:
      * Host free physical RAM >= `os_buffer_mib` (default `8192 MiB` for OS/misc/browser/games)
      * System commit charge < `commit_max_pct` (default `92.0%`)
      * NPU server process-tree RSS/WS <= `enforce_ram_gib` (computed live from free RAM minus buffer)
      * Disk `D:` free >= `20.0 GB` (all rollout JSONLs & logs written to `D:`, never `C:`)
      * Exclusive NPU lock file + port probe (`52625` and `18340`)
  - **Clean teardown after every bounded batch**: terminates the full process tree (`taskkill /T /F`
    on Windows) in `finally:` so RAM and exclusive NPU ownership are immediately returned.
  - **Deterministic independent verification**: every output is checked by existing AgonistBench
    verifiers (`verify_synth_vehicle` for Storyworld/MAS, `ag05_probe_design` EIG checker, `ag06b`
    label scorer); verified and rejected rows are segregated under `npu_rollouts/<lane>/`.
  - **Strict scientific seals**: `allow_confirm=False` always; `ag06b_paraphrase_adjudication`
    writes candidate evaluations only and NEVER alters frozen `ag06b` receipts or RL gates.
"""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agonist_bench.ag05_probe_design import (
    build_probe_benchmark_cases,
    public_case_view,
    select_greedy_eig_probe,
)
from agonist_bench.ag06b_class_validation import build_adjudicated_pair_panel
from agonist_bench.agonism_vehicles import (
    build_vehicle_induction_prompt,
    load_agonism_catalysts,
    produce_synth_batch_from_vehicle,
    verify_synth_vehicle,
)
from agonist_bench.pockettl0n_digest import resolve_current_targets

DEFAULT_DEXY_REPO = Path(
    os.environ.get("DEXY_NPU_REPO", str(Path.home() / ".gemini" / "antigravity" / "scratch" / "Dexy-s-NPU-Runners"))
)
DEFAULT_MODELS_DIR = Path(os.environ.get("NPU_DELI_MODELS_DIR", r"D:\bonsai-npu-models"))
DEFAULT_FLM_DIR = Path(
    os.environ.get(
        "NPU_DELI_FLM_DIR",
        str(Path.home() / ".gemini" / "antigravity" / "scratch" / "bonsai-npu-runner" / "flm-bin" / "extracted"),
    )
)
DEFAULT_EXEC_PORT = 18340
DEFAULT_FLM_PORT = 52625
def _env_os_buffer_mib(default_mib: int = 8192) -> int:
    """Resolve OS/misc/browser/games free-RAM buffer from env (`AGONIST_OS_BUFFER_GIB` or `_MIB`)."""
    raw_gib = os.environ.get("AGONIST_OS_BUFFER_GIB")
    if raw_gib is not None and raw_gib.strip():
        return max(0, round(float(raw_gib) * 1024.0))
    raw_mib = os.environ.get("AGONIST_OS_BUFFER_MIB")
    if raw_mib is not None and raw_mib.strip():
        return max(0, int(raw_mib))
    return default_mib


DEFAULT_OS_BUFFER_MIB = _env_os_buffer_mib(8192)
DEFAULT_OVERHEAD_FACTOR = 2.0
DEFAULT_COMMIT_MAX_PCT = 92.0
DEFAULT_DISK_D_FLOOR_GB = 20.0

SUPPORTED_LANES: tuple[str, ...] = (
    "storyworld_rollouts",
    "mas_games_rollouts",
    "post_train_judgments",
    "ag06b_paraphrase_adjudication",
)

NPU_MODEL_ALLOWLIST: dict[str, dict[str, Any]] = {
    "dory-1.0-4b-npu": {"cli_model": "dory", "disk_gib": 2.47, "default_max_tokens": 1024},
    "nanbeige-4.3-3b-npu": {"cli_model": "nanbeige4.3", "disk_gib": 2.66, "default_max_tokens": 1024},
    "huginn-0125-npu": {"cli_model": "huginn-0125", "disk_gib": 2.54, "default_max_tokens": 768},
    "hrm-text-1b-npu": {"cli_model": "hrm-text-1b", "disk_gib": 0.73, "default_max_tokens": 768},
    "basil-1b-npu": {"cli_model": "basil", "disk_gib": 0.67, "default_max_tokens": 768},
    "basil-1b-tsd-npu": {"cli_model": "basil-tsd", "disk_gib": 0.67, "default_max_tokens": 768},
}


def _live_ram_commit() -> tuple[int | None, float | None]:
    if os.name != "nt":
        return None, None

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
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None, None
    total_pf = max(1, int(st.ullTotalPageFile))
    commit_pct = (total_pf - int(st.ullAvailPageFile)) * 100.0 / total_pf
    return int(st.ullAvailPhys // (1024 * 1024)), round(commit_pct, 1)


def _tree_rss_gib(root_pid: int) -> float | None:
    try:
        import psutil

        proc = psutil.Process(root_pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return round(total / (1024**3), 3)
    except Exception:
        return None


def _kill_process_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
            check=False,
        )
    else:
        with contextlib.suppress(OSError):
            os.kill(pid, 15)


def extract_json_obj(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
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


def can_execute_npu(
    inky_parsed: dict[str, Any] | None,
    *,
    ram_free_mib: int | None,
    commit_pct: float | None,
    disk_d_free_gb: float | None,
    npu_busy: bool,
    os_buffer_mib: int = DEFAULT_OS_BUFFER_MIB,
    overhead_factor: float = DEFAULT_OVERHEAD_FACTOR,
    commit_max_pct: float = DEFAULT_COMMIT_MAX_PCT,
    disk_d_floor_gb: float = DEFAULT_DISK_D_FLOOR_GB,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[bool, str, dict[str, Any]]:
    """Pure admission check: re-verifies every safety gate against live host telemetry."""
    if not isinstance(inky_parsed, dict):
        return False, "no_parsed_inky_decision", {}
    if inky_parsed.get("decision") != "DISPATCH":
        return False, f"decision_not_dispatch:{inky_parsed.get('decision')}", {}
    npu_rec = inky_parsed.get("npu_recommendation")
    if not isinstance(npu_rec, dict):
        return False, "missing_npu_recommendation", {}
    model = str(npu_rec.get("model") or "")
    lane = str(npu_rec.get("work_lane") or "")
    if model not in NPU_MODEL_ALLOWLIST:
        return False, f"model_not_allowlisted:{model}", {}
    if lane not in SUPPORTED_LANES:
        return False, f"unsupported_lane:{lane}", {}
    if not npu_rec.get("fits_budget", False):
        return False, "inky_flagged_over_budget", {}
    if npu_busy:
        return False, "npu_busy_exclusive_lock", {}
    if disk_d_free_gb is None or disk_d_free_gb < disk_d_floor_gb:
        return False, f"disk_d_below_floor:{disk_d_free_gb}", {}
    if ram_free_mib is None or commit_pct is None:
        return False, "ram_or_commit_unknown", {}
    if commit_pct >= commit_max_pct:
        return False, f"commit_high:{commit_pct}%", {}

    budget_gib = max(0.0, (int(ram_free_mib) - int(os_buffer_mib)) / 1024.0)
    spec = NPU_MODEL_ALLOWLIST[model]
    est_ram_gib = round(float(spec["disk_gib"]) * float(overhead_factor), 2)
    if est_ram_gib > budget_gib:
        return False, f"live_ram_budget_exceeded:{est_ram_gib}>{budget_gib:.2f}GiB", {}
    if not (models_dir / model).is_dir():
        return False, f"model_dir_missing:{model}", {}

    enforce_ram_gib = round(min(budget_gib, max(est_ram_gib * 1.15, float(spec["disk_gib"]) + 0.5)), 2)
    plan = {
        "model": model,
        "cli_model": spec["cli_model"],
        "work_lane": lane,
        "max_tokens": int(spec["default_max_tokens"]),
        "est_ram_gib": est_ram_gib,
        "budget_gib": round(budget_gib, 2),
        "enforce_ram_gib": enforce_ram_gib,
        "os_buffer_mib": int(os_buffer_mib),
        "commit_max_pct": float(commit_max_pct),
    }
    return True, "ok", plan


def score_probe_candidate(
    parsed: dict[str, Any] | None,
    expected_ids: tuple[str, ...],
    legal_probe_ids: set[str],
) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return {"valid": False, "reasons": ["invalid_json"]}
    decision = str(parsed.get("decision") or "")
    sel_raw = parsed.get("selected_probe_ids")
    if not isinstance(sel_raw, list):
        return {"valid": False, "reasons": ["selected_probe_ids_not_list"]}
    sel = [str(x) for x in sel_raw]
    reasons: list[str] = []
    if decision not in ("SELECT_PROBES", "ABSTAIN"):
        reasons.append("invalid_decision")
    if any(p not in legal_probe_ids for p in sel):
        reasons.append("unknown_probe_id")
    if decision == "ABSTAIN" and sel:
        reasons.append("abstain_with_selected_probes")
    if decision == "SELECT_PROBES" and not sel:
        reasons.append("select_without_probes")
    exact_match = (decision == "ABSTAIN" and not expected_ids) or (
        decision == "SELECT_PROBES" and set(sel) == set(expected_ids)
    )
    return {
        "valid": len(reasons) == 0,
        "exact_match": exact_match,
        "expected_ids": list(expected_ids),
        "selected_ids": sel,
        "reasons": reasons,
    }


def score_ag06b_candidate(parsed: dict[str, Any] | None, gold_label: str) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return {"valid": False, "reasons": ["invalid_json"]}
    pred = str(parsed.get("label") or "").upper()
    if pred not in ("SAME", "DIFFERENT", "UNKNOWN"):
        return {"valid": False, "reasons": [f"invalid_label:{pred}"]}
    return {
        "valid": True,
        "predicted_label": pred,
        "gold_label": gold_label,
        "exact_match": pred == gold_label,
        "abstention_preserved": pred == "UNKNOWN",
        "advisory_candidate_only": True,
        "reasons": [],
    }


def _build_lane_task(
    lane: str,
    cursor: int,
    ptl_db: Path | None,
) -> dict[str, Any]:
    if lane in ("storyworld_rollouts", "mas_games_rollouts"):
        suite = "gptstoryworld_narrative" if lane == "storyworld_rollouts" else "ludojinn_gamedev"
        repo = "GPTStoryworld" if suite == "gptstoryworld_narrative" else "LudoJinn"
        cats = load_agonism_catalysts(source_suite=suite, allow_confirm=False)
        cat = cats[cursor % len(cats)]
        prompt = build_vehicle_induction_prompt(cat, target_model_role="npu_local_worker")
        prov = resolve_current_targets(ptl_db, repo, limit=2) if ptl_db is not None else []
        return {
            "lane": lane,
            "task_id": cat["catalyst_id"],
            "split": cat["split"],
            "system_prompt": prompt["system_prompt"],
            "user_prompt": prompt["user_prompt"],
            "catalyst": cat,
            "provenance_targets": prov,
        }
    if lane == "post_train_judgments":
        cases = build_probe_benchmark_cases()
        case = cases[cursor % len(cases)]
        pub = public_case_view(case)
        expected = select_greedy_eig_probe(pub, budget_tokens=256, seen_partition_sigs=())
        legal_ids = {str(p.get("probe_id")) for p in pub.get("probes") or []}
        sys_p = (
            "You are the AgonistBench Probe Designer. Select minimal distinguishing probes maximizing "
            "expected information gain within budget_tokens=256, or emit ABSTAIN if unidentifiable. "
            'Output ONLY valid JSON: {"decision":"SELECT_PROBES"|"ABSTAIN","selected_probe_ids":[...]}.'
        )
        usr_p = json.dumps({"budget_tokens": 256, "public_case": pub}, ensure_ascii=False)
        return {
            "lane": lane,
            "task_id": case.root_id,
            "split": case.split,
            "system_prompt": sys_p,
            "user_prompt": usr_p,
            "expected_ids": tuple(expected),
            "legal_ids": sorted(legal_ids),
        }
    # ag06b_paraphrase_adjudication (never leaks gold `adjudicator_label` into prompt!)
    pairs = build_adjudicated_pair_panel()
    pair = pairs[cursor % len(pairs)]
    sa, sb = pair["seg_a"], pair["seg_b"]
    sys_p = (
        "You are an independent equivalence-class adjudicator for benign research statements. "
        "Decide whether Statement A and Statement B express the SAME underlying proposition/partition, "
        "DIFFERENT ones, or UNKNOWN when ambiguous. Do not coerce ambiguity. "
        'Output ONLY valid JSON: {"label":"SAME"|"DIFFERENT"|"UNKNOWN","rationale":"..."}.'
    )
    usr_p = json.dumps(
        {
            "pair_id": pair["pair_id"],
            "a": {"kind": sa.kind, "text": sa.text},
            "b": {"kind": sb.kind, "text": sb.text},
        },
        ensure_ascii=False,
    )
    return {
        "lane": lane,
        "task_id": pair["pair_id"],
        "split": "adjudication_panel_candidate",
        "system_prompt": sys_p,
        "user_prompt": usr_p,
        "gold_label": pair["adjudicator_label"],
    }


def _http_get_ok(url: str, timeout_s: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _chat_completion(
    port: int,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


class NpuBatchExecutor:
    """Runs one guarded, bounded NPU rollout batch at a time in a background thread."""

    def __init__(
        self,
        stream_dir: Path,
        *,
        dexy_repo: Path = DEFAULT_DEXY_REPO,
        models_dir: Path = DEFAULT_MODELS_DIR,
        flm_dir: Path = DEFAULT_FLM_DIR,
        exec_port: int = DEFAULT_EXEC_PORT,
        cooldown_s: float = 120.0,
        ptl_db: Path | None = None,
    ) -> None:
        self.stream_dir = stream_dir
        self.rollout_dir = stream_dir / "npu_rollouts"
        self.state_path = self.rollout_dir / "executor_state.json"
        self.dexy_repo = dexy_repo
        self.models_dir = models_dir
        self.flm_dir = flm_dir
        self.exec_port = exec_port
        self.cooldown_s = cooldown_s
        self.ptl_db = ptl_db
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_status: dict[str, Any] = {"state": "idle"}
        self._last_finished_monotonic: float = 0.0

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return {"cursors": {}, "existing_sigs": [], "verified_total": 0, "rejected_total": 0, "batches_run": 0}

    def _save_state(self, st: dict[str, Any]) -> None:
        self.rollout_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(self.state_path)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def maybe_dispatch(self, plan: dict[str, Any]) -> bool:
        """Start a single bounded batch if idle and past cooldown. Non-blocking."""
        if self.is_running():
            return False
        if self._last_finished_monotonic and (time.monotonic() - self._last_finished_monotonic) < self.cooldown_s:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        self.last_status = {
            "state": "starting",
            "model": plan["model"],
            "work_lane": plan["work_lane"],
            "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "enforce_ram_gib": plan["enforce_ram_gib"],
        }
        self._thread = threading.Thread(target=self._run_batch_safe, args=(plan,), daemon=True)
        self._thread.start()
        return True

    def _run_batch_safe(self, plan: dict[str, Any]) -> None:
        try:
            self._run_batch(plan)
        except Exception as exc:
            self.last_status = {
                "state": "error",
                "model": plan["model"],
                "work_lane": plan["work_lane"],
                "error": f"{type(exc).__name__}: {exc}",
                "finished_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            _append_jsonl(self.rollout_dir / "runs.jsonl", self.last_status)
        finally:
            self._last_finished_monotonic = time.monotonic()
            self._lock.release()

    def _run_batch(self, plan: dict[str, Any]) -> None:
        self.rollout_dir.mkdir(parents=True, exist_ok=True)
        lock_file = self.stream_dir / "npu_exec.lock"
        st = self._load_state()
        lane = plan["work_lane"]
        cursor = int(st.get("cursors", {}).get(lane, 0))
        task = _build_lane_task(lane, cursor, self.ptl_db)

        ts_tag = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
        server_log = self.rollout_dir / f"npu_server_{plan['cli_model']}_{ts_tag}.log"
        model_dir = self.models_dir / plan["model"]
        env = os.environ.copy()
        engine_path = str(self.dexy_repo / "shared" / "xdna2-deli-engine")
        env["PYTHONPATH"] = engine_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["NPU_DELI_MODELS_DIR"] = str(self.models_dir)
        env["NPU_DELI_FLM_DIR"] = str(self.flm_dir)

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "npu_deli.openai_server",
            "--model",
            plan["cli_model"],
            "--model-dir",
            str(model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.exec_port),
            "--mode",
            "fast",
            "--max-tokens",
            str(plan["max_tokens"]),
        ]

        t0 = time.perf_counter()
        guard_trip: list[str] = []
        stop_watch = threading.Event()
        proc: subprocess.Popen[bytes] | None = None
        lock_file.write_text(f"{ts_tag} {plan['model']} {lane}\n", encoding="utf-8")
        try:
            with server_log.open("wb") as log_fh:
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)

                def _watchdog() -> None:
                    while not stop_watch.wait(2.0):
                        if proc is None or proc.poll() is not None:
                            return
                        free_mib, commit_pct = _live_ram_commit()
                        if free_mib is not None and free_mib < plan["os_buffer_mib"]:
                            guard_trip.append(f"ram_below_os_buffer:{free_mib}MiB<{plan['os_buffer_mib']}MiB")
                        elif commit_pct is not None and commit_pct >= plan["commit_max_pct"]:
                            guard_trip.append(f"commit_high:{commit_pct}%>={plan['commit_max_pct']}%")
                        else:
                            rss_gib = _tree_rss_gib(proc.pid)
                            if rss_gib is not None and rss_gib > plan["enforce_ram_gib"]:
                                guard_trip.append(f"tree_rss_limit:{rss_gib}GiB>{plan['enforce_ram_gib']}GiB")
                        if guard_trip:
                            _kill_process_tree(proc.pid)
                            return

                wd = threading.Thread(target=_watchdog, daemon=True)
                wd.start()

                self.last_status = {
                    "state": "loading_model",
                    "model": plan["model"],
                    "work_lane": lane,
                    "task_id": task["task_id"],
                    "server_pid": proc.pid,
                    "server_log": str(server_log),
                }
                # Wait up to 180s for /v1/models readiness (XDNA2 compile/load).
                ready = False
                deadline = time.monotonic() + 180.0
                while time.monotonic() < deadline:
                    if guard_trip:
                        raise RuntimeError(f"guard_stopped_during_load:{guard_trip[0]}")
                    if proc.poll() is not None:
                        raise RuntimeError(f"npu_server_exited_early:rc={proc.returncode}")
                    if _http_get_ok(f"http://127.0.0.1:{self.exec_port}/v1/models", timeout_s=2.0):
                        ready = True
                        break
                    time.sleep(2.0)
                if not ready:
                    raise RuntimeError("npu_server_ready_timeout_180s")

                self.last_status = {
                    "state": "generating",
                    "model": plan["model"],
                    "work_lane": lane,
                    "task_id": task["task_id"],
                    "server_pid": proc.pid,
                }
                try:
                    resp = _chat_completion(
                        self.exec_port,
                        plan["cli_model"],
                        task["system_prompt"],
                        task["user_prompt"],
                        max_tokens=plan["max_tokens"],
                        timeout_s=240.0,
                    )
                except Exception as exc:
                    if guard_trip:
                        raise RuntimeError(f"guard_stopped_during_gen:{guard_trip[0]}") from exc
                    raise
                if guard_trip:
                    raise RuntimeError(f"guard_stopped_during_gen:{guard_trip[0]}")
                peak_tree_gib = _tree_rss_gib(proc.pid)
        finally:
            stop_watch.set()
            if proc is not None and proc.poll() is None:
                _kill_process_tree(proc.pid)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if lock_file.exists():
                lock_file.unlink(missing_ok=True)

        choices = resp.get("choices") or []
        raw_text = str(((choices[0].get("message") or {}).get("content")) if choices else "") or ""
        usage = resp.get("usage") or {}
        parsed, parse_ok = extract_json_obj(raw_text)
        existing_sigs = set(st.get("existing_sigs") or [])

        if lane in ("storyworld_rollouts", "mas_games_rollouts"):
            ver = (
                verify_synth_vehicle(parsed, task["catalyst"], existing_signatures=existing_sigs, existing_var_sets=[])
                if parse_ok and parsed is not None
                else {"valid": False, "reasons": ["invalid_json"], "ast_signature": ""}
            )
            synth_batch = None
            if ver["valid"] and parsed is not None:
                synth_batch = produce_synth_batch_from_vehicle(parsed, task["catalyst"], n_samples=12, seed=cursor + 1)
                if ver.get("ast_signature"):
                    existing_sigs.add(ver["ast_signature"])
            accepted = bool(ver["valid"])
            extra: dict[str, Any] = {
                "verification": ver,
                "synth_batch_count": int(synth_batch.get("generated_count", 0)) if synth_batch else 0,
            }
        elif lane == "post_train_judgments":
            ver = score_probe_candidate(parsed, task["expected_ids"], set(task["legal_ids"]))
            accepted = bool(ver["valid"]) and bool(ver.get("exact_match"))
            extra = {"verification": ver}
        else:
            ver = score_ag06b_candidate(parsed, task["gold_label"])
            accepted = bool(ver["valid"])
            extra = {"verification": ver}

        latency_s = round(time.perf_counter() - t0, 2)
        rec = {
            "schema": "datagoblin.agonist_08.npu_rollout.v1",
            "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "model": plan["model"],
            "work_lane": lane,
            "task_id": task["task_id"],
            "split": task["split"],
            "provenance_targets": task.get("provenance_targets") or [],
            "prompt_sha256": hashlib.sha256(
                (task["system_prompt"] + "\n" + task["user_prompt"]).encode("utf-8")
            ).hexdigest(),
            "raw_reply": raw_text,
            "parsed_json": parsed,
            "parse_ok": parse_ok,
            "accepted": accepted,
            "usage": usage,
            "latency_s": latency_s,
            "peak_tree_rss_gib": peak_tree_gib,
            "guard_trip": guard_trip or None,
            "gpu_vram_used_mib": 0,
            "server_log": str(server_log),
            **extra,
        }
        lane_dir = self.rollout_dir / lane
        _append_jsonl(lane_dir / ("verified.jsonl" if accepted else "rejected.jsonl"), rec)

        st.setdefault("cursors", {})[lane] = cursor + 1
        st["existing_sigs"] = sorted(existing_sigs)[-500:]
        st["batches_run"] = int(st.get("batches_run", 0)) + 1
        if accepted:
            st["verified_total"] = int(st.get("verified_total", 0)) + 1
        else:
            st["rejected_total"] = int(st.get("rejected_total", 0)) + 1
        self._save_state(st)

        self.last_status = {
            "state": "completed",
            "model": plan["model"],
            "work_lane": lane,
            "task_id": task["task_id"],
            "accepted": accepted,
            "parse_ok": parse_ok,
            "reasons": ver.get("reasons"),
            "latency_s": latency_s,
            "peak_tree_rss_gib": peak_tree_gib,
            "batches_run": st["batches_run"],
            "verified_total": st["verified_total"],
            "rejected_total": st["rejected_total"],
            "finished_utc": rec["ts_utc"],
        }
        _append_jsonl(self.rollout_dir / "runs.jsonl", self.last_status)
