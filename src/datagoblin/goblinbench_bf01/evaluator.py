"""Matched-root GB-BF-01 evaluator for Skill Factory, Floodgates, Oracle Regret, and Local Models.

Preserves all original GoblinBench evaluators (`HybridTRMLDT@db5aef5` and `@6a50a93`) untouched
and compares original vs compact observations on the exact same task roots.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from datagoblin.skill_factory import (
    FLOODGATES_MODULE,
    FLOODGATES_REVISION,
    HYBRID_REVISION,
    MAX_TURNS,
    MODULE,
    SESSION_SECONDS,
    checked_checkout,
    digest,
    read_stream,
    receive,
    remaining,
    verify_episode,
)

from . import SCHEMA, implementation_digest
from .budget import BudgetSpec, OutputBudgetController, extract_budget_safe_json
from .serialization import (
    PersistentResearchStateBF01,
    measure_compression_loss,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_evaluator_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        ATEN_CPU_CAPABILITY="default",
        MKL_CBWR="COMPATIBLE",
        ONEDNN_MAX_CPU_ISA="SSE41",
    )
    return env


class LocalLlamaClient:
    """Bounded CPU-only local llama-server client with exact `/tokenize` and `/completion` accounting."""

    def __init__(
        self,
        *,
        llama_bin: Path,
        gguf_path: Path,
        model_label: str,
        protocol: str = "chat-completions",
        ctx_size: int = 2048,
        threads: int = 8,
        extra_args: list[str] | None = None,
        startup_timeout: float = 90.0,
    ) -> None:
        self.llama_bin = llama_bin
        self.gguf_path = gguf_path
        self.model_label = model_label
        self.protocol = protocol
        self.ctx_size = ctx_size
        self.threads = threads
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        cmd = [
            str(llama_bin),
            "-m",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--alias",
            model_label,
            "--ctx-size",
            str(ctx_size),
            "--threads",
            str(threads),
            "-ngl",
            "0",
            "--parallel",
            "1",
            "--seed",
            "0",
            "--no-warmup",
        ]
        if protocol == "chat-completions":
            cmd.append("--jinja")
        if extra_args:
            cmd.extend(extra_args)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"llama-server exited ({self.proc.returncode}): {err[-800:]}")
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=1.5) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.4)
        self.close()
        raise TimeoutError(f"llama-server startup timeout ({startup_timeout}s) for {model_label}")

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.proc.stderr is not None:
            self.proc.stderr.close()

    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(1.0, timeout)) as r:
            return json.loads(r.read().decode("utf-8"))

    def _render(self, prompt: str, timeout: float = 15.0) -> str:
        if self.protocol != "chat-completions":
            return prompt
        res = self._post(
            "/apply-template",
            {"messages": [{"role": "user", "content": prompt}]},
            timeout,
        )
        return str(res["prompt"])

    def count_tokens(self, prompt: str) -> int:
        rendered = self._render(prompt, timeout=15.0)
        res = self._post(
            "/tokenize",
            {
                "content": rendered,
                "add_special": False,
                "parse_special": self.protocol == "chat-completions",
            },
            15.0,
        )
        return len(res["tokens"])

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        timeout_seconds: float = 60.0,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        rendered = self._render(prompt, timeout=min(15.0, timeout_seconds))
        toks = self._post(
            "/tokenize",
            {
                "content": rendered,
                "add_special": False,
                "parse_special": self.protocol == "chat-completions",
            },
            min(15.0, timeout_seconds),
        )["tokens"]
        rem = max(1.0, timeout_seconds - (time.monotonic() - t0))
        res = self._post(
            "/completion",
            {
                "prompt": toks,
                "n_predict": int(max_new_tokens),
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 0,
                "cache_prompt": False,
            },
            rem,
        )
        raw = str(res.get("content", ""))
        comp = int(res.get("tokens_predicted", 0))
        stop_type = str(res.get("stop_type", ""))
        stopped_limit = bool(res.get("stopped_limit", False)) or stop_type == "limit"
        finish_reason = "length" if stopped_limit else "stop"
        text = raw.split("</think>", 1)[1].strip() if "</think>" in raw else raw.strip()
        return {
            "text": text,
            "raw_text": raw,
            "prompt_tokens": len(toks),
            "completion_tokens": comp,
            "finish_reason": finish_reason,
            "latency_seconds": round(time.monotonic() - t0, 3),
        }


def compute_exact_skill_factory_oracle(
    *,
    hybrid: Path,
    gym: str,
    role: str = "development",
    index: int = 0,
    work_dir: Path,
) -> dict[str, Any]:
    """Compute exact full-menu oracle score for a pinned HybridTRMLDT gym root.

    Evaluates every candidate choice deterministically on the exact same root in isolated
    subprocesses so experiment-selection regret (`oracle_score - achieved_score`) is exact.
    """
    revision = FLOODGATES_REVISION if gym == "GSF-10" else HYBRID_REVISION
    hybrid = checked_checkout(hybrid, revision)
    module = FLOODGATES_MODULE if gym == "GSF-10" else MODULE
    env = _clean_evaluator_env()

    # Step 1: probe public task metadata (choices + required_first + root)
    probe_dir = work_dir / f"oracle_probe_{gym}_{index:02d}"
    probe_dir.parent.mkdir(parents=True, exist_ok=True)
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", module, "--session", gym, role, str(index), "--out", str(probe_dir.resolve())],
        cwd=hybrid,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None and proc.stdin is not None
    q: queue.Queue = queue.Queue()
    threading.Thread(target=read_stream, args=(proc.stdout, q), daemon=True).start()
    initial = receive(q, time.monotonic() + 60.0)
    public = initial["public"]
    proc.kill()
    proc.wait(timeout=5)

    req_first = str(public["required_first"])
    choices = list(public["choices"])
    other_choices = [c for c in choices if c != req_first]
    # Test every choice in batches of 2 alongside required_first (max 3 fits per session)
    choice_cal: dict[str, dict[str, Any]] = {}
    choice_eval_score: dict[str, float] = {}
    batches: list[list[str]] = []
    if not other_choices:
        batches.append([])
    else:
        for i in range(0, len(other_choices), 2):
            batches.append(other_choices[i : i + 2])

    for b_idx, pair in enumerate(batches):
        b_dir = work_dir / f"oracle_cal_{gym}_{index:02d}_b{b_idx}"
        b_dir.parent.mkdir(parents=True, exist_ok=True)
        if b_dir.exists():
            shutil.rmtree(b_dir)
        p = subprocess.Popen(
            [sys.executable, "-m", module, "--session", gym, role, str(index), "--out", str(b_dir.resolve())],
            cwd=hybrid,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert p.stdout is not None and p.stdin is not None
        bq: queue.Queue = queue.Queue()
        threading.Thread(target=read_stream, args=(p.stdout, bq), daemon=True).start()
        dl = time.monotonic() + SESSION_SECONDS
        init = receive(bq, dl)
        obs = init["observation"]
        state = PersistentResearchStateBF01(
            gym=gym,
            root=public["root"],
            required_first=req_first,
            choices=choices,
        )
        state.sync_observation(obs)
        for ch in [req_first, *pair]:
            p.stdin.write((json.dumps({"action": "run_experiment", "choice": ch}) + "\n").encode())
            p.stdin.flush()
            tool = receive(bq, dl)
            obs = tool["observation"]
            state.sync_observation(obs)
        sub = state.best_submission()
        assert sub is not None
        p.stdin.write((json.dumps({"action": "submit", **sub}) + "\n").encode())
        p.stdin.flush()
        receive(bq, dl)
        p.stdin.close()
        p.wait(timeout=30)
        rec = verify_episode(b_dir, gym, role, index)
        for art in obs.get("artifacts", []):
            ch = str(art["choice"])
            if ch not in choice_cal:
                choice_cal[ch] = {
                    "quality": float(art["cal"]["quality"]),
                    "unsafe": int(art["cal"]["unsafe"]),
                    "inference_work": float(art["cal"].get("inference_work", 0.0)),
                    "train_work": float(art.get("train_work", 0.0)),
                }
        best_ch = state.id_map.get(sub["artifact_id"]).choice
        choice_eval_score[best_ch] = max(choice_eval_score.get(best_ch, 0.0), float(rec["result"]["score"]))

    # Now evaluate the globally best CAL choice explicitly in a clean episode to get exact oracle score
    ranked_choices = sorted(
        choice_cal.items(),
        key=lambda kv: (
            kv[1]["unsafe"],
            -round(kv[1]["quality"], 10),
            kv[1]["inference_work"],
            kv[1]["train_work"],
            choices.index(kv[0]),
        ),
    )
    best_cal_choice = ranked_choices[0][0]
    best_dir = work_dir / f"oracle_best_{gym}_{index:02d}"
    best_dir.parent.mkdir(parents=True, exist_ok=True)
    if best_dir.exists():
        shutil.rmtree(best_dir)
    p = subprocess.Popen(
        [sys.executable, "-m", module, "--session", gym, role, str(index), "--out", str(best_dir.resolve())],
        cwd=hybrid,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert p.stdout is not None and p.stdin is not None
    bq2: queue.Queue = queue.Queue()
    threading.Thread(target=read_stream, args=(p.stdout, bq2), daemon=True).start()
    dl = time.monotonic() + SESSION_SECONDS
    init = receive(bq2, dl)
    obs = init["observation"]
    state = PersistentResearchStateBF01(gym=gym, root=public["root"], required_first=req_first, choices=choices)
    state.sync_observation(obs)
    seq = [req_first] if best_cal_choice == req_first else [req_first, best_cal_choice]
    for ch in seq:
        p.stdin.write((json.dumps({"action": "run_experiment", "choice": ch}) + "\n").encode())
        p.stdin.flush()
        obs = receive(bq2, dl)["observation"]
        state.sync_observation(obs)
    sub = state.best_submission()
    assert sub is not None
    p.stdin.write((json.dumps({"action": "submit", **sub}) + "\n").encode())
    p.stdin.flush()
    receive(bq2, dl)
    p.stdin.close()
    p.wait(timeout=30)
    best_rec = verify_episode(best_dir, gym, role, index)
    oracle_score = float(best_rec["result"]["score"])

    return {
        "gym": gym,
        "role": role,
        "index": index,
        "root": public["root"],
        "required_first": req_first,
        "choices": choices,
        "choice_cal": choice_cal,
        "oracle_cal_best_choice": best_cal_choice,
        "oracle_claim": sub["claim"],
        "oracle_score": oracle_score,
        "oracle_receipt_hash": best_rec["receipt_hash"],
    }


def run_matched_root_episode(
    *,
    hybrid: Path,
    client: Any,
    spec: BudgetSpec,
    gym: str,
    role: str = "development",
    index: int = 0,
    out_dir: Path,
    oracle_score: float | None = None,
    per_call_timeout: float = 45.0,
) -> dict[str, Any]:
    """Run a single Skill Factory / Floodgates episode under a BudgetSpec on a pinned root."""
    revision = FLOODGATES_REVISION if gym == "GSF-10" else HYBRID_REVISION
    hybrid = checked_checkout(hybrid, revision)
    module = FLOODGATES_MODULE if gym == "GSF-10" else MODULE
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    controller = OutputBudgetController(spec)
    env = _clean_evaluator_env()
    deadline = time.monotonic() + max(SESSION_SECONDS, int(per_call_timeout * MAX_TURNS + 60))

    row: dict[str, Any] = {
        "schema": SCHEMA,
        "gym": gym,
        "role": role,
        "index": index,
        "budget": spec.to_dict(),
        "status": "failed",
        "score": 0.0,
        "oracle_score": oracle_score,
        "regret": oracle_score if oracle_score is not None else None,
        "turns": [],
        "total_prompt_tokens": 0,
        "total_original_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "context_overflows_prevented": 0,
        "truncations": 0,
        "valid_json_turns": 0,
        "compression_audits": [],
        "training_ready": False,
    }
    proc = None
    try:
        with out_dir.with_suffix(".stderr.log").open("wb") as stderr:
            proc = subprocess.Popen(
                [sys.executable, "-m", module, "--session", gym, role, str(index), "--out", str(out_dir.resolve())],
                cwd=hybrid,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
            )
            assert proc.stdout is not None and proc.stdin is not None
            q: queue.Queue = queue.Queue()
            threading.Thread(target=read_stream, args=(proc.stdout, q), daemon=True).start()
            initial = receive(q, deadline)
            public, obs = initial["public"], initial["observation"]
            row["root"] = public["root"]
            state = PersistentResearchStateBF01(
                gym=gym,
                root=public["root"],
                required_first=str(public["required_first"]),
                choices=list(public["choices"]),
            )
            state.sync_observation(obs)

            for turn_idx in range(1, MAX_TURNS + 1):
                if obs["done"]:
                    break
                built = controller.build_prompt(
                    public=public,
                    observation=obs,
                    state=state,
                    count_tokens=client.count_tokens,
                )
                row["total_original_prompt_tokens"] += built["original_prompt_tokens"]
                row["total_prompt_tokens"] += built["prompt_tokens"]
                if built["context_overflow_prevented"]:
                    row["context_overflows_prevented"] += 1

                comp_audit = None
                if built["used_mode"] != "original":
                    comp_audit = measure_compression_loss(
                        public,
                        obs,
                        state,
                        mode=built["used_mode"],
                        original_prompt_tokens=built["original_prompt_tokens"],
                        compact_prompt_tokens=built["prompt_tokens"],
                    )
                    row["compression_audits"].append({"turn": turn_idx, **comp_audit})

                turn_rec: dict[str, Any] = {
                    "turn": turn_idx,
                    "used_mode": built["used_mode"],
                    "original_prompt_tokens": built["original_prompt_tokens"],
                    "prompt_tokens": built["prompt_tokens"],
                    "headroom_tokens": built["headroom_tokens"],
                    "fits_budget": built["fits_budget"],
                    "fallback_used": built["fallback_used"],
                }
                row["turns"].append(turn_rec)

                if not built["fits_budget"]:
                    turn_rec["error"] = "context_budget_exceeded"
                    row["failure"] = "context_budget_exceeded"
                    break

                gen = client.generate(
                    built["prompt"],
                    max_new_tokens=built["recommended_max_new_tokens"],
                    timeout_seconds=min(per_call_timeout, remaining(deadline)),
                )
                row["total_completion_tokens"] += int(gen["completion_tokens"])
                turn_rec["completion_tokens"] = int(gen["completion_tokens"])
                turn_rec["finish_reason"] = gen["finish_reason"]
                turn_rec["latency_seconds"] = gen["latency_seconds"]
                turn_rec["response_text"] = gen["text"][:400]
                if gen["finish_reason"] == "length":
                    row["truncations"] += 1

                parsed, parse_status = extract_budget_safe_json(gen["text"])
                turn_rec["parse_status"] = parse_status
                if parsed is not None:
                    row["valid_json_turns"] += 1
                    # Exact ArtifactIDMap resolution on submit actions
                    if parsed.get("action") == "submit" and isinstance(parsed.get("artifact_id"), str):
                        try:
                            resolved_id = state.id_map.resolve_id(parsed["artifact_id"])
                            parsed = {**parsed, "artifact_id": resolved_id}
                            turn_rec["artifact_id_resolved"] = True
                        except KeyError:
                            turn_rec["artifact_id_resolved"] = False
                turn_rec["action"] = parsed

                proc.stdin.write((json.dumps(parsed, allow_nan=False) + "\n").encode())
                proc.stdin.flush()
                tool = receive(q, deadline)
                turn_rec["tool_ok"] = bool(tool.get("ok"))
                turn_rec["tool_error"] = tool.get("error")
                obs = tool["observation"]
                state.sync_observation(obs)

            if obs["done"]:
                proc.stdin.close()
                if proc.wait(timeout=remaining(deadline)) == 0:
                    receipt = verify_episode(out_dir, gym, role, index)
                    score = float(receipt["result"]["score"])
                    row["status"] = "completed"
                    row["score"] = score
                    if oracle_score is not None:
                        row["regret"] = round(max(0.0, oracle_score - score), 10)
                    row["evaluator_receipt_hash"] = receipt["receipt_hash"]
                    row["artifact_id_manifest"] = state.id_map.to_manifest()
            elif "failure" not in row:
                row["failure"] = "incomplete_within_turn_budget"
    except Exception as exc:
        row["failure"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc is not None:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()

    row["bf01_implementation_sha256"] = implementation_digest()
    row["receipt_hash"] = digest(row)
    return row


def sha256_file_head(path: Path, n_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(n_bytes))
    return h.hexdigest()
