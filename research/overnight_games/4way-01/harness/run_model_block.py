"""Run one pinned BF16 model block across all 3 real game engines concurrently.

Intended to be invoked INSIDE a single VRAMorama lease:
  vramorama.exe run --vram 3000M --owner overnight-games-01 -- python run_model_block.py ...

Lifecycle:
  1. Start `batched_bf16_server.py` for the requested model on localhost:PORT.
  2. Wait for GET /health READY and save model metadata + SHA-256 verification receipt.
  3. Launch all 3 real game drivers concurrently (`ai_diplomacy`, `ai_court`, `they_sing`),
     all sharing the batched GPU inference queue for maximum GPU utilization.
  4. Periodically log combined progress (tokens, gen_tps, peak VRAM, GPU temp).
  5. Gracefully POST /shutdown, wait for model unload, and exit cleanly so VRAMorama
     releases the lease before the next model block starts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from contextlib import suppress
from pathlib import Path

PYTHON_EXE = r"E:\storyworld-4way-01\.venv\Scripts\python.exe"
NODE_EXE = r"C:\Users\patri\AppData\Roaming\nvm\v18.17.1\node.exe"
HARNESS_DIR = Path(r"E:\overnight-games-01\harness")


def http_json(url: str, *, method: str = "GET", timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["datagoblin_aleph", "basil", "dory", "nanbeige"])
    ap.add_argument("--root", default=r"E:\overnight-games-01")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--batch-wait-ms", type=int, default=200)
    ap.add_argument("--basil-commit-k", type=int, default=1)
    ap.add_argument("--verify-weights", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--dip-target", type=int, default=50000)
    ap.add_argument("--court-target", type=int, default=50000)
    ap.add_argument("--ts-target", type=int, default=50000)
    ap.add_argument("--dip-concurrency", type=int, default=1)
    ap.add_argument("--court-concurrency", type=int, default=1)
    ap.add_argument("--ts-concurrency", type=int, default=1)
    ap.add_argument("--dip-max-phases", type=int, default=12)
    ap.add_argument("--court-max-turns", type=int, default=10)
    ap.add_argument("--ts-max-turns", type=int, default=6)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--max-wall-s", type=float, default=0.0)
    ap.add_argument("--pause-temp-c", type=float, default=87.5)
    ap.add_argument("--resume-temp-c", type=float, default=83.0)
    ap.add_argument("--hard-stop-temp-c", type=float, default=91.0)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--mode", default="mixed", choices=["selfplay", "vs_baseline", "mixed"])
    ap.add_argument("--stats-suffix", default="")
    args = ap.parse_args()

    root = Path(args.root)
    logs_dir = root / "logs" / args.model
    stats_dir = root / "server_stats"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    stats_file = stats_dir / f"{args.model}{args.stats_suffix}_stats.json"
    meta_file = stats_dir / f"{args.model}{args.stats_suffix}_metadata.json"

    srv_cmd = [
        PYTHON_EXE,
        str(HARNESS_DIR / "batched_bf16_server.py"),
        "--model", args.model,
        "--port", str(args.port),
        "--max-batch-size", str(args.max_batch_size),
        "--batch-wait-ms", str(args.batch_wait_ms),
        "--basil-commit-k", str(args.basil_commit_k),
        "--pause-temp-c", str(args.pause_temp_c),
        "--resume-temp-c", str(args.resume_temp_c),
        "--hard-stop-temp-c", str(args.hard_stop_temp_c),
        "--max-wall-s", str(args.max_wall_s),
        "--stats-file", str(stats_file),
    ]
    if args.verify_weights:
        srv_cmd.append("--verify-weights")

    srv_log = (logs_dir / "server.log").open("w", encoding="utf-8")
    print(f"[block:{args.model}] starting server: {' '.join(srv_cmd)}", flush=True)
    srv_proc = subprocess.Popen(srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT)

    base_url = f"http://127.0.0.1:{args.port}"
    chat_url = f"{base_url}/v1/chat/completions"

    try:
        # Wait up to 10 minutes for model load + SHA-256 verification
        t_wait = time.time()
        health = None
        while time.time() - t_wait < 600:
            if srv_proc.poll() is not None:
                raise RuntimeError(
                    f"Server exited early with code {srv_proc.returncode}; see {logs_dir / 'server.log'}"
                )
            try:
                health = http_json(f"{base_url}/health", timeout=3.0)
                if health.get("status") == "ok":
                    break
            except Exception:
                time.sleep(2.0)
        if not health or health.get("status") != "ok":
            raise RuntimeError("Server did not become healthy within 600s")

        meta_file.write_text(json.dumps(health.get("metadata", {}), indent=2), encoding="utf-8")
        print(
            f"[block:{args.model}] SERVER READY in {round(time.time()-t_wait, 1)}s "
            f"(max_batch={args.max_batch_size}, port={args.port})",
            flush=True,
        )

        # Launch all 3 game drivers concurrently
        env = os.environ.copy()
        env["PATH"] = r"C:\Users\patri\AppData\Roaming\nvm\v18.17.1;" + env.get("PATH", "")

        drivers: list[tuple[str, subprocess.Popen, object]] = []
        game_specs = [
            (
                "ai_diplomacy",
                args.dip_target,
                [
                    PYTHON_EXE,
                    str(HARNESS_DIR / "driver_diplomacy.py"),
                    "--model-id", args.model,
                    "--server-url", chat_url,
                    "--out-dir", str(root / "rollouts" / args.model / "ai_diplomacy"),
                    "--mode", args.mode,
                    "--concurrency", str(args.dip_concurrency),
                    "--max-phases", str(args.dip_max_phases),
                    "--max-tokens", str(args.max_tokens),
                    "--temperature", str(args.temperature),
                    "--top-p", str(args.top_p),
                    "--seed-base", str(1000 + args.seed_offset),
                    "--target-gen-tokens", str(args.dip_target),
                    "--max-episodes", str(args.max_episodes),
                ],
            ),
            (
                "ai_court",
                args.court_target,
                [
                    NODE_EXE,
                    str(HARNESS_DIR / "driver_court.mjs"),
                    "--model-id", args.model,
                    "--server-url", chat_url,
                    "--out-dir", str(root / "rollouts" / args.model / "ai_court"),
                    "--mode", args.mode,
                    "--concurrency", str(args.court_concurrency),
                    "--max-turns", str(args.court_max_turns),
                    "--max-tokens", str(args.max_tokens),
                    "--temperature", str(args.temperature),
                    "--top-p", str(args.top_p),
                    "--seed-base", str(2000 + args.seed_offset),
                    "--target-gen-tokens", str(args.court_target),
                    "--max-episodes", str(args.max_episodes),
                ],
            ),
            (
                "they_sing",
                args.ts_target,
                [
                    NODE_EXE,
                    str(HARNESS_DIR / "driver_theysing.mjs"),
                    "--model-id", args.model,
                    "--server-url", chat_url,
                    "--out-dir", str(root / "rollouts" / args.model / "they_sing"),
                    "--mode", args.mode,
                    "--concurrency", str(args.ts_concurrency),
                    "--max-turns", str(args.ts_max_turns),
                    "--max-tokens", str(args.max_tokens),
                    "--temperature", str(args.temperature),
                    "--top-p", str(args.top_p),
                    "--seed-base", str(3000 + args.seed_offset),
                    "--target-gen-tokens", str(args.ts_target),
                    "--max-episodes", str(args.max_episodes),
                ],
            ),
        ]

        for gname, gtarget, cmd in game_specs:
            if gtarget <= 0:
                continue
            lf = (logs_dir / f"{gname}.log").open("w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            drivers.append((gname, p, lf))
            print(f"[block:{args.model}] launched {gname} (pid={p.pid}, target_gen={gtarget})", flush=True)

        # Monitor drivers until all complete
        last_log = 0.0
        stop_seen_at = None
        while True:
            alive = [(n, p) for n, p, _ in drivers if p.poll() is None]
            now = time.time()
            if now - last_log >= 60.0 or not alive:
                last_log = now
                try:
                    st = http_json(f"{base_url}/stats", timeout=5.0)
                    print(
                        f"[block:{args.model}] active={[n for n,_ in alive]} "
                        f"reqs={st.get('requests_completed')} gen_tok={st.get('generated_tokens')} "
                        f"tot_tok={st.get('total_rollout_tokens')} tps={st.get('overall_gen_tps')} "
                        f"vram_res={st.get('peak_vram_res_mib')}MiB temp={st.get('last_gpu_temp_c')}C "
                        f"cd={st.get('cooldown_events')}({st.get('cooldown_total_s')}s)",
                        flush=True,
                    )
                    if st.get("resource_stop_reason"):
                        if stop_seen_at is None:
                            stop_seen_at = now
                        elif now - stop_seen_at > 45.0 and alive:
                            print(
                                f"[block:{args.model}] resource_stop_reason={st.get('resource_stop_reason')} "
                                f"for >45s; terminating lingering drivers {[n for n,_ in alive]}",
                                flush=True,
                            )
                            for _, p in alive:
                                p.terminate()
                except Exception as exc:
                    print(f"[block:{args.model}] stats check failed: {exc}", flush=True)
            if not alive:
                break
            if srv_proc.poll() is not None:
                print(
                    f"[block:{args.model}] server exited unexpectedly (rc={srv_proc.returncode}); terminating drivers",
                    flush=True,
                )
                for _, p, _ in drivers:
                    if p.poll() is None:
                        p.terminate()
                break
            time.sleep(3.0)

        for gname, p, lf in drivers:
            rc = p.wait(timeout=30)
            lf.close()
            print(f"[block:{args.model}] driver {gname} exited rc={rc}", flush=True)

    finally:
        # Gracefully shut down server so GPU VRAM is 100% freed before VRAMorama exits
        with suppress(Exception):
            http_json(f"{base_url}/shutdown", method="POST", timeout=5.0)
        try:
            srv_proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
        srv_log.close()
        print(f"[block:{args.model}] BLOCK COMPLETE", flush=True)


if __name__ == "__main__":
    main()
