"""2x-Parallel Round-Robin Orchestrator for the 7-Arm Nested Meta-Coda 10M/100M Tournament (A100 40G/80G).

Pre-packs the verified 10M corpus cache ONCE, then runs `--workers 2` parallel GPU subprocesses
pulling (seed, arm) cells in round-robin order across all 7 arms:
  round 1 (seed 0): direct, a2, flat_matched, nested_ce, nested_generic_aux, nested_bpd_metacoda, nested_shuffled_credit
  round 2 (seed 1): direct, a2, flat_matched, nested_ce, nested_generic_aux, nested_bpd_metacoda, nested_shuffled_credit

After every completed seed (and at tournament end), runs `--aggregate-only` to verify cross-worker
bitwise step-0 nested parity, compute paired deltas, invoke EvalMath preflight, and write
`tournament_summary.json` + `TOURNAMENT_REPORT.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_benchmarks import build_text_encoder  # noqa: E402
from lsa_schedules import ARM_NAMES  # noqa: E402
from run_tournament import _load_zip10m_batches  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stagger-s", type=float, default=2.0, help="Seconds between staggered CUDA worker launches")
    p.add_argument("--preset", default="100m_param")
    p.add_argument("--seeds", default="20261223,20261224")
    p.add_argument("--arms", default=",".join(ARM_NAMES))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--pretrain-tokens", type=int, default=10_000_000)
    p.add_argument("--pretrain-start-pack", type=int, default=0)
    p.add_argument("--lr-total-tokens", type=int, default=0)
    p.add_argument("--lr-pretrain", type=float, default=6e-4)
    p.add_argument("--lr-sft", type=float, default=1.5e-4)
    p.add_argument("--sft-roots", type=int, default=96)
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--eval-split", default="nmc_dev_pilot")
    p.add_argument("--eval-roots", type=int, default=96)
    p.add_argument("--tokenizer-path", type=Path, required=True)
    p.add_argument("--zip10m-path", type=Path, default=None)
    p.add_argument("--packed-corpus-npz", type=Path, default=None)
    p.add_argument("--retention-npz", type=Path, default=None)
    p.add_argument("--dev-panel-dir", type=Path, default=None)
    p.add_argument("--blimp-ewok-json", type=Path, default=None)
    p.add_argument("--evalmath-root", type=Path, default=None)
    p.add_argument("--outer-depths", default="1,2,3,4")
    p.add_argument("--inner-depths", default="1,2,3")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--save-pretrain-resume", action="store_true")
    p.add_argument("--resume-pretrain-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.out_dir / "worker_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    use_packed = args.packed_corpus_npz is not None
    if not use_packed and args.zip10m_path is None:
        raise ValueError("Provide either --packed-corpus-npz or --zip10m-path")

    # Step 1: Pre-pack verified 10M shard cache ONCE before spawning parallel workers (zero race!)
    if not use_packed:
        enc = build_text_encoder(args.tokenizer_path)
        _load_zip10m_batches(
            args.zip10m_path,
            enc,
            max_tokens=args.pretrain_tokens,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            reserve_retention=(args.retention_npz is None),
            cache_path=args.out_dir / "zip10m_packed_cache.pt",
        )

    # Round-robin queue: all 7 arms of seed 0 first, then all 7 arms of seed 1, etc.
    queue: deque[tuple[int, str]] = deque()
    for seed in seeds:
        for arm in arms:
            queue.append((seed, arm))

    def base_cmd() -> list[str]:
        cmd = [
            sys.executable,
            "-u",
            str(HERE / "run_tournament.py"),
            "--mode", "packed_npz" if use_packed else "zip10m",
            "--preset", args.preset,
            "--device", "cuda",
            "--dtype", "bf16",
            "--grad-ckpt",
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--seq-len", str(args.seq_len),
            "--pretrain-tokens", str(args.pretrain_tokens),
            "--pretrain-start-pack", str(args.pretrain_start_pack),
            "--lr-total-tokens", str(args.lr_total_tokens),
            "--lr-pretrain", str(args.lr_pretrain),
            "--lr-sft", str(args.lr_sft),
            "--sft-roots", str(args.sft_roots),
            "--sft-epochs", str(args.sft_epochs),
            "--eval-split", args.eval_split,
            "--eval-roots", str(args.eval_roots),
            "--tokenizer-path", str(args.tokenizer_path),
            "--outer-depths", args.outer_depths,
            "--inner-depths", args.inner_depths,
            "--out-dir", str(args.out_dir),
        ]
        if use_packed:
            cmd.extend(["--packed-corpus-npz", str(args.packed_corpus_npz)])
        else:
            cmd.extend(["--zip10m-path", str(args.zip10m_path)])
        if args.retention_npz is not None:
            cmd.extend(["--retention-npz", str(args.retention_npz)])
        if args.dev_panel_dir is not None:
            cmd.extend(["--dev-panel-dir", str(args.dev_panel_dir)])
        if args.blimp_ewok_json is not None:
            cmd.extend(["--blimp-ewok-json", str(args.blimp_ewok_json)])
        if args.evalmath_root is not None:
            cmd.extend(["--evalmath-root", str(args.evalmath_root)])
        if args.save_checkpoints:
            cmd.append("--save-checkpoints")
        if args.save_pretrain_resume:
            cmd.append("--save-pretrain-resume")
        if args.resume_pretrain_dir is not None:
            cmd.extend(["--resume-pretrain-dir", str(args.resume_pretrain_dir)])
        return cmd

    t_start = time.monotonic()
    active: list[dict[str, Any]] = []
    completed: list[tuple[int, str, float]] = []
    failed: list[tuple[int, str, int]] = []
    aggregated_seeds: set[int] = set()
    num_gpus = max(1, int(torch.cuda.device_count())) if torch.cuda.is_available() else 1
    launched_count = 0

    print(
        f"[orchestrator] starting {len(queue)} cells with workers={args.workers} "
        f"(num_gpus={num_gpus}, stagger={args.stagger_s:.1f}s, round-robin across {len(arms)} arms x {len(seeds)} seeds)",
        flush=True,
    )

    while queue or active:
        # Fill free worker slots (staggered to avoid simultaneous CUDA context init spikes)
        while queue and len(active) < args.workers:
            seed, arm = queue.popleft()
            log_path = logs_dir / f"seed{seed}_{arm}.log"
            cmd = base_cmd() + ["--seeds", str(seed), "--arms", arm, "--worker-only"]
            env = os.environ.copy()
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if args.workers >= 2:
                cpu_cnt = os.cpu_count() or 8
                threads = max(1, min(4, cpu_cnt // max(1, args.workers)))
                env.setdefault("OMP_NUM_THREADS", str(threads))
                env.setdefault("MKL_NUM_THREADS", str(threads))
            gpu_idx = launched_count % num_gpus
            if num_gpus > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            fh = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            launched_count += 1
            active.append({
                "seed": seed,
                "arm": arm,
                "gpu_idx": gpu_idx,
                "proc": proc,
                "fh": fh,
                "log_path": log_path,
                "t0": time.monotonic(),
            })
            print(
                f"[launch] slot={len(active)}/{args.workers} gpu={gpu_idx} seed={seed} arm={arm} pid={proc.pid}",
                flush=True,
            )
            if args.stagger_s > 0.0 and queue and len(active) < args.workers:
                time.sleep(args.stagger_s)

        time.sleep(3.0)
        still_running: list[dict[str, Any]] = []
        for slot in active:
            rc = slot["proc"].poll()
            if rc is None:
                still_running.append(slot)
                continue
            slot["fh"].close()
            dur = round(time.monotonic() - slot["t0"], 1)
            seed, arm = slot["seed"], slot["arm"]
            if rc == 0:
                completed.append((seed, arm, dur))
                print(
                    f"[done] seed={seed} arm={arm:22s} wall={dur:.1f}s "
                    f"({len(completed)}/{len(seeds) * len(arms)} done, elapsed={time.monotonic() - t_start:.0f}s)",
                    flush=True,
                )
            else:
                failed.append((seed, arm, int(rc)))
                tail = slot["log_path"].read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                print(f"[FAIL] seed={seed} arm={arm} rc={rc} tail:\n" + "\n".join(tail), flush=True)
        active = still_running

        # Write intermediate aggregated report as soon as a full seed finishes!
        for s in seeds:
            if s in aggregated_seeds:
                continue
            done_for_s = {a for sd, a, _ in completed if sd == s}
            if done_for_s == set(arms):
                aggregated_seeds.add(s)
                done_seeds = [str(sd) for sd in seeds if sd in aggregated_seeds]
                agg_cmd = base_cmd() + ["--seeds", ",".join(done_seeds), "--arms", ",".join(arms), "--aggregate-only"]
                rc_agg = subprocess.run(agg_cmd, check=False).returncode
                print(f"[aggregate] seeds={done_seeds} rc={rc_agg}", flush=True)

    meta = {
        "schema": "nested_metacoda.parallel_round_robin.v1",
        "workers": args.workers,
        "num_gpus": num_gpus,
        "stagger_s": args.stagger_s,
        "total_wall_seconds": round(time.monotonic() - t_start, 2),
        "completed": [{"seed": s, "arm": a, "wall_s": d} for s, a, d in completed],
        "failed": [{"seed": s, "arm": a, "rc": rc} for s, a, rc in failed],
    }
    (args.out_dir / "orchestrator_receipt.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if failed:
        print(f"[orchestrator] FAILED cells: {failed}", flush=True)
        return 1
    print(f"[orchestrator] ALL {len(completed)} cells finished in {meta['total_wall_seconds']:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
