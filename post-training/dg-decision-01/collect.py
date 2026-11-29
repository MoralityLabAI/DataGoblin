"""Collection stage: populate the deterministic call table for a task list with real DG + Liquid calls."""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import arms as A
import controller as C
import menu_envs as M
from calls import Table
from quotient import ROW_FAMILIES, twin
from runtime import DGAdapter, LiquidAdapter, RssGuard, sha256


def enumerate_calls(T: Table, t: M.Task, with_controller: bool = True) -> None:
    A.arm_A(T, t)
    A.arm_B(T, t, 2.0)           # forces the whole r=1,2,4 ladder
    A.arm_C(T, t)
    A.arm_D(T, t)
    A.arm_E(T, t)
    A.arm_F(T, t)
    A.arm_G(T, t)
    A.arm_I(T, t)
    if with_controller:
        for node in C.NODES:
            dgs, liq = C.node_state(T, t, node)
            for a in C.ACTIONS[node[:2] if not node.startswith("NL") else node]:
                if a in ("RETRIEVE",):
                    continue
                C.apply_action(T, t, node, a, dgs, liq)


def task_list(spec: str) -> list[M.Task]:
    """spec: split:per_family:offset[:gen] ; 'twin:<split>:<per_family>:<offset>' builds equivalent twins."""
    parts = spec.split(":")
    if parts[0] == "twin":
        base = M.make_split(parts[1], int(parts[2]), int(parts[3]), families=ROW_FAMILIES)
        import random
        out = []
        for t in base:
            w = twin(t, random.Random(t.root))
            if w is not None:
                out.append(w)
        return out
    split, n, off = parts[0], int(parts[1]), int(parts[2])
    gen = int(parts[3]) if len(parts) > 3 else -1
    return M.make_split(split, n, off, gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--liquid", type=Path, required=True)
    ap.add_argument("--dg", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--engine-root", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    tasks: list[M.Task] = []
    for s in a.specs:
        tasks += task_list(s)
    print(f"{len(tasks)} tasks", flush=True)
    with RssGuard() as guard:
        liq = LiquidAdapter(a.server, a.liquid, a.threads, logdir=a.run)
        dg = DGAdapter(a.dg, a.tokenizer, a.engine_root, a.threads)
        load = {"liquid": liq.load(), "dg": dg.load(), "dg_sha256": sha256(a.dg), "liquid_sha256": sha256(a.liquid)}
        T = Table(a.run / "calls.jsonl", {"dg": dg, "liquid": liq}, guard)
        q: queue.Queue = queue.Queue()
        for t in tasks:
            q.put(t)
        done = [0]
        t0 = time.monotonic()
        errs: list[Exception] = []

        def worker():
            while True:
                try:
                    t = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    enumerate_calls(T, t)
                except Exception as e:
                    errs.append(e)
                    return
                done[0] += 1
                if done[0] % 10 == 0:
                    el = time.monotonic() - t0
                    print(
                        f"{done[0]}/{len(tasks)} tasks {el:.0f}s "
                        f"live_calls={T.live_calls} rss={guard._tree() / 2**30:.2f}GiB",
                        flush=True,
                    )

        ths = [threading.Thread(target=worker) for _ in range(a.workers)]
        for x in ths:
            x.start()
        for x in ths:
            x.join()
        if errs:
            raise errs[0]
        meta = {"load": load, "tasks": len(tasks), "wall_s": time.monotonic() - t0, "live_calls": T.live_calls,
                "peak_combined_rss_gib": guard.peak / 2**30, "rss_cap_violated": guard.violated,
                "threads_each": a.threads, "workers": a.workers, "rss_timeline": guard.timeline[-200:]}
        with (a.run / "collect_meta.jsonl").open("a") as f:
            f.write(json.dumps(meta) + "\n")
        print(json.dumps({k: v for k, v in meta.items() if k != "rss_timeline"}, indent=1))
        dg.close()
        liq.close()


if __name__ == "__main__":
    main()
