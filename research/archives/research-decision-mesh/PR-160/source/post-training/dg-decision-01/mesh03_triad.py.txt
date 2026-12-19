"""MESH-03E: hash-pinned real GGUF third specialist, matched-compute controls.

The third model is loaded through its own CPU llama.cpp server. No model is
silently substituted and no proxy results are labeled real-weight evidence.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import arms as A
import controller as C
import menu_envs as M
import mesh02 as E
import numpy as np
from calls import Table
from runtime import DGAdapter, LiquidAdapter, RssGuard, sha256

MODELS = ("dg", "liquid", "third")


def splits():
    train = M.make_split("train", 6, 5000)
    dev = M.make_split("dev", 2, 5000)
    confirm = M.make_split("confirm", 32, 5000)
    assert M.split_disjoint(train, dev, confirm, *E.splits())
    return train, dev, confirm


def vote(rows):
    return A.argmax(np.sum([A.probs(r["lp"]) for r in rows], axis=0))


def stage(rows, mode="vote"):
    path = A.Path()
    for i, row in enumerate(rows):
        path.add(row, vote(rows[:i + 1]), mode)
    return path.stages


def row_for(T, t, name, k=0):
    return T.call(name, t, k, 2 if name == "dg" else None)


def route_features(t, rows):
    x = [float(t.family == f) for f in M.FAMILIES]
    for row in rows:
        x.extend([*A.conf(row["lp"]), row["mass"]])
    if len(rows) == 2:
        x.extend([A.js(rows[0]["lp"], rows[1]["lp"]),
                  float(A.argmax(rows[0]["lp"]) != A.argmax(rows[1]["lp"]))])
    return np.asarray(x)


def fit_router(T, tasks, use_third):
    models = {}
    for n in (1, 2):
        start = ("dg", "liquid")[:n]
        rows = [[row_for(T, t, name) for name in start] for t in tasks]
        x = np.asarray([route_features(t, v) for t, v in zip(tasks, rows, strict=True)])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        names = ["stop", "decline"] + (["liquid"] if n == 1 else [])
        if use_third:
            names.append("third")
        for action in names:
            ys, costs = [], []
            for t, r in zip(tasks, rows, strict=True):
                if action == "decline":
                    dec, cost = -1, 0.
                elif action == "stop":
                    dec, cost = vote(r), 0.
                else:
                    other = row_for(T, t, action)
                    dec, cost = vote([*r, other]), other["cpu"]
                ys.append(E.loss(t, dec))
                costs.append(cost)
            reg = C._Ridge(alpha=8.).fit((x - mu) / sd, np.asarray(ys))
            models[n, action] = reg, mu, sd, float(np.mean(costs))
    return models


def routed(T, t, models, lam):
    r = [row_for(T, t, "dg")]
    path = A.Path()
    path.add(r[0], vote(r), "dg")
    while True:
        x = route_features(t, r)
        options = []
        for (n, action), (reg, mu, sd, cost) in models.items():
            if n == len(r):
                pred = float(np.clip(reg.predict(((x - mu) / sd)[None])[0], 0, 1))
                options.append((pred + lam * cost, action))
        action = min(options)[1]
        if action == "stop":
            break
        if action == "decline":
            path.stages.append(A.Stage(-1, path.cpu, path.tok, path.n, "decline"))
            break
        other = row_for(T, t, action)
        r.append(other)
        path.add(other, vote(r), action)
        if action == "third":
            break
    return path.stages


def evaluate(T, train, dev, confirm):
    policies, lams = {}, {}
    for name, third in (("adaptive_dyad", False), ("adaptive_triad", True)):
        models = fit_router(T, train, third)
        lams[name] = min(E.LAMBDAS, key=lambda v: E.rank_policy(
            dev, {t.root: routed(T, t, models, v) for t in dev}))
        policies[name] = {t.root: routed(T, t, models, lams[name]) for t in confirm}
    controls = {
        "dg": (("dg", 0),), "liquid": (("liquid", 0),), "third": (("third", 0),),
        "dyad": (("dg", 0), ("liquid", 0)), "dg_third": (("dg", 0), ("third", 0)),
        "liquid_third": (("liquid", 0), ("third", 0)),
        "triad": (("dg", 0), ("liquid", 0), ("third", 0)),
        "liquid2": (("liquid", 0), ("liquid", 1)),
        "liquid3": (("liquid", 0), ("liquid", 1), ("liquid", 2)),
        "dg3": (("dg", 0), ("dg", 1), ("dg", 2)),
        "third3": (("third", 0), ("third", 1), ("third", 2)),
    }
    for name, calls in controls.items():
        policies[name] = {t.root: stage([row_for(T, t, model, k) for model, k in calls])
                          for t in confirm}
    pairs = {}
    for name in ("adaptive_dyad", "dyad", "triad", "liquid3", "dg3", "third3"):
        pairs[name] = E.paired_interval(confirm, policies["adaptive_triad"], policies[name])
    joint_fail = [t for t in confirm if all(
        t.regret(A.argmax(row_for(T, t, m)["lp"])) > 1e-9 for m in ("dg", "liquid"))]
    repair = sum(t.regret(A.argmax(row_for(T, t, "third")["lp"])) < 1e-9 for t in joint_fail)
    # Offline truncation of frozen paths; common decline fallback.
    budgets = {}
    for cap in (1, 2, 3):
        budgets[str(cap)] = {}
        for name, runs in policies.items():
            trunc = {t.root: [A.at_budget(runs[t.root], cap, "calls")
                              or A.Stage(-1, 0., 0, 0, "budget_decline")] for t in confirm}
            budgets[str(cap)][name] = E.metrics(confirm, trunc)
    return {"schema": "dg-mesh03.triad.v1", "dev_frozen_lambda": lams,
            "confirm": {name: E.metrics(confirm, runs) for name, runs in policies.items()},
            "paired_adaptive_triad_intervals": pairs,
            "joint_failure": {"n": len(joint_fail), "third_repairs": repair,
                              "conditional_rate": repair / len(joint_fail) if joint_fail else None},
            "call_budget_metrics": budgets,
            "per_family": {f: {name: E.metrics([t for t in confirm if t.family == f], runs)
                               for name, runs in policies.items()} for f in M.FAMILIES}}


def collect(a):
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    a.out.mkdir(parents=True, exist_ok=False)
    for name in ("dg", "liquid", "third", "tokenizer"):
        path = getattr(a, name)
        if sha256(path) != getattr(a, name + "_sha256").lower():
            raise ValueError(f"{name} digest mismatch")
    ts = splits()
    all_tasks = [t for split in ts for t in split]
    if a.smoke:
        all_tasks = ts[0][:4]
    with RssGuard() as guard, contextlib.ExitStack() as stack:
        # Four total inference threads, sequential calls; simultaneous residency.
        dg = DGAdapter(a.dg, a.tokenizer, a.engine_root, 2)
        liq_dir = a.out / "liquid"
        third_dir = a.out / "third"
        liq_dir.mkdir()
        third_dir.mkdir()
        liquid = LiquidAdapter(a.server, a.liquid, 1, port=a.port, logdir=liq_dir)
        third = LiquidAdapter(a.server, a.third, 1, port=a.port + 1, logdir=third_dir)
        loads = {}
        for name, adapter in (("dg", dg), ("liquid", liquid), ("third", third)):
            # The server processes are cleaned even on a mid-load failure.
            stack.callback(adapter.close)
            loads[name] = adapter.load()
            if guard._tree() > guard.cap:
                raise MemoryError("synchronous combined RSS cap exceeded")
            guard.check()
        T = Table(a.out / "calls.jsonl", {"dg": dg, "liquid": liquid, "third": third}, guard)
        for t in all_tasks:
            for name in MODELS:
                for k in range(3):
                    row_for(T, t, name, k)
            guard.check()
        meta = {"model_sha256": {name: getattr(a, name + "_sha256").lower()
                                 for name in ("dg", "liquid", "third", "tokenizer")},
                "third_id": a.third_id, "loads": loads, "roots": [t.root for t in all_tasks],
                "threads": {"dg": 2, "liquid": 1, "third": 1}, "gpu": False,
                "peak_combined_rss_bytes": guard.peak, "rss_cap_violated": guard.violated,
                "real_calls": T.live_calls, "smoke_only": a.smoke}
        guard.check()
        (a.out / "collect_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not a.smoke:
        # Policy selection uses train/dev only, never confirmation outcomes.
        result = evaluate(Table(a.out / "calls.jsonl"), *ts)
        result.update({"evidence": "real model weights, CPU-only", "qualification": meta,
                       "calls_sha256": sha256(a.out / "calls.jsonl")})
        (a.out / "triad_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    for name in ("server", "dg", "liquid", "third", "tokenizer", "engine-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("dg", "liquid", "third", "tokenizer"):
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--third-id", required=True)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    start = time.monotonic()
    collect(a)
    print(f"completed in {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
