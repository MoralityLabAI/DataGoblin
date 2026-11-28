"""AFG-07: language-quality qualification of a native Direct-A checkpoint.

Four measurements on held-out real text and prompts, each with a
registered gate and a 95% interval grouped by source document:

- teacher-forced cross-entropy (nats per token) on real-text windows;
- repetition: adjacent repeat rate and repeated 4-gram rate of greedy
  continuations, plus the longest single-token run;
- continuation diversity: distinct-1 and distinct-2 across continuations
  and the fraction of prompt pairs with identical continuations;
- prompt sensitivity: mean pairwise Jensen-Shannon divergence of the
  next-token distributions at the end of different prompts.

Greedy continuations use N.serial, which checks every cached step
against the independent cold forward. A checkpoint qualifies for
language drafting only if every gate passes. Final qualification at
scale (AFG-08) uses the sealed AFG-04 test documents; development
measurement uses the CAL and development splits.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import afg03_checkpoint as A
import afg04_depth as D
import afg04_lib as L
import afg08_campaign as G
import native_cache as N
import torch
from torch.nn import functional as F

SCHEMA = "aleph.direct_a.afg07.v1"
CONTINUATION = 32
GATES = {"heldout_ce_nats": ("max", 5.0), "adjacent_repeat_rate": ("max", 0.5), "distinct_2": ("min", 0.3),
         "identical_pair_fraction": ("max", 0.2), "next_token_js_nats": ("min", 0.1)}
DEFAULT = dict(continuation=CONTINUATION, threads=2, wall_seconds=1800, allocator_gib=10., precision="fp32",
               device="cuda:0", checkpoint_tokens=10_000_000)


def source_manifest():
    return {**D.source_manifest(), "afg07_quality.py": N.file_sha(Path(__file__).resolve())}


@torch.no_grad()
def heldout_loss(d, rows, deadline):
    out = []
    for w in rows:
        deadline.check()
        z, _ = d.append(w["ids"][:-1])
        y = torch.tensor(w["ids"][1:], device=d.device)
        out.append({"root": w["root"], "group": w["group"], "tokens": len(y),
                    "nll": float(F.cross_entropy(z[0], y, reduction="sum"))})
    return out


def ngrams(seq, n):
    return [tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]


def repetition(c):
    adjacent = sum(c[i] == c[i-1] for i in range(1, len(c)))
    grams = ngrams(c, 4)
    seen, repeated = set(), 0
    for g in grams:
        repeated += g in seen
        seen.add(g)
    run = best = 1
    for i in range(1, len(c)):
        run = run+1 if c[i] == c[i-1] else 1
        best = max(best, run)
    return {"adjacent": adjacent, "positions": len(c)-1, "repeated_4grams": repeated, "fourgrams": len(grams),
            "longest_run": best}


def js(p, q):
    m = (p+q)/2

    def kl(a):
        return float((a*(torch.log(a.clamp_min(1e-30))-torch.log(m.clamp_min(1e-30)))).sum())
    return (kl(p)+kl(q))/2


@torch.no_grad()
def continuations(d, rows, n, deadline):
    diag = N.Diagnostics(d.dtype)
    out, dists = [], []
    for w in rows:
        deadline.cool("quality:continuation")
        seq = N.serial(d, w["ids"], n, diag)
        z, _ = d.append(w["ids"])
        dists.append(torch.softmax(z[0, -1].double(), -1))
        c = seq[len(w["ids"]):]
        out.append({"root": w["root"], "group": w["group"], "continuation": c, **repetition(c)})
    m = len(dists)
    pair_js = [[0.]*m for _ in range(m)]
    for i, j in itertools.combinations(range(m), 2):
        pair_js[i][j] = pair_js[j][i] = js(dists[i], dists[j])
    return out, pair_js, diag.receipt()


def distinct(conts, n):
    grams = [g for c in conts for g in ngrams(c, n)]
    return len(set(grams))/len(grams) if grams else 0.


def identical_pairs(conts):
    pairs = list(itertools.combinations(range(len(conts)), 2))
    return sum(conts[i] == conts[j] for i, j in pairs)/len(pairs) if pairs else 0.


def mean_js(indices, pair_js):
    vals = [pair_js[i][j] for a, i in enumerate(indices) for j in indices[a+1:] if i != j]
    return sum(vals)/len(vals) if vals else 0.


def summarize(losses, conts, pair_js):
    seqs = [c["continuation"] for c in conts]
    return {
        "heldout_ce_nats": sum(r["nll"] for r in losses)/sum(r["tokens"] for r in losses),
        "adjacent_repeat_rate": sum(c["adjacent"] for c in conts)/sum(c["positions"] for c in conts),
        "repeated_4gram_rate": sum(c["repeated_4grams"] for c in conts)/max(1, sum(c["fourgrams"] for c in conts)),
        "longest_run_max": max(c["longest_run"] for c in conts),
        "distinct_1": distinct(seqs, 1), "distinct_2": distinct(seqs, 2),
        "distinct_continuations": len({tuple(s) for s in seqs}), "continuations": len(seqs),
        "identical_pair_fraction": identical_pairs(seqs),
        "next_token_js_nats": mean_js(list(range(len(seqs))), pair_js),
    }


def gates(summary):
    out = {}
    for key, (kind, limit) in GATES.items():
        v = summary[key]
        out[key] = {"value": v, "limit": limit, "kind": kind, "pass": v <= limit if kind == "max" else v >= limit}
    return {"gates": out, "qualified": all(g["pass"] for g in out.values())}


def intervals(losses, conts, pair_js):
    """Each statistic recomputed on source-document groups drawn with replacement."""
    index = {c["root"]: i for i, c in enumerate(conts)}
    units = {}
    for r in losses:
        units.setdefault(r["group"], {"loss": [], "conts": []})["loss"].append(r)
    for c in conts:
        units.setdefault(c["group"], {"loss": [], "conts": []})["conts"].append(c)

    def stat(key):
        def f(xs):
            loss = [r for x in xs for r in x["loss"]]
            cs = [c for x in xs for c in x["conts"]]
            if key == "heldout_ce_nats":
                return sum(r["nll"] for r in loss)/sum(r["tokens"] for r in loss)
            if key == "adjacent_repeat_rate":
                return sum(c["adjacent"] for c in cs)/sum(c["positions"] for c in cs)
            seqs = [c["continuation"] for c in cs]
            if key == "distinct_2":
                return distinct(seqs, 2)
            if key == "identical_pair_fraction":
                return identical_pairs(seqs)
            return mean_js([index[c["root"]] for c in cs], pair_js)
        return f
    return {key: L.cluster_bootstrap(units, stat(key), resamples=2000) for key in GATES}


def measure(d, texts, prompts, deadline, n=CONTINUATION):
    """Deterministic qualification receipt for a loaded decoder (used standalone and by AFG-04 cell B)."""
    t = time.perf_counter()
    losses = heldout_loss(d, texts, deadline)
    conts, pair_js, parity = continuations(d, prompts, n, deadline)
    summary = summarize(losses, conts, pair_js)
    return {"schema": SCHEMA, "continuation_tokens": n, "texts": len(texts), "prompts": len(prompts),
            "parity": parity, "per_text": losses, "per_prompt": conts, "pairwise_js_nats": pair_js,
            "summary": summary, **gates(summary),
            "statistics": {"unit": "source document group", **intervals(losses, conts, pair_js)}}, {
            "seconds": time.perf_counter()-t}


def run(out, data, data_sha, cfg, *, checkpoint=None, fixture=False):
    if (set(cfg) != set(DEFAULT) or cfg["precision"] != "fp32" or not 8 <= cfg["continuation"] <= 64
            or cfg["checkpoint_tokens"] not in G.TOKENS):
        raise ValueError("invalid quality config")
    deadline = A.Deadline(cfg["wall_seconds"])
    out.mkdir(parents=True, exist_ok=False)
    stage, observations, started = "input", {}, time.perf_counter()
    context = {"source_manifest": source_manifest(), "config": cfg, "data_sha256": data_sha}
    try:
        by, panel = D.parse_panel(data, 64 if fixture else 49152, fixture=fixture)
        A.atomic_json(out/"input_panel.json", data)
        stage = "device"
        device, observations["hardware"] = A.setup_device(cfg)
        if device.type == "cuda":
            deadline.thermal = A.ThermalGate(deadline)
        stage = "checkpoint"
        if fixture:
            model, checkpoint_sha = N.mini_model(), None
        else:
            model, checkpoint_sha = G.load_for_run(checkpoint, cfg["checkpoint_tokens"], device)
        model = model.to(device).eval().requires_grad_(False)
        d = N.Decoder(model, torch.float32)
        target_hash = N.tensor_hash(model)
        stage = "parity"
        qualification = N.qualify(d, [w["ids"] for w in by["cal"][:2]], n=8)
        stage = "quality"
        result, timing = measure(d, by["cal"]+by["dev"], by["dev"], deadline, cfg["continuation"])
        observations.update(timing=timing, memory=A.memory(device))
        if deadline.thermal is not None:
            observations["thermal"] = deadline.thermal.receipt()
        d.frozen()
        if N.tensor_hash(model) != target_hash:
            raise AssertionError("target mutated")
        stable = {"schema": SCHEMA, "fixture": fixture, "checkpoint_sha256": checkpoint_sha,
                  "target_weights_hash": target_hash, "source_manifest": context["source_manifest"],
                  "data_sha256": data_sha, "panel": panel, "config": cfg, "qualification": qualification,
                  "quality": result}
        observations["elapsed_seconds"] = time.perf_counter()-started
        report = {"stable": stable, "observations": observations}
        A.atomic_json(out/"report.json", report)
        A.atomic_json(out/"progress.json", {"status": "complete", "stage": stage})
        return report
    except Exception as error:
        A.atomic_json(out/"progress.json", {"status": "blocked", "stage": stage, "error_type": type(error).__name__,
                                            "reason": str(error)[:2000], "context": context,
                                            "elapsed_seconds": time.perf_counter()-started,
                                            "observations": observations})
        raise


def audit_quality(q):
    """Recompute summary, gates and grouped intervals from the per-text and per-prompt receipts."""
    for c in q["per_prompt"]:
        if repetition(c["continuation"]) != {
                k: c[k] for k in ("adjacent", "positions", "repeated_4grams", "fourgrams", "longest_run")}:
            raise ValueError("repetition receipt")
    if summarize(q["per_text"], q["per_prompt"], q["pairwise_js_nats"]) != q["summary"]:
        raise ValueError("summary replay")
    if gates(q["summary"]) != {"gates": q["gates"], "qualified": q["qualified"]}:
        raise ValueError("gate replay")
    if {"unit": "source document group", **intervals(q["per_text"], q["per_prompt"], q["pairwise_js_nats"])} != q[
            "statistics"]:
        raise ValueError("interval replay")


def audit(out):
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    s = report["stable"]
    q = s["quality"]
    if s["source_manifest"] != source_manifest():
        raise ValueError("source mismatch")
    audit_quality(q)
    if s["fixture"]:
        data = json.loads((out/"input_panel.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="afg07-audit-") as folder:
            replay = run(Path(folder)/"replay", data, s["data_sha256"], s["config"], fixture=True)
        if replay["stable"] != s:
            raise ValueError("fixture replay")
    return {"status": "audited_fixture_replay" if s["fixture"] else "audited_receipts", "qualified": q["qualified"],
            "summary": {k: round(v, 6) if isinstance(v, float) else v for k, v in q["summary"].items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--data-sha256")
    p.add_argument("--out", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default=DEFAULT["device"])
    p.add_argument("--checkpoint-tokens", type=int, default=DEFAULT["checkpoint_tokens"])
    a = p.parse_args()
    if a.audit:
        print(json.dumps(audit(a.audit), sort_keys=True))
        return
    cfg = dict(DEFAULT, device=a.device, checkpoint_tokens=a.checkpoint_tokens)
    if a.fixture:
        cfg.update(device="cpu", threads=1, continuation=12)
        data = D.fixture_panel()
        sha = N.digest(data)
    else:
        if not (a.execute and a.checkpoint and a.data and a.data_sha256 and a.out):
            p.error("real checkpoint requires --execute, --checkpoint, --data, --data-sha256 and --out")
        sha = N.file_sha(a.data)
        if sha != a.data_sha256:
            raise ValueError("operator token-panel hash mismatch")
        data = json.loads(a.data.read_text(encoding="utf-8"))
    try:
        r = run(a.out, data, sha, cfg, checkpoint=a.checkpoint, fixture=a.fixture)
    except A.ThermalPause as error:
        print(json.dumps({"status": "thermal_pause", "reason": str(error)[:500]}))
        sys.exit(A.PAUSE_EXIT)
    q = r["stable"]["quality"]
    print(json.dumps({"qualified": q["qualified"], "summary": q["summary"]}, sort_keys=True))


if __name__ == "__main__":
    main()
