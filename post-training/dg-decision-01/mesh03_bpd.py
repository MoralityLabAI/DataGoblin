"""MESH-03D: real reference-engine exact-basis features; matched offline ablation.

No learned BPD gates are claimed. The measured features use the physical
down-projection's exact column decomposition and the current pass inputs.
Reference BF16/FP32 evidence is kept separate from native Q4 evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import arms as A
import controller as C
import menu_envs as M
import mesh02 as E
import numpy as np
from calls import Table, key_of
from runtime import LABELS, RssGuard, sha256

DEPTHS = (1, 2, 4)
MODES = ("confidence", "trajectory", "exact_basis", "shuffled_basis")
FEATURE_DIM = 8


def basis_features(contributions):
    """Each row is |x_i| ||W[:,i]|| for a completed visit, not future visits."""
    x = np.asarray(contributions, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("invalid component contributions")
    total = x.sum(axis=1)
    p = x / np.maximum(total[:, None], 1e-30)
    last = p[-1]
    support = 1.0 / max(float((last * last).sum()) * len(last), 1e-30)
    support = min(support, 1.0) if total[-1] > 0 else 0.0
    top = np.sort(last)[::-1]
    cover90 = (int(np.searchsorted(np.cumsum(top), .9)) + 1) / len(last) if total[-1] > 0 else 0.0
    changes = np.abs(np.diff(p, axis=0)).sum(axis=1)
    return [
        math.log1p(float(total[-1])), support, float(top[:min(8, len(top))].sum()),
        min(1.0, cover90), float(changes[-1]) if len(changes) else 0.0,
        float(changes.mean()) if len(changes) else 0.0,
        math.log1p(float(total.max())) - math.log1p(float(total.min())),
        float(np.abs(p[-1] - p[0]).sum()),
    ]


def root_sets():
    # Disjoint from the original MESH-01 and MESH-02 confirmation roots.
    train = M.make_split("train", 6, 3000)
    dev = M.make_split("dev", 2, 3000)
    confirm = M.make_split("confirm", 32, 3000)
    assert M.split_disjoint(train, dev, confirm, *E.splits())
    return train, dev, confirm


def capture(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(a.engine_root))
    import torch
    from Agonist.cpu_runner import engine
    from tokenizers import Tokenizer

    if not 1 <= a.threads <= 4 or a.dtype not in ("bf16", "fp32"):
        raise ValueError("invalid CPU reference configuration")
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=False)
    ts = dict(zip(("train", "dev", "confirm"), root_sets(), strict=True))[a.split]
    if a.limit is not None:
        ts = ts[:a.limit]
    with RssGuard() as guard:
        model = engine.AlephCPU.load(a.weights, a.sha256, dtype=a.dtype, backend="torch")
        guard.check()
        if not model.cfg.core_start <= a.block < model.cfg.core_end:
            raise ValueError("select a physically tied core block")
        layer = model.blocks[a.block].down
        w = layer.weight.detach()
        norms = w.float().square().sum(0).sqrt()
        tok = Tokenizer.from_file(str(a.tokenizer))
        letter_ids = [tok.encode(" " + lab, add_special_tokens=False).ids for lab in LABELS]
        if any(len(x) != 1 for x in letter_ids) or len({x[0] for x in letter_ids}) != len(LABELS):
            raise ValueError("letter tokenizer mismatch")
        original = engine.linear
        contributions = []
        raw_inputs = []
        feature_cpu = 0.0

        def observed_linear(x, module):
            nonlocal feature_cpu
            y = original(x, module)
            if module is layer:
                start = time.process_time()
                # Match the dtype that engine.linear presents to F.linear.
                v = x[0, -1].to(w.dtype).float()
                contributions.append((v.abs() * norms).numpy().copy())
                if a.export_vectors and len(raw_inputs) < a.vector_cap:
                    raw_inputs.append(v.numpy().copy())
                feature_cpu += time.process_time() - start
            return y

        engine.linear = observed_linear
        try:
            with torch.inference_mode(), (a.out / "dg_reference.jsonl").open("x", encoding="utf-8") as out:
                for t in ts:
                    perm = M.perm_for(t, 0)
                    prompt = t.render(perm)
                    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False).ids], dtype=torch.long)
                    if ids.shape[1] > a.context:
                        raise ValueError("prompt exceeds registered context")
                    for depth in DEPTHS:
                        contributions.clear()
                        feature_cpu = 0.0
                        start = time.process_time()
                        wall = time.monotonic()
                        model.check_ids(ids)
                        x = model.embed(ids).float()
                        table = engine.rotary_table(model.cfg.width // model.cfg.heads, 0, ids.shape[1])
                        for physical in model.make_schedule(depth, 1):
                            x = model.blocks[physical](x, 0, table)
                        logits = torch.nn.functional.linear(
                            engine.rms(x[:, -1], model.norm).to(model.embed.weight.dtype), model.embed.weight
                        )[0].float()
                        full = torch.log_softmax(logits, dim=-1)
                        raw = full[[z[0] for z in letter_ids[:t.n]]]
                        lp = torch.log_softmax(raw, dim=0).tolist()
                        canon = [0.0] * t.n
                        for i, c in enumerate(perm):
                            canon[c] = lp[i]
                        if len(contributions) != depth:
                            raise ValueError("physical-block visit count mismatch")
                        ft = time.process_time()
                        feat = basis_features(contributions)
                        feature_cpu += time.process_time() - ft
                        row = {"key": key_of("dg", t, 0, depth, None), "root": t.root,
                               "family": t.family, "split": t.split, "model": "dg",
                               "depth": depth, "perm": 0, "prop": None, "lp": canon,
                               "mass": float(raw.exp().sum()), "tokens": ids.shape[1],
                               "cpu": time.process_time() - start, "wall": time.monotonic() - wall,
                               "mechanistic_cpu": feature_cpu, "exact_basis": feat,
                               "physical_block": a.block, "precision": a.dtype,
                               "checkpoint_sha256": a.sha256}
                        out.write(json.dumps(row, allow_nan=False) + "\n")
                        out.flush()
                        guard.check()
            if a.export_vectors:
                # Direct input to BPD v3 score_exported_basis.py. Bounded last-token sample.
                np.savez(a.out / "bpd_module_vectors.npz", W=w.float().numpy(), inputs=np.asarray(raw_inputs))
        finally:
            engine.linear = original
        meta = {"schema": "dg-mesh03.reference_basis.v1", "roots": [t.root for t in ts],
                "precision": a.dtype, "checkpoint_sha256": sha256(a.weights),
                "tokenizer_sha256": sha256(a.tokenizer), "engine_sha256": sha256(Path(engine.__file__)),
                "physical_block": a.block, "threads": a.threads, "context": a.context,
                "peak_combined_rss_bytes": guard.peak, "rss_cap_violated": guard.violated,
                "evidence": "real weight reference exact-column-basis contributions; no fitted BPD gates"}
        guard.check()
    (a.out / "capture_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def feature(task, reads, mode, basis=None):
    current = reads[-1]
    fam = [float(f == task.family) for f in M.FAMILIES]
    feat = [*fam, *A.conf(current["lp"]), current["mass"], math.log1p(current["tokens"]), len(reads)]
    if mode != "confidence":
        js = [A.js(x["lp"], y["lp"]) for x, y in zip(reads[:-1], reads[1:], strict=True)]
        feat.extend([float(np.mean(js)) if js else 0.0, js[-1] if js else 0.0,
                     float(sum(A.argmax(x["lp"]) != A.argmax(y["lp"])
                               for x, y in zip(reads[:-1], reads[1:], strict=True)))])
    if mode in ("exact_basis", "shuffled_basis"):
        values = current["exact_basis"] if basis is None else basis
        if len(values) != FEATURE_DIM or not np.isfinite(values).all():
            raise ValueError("invalid basis feature")
        feat.extend(values)
    return np.asarray(feat, dtype=np.float64)


def read_data(paths, tasks, liquid_path):
    root_map = {t.root: t for t in tasks}
    dg = {}
    identity = set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            t = root_map.get(row["root"])
            if t is None:
                continue
            if row["split"] != t.split or row["family"] != t.family:
                raise ValueError("root metadata mismatch")
            key = (t.root, row["depth"])
            if key in dg:
                raise ValueError("duplicate reference observation")
            dg[key] = row
            identity.add((row["checkpoint_sha256"], row["precision"], row["physical_block"]))
    if len(identity) != 1 or set(dg) != {(t.root, d) for t in tasks for d in DEPTHS}:
        raise ValueError("reference checkpoint/geometry or coverage mismatch")
    T = Table(liquid_path)
    liq = {t.root: T.call("liquid", t, 0) for t in tasks}
    return dg, liq, next(iter(identity))


def shuffled_features(dg, tasks, seed=20261129):
    rng = np.random.default_rng(seed)
    result = {}
    for family in M.FAMILIES:
        roots = [t.root for t in tasks if t.family == family]
        donors = rng.permutation(roots).tolist()
        if len(roots) > 1 and roots == donors:
            donors = donors[1:] + donors[:1]
        for root, donor in zip(roots, donors, strict=True):
            for depth in DEPTHS:
                result[root, depth] = dg[donor, depth]["exact_basis"]
    return result


def policy_features(t, reads, mode, shuffled):
    values = shuffled[t.root, reads[-1]["depth"]] if mode == "shuffled_basis" else None
    return feature(t, reads, mode, values)


def fit_policy(dg, liq, tasks, mode, shuffled):
    models = {}
    for i, depth in enumerate(DEPTHS):
        x = np.asarray([policy_features(t, [dg[t.root, d] for d in DEPTHS[:i + 1]], mode, shuffled)
                        for t in tasks])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        actions = ["stop", "liquid", "abstain"] + (["more"] if i < 2 else [])
        for action in actions:
            labels = []
            costs = []
            for t in tasks:
                row = (dg[t.root, depth] if action == "stop" else liq[t.root] if action == "liquid"
                       else dg[t.root, DEPTHS[i + 1]] if action == "more" else None)
                d = -1 if row is None else A.argmax(row["lp"])
                labels.append(E.loss(t, d))
                costs.append(row["cpu"] if action in ("more", "liquid") else 0.0)
            model = C._Ridge(alpha=8.0).fit((x - mu) / sd, np.asarray(labels))
            models[depth, action] = (model, mu, sd, float(np.mean(costs)))
    return models


def run_policy(dg, liq, tasks, mode, shuffled, models, lam):
    stages = {}
    for t in tasks:
        path = A.Path()
        reads = []
        for depth in DEPTHS:
            row = dg[t.root, depth]
            reads.append(row)
            decision = A.argmax(row["lp"])
            path.add(row, decision, f"r{depth}")
            x = policy_features(t, reads, mode, shuffled)
            options = []
            for (r, action), (model, mu, sd, cost) in models.items():
                if r == depth:
                    pred = float(np.clip(model.predict(((x - mu) / sd)[None])[0], 0, 1))
                    options.append((pred + lam * cost, action))
            action = min(options)[1]
            if action == "more":
                continue
            if action == "liquid":
                q = liq[t.root]
                path.add(q, A.argmax(q["lp"]), "liquid")
            elif action == "abstain":
                path.stages.append(A.Stage(-1, path.cpu, path.tok, path.n, "abstain"))
            break
        stages[t.root] = path.stages
    return stages


def ablate(a):
    train, dev, confirm = root_sets()
    dg, liq, identity = read_data(a.reference, train + dev + confirm, a.liquid_calls)
    shuffled = {}
    for i, tasks in enumerate((train, dev, confirm)):
        shuffled.update(shuffled_features(dg, tasks, 20261129 + i))
    frozen = {}
    scores = {}
    for mode in MODES:
        model = fit_policy(dg, liq, train, mode, shuffled)
        lam = min(E.LAMBDAS, key=lambda v: E.rank_policy(dev, run_policy(dg, liq, dev, mode, shuffled, model, v)))
        frozen[mode] = lam
        scores[mode] = run_policy(dg, liq, confirm, mode, shuffled, model, lam)
    result = {"schema": "dg-mesh03.basis_ablation.v1", "identity": identity, "frozen_lambda": frozen,
              "confirm": {k: E.metrics(confirm, v) for k, v in scores.items()},
              "paired": {k: E.paired_interval(confirm, scores["exact_basis"], scores[k])
                         for k in MODES if k != "exact_basis"},
              "evidence": "reference-engine exact-basis readouts; all arms pay the instrumented DG call cost",
              "feature_cpu_mean": float(np.mean([r["mechanistic_cpu"] for r in dg.values()])),
              "reference_sha256": [sha256(p) for p in a.reference], "liquid_calls_sha256": sha256(a.liquid_calls)}
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)


def main():
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="mode", required=True)
    c = subs.add_parser("capture")
    for name in ("engine-root", "weights", "tokenizer", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    c.add_argument("--sha256", required=True)
    c.add_argument("--split", choices=("train", "dev", "confirm"), required=True)
    c.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    c.add_argument("--block", type=int, default=5)
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--context", type=int, default=512)
    c.add_argument("--limit", type=int)
    c.add_argument("--export-vectors", action="store_true")
    c.add_argument("--vector-cap", type=int, default=128)
    b = subs.add_parser("ablate")
    b.add_argument("--reference", type=Path, nargs=3, required=True)
    b.add_argument("--liquid-calls", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    capture(a) if a.mode == "capture" else ablate(a)


if __name__ == "__main__":
    main()
