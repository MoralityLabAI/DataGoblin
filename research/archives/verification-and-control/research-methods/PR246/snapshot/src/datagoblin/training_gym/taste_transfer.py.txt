"""DG-TASTE-12: bounded, verified transport of affine proof certificates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics as stats
import time
from pathlib import Path

import numpy as np

VERSION = "dg-taste-12-v1"
ARMS = ("cold", "recency", "overlap", "learned", "shuffled", "indexed", "lazy")
LEVELS = (25, 26, 27)


def xor_all(values):
    out = 0
    for v in values:
        out ^= v
    return out


def eliminate(rows, target):
    """Return witness indices or a dual separator, with counted row operations."""
    basis = {}
    work = 0
    for i, row in enumerate(rows):
        w = 1 << i
        work += 1
        while row:
            pivot = row.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = (row, w)
                break
            b, v = basis[pivot]
            row ^= b
            w ^= v
            work += 1
    w, residual = 0, target
    for pivot in sorted(basis, reverse=True):
        if residual >> pivot & 1:
            b, v = basis[pivot]
            residual ^= b
            w ^= v
            work += 1
    if not residual:
        return {"indices": [i for i in range(len(rows)) if w >> i & 1]}, work
    # Choose a free coordinate; solve pivot coordinates in ascending order.
    dual = residual & -residual
    for pivot in sorted(basis):
        row, _ = basis[pivot]
        if (row & dual).bit_count() % 2:
            dual ^= 1 << pivot
        work += 1
    return {"separator": dual}, work


def verify(rows, target, proof):
    if not isinstance(proof, dict):
        return False
    if set(proof) == {"indices"}:
        ids = proof["indices"]
        return (isinstance(ids, list) and all(type(i) is int and 0 <= i < len(rows) for i in ids)
                and ids == sorted(set(ids)) and xor_all(rows[i] for i in ids) == target)
    if set(proof) == {"separator"}:
        v = proof["separator"]
        return (type(v) is int and v > 0 and (target & v).bit_count() % 2 == 1
                and all((r & v).bit_count() % 2 == 0 for r in rows))
    return False


def permute(mask, mapping):
    return sum(1 << j for i, j in enumerate(mapping) if mask >> i & 1)


def independent_add(rows, n, rng):
    while True:
        r = rng.randrange(1, 1 << n)
        if "separator" in eliminate(rows, r)[0]:
            return r


def stream(root, split, task, level, index, length=24):
    if not root or split not in ("train", "dev", "test") or not 1 <= task <= 12 or level not in LEVELS:
        raise ValueError("invalid generation parameters")
    if index < 0 or length < 1:
        raise ValueError("invalid stream size")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, level, index]).encode()).hexdigest()
    rng = random.Random(int(seed, 16))
    n = 16 + 8 * (level - 25)
    templates = []
    for _ in range(4):
        basis = []
        for _ in range(n - 8):
            basis.append(independent_add(basis, n, rng))
        supports = [rng.sample(basis, 3 + (level - 25)) for _ in range(2)]
        templates.append((basis, supports))
    family, slot = 0, 0
    for t in range(length):
        if t == 0 or rng.random() < .50:
            family = rng.randrange(len(templates))
        if t == 0 or rng.random() < .55:
            slot = rng.randrange(2)
        basis, supports = templates[family]
        witness = supports[slot]
        target = xor_all(witness)
        rows = basis[:]
        revised = rng.random() < .25 + .05 * (level - 25)
        if revised:
            dropped = rng.choice(witness)
            rows.remove(dropped)
            extra = independent_add(basis, n, rng)
            rows.extend((extra, extra ^ dropped))
        # Distractors are independent of the current span.
        while len(rows) < n - 1:
            rows.append(independent_add(rows, n, rng))
        if rng.random() < .30:
            a, b = rng.sample(witness, 2)
            redundant = a ^ b
            if redundant not in rows:
                rows.append(redundant)
        rng.shuffle(rows)
        role_to_local = rng.sample(range(n), n)
        local_to_role = [role_to_local.index(i) for i in range(n)]
        secret = rng.randrange(1 << n)
        public_rows = [permute(r, role_to_local) for r in rows]
        public_target = permute(target, role_to_local)
        rhs = [(r & secret).bit_count() % 2 for r in rows]
        yield {"schema": VERSION, "id": hashlib.sha256(f"{seed}:{t}".encode()).hexdigest()[:32],
               "stream_id": seed[:32], "task": task, "level": level, "step": t, "n": n,
               "local_to_role": local_to_role, "rows": public_rows, "target": public_target, "rhs": rhs}


def decode(p):
    mapping = p["local_to_role"]
    rows = [permute(r, mapping) for r in p["rows"]]
    target = permute(p["target"], mapping)
    # Every examined coordinate counts, including zero bits (permute scans n).
    return rows, target, p["n"] * (len(rows) + 1)


def features(entry, rowset, target, step):
    overlap = len(entry["rowset"] & rowset) / len(entry["rowset"] | rowset)
    return [float(entry["target"] == target), overlap, len(entry["support"]),
            step - entry["step"], (entry["target"] ^ target).bit_count()]


def applicable(entry, rowset, target):
    return entry["target"] == target and set(entry["support"]) <= rowset


def attempt(entry, index, target):
    work = 1
    if entry["target"] != target:
        return None, work, "target_mismatch"
    ids = []
    for r in entry["support"]:
        work += 1
        if r not in index:
            return None, work, "missing_premise"
        ids.append(index[r])
    return {"indices": sorted(ids)}, work, "transported"


def score(gate, x):
    mean, scale, coef, intercept = gate
    return float(((np.asarray(x) - mean) / scale) @ coef + intercept)


def run(worlds, arm, capacity=4, gate=None, threshold=.5, collect=False, work=False):
    if arm not in ARMS or capacity < 1 or (collect and arm != "indexed"):
        raise ValueError("invalid policy or memory capacity")
    memory, labels, receipts = [], [], []
    total = dict(solved=0, transferred=0, attempts=0, rejected=0, row_work=0, map_work=0, selector_cpu_s=0.)
    for p in worlds:
        start = time.process_time()
        proof, tried, chosen = None, [], None
        row_work, map_work = 0, 0
        if arm == "lazy":
            # Translate target and witness only; local premise lookup avoids full canonicalization.
            target = permute(p["target"], p["local_to_role"])
            map_work += p["n"]
            inverse = [0] * p["n"]
            for local, role in enumerate(p["local_to_role"]):
                inverse[role] = local
            map_work += p["n"]
            row_work += len(memory)
            candidates = [e for e in reversed(memory) if e["target"] == target]
            if candidates:
                local_index = {r: i for i, r in enumerate(p["rows"])}
                row_work += len(local_index)
                for e in candidates:
                    local_support = [permute(r, inverse) for r in e["support"]]
                    map_work += p["n"] * len(local_support)
                    local_entry = {**e, "support": local_support}
                    proposal, cost, why = attempt(local_entry, local_index, target)
                    row_work += cost
                    tried.append({"source": e["id"], "result": why, "cost": cost})
                    if proposal is not None:
                        proof, chosen = proposal, e["id"]
                        break
        elif arm != "cold":
            canonical, target, map_work = decode(p)
            rowset = set(canonical)
            index = {r: i for i, r in enumerate(canonical)}
            row_work += len(canonical)
            if collect:
                for e in memory:
                    labels.append({"features": features(e, rowset, target, p["step"]),
                                   "label": int(applicable(e, rowset, target)), "id": p["id"],
                                   "source": e["id"]})
            candidates = []
            if arm == "indexed":
                # Count the bounded scan even when target matches are absent.
                row_work += len(memory)
                candidates = [e for e in reversed(memory) if e["target"] == target]
            elif arm == "recency":
                candidates = memory[-1:]
            elif arm in ("overlap", "learned", "shuffled") and memory:
                scored = []
                for e in memory:
                    # Account for set-intersection/union traversal conservatively.
                    row_work += len(e["rowset"]) + len(rowset)
                    x = features(e, rowset, target, p["step"])
                    val = x[1] if arm == "overlap" else score(gate, x)
                    scored.append((val, e["step"], e))
                val, _, e = max(scored, key=lambda r: (r[0], r[1]))
                if arm == "overlap" or val >= threshold:
                    candidates = [e]
            for e in candidates:
                proposal, cost, why = attempt(e, index, target)
                row_work += cost
                tried.append({"source": e["id"], "result": why, "cost": cost})
                if proposal is not None:
                    proof, chosen = proposal, e["id"]
                    break
        if proof is None:
            proof, cost = eliminate(p["rows"], p["target"])
            row_work += cost
        if "indices" not in proof or not verify(p["rows"], p["target"], proof):
            raise AssertionError("invalid submitted proof")
        ids = proof["indices"]
        row_work += len(ids)  # independent parity/RHS verification per premise
        value = xor_all(p["rhs"][i] for i in ids)
        if arm == "lazy":
            if chosen is not None:
                support = next(e["support"] for e in memory if e["id"] == chosen)
            else:
                support = tuple(sorted(permute(p["rows"][i], p["local_to_role"]) for i in ids))
                map_work += p["n"] * len(ids)
            memory = [e for e in memory if (e["target"], e["support"]) != (target, support)]
            memory.append({"id": p["id"], "step": p["step"], "target": target, "support": support})
            memory = memory[-capacity:]
        elif arm != "cold":
            support = tuple(sorted(canonical[i] for i in ids))
            memory = [e for e in memory if (e["target"], e["support"]) != (target, support)]
            memory.append({"id": p["id"], "step": p["step"], "target": target,
                           "rowset": rowset, "support": support})
            memory = memory[-capacity:]
        total["selector_cpu_s"] += time.process_time() - start
        total["solved"] += 1
        total["transferred"] += int(chosen is not None)
        total["attempts"] += len(tried)
        total["rejected"] += sum(x["result"] != "transported" for x in tried)
        total["row_work"] += row_work
        total["map_work"] += map_work
        if work:
            removed = ids[0]
            reduced = [r for i, r in enumerate(p["rows"]) if i != removed]
            stress, _ = eliminate(reduced, p["target"])
            if not verify(reduced, p["target"], stress):
                raise AssertionError("stress proof failed")
            receipts.append({"observation": p, "proof": proof, "value": value, "source": chosen,
                             "attempts": tried, "row_work": row_work, "map_work": map_work,
                             "stress": {"remove_index": removed, "proof": stress}})
    return total, labels, receipts


def fit(labels, shuffle=False):
    x = np.array([r["features"] for r in labels], dtype=float)
    y = np.array([r["label"] for r in labels], dtype=float)
    if shuffle:
        y = np.random.default_rng(1212).permutation(y)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + 4*np.eye(z.shape[1]), z.T @ (y-y.mean()))
    return mean, scale, coef, float(y.mean())


def dataset(root, split, count, levels, length):
    return [list(stream(root, split, task, level, i, length))
            for level in levels for task in range(1, 13) for i in range(count)]


def campaign(roots, count=1, levels=LEVELS, length=24, capacity=4):
    if set(roots) != {"train", "dev", "test"} or not all(roots.values()) or len(set(roots.values())) != 3:
        raise ValueError("distinct split roots required")
    data = {s: dataset(r, s, count, levels, length) for s, r in roots.items()}
    labels = [r for ws in data["train"] for r in run(ws, "indexed", capacity, collect=True)[1]]
    gates = {a: fit(labels, a == "shuffled") for a in ("learned", "shuffled")}
    thresholds = {}
    for arm, gate in gates.items():
        thresholds[arm] = min((.1, .3, .5, .7, .9, 2.), key=lambda t: (
            sum(run(ws, arm, capacity, gate, t)[0]["row_work"] for ws in data["dev"]), -t))
    summary, per_stream = {}, {}
    for arm in ARMS:
        rows = [run(ws, arm, capacity, gates.get(arm), thresholds.get(arm, .5))[0] for ws in data["test"]]
        per_stream[arm] = rows
        summary[arm] = {k: sum(r[k] for r in rows) for k in rows[0]}
        summary[arm]["combined_work"] = summary[arm]["row_work"] + summary[arm]["map_work"]
    contrasts = {}
    for arm in ARMS[1:]:
        # Stream, not episode, is the resampling unit.
        d = [b["row_work"] - a["row_work"] for a, b in zip(per_stream["cold"], per_stream[arm], strict=True)]
        rng = random.Random(1212)
        boot = sorted(stats.mean(rng.choices(d, k=len(d))) for _ in range(2000))
        contrasts[arm] = {"mean_row_work_delta_per_stream": stats.mean(d), "ci95": [boot[50], boot[1949]]}
    return {"schema": VERSION, "streams": {s: len(v) for s, v in data.items()}, "length": length,
            "capacity": capacity, "training_pairs": len(labels),
            "positive_rate": stats.mean(r["label"] for r in labels),
            "thresholds": thresholds, "summary": summary, "contrasts": contrasts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bench", "labels"))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--levels", type=int, nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    splits = ("train", "dev", "test") if args.mode == "bench" else ("train",)
    roots = {s: os.environ.get("DG_TASTE12_"+s.upper()+"_ROOT") for s in splits}
    if (not all(roots.values()) or args.count < 1 or args.length < 2 or args.capacity < 1
            or len(set(args.levels)) != len(args.levels)):
        parser.error("provide roots, positive size/capacity, length >=2, distinct levels")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        if args.mode == "bench":
            json.dump(campaign(roots, args.count, args.levels, args.length, args.capacity), out, indent=2)
        else:
            for ws in dataset(roots["train"], "train", args.count, args.levels, args.length):
                _, labels, receipts = run(ws, "indexed", args.capacity, collect=True, work=True)
                record = {"stream": ws[0]["stream_id"], "receipts": receipts, "candidate_labels": labels}
                out.write(json.dumps(record)+"\n")


if __name__ == "__main__":
    main()
