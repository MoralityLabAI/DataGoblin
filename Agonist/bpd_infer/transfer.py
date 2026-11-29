"""Frozen-checkpoint transfer: BPD-INFER-02 and INFER-06B last-token probes.

Replay policies are evaluated prospectively from one exact all-depth trace.
Reported visit costs are counterfactual; the collection wall time is real.
Last-token predictors are diagnostics, not a compressed KV implementation.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .algebra import StateSpaceSpec
from .backend import AgonistBPDInferenceBackend, build_tiny_native_aleph, file_sha256, load_native_aleph_checkpoint
from .benchmarks import build_capability_panel
from .tournament import score_semantic_logits
from .watchdog import RAMWatchdog

DEPTHS = (1, 2, 3, 4, 6, 8)
THRESHOLDS = (-0.1, -0.03, -0.01, 0.0, 0.01, 0.03, 0.1)
CONF_THRESHOLDS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def collect(backend, items, calibration):
    records = []
    for item in items:
        backend.watchdog.check("before_root")
        out = backend.forward_incremental_depths(item["token_ids"], depths=DEPTHS, calibration=calibration)
        scores = [
            score_semantic_logits(out["logits"][k], item["option_tokens"], item["q_values"], item["optimal_indices"])
            for k in DEPTHS
        ]
        hidden = np.stack([out["hidden_last"][k].numpy() for k in DEPTHS])
        probs = [
            torch.softmax(out["logits"][k][item["option_tokens"]].float(), dim=0).cpu().numpy()
            for k in DEPTHS
        ]
        records.append({
            "id": item["id"], "family": item["family"], "n": len(item["token_ids"]),
            "scores": scores, "hidden": hidden, "probs": probs,
            "tel": out["telemetry"], "elapsed_ms": out["total_ms"],
        })
    return records


def policy_choice(row, arm, threshold, cal):
    if arm == "fixed":
        return DEPTHS.index(threshold)
    for i, tel in enumerate(row["tel"][:-1]):
        if arm == "confidence":
            stop = tel["top2_margin"] >= threshold
        elif arm in {"bpd", "logits"}:
            stop = cal.predict_delta_v(tel, use_bpd=arm == "bpd") <= threshold
        else:
            raise ValueError("unknown policy")
        if stop:
            return i
    return len(DEPTHS) - 1


def grade(rows, arm, threshold, cal, cost):
    results = []
    for row in rows:
        i = policy_choice(row, arm, threshold, cal)
        k = DEPTHS[i]
        # Each adaptive decision has to execute its own exit tail.
        visits_per_token = 1 + 10 * k + 3 * (1 if arm == "fixed" else i + 1)
        s = row["scores"][i]
        results.append({
            "id": row["id"], "family": row["family"], "k": k,
            "correct": s["correct"], "regret": s["regret"], "optimal_mass": s["optimal_mass"],
            "block_token_visits": visits_per_token * row["n"],
            "utility": s["optimal_mass"] - cost * visits_per_token / 10,
        })
    metrics = {
        "accuracy": statistics.mean(int(x["correct"]) for x in results),
        "mean_regret": statistics.mean(x["regret"] for x in results),
        "mean_optimal_mass": statistics.mean(x["optimal_mass"] for x in results),
        "mean_k": statistics.mean(x["k"] for x in results),
        "mean_block_token_visits": statistics.mean(x["block_token_visits"] for x in results),
        "mean_utility": statistics.mean(x["utility"] for x in results),
    }
    return metrics, results


def select_and_test(dev, test, cal, cost):
    grids = {
        "fixed": DEPTHS, "confidence": CONF_THRESHOLDS, "bpd": THRESHOLDS, "logits": THRESHOLDS,
    }
    report = {}
    for arm, grid in grids.items():
        candidates = [(t, grade(dev, arm, t, cal, cost)[0]) for t in grid]
        # Stable tie-breaking by fewer visits, then order in the preregistered grid.
        threshold, best = max(candidates, key=lambda x: (
            x[1]["mean_utility"], -x[1]["mean_block_token_visits"],
        ))
        heldout, roots = grade(test, arm, threshold, cal, cost)
        report[arm] = {
            "selected_on_dev": threshold, "dev": best, "dev_grid": candidates,
            "test": heldout, "test_roots": roots,
        }
    return report


def ridge(x, y, penalty=1.0):
    """Centered affine ridge, using the smaller primal/dual system."""
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    if xc.shape[0] < xc.shape[1]:
        w = xc.T @ np.linalg.solve(xc @ xc.T + penalty * np.eye(len(xc)), yc)
    else:
        w = np.linalg.solve(xc.T @ xc + penalty * np.eye(xc.shape[1]), xc.T @ yc)
    return w, ym - xm @ w


def pack(rows, max_options):
    hidden = np.stack([row["hidden"] for row in rows]).astype(np.float64)
    y = np.zeros((len(rows), len(DEPTHS), max_options))
    mask = np.zeros_like(y, dtype=bool)
    for i, row in enumerate(rows):
        for j, p in enumerate(row["probs"]):
            y[i, j, :len(p)] = p
            mask[i, j, :len(p)] = True
    return hidden, y, mask


def rmse(pred, target, mask):
    return float(np.sqrt(np.mean((pred[mask] - target[mask]) ** 2)))


def top1(pred, target, mask):
    return float(np.mean(
        np.where(mask, pred, -np.inf).argmax(axis=-1) == np.where(mask, target, -np.inf).argmax(axis=-1)
    ))


def quotient_probes(train, test, cal, ranks, seed):
    max_options = max(len(p) for row in train for p in row["probs"])
    if any(len(p) > max_options for row in test for p in row["probs"]):
        raise ValueError("held-out option geometry exceeds training geometry; preregister a wider output")
    x, y, _ = pack(train, max_options)
    tx, ty, mask = pack(test, max_options)
    # Only equally spaced depths 1..4 support a common one-loop transition fit.
    # Direct predictors can target K6/K8; extrapolate one loop at a time.
    rng = np.random.default_rng(seed)
    start = x[:, 0]
    mean = start.mean(axis=0)
    pca = np.linalg.svd(start - mean, full_matrices=False)[2].T
    random_basis, _ = np.linalg.qr(rng.normal(size=(start.shape[1], max(ranks))))
    bpd = cal.bpd_basis.detach().cpu().numpy().astype(np.float64)
    rows = []
    for horizon in (2, 4, 8):
        idx = DEPTHS.index(horizon) + 1
        targets = y[:, :idx].reshape(len(x), -1)
        learned = ridge(start, targets)[0]
        shuffled = ridge(start, targets[rng.permutation(len(x))])[0]
        bases = {
            "continuation_supervised": np.linalg.svd(learned, full_matrices=False)[0],
            "shuffled_targets": np.linalg.svd(shuffled, full_matrices=False)[0],
            "ordinary_pca": pca, "random": random_basis, "weighted_delta_bpd_proxy": bpd,
        }
        # Freeze ranks jointly: every arm must have the same available column count.
        available = min(basis.shape[1] for basis in bases.values())
        for rank in ranks:
            if rank > available:
                continue
            for arm, basis in bases.items():
                p = basis[:, :rank]
                z, tz = (x - mean) @ p, (tx - mean) @ p
                dw, db = ridge(z[:, 0], targets)
                direct = (tz[:, 0] @ dw + db).reshape(len(tx), idx, max_options)
                last = min(horizon, 4)
                aw, ab = ridge(z[:, :last-1].reshape(-1, rank), z[:, 1:last].reshape(-1, rank))
                rw, rb = ridge(z[:, :last].reshape(-1, rank), y[:, :last].reshape(-1, max_options))
                state = tz[:, 0]
                pred = []
                for k in range(1, 9):
                    if k in DEPTHS:
                        pred.append(state @ rw + rb)
                    state = state @ aw + ab
                rollout = np.stack(pred, axis=1)
                rows.append({
                    "horizon": horizon, "rank": rank, "arm": arm,
                    "direct_rmse": rmse(direct, ty[:, :idx], mask[:, :idx]),
                    "direct_agreement": top1(direct, ty[:, :idx], mask[:, :idx]),
                    "rollout_rmse": rmse(rollout, ty, mask),
                    "rollout_agreement": top1(rollout, ty, mask),
                    "extension_rmse_k8": rmse(rollout[:, -1], ty[:, -1], mask[:, -1]),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizer-sha256")
    parser.add_argument("--per-family", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--loop-cost", type=float, default=0.01)
    parser.add_argument("--max-rss-gib", type=float, default=8.0)
    parser.add_argument("--min-free-gib", type=float, default=2.0)
    parser.add_argument("--max-wall-seconds", type=float, default=3600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.per_family < 1 or args.rank < 4 or args.threads < 1 or args.out.exists():
        parser.error("invalid panel/rank/threads or output already exists")
    if not math.isfinite(args.loop_cost) or args.loop_cost < 0:
        parser.error("invalid cost")
    torch.set_num_threads(args.threads)
    watchdog = RAMWatchdog(
        max_rss_gib=args.max_rss_gib, min_free_ram_gib=args.min_free_gib,
        max_wall_seconds=args.max_wall_seconds,
    )
    if args.fixture:
        spec = StateSpaceSpec.tiny_aleph(width=64, vocab=256)
        dtype = torch.float32
        model = build_tiny_native_aleph(width=64, vocab=256, dtype=dtype, seed=1401)
        tokenizer = None
        provenance = {"kind": "random_weight_fixture", "seed": 1401}
    else:
        if not all([args.checkpoint, args.checkpoint_sha256, args.tokenizer, args.tokenizer_sha256]):
            parser.error("require immutable checkpoint and tokenizer paths and full SHA-256 digests")
        from tokenizers import Tokenizer

        if file_sha256(args.tokenizer) != args.tokenizer_sha256:
            parser.error("tokenizer digest mismatch")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        spec = StateSpaceSpec.aleph_1b()
        dtype = torch.bfloat16
        model, sha = load_native_aleph_checkpoint(
            args.checkpoint, expected_sha256=args.checkpoint_sha256, dtype=dtype, watchdog=watchdog,
        )
        provenance = {"kind": "native_frozen", "checkpoint_sha256": sha, "tokenizer_sha256": args.tokenizer_sha256}
    backend = AgonistBPDInferenceBackend(model, spec, dtype=dtype, watchdog=watchdog)
    panels = {
        split: build_capability_panel(split, per_family=args.per_family, tokenizer=tokenizer)
        for split in ("train", "dev", "ood")
    }
    ids = [item["id"] for panel in panels.values() for item in panel]
    if len(set(ids)) != len(ids):
        raise ValueError("root ID leakage")
    # Identical tokenized tasks across splits would undermine transfer; fail closed.
    roots = {}
    for split, panel in panels.items():
        for item in panel:
            tokens = tuple(item["token_ids"])
            if tokens in roots and roots[tokens] != split:
                raise ValueError("cross-split tokenized prompt collision")
            roots[tokens] = split
    start = time.perf_counter()
    cal = backend.fit_bpd_calibration(
        panels["train"], depths=DEPTHS, rank=args.rank, loop_cost=args.loop_cost, seed=1401,
    )
    train, dev, test = (collect(backend, panels[s], cal) for s in ("train", "dev", "ood"))
    selection = select_and_test(dev, test, cal, args.loop_cost)
    probe_rows = quotient_probes(train, test, cal, (4, 8, 16, 32), 1401)
    receipt = {
        "schema": "bpd.infer.02.06b.transfer.v1", "provenance": provenance,
        "depths": DEPTHS, "rank": args.rank, "loop_cost": args.loop_cost,
        "roots": {split: [item["id"] for item in panel] for split, panel in panels.items()},
        "policies": selection, "quotient_probes": probe_rows,
        "collection_and_fit_seconds": time.perf_counter() - start,
        "watchdog": watchdog.snapshot(),
        "scope": "all-depth replay policy estimates and last-token predictive probes; no native speed or KV claim",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
