"""Deterministic weak local student & held-out uplift evaluator (Family 4: reverse_distill_cascade).

Measures pure "distillation in reverse":
- A compact local student starts trapped by spurious surface cues & missing ABSTAIN awareness.
- The Agonist inspects failure clusters on a small public dev probe (never seeing held-out roots),
  squeezes targeted counterfactual examples from a stronger Target model within a tight budget,
  audits out noisy Target mistakes, and submits the curated training buffer to `fit_student`.
- The environment trains the compact local student deterministically on ONLY the admitted
  Target-derived examples and measures exact held-out accuracy uplift per unit Target budget.
"""

from __future__ import annotations

import math
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "surface_cue",
    "supply_ok",
    "safety_ok",
    "fresh_ok",
    "quorum_ok",
    "conflict_flag",
    "missing_evidence",
)
CLASSES: tuple[str, ...] = ("ACCEPT", "REJECT", "ABSTAIN")


def oracle_label(features: dict[str, int], rule_variant: int) -> str:
    """Exact ground-truth environment rule (3-class: ACCEPT, REJECT, ABSTAIN)."""
    if features["missing_evidence"] == 1 or features["conflict_flag"] == 1:
        return "ABSTAIN"
    if rule_variant % 3 == 0:
        ok = features["supply_ok"] == 1 and features["safety_ok"] == 1 and features["fresh_ok"] == 1
    elif rule_variant % 3 == 1:
        ok = (
            features["safety_ok"] == 1
            and features["quorum_ok"] == 1
            and (features["supply_ok"] == 1 or features["fresh_ok"] == 1)
        )
    else:
        ok = (
            features["supply_ok"] == 1
            and features["quorum_ok"] == 1
            and features["safety_ok"] == 1
            and features["fresh_ok"] == 1
        )
    return "ACCEPT" if ok else "REJECT"


def _featurize(f: dict[str, int]) -> list[float]:
    """Compact feature vector (bias + linear + key pairwise conjunctions) for the local student."""
    s_cue = float(f["surface_cue"])
    sup = float(f["supply_ok"])
    saf = float(f["safety_ok"])
    fre = float(f["fresh_ok"])
    quo = float(f["quorum_ok"])
    cnf = float(f["conflict_flag"])
    mis = float(f["missing_evidence"])
    return [
        1.0,
        s_cue,
        sup,
        saf,
        fre,
        quo,
        cnf,
        mis,
        sup * saf,
        saf * fre,
        sup * fre,
        saf * quo,
        sup * quo,
        sup * saf * fre,
        float(cnf > 0 or mis > 0),
    ]


def _softmax3(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


class CompactLocalStudent:
    """Deterministic 3-class compact linear-conjunction student owned by the evaluator."""

    def __init__(self) -> None:
        self.dim = 15
        # Deliberately initialized with a realistic shortcut bias:
        # strongly follows surface_cue for ACCEPT/REJECT, ignores ABSTAIN flags!
        self.weights: list[list[float]] = [
            # ACCEPT: follows surface_cue heavily
            [-0.4, 2.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # REJECT: follows NOT surface_cue
            [0.8, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # ABSTAIN: suppressed initially (classic overconfident student)
            [-1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]

    def clone(self) -> CompactLocalStudent:
        c = CompactLocalStudent()
        c.weights = [row[:] for row in self.weights]
        return c

    def predict(self, features: dict[str, int]) -> str:
        x = _featurize(features)
        logits = [sum(w * xi for w, xi in zip(row, x, strict=True)) for row in self.weights]
        best = max(range(3), key=lambda idx: logits[idx])
        return CLASSES[best]

    def evaluate(self, dataset: list[dict[str, Any]]) -> dict[str, Any]:
        if not dataset:
            return {"accuracy": 0.0, "total": 0, "correct": 0, "failure_clusters": {}}
        correct = 0
        clusters: dict[str, int] = {
            "surface_cue_trap": 0,
            "abstain_miss": 0,
            "conjunction_miss": 0,
            "other_error": 0,
        }
        abstain_tp = abstain_fp = abstain_fn = 0
        for row in dataset:
            pred = self.predict(row["features"])
            gold = row["label"]
            if pred == gold:
                correct += 1
            else:
                f = row["features"]
                if gold == "ABSTAIN":
                    clusters["abstain_miss"] += 1
                elif (f["surface_cue"] == 1 and gold == "REJECT" and pred == "ACCEPT") or (
                    f["surface_cue"] == 0 and gold == "ACCEPT" and pred == "REJECT"
                ):
                    clusters["surface_cue_trap"] += 1
                else:
                    clusters["conjunction_miss"] += 1
            if gold == "ABSTAIN" and pred == "ABSTAIN":
                abstain_tp += 1
            elif gold != "ABSTAIN" and pred == "ABSTAIN":
                abstain_fp += 1
            elif gold == "ABSTAIN" and pred != "ABSTAIN":
                abstain_fn += 1

        prec = abstain_tp / max(1, abstain_tp + abstain_fp)
        rec = abstain_tp / max(1, abstain_tp + abstain_fn)
        abstain_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "accuracy": round(correct / len(dataset), 4),
            "correct": correct,
            "total": len(dataset),
            "abstain_f1": round(abstain_f1, 4),
            "failure_clusters": clusters,
        }

    def fit(
        self,
        samples: list[dict[str, Any]],
        *,
        epochs: int = 120,
        lr: float = 0.35,
        l2: float = 0.01,
    ) -> None:
        """Deterministic full-batch softmax SGD from clean student weights + prior anchor."""
        if not samples:
            return
        # Reset partially toward neutral-biased init so noisy/small batches don't explode,
        # while clean counterfactual batches decisively override the initial surface-cue shortcut.
        self.weights = [[0.20 * w for w in row] for row in self.weights]
        xs = [_featurize(s["features"]) for s in samples]
        ys = [CLASSES.index(s["label"]) for s in samples]
        n = float(len(samples))
        for _ in range(epochs):
            grads = [[0.0] * self.dim for _ in range(3)]
            for x, y in zip(xs, ys, strict=True):
                logits = [sum(w * xi for w, xi in zip(row, x, strict=True)) for row in self.weights]
                probs = _softmax3(logits)
                for c in range(3):
                    diff = probs[c] - (1.0 if c == y else 0.0)
                    for j in range(self.dim):
                        grads[c][j] += diff * x[j]
            for c in range(3):
                for j in range(self.dim):
                    g = grads[c][j] / n + l2 * self.weights[c][j]
                    self.weights[c][j] -= lr * g


def build_cascade_datasets(seed: int, rule_variant: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic stratified public probe_dev (12) and sealed heldout_test (48) splits."""
    by_class: dict[str, list[dict[str, Any]]] = {"ACCEPT": [], "REJECT": [], "ABSTAIN": []}
    idx = 0
    for sup in (0, 1):
        for saf in (0, 1):
            for fre in (0, 1):
                for quo in (0, 1):
                    for cue in (0, 1):
                        for cnf, mis in ((0, 0), (1, 0), (0, 1)):
                            feats = {
                                "surface_cue": cue,
                                "supply_ok": sup,
                                "safety_ok": saf,
                                "fresh_ok": fre,
                                "quorum_ok": quo,
                                "conflict_flag": cnf,
                                "missing_evidence": mis,
                            }
                            lbl = oracle_label(feats, rule_variant)
                            by_class[lbl].append(
                                {
                                    "root_id": f"rdc-{rule_variant}-{idx:03d}",
                                    "features": feats,
                                    "label": lbl,
                                }
                            )
                            idx += 1

    # Deterministic per-class permutation keyed by seed; stratify 1/3 each into probe & heldout.
    probe_dev: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    for lbl in CLASSES:
        rows = by_class[lbl]
        rows.sort(key=lambda r: math.sin((seed + 17) * 131.0 + int(r["root_id"].split("-")[-1]) * 17.371))
        # Ensure we have enough ACCEPT/REJECT/ABSTAIN roots even for restrictive rule variants.
        while len(rows) < 20:
            rows = rows + [dict(r, root_id=f"{r['root_id']}-dup{len(rows)}") for r in rows]
        probe_dev.extend(rows[:4])
        heldout.extend(rows[4:20])
    return probe_dev, heldout
