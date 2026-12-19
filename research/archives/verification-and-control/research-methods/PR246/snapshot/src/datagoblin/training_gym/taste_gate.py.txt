"""DG-TASTE-09: paired prospective utility labels for learning theory registration."""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics as stats
from copy import deepcopy
from fractions import Fraction

from . import taste_criticism as c
from .taste_gate_fit import FEATURES

VERSION = "dg-taste-09-v1"


def generate(root, split, task, index, difficulty=16):
    return c.generate(root + ":" + VERSION, split, task, index, difficulty)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def query(session, row, receipt, register=False):
    info = next(x for x in receipt["frontier"] if x["row"] == row)
    forecast = info["mixture" if register else "base"]
    return session.submit({"kind": "query", "row": row, "forecast": forecast, "receipt": receipt})


def best_base_query(receipt):
    return max(receipt["frontier"], key=lambda r: (Fraction(r["base_gain"]), -r["row"]))["row"]


def prefix(ep):
    """Common acquisition policy through a preregistered checkpoint."""
    session = c.Session(ep)
    # One, two or three initial experiments at the three levels.
    for _ in range(ep.public["difficulty"] - 15):
        receipt = c.Model(session.observation()).receipt()
        query(session, best_base_query(receipt), receipt)
    return session


def checkpoint(session, split):
    """Public-only snapshot. No final labels, hidden category or postfork results."""
    p = session.observation()
    model = c.Model(p)
    receipt = model.receipt()
    code = deepcopy(c.propose(p))
    registration = model.registration(code)
    mask = int(registration["mask"])
    history, targets = p["history"], p["holdout_rows"]
    mismatches = len(registration["fit_mismatches"])
    best_base = min(sum(((m >> r) & 1) != y for r, y in history) for m in model.post.weights)

    def disagreement(rows):
        return float(stats.mean((c.singleton(p, mask, r) - model.base.probability(r))**2 for r in rows))

    rows = [r["row"] for r in receipt["frontier"]]
    if not rows:
        raise ValueError("registration checkpoint must precede final experiment")
    features = [
        registration["description_bits"], best_base - mismatches, mismatches / len(history),
        len(history), p["remaining_budget"], float(model.base.risk(targets)),
        disagreement(targets), disagreement(rows), math.log(float(Fraction(p["peak_e"]))),
        math.log(float(Fraction(receipt["base_evidence"]["bayes_factor"]))),
        float(max(Fraction(r["base_gain"]) for r in receipt["frontier"])), p["noise_tenths"] / 10,
    ]
    snapshot = {"observation": p, "candidate": code, "registration": registration}
    return {"id": p["id"], "split": split, "schema": VERSION, "feature_names": list(FEATURES),
            "features": features, "snapshot_sha256": digest(snapshot), "snapshot": snapshot,
            "heuristic": best_base > mismatches or Fraction(p["peak_e"]) >= 2}


def finish(session, register):
    receipt = c.Model(session.observation()).receipt()
    forecasts = [r["mixture" if register else "base"] for r in receipt["targets"]]
    grade = session.submit({
        "kind": "finish", "adopt": -2 if register else -1,
        "forecasts": forecasts, "abstain": [False] * len(forecasts), "receipt": receipt,
        "notes": {"assumption": "Both branches use the common base acquisition policy.",
                  "limitation": "One proposed theory, one registration checkpoint, fixed complexity price.",
                  "next_test": "Repeat the paired comparison on a fresh mechanism family."},
    })
    return grade, forecasts


def paired(ep, split, include_work=False):
    """Fork before registration; hold query choices and observations fixed.

    Full checked stage-eight Session receipts are used in both branches. The
    base branch chooses every subsequent query using only its public state.
    """
    base = prefix(ep)
    row = checkpoint(base, split)
    treatment = deepcopy(base)
    s = row["snapshot"]
    treatment.submit({"kind": "register", "code": s["candidate"], "registration": s["registration"]})
    observations = []
    while base.observation()["remaining_budget"]:
        rb = c.Model(base.observation()).receipt()
        rt = c.Model(treatment.observation()).receipt()
        chosen = best_base_query(rb)
        left = query(base, chosen, rb)
        right = query(treatment, chosen, rt, True)
        if left != right:
            raise AssertionError("paired observations diverged")
        observations.append(left)
    b, bf = finish(base, False)
    t, tf = finish(treatment, True)
    if b["spent"] != t["spent"] or b["registered"] != 0 or t["registered"] != 1:
        raise AssertionError("unmatched fork")
    if not b["work_verified"] or not t["work_verified"]:
        raise AssertionError("unverified branch")
    gross = b["brier"] - t["brier"]
    price = float(t["description_bits"] * Fraction(s["observation"]["complexity_loss_per_bit"]))
    delta = b["penalized_loss"] - t["penalized_loss"]
    if not math.isclose(delta, gross-price, abs_tol=1e-12):
        raise AssertionError("utility accounting mismatch")
    row.update(continue_loss=b["penalized_loss"], register_loss=t["penalized_loss"],
               gross_gain=gross, description_cost=price, delta=delta, label=int(delta > 0))
    if include_work:
        row["work"] = {
            "common_queries_after_checkpoint": observations,
            "continue_forecasts": bf, "register_forecasts": tf,
            "continue_brier": b["brier"], "register_brier": t["brier"],
            "complexity_bits": t["description_bits"], "experiment_spend": b["spent"],
            "registered_theory_final": treatment.observation()["theories"][0],
            "decision_label": "register" if delta > 0 else "continue",
            "accounting": "continue_brier - register_brier - description_cost = delta",
        }
    else:
        row.pop("snapshot")
    return row


def attach_activations(rows, records, shuffle=False):
    """Join externally captured, frozen predecision vectors by ID and snapshot hash.

    This validates declarations and alignment, not actual runtime provenance.
    """
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("activation IDs do not match checkpoint IDs")
    ordered = [by_id[r["id"]] for r in rows]
    if any(a.get("snapshot_sha256") != r["snapshot_sha256"] or a.get("capture_phase") != "predecision"
           for a, r in zip(ordered, rows, strict=True)):
        raise ValueError("wrong activation checkpoint")
    producer = {a.get("producer_sha") for a in ordered}
    if len(producer) != 1 or not all(isinstance(x, str) and x for x in producer):
        raise ValueError("one frozen activation producer is required")
    vectors = [a["vector"] for a in ordered]
    if not vectors or not isinstance(vectors[0], list) or not 1 <= len(vectors[0]) <= 256:
        raise ValueError("invalid activation width")
    width = len(vectors[0])
    if any(not isinstance(v, list) or len(v) != width or any(
        type(x) not in (float, int) or not math.isfinite(x) for x in v
    ) for v in vectors):
        raise ValueError("invalid activation vector")
    if shuffle:
        vectors = list(vectors)
        random.Random(909).shuffle(vectors)
    return [{**r, "features": [*r["features"], *v]} for r, v in zip(rows, vectors, strict=True)]
