"""Independent CATLOOP-15 information and paired-score receipt audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ARMS = (
    "terminal", "visible", "clean", "flip10", "flip25", "flip40",
    "flip50", "inverted", "random_null", "shuffled",
)
SEEDS = (401, 419, 443, 467, 491, 503)
N_LABELS = 1152
N_READOUT = 192


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def same_number(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-10, rel_tol=0)


def information(counts: list) -> tuple[float, float, float]:
    require(isinstance(counts, list) and len(counts) == 2, "visible strata")
    for a in counts:
        require(isinstance(a, list) and len(a) == 2, "hidden strata")
        for b in a:
            require(isinstance(b, list) and len(b) == 2, "target strata")
            require(all(type(v) is int and v >= 0 for v in b), "integer counts")
    n = sum(v for a in counts for b in a for v in b)
    require(n > 0, "empty contingency")
    mi = entropy = agreement = 0.0
    for a in counts:
        nb = [sum(b) for b in a]
        nz = [sum(a[b][z] for b in range(2)) for z in range(2)]
        na = sum(nb)
        if not na:
            continue
        for b in range(2):
            if nb[b]:
                entropy -= nb[b] / n * math.log2(nb[b] / na)
            agreement += a[b][b] / n
            for z in range(2):
                c = a[b][z]
                if c:
                    mi += c / n * math.log2(c * na / (nb[b] * nz[z]))
    return mi, entropy, agreement


def score(row: dict) -> tuple[float, float]:
    bits = row["outcomes"]
    require(len(bits) == N_READOUT, "readout size")
    require(all(isinstance(b, str) and len(b) == 3 and set(b) <= {"0", "1"} for b in bits),
            "readout bits")
    acc = sum(b[0] == "1" for b in bits) / N_READOUT
    sem = sum(b[:2] == "11" for b in bits) / N_READOUT
    require(same_number(acc, row["accuracy"]) and same_number(sem, row["semantic"]),
            "readout metric mismatch")
    return acc, sem


def audit(data: dict) -> dict:
    require(data["schema"] == "catloop.information.pilot.v1", "schema")
    cfg = data["cfg"]
    require(tuple(cfg["teacherSeeds"]) == SEEDS and tuple(cfg["arms"]) == ARMS, "experiment grid")
    require((cfg["replicas"], cfg["updates"], cfg["batch"], cfg["test"]) == (2, 96, 12, 192),
            "budget contract")
    require(cfg["auxWeight"] == 0.5 and data["modelCalls"] == 0, "auxiliary contract")
    targets = {}
    for row in data["targetReceipts"]:
        key = (row["teacherSeed"], row["rep"])
        require(key not in targets, "duplicate target record")
        require(row["seed"] == key[0] + 20000 + key[1] * 100000, "seed mapping")
        rec = {}
        for x in row["information"]:
            arm, counts = x["arm"], x["counts"]
            require(arm in ARMS[1:] and arm not in rec, "target arm")
            mi, ent, acc = information(counts)
            require(sum(v for a in counts for b in a for v in b) == N_LABELS, "target budget")
            require(same_number(mi, x["conditionalMI"]), "MI mismatch")
            require(same_number(ent, x["conditionalEntropy"]), "entropy mismatch")
            require(same_number(acc, x["hiddenAgreement"]), "agreement mismatch")
            rec[arm] = counts
        require(set(rec) == set(ARMS[1:]), "incomplete targets")
        clean = rec["clean"]
        require(rec["inverted"] == [[list(reversed(b)) for b in a] for a in clean], "inversion")
        for counts in rec.values():
            require([[sum(b) for b in a] for a in counts] == [[sum(b) for b in a] for a in clean],
                    "oracle marginals changed")
        if row["teacherVisibleAccuracy"] == 1:
            for arm in ("random_null", "shuffled"):
                require([sum(b[1] for b in a) for a in rec[arm]] ==
                        [sum(b[1] for b in a) for a in clean], "prevalence mismatch")
        targets[key] = row["seed"]
    roots = {(seed, rep) for seed in SEEDS for rep in range(2)}
    require(set(targets) == roots, "target coverage")
    scores = {}
    tokens = {}
    for row in data["results"]:
        root = (row["teacherSeed"], row["rep"])
        arm = row["arm"]
        key = (*root, arm)
        require(root in roots and arm in ARMS and key not in scores, "fit coverage")
        require(row["seed"] == targets[root], "fit seed")
        require(row["labels"] == N_LABELS, "terminal budget")
        require(row["auxLabels"] == (0 if arm == "terminal" else N_LABELS), "auxiliary budget")
        tokens.setdefault(root, row["tokens"])
        require(tokens[root] == row["tokens"], "token yoking")
        require([s["update"] for s in row["stages"]] == [48, 96], "stage grid")
        for stage in row["stages"]:
            score(stage["ordinary"])
            score(stage["long"])
        scores[key] = score(row["stages"][-1]["long"])[0]
    require(len(scores) == len(roots) * len(ARMS), "missing fits")
    pairs = [
        {"teacher_seed": seed, "rep": rep,
         "difference": scores[seed, rep, "clean"] - scores[seed, rep, "flip50"]}
        for seed in SEEDS for rep in range(2)
    ]
    for row in data["paired"]:
        key = (row["teacherSeed"], row["rep"])
        require(same_number(row["clean"], scores[(*key, "clean")]), "clean pair")
        require(same_number(row["flip50"], scores[(*key, "flip50")]), "control pair")
    return {
        "schema": "datagoblin.catloop.information_audit.v1",
        "verified_fits": len(scores),
        "verified_contingencies": len(targets) * (len(ARMS) - 1),
        "teacher_clusters": len(SEEDS),
        "paired": pairs,
        "mean_difference": sum(p["difference"] for p in pairs) / len(pairs),
        "training_ready": False,
        "scope": "Arithmetic replay of stored labels and predictions; no independent retraining or promotion.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(args.input.stat().st_size <= 4 * 1024 * 1024, "receipt byte limit")
    raw = args.input.read_bytes()
    result = audit(json.loads(raw))
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
