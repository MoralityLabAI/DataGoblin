"""Arithmetic audit of CATLOOP-17 held-out teacher predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

SEEDS = (401, 419, 443, 467, 491, 503)
TARGETS = ("clean", "inverted", "flip25", "flip50", "visible")
MODES = ("pulse", "sustained")
RIDGES = ("ridge_cheap", "ridge_h4_no_mi", "ridge_full")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def mean(xs: list[float]) -> float:
    require(bool(xs), "empty group")
    # Match the upstream sequential floating reduction order.
    value = 0.0
    for x in xs:
        value += x
    return value / len(xs)


def close(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-8


def feature(row: dict, key: str) -> float:
    return row["information"][key] if key in ("mi", "agreement") else row[key]


def predict(model: dict, rows: list[dict]) -> list[float]:
    keys, scale, coef = model["keys"], model["scales"], model["coef"]
    require(len(keys) == len(scale) == len(coef), "model shape")
    require(all(math.isfinite(s) and s > 0 for s in scale), "invalid scale")
    centers = [mean([feature(row, key) for row in rows]) for key in keys]
    result = []
    for row in rows:
        value = 0.0
        for i, key in enumerate(keys):
            value += coef[i] * ((feature(row, key) - centers[i]) / scale[i])
        result.append(value)
    return result


def selection(rows: list[dict], predictions: list[float]) -> tuple[str, float]:
    require(len(rows) == len(predictions) == 5, "candidate count")
    require(all(math.isfinite(x) for x in predictions), "nonfinite prediction")
    best = 0
    for i in range(1, len(rows)):
        if predictions[i] > predictions[best] + 1e-12:
            best = i
    return rows[best]["target"], max(row["actual"] for row in rows) - rows[best]["actual"]


def audit(data: dict) -> dict:
    require(data["schema"] == "catloop.valuation.pilot.v1", "schema")
    require(data["modelCalls"] == 0, "model calls")
    config = data["config"]
    require(tuple(config["teacherSeeds"]) == SEEDS, "teacher grid")
    require(tuple(config["targets"]) == TARGETS and tuple(config["modes"]) == MODES, "target grid")
    require(config["lambda"] == 10 and config["margin"] == 0.005, "frozen protocol")
    groups: dict[tuple, list] = {}
    for row in data["features"]:
        key = (row["teacherSeed"], row["seed"], row["start"], row["mode"])
        groups.setdefault(key, []).append(row)
    require(len(groups) == 48, "group count")
    for key, rows in groups.items():
        teacher, seed, start, mode = key
        require(teacher in SEEDS and seed in (teacher + 30000, teacher + 130000), "seed mapping")
        require(start in (24, 64) and mode in MODES, "fork grid")
        require(tuple(row["target"] for row in rows) == TARGETS, "candidate order")
    folds = {}
    for fold in data["folds"]:
        key = (fold["heldTeacher"], fold["mode"])
        require(key not in folds, "duplicate fold")
        require(fold["trainTeachers"] == [s for s in SEEDS if s != key[0]], "teacher leakage")
        require(set(fold["models"]) == set(RIDGES), "model grid")
        for name, model in fold["models"].items():
            require(model["n"] == 100 and model["keys"] == data["featureSets"][name], "fit shape")
        folds[key] = fold
    require(set(folds) == {(s, m) for s in SEEDS for m in MODES}, "fold coverage")
    seen = set()
    primary = []
    verified = 0
    for dec in data["decisions"]:
        key = (dec["teacherSeed"], dec["seed"], dec["start"], dec["mode"])
        require(key in groups and key not in seen, "decision coverage")
        seen.add(key)
        rows = groups[key]
        fold = folds[(key[0], key[3])]
        results = {r["method"]: r for r in dec["results"]}
        for name, model in fold["models"].items():
            pred = predict(model, rows)
            rec = results[name]
            require(len(rec["predictions"]) == 5, "prediction shape")
            require(all(close(a, b) for a, b in zip(pred, rec["predictions"], strict=True)),
                    "prediction mismatch")
            target, regret = selection(rows, pred)
            require(target == rec["selected"] and close(regret, rec["regret"]), "ridge regret")
            verified += 1
        target, regret = selection(rows, [r["h16"] for r in rows])
        require(target == results["h16"]["selected"] and close(regret, results["h16"]["regret"]),
                "H16 regret")
        if key[3] == "sustained":
            primary.append(results["ridge_full"]["regret"] - regret)
    require(seen == set(groups), "missing decisions")
    delta = mean(primary)
    require(close(delta, data["meanPrimaryDelta"]), "primary mismatch")
    online = {row["method"]: row for row in data["cost"]["online"]}
    require(online["ridge"]["updates"] == 52 and online["h16"]["updates"] == 112, "update counts")
    fields = ("trainForward", "trainReverse", "goalGradientForward", "goalGradientReverse",
              "teacherForward", "calibrationForward")
    visits = {m: sum(online[m][k] for k in fields) for m in ("ridge", "h16")}
    return {"schema": "datagoblin.catloop.valuation_audit.v1", "verified_decisions": len(seen),
            "verified_ridge_predictions": verified, "mean_primary_delta": delta,
            "online_counted_visits": visits, "training_ready": False,
            "scope": "Stored coefficient/prediction arithmetic and declared custody; no independent fit or timing."}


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
