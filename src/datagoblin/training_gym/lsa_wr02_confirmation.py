"""Locked two-panel confirmation of the WR02 pilot (CPU only)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import lsa_wr02 as wr

PANELS = {"P1": 270201, "P2": 270202}
FAMILIES = ("belief", "horn")
PILOT_SEEDS = range(260201, 260209)
PRIMARY = (
    ("B1", "belief", "A:T25:300:macro", 1, .02),
    ("B2", "belief", "A:T25:300:target:true_minus_shuffled", 1, .05),
    ("H1", "horn", "A:T25:100:target", -1, .05),
)


def ids(data):
    return {r["id"] for rows in data.values() for r in rows}


def panels(root=wr.ROOT):
    excluded = wr.historical_ids(root)
    old = set(excluded)
    p = wr.PROFILES["pilot"]
    for seed in PILOT_SEEDS:
        old.update(ids(wr.panel(seed, p["count"], p["eval_count"], excluded)))
    p = wr.PROFILES["confirm"]
    result = {}
    for key, seed in PANELS.items():
        data = wr.panel(seed, p["count"], p["eval_count"], old)
        keys = ids(data)
        wr.require(len(keys) == sum(map(len, data.values())) and not keys & old,
                   "confirmation root collision")
        old.update(keys)
        result[key] = data
    return result


def prepare(family, panel_name, out, *, root=wr.ROOT):
    wr.require(family in FAMILIES and panel_name in PANELS, "registered confirmation cell")
    data_panels = panels(root)
    plan = {k: {s: wr.digest(rows) for s, rows in data.items()}
            for k, data in data_panels.items()}
    data = data_panels[panel_name]
    p = wr.PROFILES["confirm"]
    frozen = wr.read(root / "reports/lsa_wr01/round1" / (family + "_frozen.json"))
    a = frozen["proposal"]["architecture"]
    b = wr.baseline_arch(a)
    wr.validate_arch(a)
    for arch, key in ((a, "identity"), (b, "baseline_identity")):
        identity = frozen[key]
        wr.require(identity["pin"] == wr.LSA_PIN and
                   identity["full_architecture_sha256"] == wr.digest(arch), "identity mismatch")
    placebo, corruption = wr.shuffled_rows(data["train"], PANELS[panel_name] + 1)
    host = {"profile": "confirm", "family": family, "data": data,
            "data_seed": PANELS[panel_name], "placebo": placebo, "corruption": corruption,
            **wr.CUSTODY}
    keys = [f"{arch}:{cond}:{step}:{metric}" for arch in ("A", "B")
            for cond in wr.CONDITIONS for step in p["steps"] for metric in wr.METRICS]
    paired = [k for k in keys if k.split(":")[1] != "T0"]
    request = {"schema": "dg.lsa_wr02.confirmation.v1", "family": family,
               "profile": "confirm", "architecture": {"A": a, "B": b},
               "source_frozen_sha256": frozen["frozen_sha256"], "native_rechecked": False,
               "host_sha256": wr.digest(host), "steps": p["steps"], "seed_count": len(p["seeds"]),
               "count": p["count"], "eval_count": p["eval_count"], "conditions": wr.CONDITIONS,
               "sampler": wr.baseline_recipe(), "task_definitions": wr.DESCRIPTIONS,
               "forecast_keys": keys, "pair_keys": paired, "panel": panel_name,
               "panel_commitments": plan, **wr.CUSTODY}
    request["historical_reference"] = wr.historical_reference(root, family, request)
    pilot = wr.read(root / "reports/lsa_wr02/pilot_log_summary.json")
    rows = next(x["rows"] for x in pilot["data"] if x["family"] == family)
    win = {(x["arch"], x["condition"], x["step"], x["metric"]): x["positive"]
           for x in rows if x["contrast"] == "vs_zero"}
    forecast = dict(request["historical_reference"]["forecast"])
    probabilities = {}
    for key in paired:
        arch, condition, step, metric = key.split(":")
        probabilities[key] = (win[(arch, condition, min(int(step), 300), metric)] + 1) / 6
    forecast["benefit_probability"] = probabilities
    forecast["mechanism"] = "Pilot sign frequency with Beta(1,1) smoothing; absolute bins from WR01."
    forecast["falsifier"] = "Frozen prospective scores and preregistered directional replication gates."
    request["pilot_summary_sha256"] = wr.digest(pilot)
    wr.validate_forecast(request, forecast)
    record = {"request_sha256": wr.digest(request), "forecast": forecast, "mock": False,
              "forecast_source": "pilot_sign_calibrated", **wr.CUSTODY}
    record["frozen_sha256"] = wr.digest(record)
    out = Path(out)
    wr.write(out / "host.json", host)
    wr.write(out / "request.json", request)
    wr.write(out / "frozen.json", record)
    return request


def sign_p(deltas):
    positive = sum(x > 0 for x in deltas)
    n = sum(x != 0 for x in deltas)
    return sum(math.comb(n, k) for k in range(positive, n+1)) / (2**n)


def holm(raw):
    result = {}
    running = 0.
    for i, (key, p) in enumerate(sorted(raw.items(), key=lambda kv: kv[1])):
        running = max(running, min(1., (len(raw)-i)*p))
        result[key] = running
    return result


def analyze(root, out):
    root = Path(root)
    cells = {}
    commits = []
    seeds = set(wr.PROFILES["confirm"]["seeds"])
    for path in root.rglob("report.json"):
        report = wr.read(path)
        protocol = wr.read(path.parent / "protocol.json")
        req = protocol["request"]
        key = (req["family"], req["panel"])
        wr.require(key not in cells, "duplicate result")
        wr.require(report["rows"] == report["expected_rows"] == 240, "incomplete tournament")
        wr.require(report["forecast_source"] == "pilot_sign_calibrated" and not report["mock"],
                   "incorrect forecast provenance")
        commits.append(wr.digest(req["panel_commitments"]))
        cells[key] = report
    wr.require(set(cells) == {(f, p) for f in FAMILIES for p in PANELS}, "missing registered cell")
    wr.require(len(set(commits)) == 1, "panel commitment mismatch")
    results = []
    for name, family, key, direction, threshold in PRIMARY:
        by_panel = {}
        for panel_name in PANELS:
            rows = [x for x in cells[(family, panel_name)]["paired_effects"] if x["key"] == key]
            wr.require(len(rows) == len(seeds) and {x["seed"] for x in rows} == seeds,
                       "incomplete seed contrasts")
            by_panel[panel_name] = {x["seed"]: direction*x["delta"] for x in rows}
        means = {p: sum(v.values())/len(seeds) for p, v in by_panel.items()}
        blocks = {s: sum(v[s] for v in by_panel.values())/len(PANELS) for s in sorted(seeds)}
        positive = sum(v > 0 for v in blocks.values())
        results.append({"id": name, "endpoint": key, "direction": direction,
                        "family": family, "threshold": threshold, "panel_means": means,
                        "seed_blocks": blocks, "positive_blocks": positive,
                        "raw_p": sign_p(list(blocks.values())),
                        "effect_gate": all(v >= threshold for v in means.values()),
                        "sign_gate": positive >= 6})
    adjusted = holm({x["id"]: x["raw_p"] for x in results})
    for x in results:
        x["holm_p"] = adjusted[x["id"]]
        x["replicated"] = x["effect_gate"] and x["sign_gate"] and x["holm_p"] <= .05
    scores = []
    for (family, panel_name), report in sorted(cells.items()):
        forecasts = report["forecast_scores"]
        paired = [x for x in report["paired_effects"] if "brier" in x]
        scores.append({"family": family, "panel": panel_name,
                       "rps": sum(x["rps"] for x in forecasts)/len(forecasts),
                       "uniform_rps": sum(x["reference_rps"] for x in forecasts)/len(forecasts),
                       "brier": sum(x["brier"] for x in paired)/len(paired),
                       "historical_brier": sum(x["historical_brier"] for x in paired)/len(paired)})
    result = {"schema": "dg.lsa_wr02.confirmation.summary.v1", "models": 320,
              "checkpoints": 960, "panel_commitments_sha256": commits[0],
              "primary": results, "forecast_scores": scores, **wr.CUSTODY}
    wr.write(out, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("prepare", "execute"):
        q = sub.add_parser(cmd)
        q.add_argument("--family", choices=FAMILIES, required=True)
        q.add_argument("--panel", choices=PANELS, required=True)
        q.add_argument("--out", required=True)
    q = sub.add_parser("analyze")
    q.add_argument("--root", required=True)
    q.add_argument("--out", required=True)
    args = p.parse_args()
    if args.command == "analyze":
        analyze(args.root, args.out)
    else:
        out = Path(args.out)
        prepare(args.family, args.panel, out)
        if args.command == "execute":
            wr.run(out/"request.json", out/"host.json", out/"frozen.json", out/"results")


if __name__ == "__main__":
    main()
