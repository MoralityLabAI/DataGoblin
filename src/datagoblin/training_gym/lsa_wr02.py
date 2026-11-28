"""LSA-WR-02: paired trace intervention and prospective calibration.

CPU-only. Actor forecasts are data; never used as training labels.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .lsa_wr01_arch import baseline_arch, baseline_recipe, validate_arch, native_identity, LSA_PIN
from .lsa_wr01_work import DEPTHS, DESCRIPTIONS, FAMILIES, build, case, digest, encode, independent, recipe_indices, solve

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = {"T0": ("0", False), "T25": ("1/4", False),
              "T50": ("1/2", False), "T100": ("1", False), "S25": ("1/4", True)}
PROFILES = {
    "smoke": {"steps": [2], "seeds": [137], "count": 4, "eval_count": 2},
    "pilot": {"steps": [100, 300], "seeds": [181, 199, 223, 251], "count": 32, "eval_count": 16},
    "confirm": {"steps": [100, 300, 1000], "seeds": [307, 331, 367, 401, 433, 461, 503, 541],
                "count": 32, "eval_count": 32},
}
METRICS = ("macro", "target")
CUSTODY = {"custody": "research_only", "training_eligible": False, "teacher_data_included": False}


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def shuffled_rows(rows, seed):
    """Derange trace donors within family/depth/trace length. Preserve final labels."""
    result = copy.deepcopy(rows)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["trace"]:
            groups[(row["family"], row["depth"], len(row["trace"]))].append(i)
    rng = random.Random(seed)
    changed = Counter()
    eligible = Counter()
    for ids in groups.values():
        rng.shuffle(ids)
        for i, j in zip(ids, ids[1:] + ids[:1]):
            result[i]["trace"] = list(rows[j]["trace"])
            f = rows[i]["family"]
            eligible[f] += 1
            changed[f] += rows[i]["trace"] != rows[j]["trace"]
    return result, {"eligible": dict(eligible), "changed": dict(changed)}


def panel(seed, count, eval_count, excluded):
    """Draw exact-root-disjoint rows, with bounded rejection per depth."""
    result = {}
    seen = set(excluded)
    for split in ("ood", "dev", "train"):
        n = count if split == "train" else eval_count
        require(n % 2 == 0, "even per-family count")
        selected = []
        for family in FAMILIES:
            for depth in DEPTHS[split]:
                rng = random.Random(int(digest(["wr02", split, seed, family, depth])[:15], 16))
                accepted = 0
                for _ in range(50000):
                    x = case(family, depth, rng)
                    key = digest([family, x])
                    if key in seen:
                        continue
                    answer, trace = solve(family, x)
                    require(answer == independent(family, x) and 0 <= answer <= 31,
                            "independent oracle disagreement")
                    seen.add(key)
                    selected.append({"id": key, "family": family, "depth": depth, "input": x,
                                     "tokens": encode(family, x), "answer": answer, "trace": trace})
                    accepted += 1
                    if accepted == n // 2:
                        break
                require(accepted == n // 2, f"root pool exhausted: {family} depth {depth}")
        result[split] = selected
    return result


def historical_ids(root):
    seen = set()
    for rnd in ("round1", "round2"):
        for family in FAMILIES:
            f = read(root / "reports" / "lsa_wr01" / rnd / (family + "_frozen.json"))
            seen.update(f["proposal"]["probe_answers"])
            for split in ("train", "dev", "ood"):
                rows = build(split, 32 if split == "train" else 16, f["data_seed"])
                require(digest(rows) == f["data_sha256"][split],
                        "historical panel reconstruction mismatch")
                seen.update(row["id"] for row in rows)
    return seen


def historical_reference(root, family, request):
    """Persistence forecast from matching WR01 uniform-recipe cells.

    Exact architecture hash matching; no use of proposed-recipe cells.
    Jeffreys-style 0.5 per-bin smoothing. No trend extrapolation or causal
    trace-effect estimate from a confounded historical comparison.
    """
    values = defaultdict(list)
    sources = []
    for rnd in ("round1", "round2"):
        base = root / "reports" / "lsa_wr01" / rnd
        f = read(base / (family + "_frozen.json"))
        rec = read(base / (family + "_tournament_receipt.json"))
        require(rec["frozen_sha256"] == f["frozen_sha256"], "historical receipt lineage")
        for arch, cell, identity in (("A", "AB", "identity"), ("B", "BB", "baseline_identity")):
            if f[identity]["full_architecture_sha256"] != digest(request["architecture"][arch]):
                continue
            matching = [x for x in rec["cell_summaries"]
                        if x["cell"] == cell and x["status"] == "completed" and x["updates"] == 100]
            for row in matching:
                values[(arch, "macro")].append(row["ood_macro"])
                values[(arch, "target")].append(row["ood_by_family"][family])
            if matching:
                sources.append({"round": rnd, "cell": cell, "receipt_sha256": digest(rec),
                                "observations": len(matching)})
    distributions = {}
    for key in request["forecast_keys"]:
        arch, _, _, metric = key.split(":")
        observations = values[(arch, metric)]
        require(observations, "missing matched historical observations")
        counts = [.5] * 10
        for value in observations:
            counts[min(9, int(value * 10))] += 1
        distributions[key] = [x/sum(counts) for x in counts]
    forecast = {"distributions": distributions,
                "benefit_probability": {k: .5 for k in request["pair_keys"]},
                "mechanism": "Historical persistence: uniform-recipe 100-step performance, with smoothed bins.",
                "falsifier": "Prospective scores on fresh panels; historical data cannot isolate trace effects."}
    return {"forecast": forecast, "sources": sources, "method": "wr01_matched_persistence_v1"}


def prepare(family, profile, data_seed, out, *, root=ROOT, prior_host=None, checkout=None):
    require(family in FAMILIES and profile in PROFILES, "registered family/profile")
    frozen = read(root / "reports" / "lsa_wr01" / "round1" / (family + "_frozen.json"))
    a = frozen["proposal"]["architecture"]
    b = baseline_arch(a)
    validate_arch(a)
    require(len(a["sigma"]) > 1, "requires intermediate supervision site")
    for arch, key in ((a, "identity"), (b, "baseline_identity")):
        identity = frozen[key]
        require(identity["pin"] == LSA_PIN and identity["full_architecture_sha256"] == digest(arch),
                "WR01 architecture identity mismatch")
        if checkout is not None:
            require(native_identity(arch, checkout) == identity, "native identity differs")
    p = PROFILES[profile]
    excluded = historical_ids(root) if profile != "smoke" else set()
    if profile == "confirm":
        require(prior_host is not None, "confirmation needs pilot host")
        prior = read(prior_host)
        require(prior["profile"] == "pilot" and prior["family"] == family, "matching pilot required")
        excluded.update(row["id"] for rows in prior["data"].values() for row in rows)
    data = panel(data_seed, p["count"], p["eval_count"], excluded)
    placebo, corruption = shuffled_rows(data["train"], data_seed + 1)
    host = {"profile": profile, "family": family, "data": data, "data_seed": data_seed,
            "placebo": placebo, "corruption": corruption, **CUSTODY}
    keys = [f"{arch}:{cond}:{step}:{metric}" for arch in ("A", "B") for cond in CONDITIONS
            for step in p["steps"] for metric in METRICS]
    pair_keys = [f"{arch}:{cond}:{step}:{metric}" for arch in ("A", "B")
                 for cond in ("T25", "T50", "T100", "S25")
                 for step in p["steps"] for metric in METRICS]
    request = {"schema": "dg.lsa_wr02.request.v1", "family": family, "profile": profile,
               "architecture": {"A": a, "B": b}, "source_frozen_sha256": frozen["frozen_sha256"],
               "native_rechecked": checkout is not None, "host_sha256": digest(host),
               "steps": p["steps"], "seed_count": len(p["seeds"]), "count": p["count"],
               "eval_count": p["eval_count"], "conditions": CONDITIONS,
               "sampler": baseline_recipe(), "task_definitions": DESCRIPTIONS, "forecast_keys": keys, "pair_keys": pair_keys,
               "accuracy_bins": "[0,.1), [.1,.2), ... [.9,1]",
               "pair_event": "OOD accuracy strictly greater than same architecture T0 at same seed",
               "explanation": "Explain computation, uncertainty, auxiliary interference, and a falsifiable intervention.",
               **CUSTODY}
    if profile != "smoke":
        request["historical_reference"] = historical_reference(root, family, request)
    out = Path(out)
    write(out / "host.json", host)
    write(out / "request.json", request)
    return request


def validate_forecast(request, forecast):
    require(set(forecast) == {"distributions", "benefit_probability", "mechanism", "falsifier"},
            "forecast fields")
    d = forecast["distributions"]
    q = forecast["benefit_probability"]
    require(set(d) == set(request["forecast_keys"]) and set(q) == set(request["pair_keys"]),
            "forecast keys")
    def prob(x):
        return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1
    for v in d.values():
        require(isinstance(v, list) and len(v) == 10 and all(prob(x) for x in v)
                and abs(sum(v)-1) <= 1e-8, "ten normalized bin probabilities")
    require(all(prob(x) for x in q.values()), "paired benefit probability")
    for key in ("mechanism", "falsifier"):
        require(isinstance(forecast[key], str) and 20 <= len(forecast[key]) <= 12000, key)


def reference(request):
    return {"distributions": {k: [.1]*10 for k in request["forecast_keys"]},
            "benefit_probability": {k: .5 for k in request["pair_keys"]},
            "mechanism": "Uniform-bin reference, no mechanistic claim.",
            "falsifier": "This reference is a plumbing control only."}


def freeze(request_path, forecast_path, out, *, historical=False):
    request = read(request_path)
    require(not historical or forecast_path is None, "choose exactly one forecast source")
    mock = forecast_path is None and not historical
    require(not mock or request["profile"] == "smoke", "prospective forecast required")
    if historical:
        require("historical_reference" in request, "missing historical forecast")
        forecast = request["historical_reference"]["forecast"]
    else:
        forecast = reference(request) if mock else read(forecast_path)
    validate_forecast(request, forecast)
    record = {"request_sha256": digest(request), "forecast": forecast, "mock": mock,
              "forecast_source": "historical" if historical else "uniform_smoke" if mock else "external",
              **CUSTODY}
    record["frozen_sha256"] = digest(record)
    write(out, record)
    return record


def ranked_score(probs, actual):
    """Normalized ranked probability score; lower is better."""
    bucket = min(9, int(actual * 10))
    return sum((sum(probs[:i+1]) - int(bucket <= i))**2 for i in range(9))/9


def gradient_alignment(model, rows):
    import torch
    from .lsa_wr01_model import objective
    params = tuple(model.parameters())
    r0 = baseline_recipe()
    r1 = {**r0, "trace_weight": "1"}
    terminal = objective(model, rows, r0)
    aux = objective(model, rows, r1) - terminal
    main_g = torch.autograd.grad(terminal, params, allow_unused=True, retain_graph=True)
    aux_g = torch.autograd.grad(aux, params, allow_unused=True)
    dot = sum(float((a*b).sum()) for a, b in zip(main_g, aux_g) if a is not None and b is not None)
    n1 = math.sqrt(sum(float((a*a).sum()) for a in main_g if a is not None))
    n2 = math.sqrt(sum(float((a*a).sum()) for a in aux_g if a is not None))
    return {"dot": dot, "terminal_norm": n1, "aux_norm": n2,
            "cosine": dot/(n1*n2) if n1*n2 else None}


def run(request_path, host_path, frozen_path, out):
    import torch
    from .lsa_wr01_model import ScheduledTransformer, objective, evaluate, cost_counts
    from torch.nn.utils import clip_grad_norm_

    request, host, frozen = map(read, (request_path, host_path, frozen_path))
    require(digest(host) == request["host_sha256"], "host commitment")
    require(digest(request) == frozen["request_sha256"], "request commitment")
    require(digest({k: v for k, v in frozen.items() if k != "frozen_sha256"})
            == frozen["frozen_sha256"], "forecast commitment")
    require(not frozen["mock"] or request["profile"] == "smoke", "mock restriction")
    forecast = frozen["forecast"]
    validate_forecast(request, forecast)
    historical = request.get("historical_reference", {}).get("forecast", reference(request))
    p = PROFILES[request["profile"]]
    require(request["steps"] == p["steps"], "registered steps")
    data = host["data"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", {"request": request, "frozen_sha256": frozen["frozen_sha256"], **CUSTODY})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    r0 = baseline_recipe()
    for seed in p["seeds"]:
        order = list(recipe_indices(data["train"], r0, max(p["steps"]), 8, seed))
        torch.manual_seed(seed)
        anchor = ScheduledTransformer(request["architecture"]["B"]).state_dict()
        for arch, a in request["architecture"].items():
            for cond, (weight, shuffled) in CONDITIONS.items():
                torch.manual_seed(seed)
                model = ScheduledTransformer(a)
                state = model.state_dict()
                for k in state:
                    if k in anchor and anchor[k].shape == state[k].shape:
                        state[k] = anchor[k].clone()
                model.load_state_dict(state)
                initial = digest({k: v.tolist() for k, v in model.state_dict().items()})
                opt = torch.optim.AdamW(model.parameters(), lr=.001)
                train = host["placebo"] if shuffled else data["train"]
                recipe = {**r0, "trace_weight": weight}
                costs = Counter()
                for step, idx in enumerate(order, 1):
                    model.train()
                    group = [train[i] for i in idx]
                    loss = objective(model, group, recipe)
                    require(bool(torch.isfinite(loss)), "nonfinite loss")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                    costs.update(cost_counts(a, group))
                    if step not in p["steps"]:
                        continue
                    dev = evaluate(model, data["dev"], 8)
                    ood = evaluate(model, data["ood"], 8)
                    diag = [data["train"][i] for i in order[0]]
                    row = {"arch": arch, "condition": cond, "step": step, "seed": seed,
                           "ood": ood, "dev": dev, "costs": dict(costs),
                           "parameters": sum(v.numel() for v in model.parameters()),
                           "visits": len(model.visits), "initial_sha256": initial,
                           "order_sha256": digest(order),
                           "true_gradient_alignment": gradient_alignment(model, diag), **CUSTODY}
                    write(out / f"{arch}-{cond}-{seed}-{step}.json", row)
                    rows.append(row)
    def accuracy(row, metric):
        return row["ood"]["macro_accuracy"] if metric == "macro" else row["ood"]["by_family"][host["family"]]
    index = {(x["arch"], x["condition"], x["step"], x["seed"]): x for x in rows}
    scores, effects = [], []
    for (arch, cond, step, seed), row in index.items():
        for metric in METRICS:
            key = f"{arch}:{cond}:{step}:{metric}"
            actual = accuracy(row, metric)
            scores.append({"key": key, "seed": seed, "actual": actual,
                           "rps": ranked_score(forecast["distributions"][key], actual),
                           "reference_rps": ranked_score([.1]*10, actual),
                           "historical_rps": ranked_score(historical["distributions"][key], actual)})
            if cond != "T0":
                base = accuracy(index[(arch, "T0", step, seed)], metric)
                event = actual > base
                probability = forecast["benefit_probability"][key]
                effects.append({"key": key, "seed": seed, "delta": actual-base,
                                "brier": (probability-int(event))**2, "reference_brier": .25,
                                "historical_brier": (historical["benefit_probability"][key]-int(event))**2})
            if cond == "T25":
                placebo = accuracy(index[(arch, "S25", step, seed)], metric)
                effects.append({"key": key+":true_minus_shuffled", "seed": seed, "delta": actual-placebo})
    by_key = defaultdict(list)
    for effect in effects:
        by_key[effect["key"]].append(effect["delta"])
    summary = []
    for key, deltas in sorted(by_key.items()):
        rng = random.Random(int(digest(key)[:15], 16))
        n = len(deltas)
        boot = sorted(sum(rng.choices(deltas, k=n))/n for _ in range(4096))
        summary.append({"key": key, "n": n, "mean_delta": sum(deltas)/n,
                        "positive": sum(x > 0 for x in deltas), "ties": sum(x == 0 for x in deltas),
                        "negative": sum(x < 0 for x in deltas),
                        "descriptive_seed_bootstrap_95": [boot[102], boot[3993]] if n > 1 else None})
    report = {"rows": len(rows), "expected_rows": 2*len(CONDITIONS)*len(p["seeds"])*len(p["steps"]),
              "forecast_scores": scores, "paired_effects": effects, "paired_summary": summary,
              "forecast_source": frozen["forecast_source"],
              "corruption": host["corruption"], "mock": frozen["mock"], **CUSTODY}
    write(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--family", required=True, choices=FAMILIES)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--data-seed", required=True, type=int)
    p.add_argument("--prior-host")
    p.add_argument("--lsa-root")
    p.add_argument("--out", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--request", required=True)
    f.add_argument("--forecast")
    f.add_argument("--historical", action="store_true")
    f.add_argument("--out", required=True)
    t = sub.add_parser("run")
    for k in ("request", "host", "frozen", "out"):
        t.add_argument("--"+k, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.family, args.profile, args.data_seed, args.out,
                prior_host=args.prior_host, checkout=args.lsa_root)
    elif args.command == "freeze":
        freeze(args.request, args.forecast, args.out, historical=args.historical)
    else:
        run(args.request, args.host, args.frozen, args.out)


if __name__ == "__main__":
    main()
