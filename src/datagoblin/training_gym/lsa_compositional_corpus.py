"""Compositional research-work tasks, generated from independent exact rules."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from fractions import Fraction as Q
from pathlib import Path

from .lsa_research_corpus import CUSTODY, SPLITS, canonical, exact, load_tokenizer, sha
from .lsa_wr01_arch import expand

FAMILIES = ("dispatch", "attachment", "factorial", "portfolio", "forecast_revision", "matched_design")
SEEDS = {"train": 310101, "dev": 310102, "ood": 310103}
TASKS = {
    "dispatch": "Expand the parenthesized loop word. Map each symbol to its physical module ID. Count unique block parameters, all parameters including the specified shared component, module visits, and gradient-visible module visits per example. A symbol reads the listed number of two-slot workspaces and optionally the padded input. Count forward and gradient-visible key slots across the batch.",
    "attachment": "Loss sites are zero-indexed. The final visit is terminal-only; intermediate supervision must lie inside the last-k gradient-visible suffix. Find invalid sites. For each valid nonfinal site i and nonempty trace of length m, attach trace entry ceil((i+1)*m/n)-1, where n is total visits. Return the site-to-label mapping, skipping empty traces.",
    "factorial": "Each row contains paired correct counts AA, AB, BA, BB in an architecture x recipe factorial. A denotes candidate, B baseline. Compute architecture effect AB-BB, recipe effect BA-BB, interaction AA-AB-BA+BB and joint AA-BB, dividing by the common evaluation count. Return per-seed effects, exact means, and whether every joint effect and the mean architecture effect meet the specified thresholds. Effects are fractions of accuracy.",
    "portfolio": "Select at most one configuration per family, or skip. Jobs execute sequentially, so each must fit the RAM cap and total CPU units must fit the budget. Maximize summed integer utility. Break ties by smaller total CPU units, then lexicographically smallest vector of choice IDs (0 means skip). Return the optimal vector, utility and CPU use.",
    "forecast_revision": "Two forecasts predict each observed ordinal bin using integer bin counts, plus a probability of a binary benefit event. Compute mean normalized ranked probability score and mean Brier score for each forecast. Choose a forecast only if it weakly improves both scores with strict improvement on at least one; otherwise report neither. Lower scores are better.",
    "matched_design": "Find all terminal versus trace-supervision comparisons with identical architecture, data panel, seed, updates, sample order and evaluation count. A valid pair has exactly one row at each weight 0 and 1/4. Exclude unmatched groups. Return row ID pairs in sorted order and the exact mean paired accuracy difference, or null if no pairs.",
}


def draw(family, split, rng):
    tier = SPLITS.index(split)
    if family == "dispatch":
        while True:
            p, q, r = (rng.randint(1, 2+tier) for _ in range(3))
            if (p+1)*q+r <= (7, 10, 12)[tier]:
                break
        k = rng.randint(1, 3)
        mapping = list(range(k))+[rng.randrange(k) for _ in range(3-k)]
        rng.shuffle(mapping)
        return {"p": p, "q": q, "r": r, "word": f"(A^{p}.B)^{q}.C^{r}",
                "modules": dict(zip("ABC", mapping)), "width": rng.choice((16, 32, 48, 64)),
                "last_k": rng.randint(1, (p+1)*q+r), "batch": rng.randint(1, 32),
                "input_slots": rng.randint(8, 160),
                "reads": {s: {"workspace_count": rng.randint(1, 2), "input": rng.choice((True, False))}
                          for s in "ABC"}}
    if family == "attachment":
        n = rng.randint(3+tier, 8+2*tier)
        last = rng.randint(1, n)
        sites = sorted(set([n-1]+rng.sample(range(n-1), rng.randint(1, n-1))))
        traces = [[rng.randrange(32) for _ in range(rng.randint(0, 4+3*tier))]
                  for _ in range(3+2*tier)]
        return {"visits": n, "last_k": last, "sites": sites, "traces": traces}
    if family == "factorial":
        count = rng.choice((32, 64, 128, 256))
        rows = []
        for _ in range(3+2*tier):
            b = rng.randrange(count+1)
            cells = [min(count, max(0, b+rng.randint(-count//3, count//3))) for _ in range(3)]
            rows.append(dict(zip(("AA", "AB", "BA", "BB"), cells+[b])))
        return {"eval_count": count, "seeds": rows, "joint_min": exact(Q(rng.randint(-4, 4), 32)),
                "architecture_min": exact(Q(rng.randint(-2, 4), 32))}
    if family == "portfolio":
        groups = []
        for _ in range(4+tier):
            groups.append([{"id": j, "cpu": rng.randint(1, 15), "ram": rng.randint(1, 12),
                            "utility": rng.randint(-3, 25)} for j in range(1, 4)])
        return {"groups": groups, "cpu_budget": rng.randint(8, 25+10*tier),
                "ram_cap": rng.randint(3, 12)}
    if family == "forecast_revision":
        rows = []
        for _ in range(3+2*tier):
            k = 4+2*tier
            rows.append({"observed": rng.randrange(k), "benefit": rng.randrange(2),
                         "A": {"counts": [rng.randint(1, 12) for _ in range(k)],
                               "q": exact(Q(rng.randrange(21), 20))},
                         "B": {"counts": [rng.randint(1, 12) for _ in range(k)],
                               "q": exact(Q(rng.randrange(21), 20))}})
        return {"observations": rows}
    if family == "matched_design":
        rows = []
        for seed in range(5+3*tier):
            key = {"architecture": rng.randrange(3), "panel": rng.randrange(4), "seed": seed,
                   "updates": rng.choice((100, 300, 1000)), "order": rng.randrange(12),
                   "count": rng.choice((32, 64, 128))}
            for arm in (0, 1):
                if rng.random() < .12:
                    continue
                row = dict(key)
                if arm and rng.random() < .35:
                    field = rng.choice(("architecture", "panel", "updates", "order"))
                    row[field] += 1
                rows.append({**row, "weight": "1/4" if arm else "0",
                             "correct": rng.randrange(row["count"]+1)})
        rng.shuffle(rows)
        return {"rows": [{"id": i, **row} for i, row in enumerate(rows)]}
    raise ValueError(family)


def solve(family, x):
    if family == "dispatch":
        p, q, r = (x[k] for k in ("p", "q", "r"))
        word = (["A"]*p+["B"])*q+["C"]*r
        assert word == expand(x["word"], x["modules"])
        mods = [x["modules"][s] for s in word]
        k = len(set(mods))
        d = x["width"]
        b = x["batch"]
        suffix = x["last_k"]
        per = {s: 2*v["workspace_count"]+x["input_slots"]*int(v["input"]) for s, v in x["reads"].items()}
        forward = b*sum(per[s] for s in word)
        grad = b*sum(per[s] for s in word[-suffix:])
        assert forward == b*sum(word.count(s)*v for s, v in per.items())
        assert grad <= forward
        block = 8*d*d+11*d
        shared = 326*d+32
        answer = {"expanded_symbols": word, "expanded_modules": mods, "unique_block_parameters": k*block,
                  "total_parameters": shared+k*block, "visits_per_module": [mods.count(i) for i in range(k)],
                  "gradient_visits_per_module": [mods[-suffix:].count(i) for i in range(k)],
                  "forward_key_slots": forward, "gradient_key_slots": grad}
        assert sum(answer["visits_per_module"]) == len(word)
        assert sum(answer["gradient_visits_per_module"]) == suffix
        return answer, (
            f"The inner word repeats {q} times and the final C repeats {r} times. There are {len(word)} visits "
            f"to {k} distinct physical blocks. Each block contains {block} parameters; shared parameters are "
            f"{shared}. Count reads for all visits and separately the last {suffix}, then multiply by batch {b}."
        )
    if family == "attachment":
        n, last = x["visits"], x["last_k"]
        invalid = [i for i in x["sites"] if i < n-last]
        attached = {}
        for i in x["sites"]:
            if i in invalid or i == n-1:
                continue
            rows = []
            for j, trace in enumerate(x["traces"]):
                if not trace:
                    continue
                index = ((i+1)*len(trace)-1)//n
                assert 0 <= index < len(trace)
                assert index == -(-((i+1)*len(trace))//n)-1
                rows.append({"row": j, "index": index, "label": trace[index]})
            attached[str(i)] = rows
        return {"invalid_sites": invalid, "valid_schedule": not invalid, "attachments": attached}, (
            f"The gradient-visible interval starts at visit {n-last}. The terminal site {n-1} is excluded "
            "from auxiliary labels. For each surviving intermediate site use integer ceiling division minus one "
            "on each nonempty trace."
        )
    if family == "factorial":
        n = x["eval_count"]
        out = []
        for row in x["seeds"]:
            aa, ab, ba, bb = (Q(row[k], n) for k in ("AA", "AB", "BA", "BB"))
            a, r = ab-bb, ba-bb
            inter = aa-ab-ba+bb
            joint = aa-bb
            assert a+r+inter == joint
            out.append(dict(architecture=a, recipe=r, interaction=inter, joint=joint))
        means = {k: sum(r[k] for r in out)/len(out) for k in out[0]}
        gates = {"joint": all(r["joint"] >= Q(x["joint_min"]) for r in out),
                 "architecture": means["architecture"] >= Q(x["architecture_min"])}
        return {"seed_effects": [{k: exact(v) for k, v in r.items()} for r in out],
                "means": {k: exact(v) for k, v in means.items()}, "gates": gates,
                "passes": all(gates.values())}, (
            "Subtract the matched baseline cell to obtain each main effect. The difference of differences "
            "is the interaction. The sum of both main effects and the interaction equals the joint effect; "
            "compute means only after normalizing each correct count."
        )
    if family == "portfolio":
        groups = [[{"id": 0, "cpu": 0, "ram": 0, "utility": 0}]+[
            o for o in group if o["ram"] <= x["ram_cap"]] for group in x["groups"]]
        budget = x["cpu_budget"]
        # Exhaustive oracle with explicit tie-break.
        candidates = []
        for choices in itertools.product(*groups):
            cost = sum(o["cpu"] for o in choices)
            if cost <= budget:
                candidates.append((-sum(o["utility"] for o in choices), cost, tuple(o["id"] for o in choices)))
        best = min(candidates)
        # Independent dynamic program: optimum per exact CPU use.
        dp = {0: (0, ())}
        for group in groups:
            nxt = {}
            for cost, (neg, ids) in dp.items():
                for o in group:
                    c = cost+o["cpu"]
                    v = (neg-o["utility"], ids+(o["id"],))
                    if c <= budget and (c not in nxt or v < nxt[c]):
                        nxt[c] = v
            dp = nxt
        check = min((v[0], c, v[1]) for c, v in dp.items())
        assert check == best
        return {"choices": list(best[2]), "utility": -best[0], "cpu": best[1]}, (
            "Discard choices above the per-job RAM cap. The dynamic-programming state is exact used CPU; "
            "extend one family at a time and keep the greatest utility, breaking ties by choice vector. "
            "Across feasible CPU states, use the specified utility, CPU and vector ordering."
        )
    if family == "forecast_revision":
        scores = {}
        for name in ("A", "B"):
            rs, bs = [], []
            for row in x["observations"]:
                c = row[name]["counts"]
                n = sum(c)
                y = row["observed"]
                rps = sum((Q(sum(c[:i+1]), n)-int(y <= i))**2 for i in range(len(c)-1))/(len(c)-1)
                assert rps == Q(sum((sum(c[:i+1])-n*int(y <= i))**2
                                    for i in range(len(c)-1)), n*n*(len(c)-1))
                rs.append(rps)
                bs.append((Q(row[name]["q"])-row["benefit"])**2)
            scores[name] = (sum(rs)/len(rs), sum(bs)/len(bs))
        def dominates(a, b):
            return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
        winner = "A" if dominates(scores["A"], scores["B"]) else (
            "B" if dominates(scores["B"], scores["A"]) else "neither")
        return {"scores": {k: {"rps": exact(v[0]), "brier": exact(v[1])} for k, v in scores.items()},
                "winner": winner}, (
            "For each ordinal forecast normalize counts and average squared cumulative errors over nonfinal bins. "
            "The Brier score is squared binary probability error. Average each score over observations and "
            "compare the two score vectors using the supplied weak/strict dominance rule."
        )
    if family == "matched_design":
        fields = ("architecture", "panel", "seed", "updates", "order", "count")
        groups = {}
        for row in x["rows"]:
            key = tuple(row[f] for f in fields)
            groups.setdefault(key, []).append(row)
        pairs = []
        values = []
        for group in groups.values():
            a = [r for r in group if r["weight"] == "0"]
            b = [r for r in group if r["weight"] == "1/4"]
            if len(a) == len(b) == 1:
                pairs.append([a[0]["id"], b[0]["id"]])
                values.append(Q(b[0]["correct"]-a[0]["correct"], a[0]["count"]))
        # Independently inspect all terminal/trace row pairs.
        brute = []
        for a in x["rows"]:
            for b in x["rows"]:
                if a["weight"] == "0" and b["weight"] == "1/4" and all(a[f] == b[f] for f in fields):
                    if sum(all(r[f] == a[f] for f in fields) for r in x["rows"]) == 2:
                        brute.append([a["id"], b["id"]])
        assert sorted(pairs) == sorted(brute)
        return {"pairs": sorted(pairs), "mean_delta": exact(sum(values)/len(values)) if values else None}, (
            "Group rows by every registered fixed factor. Accept a group only when it has one terminal and "
            "one trace row. Subtract their normalized correct counts in the trace-minus-terminal direction, "
            "then average the valid pairs."
        )
    raise ValueError(family)


def make(family, split, payload):
    answer, explanation = solve(family, payload)
    key = sha({"schema": "lsa_compositional_v2", "family": family, "payload": payload})
    prompt = TASKS[family]
    if family == "dispatch":
        prompt += " Shared parameters are 326*d+32; each physical block has 8*d*d+11*d parameters."
    prompt += "\nInputs: "+canonical(payload)
    return {"id": key, "family": family, "split": split, "payload": payload, "prompt": prompt}, {
        "id": key, "answer": answer, "explanation": explanation, **CUSTODY}


def generate(out, train=2048, dev=128, ood=128):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen, prompts = set(), set()
    manifests = []
    for split, size in (("ood", ood), ("dev", dev), ("train", train)):
        if not 1 <= size <= 10000:
            raise ValueError("bounded per-family count")
        folder = out/split
        folder.mkdir()
        counts = {}
        with (folder/"public.jsonl").open("x", encoding="utf-8") as pub, (
                folder/"gold.jsonl").open("x", encoding="utf-8") as gold:
            for family in FAMILIES:
                rng = random.Random(int(sha([SEEDS[split], family])[:16], 16))
                count = 0
                for _ in range(size*100):
                    row, label = make(family, split, draw(family, split, rng))
                    if row["id"] in seen or row["prompt"] in prompts:
                        continue
                    seen.add(row["id"])
                    prompts.add(row["prompt"])
                    pub.write(canonical(row)+"\n")
                    gold.write(canonical(label)+"\n")
                    count += 1
                    if count == size:
                        break
                if count != size:
                    raise ValueError(f"exhausted {split}/{family}: {count}")
                counts[family] = count
        hashes, sizes = {}, {}
        for name in ("public.jsonl", "gold.jsonl"):
            raw = (folder/name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            sizes[name] = len(raw)
        m = {"split": split, "seed": SEEDS[split], "counts": counts, "records": sum(counts.values()),
             "sha256": hashes, "bytes": sizes, **CUSTODY}
        (folder/"manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        manifests.append(m)
    bundle = {"schema": "dg.lsa_compositional.v2", "splits": manifests,
              "unique_roots": len(seen), "unique_prompts": len(prompts), **CUSTODY}
    (out/"manifest.json").write_text(json.dumps(bundle, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return bundle


def verify(out, tokenizer_path=None):
    out = Path(out)
    bundle = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(tokenizer_path) if tokenizer_path else None
    seen, prompts = set(), set()
    report = {"bundle_sha256": sha(bundle), "splits": {}, **CUSTODY}
    for m in bundle["splits"]:
        folder = out/m["split"]
        data = {}
        for name in ("public.jsonl", "gold.jsonl"):
            raw = (folder/name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == m["sha256"][name]
            assert len(raw) == m["bytes"][name]
            data[name] = [json.loads(s) for s in raw.splitlines()]
        assert len(data["public.jsonl"]) == len(data["gold.jsonl"]) == m["records"]
        counts = dict.fromkeys(FAMILIES, 0)
        yields = dict.fromkeys(FAMILIES, 0)
        for row, gold in zip(data["public.jsonl"], data["gold.jsonl"]):
            assert make(row["family"], m["split"], row["payload"]) == (row, gold)
            assert row["id"] not in seen and row["prompt"] not in prompts
            seen.add(row["id"])
            prompts.add(row["prompt"])
            counts[row["family"]] += 1
            if tokenizer is not None:
                text = row["prompt"]+"\n"+gold["explanation"]+"\n"+canonical(gold["answer"])
                yields[row["family"]] += len(tokenizer.encode(text, add_special_tokens=False).ids)
        assert counts == m["counts"]
        report["splits"][m["split"]] = {"records": counts,
                                      "tokens_by_family": yields if tokenizer is not None else None}
    assert len(seen) == len(prompts) == bundle["unique_roots"] == bundle["unique_prompts"]
    report["unique_roots"] = len(seen)
    report["train_tokens"] = sum(report["splits"]["train"]["tokens_by_family"].values()) if tokenizer else None
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--train", type=int, default=2048)
    p.add_argument("--dev", type=int, default=128)
    p.add_argument("--ood", type=int, default=128)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--tokenizer-path")
    p.add_argument("--report")
    args = p.parse_args()
    if not args.verify_only:
        generate(args.out, args.train, args.dev, args.ood)
    report = verify(args.out, args.tokenizer_path)
    if args.report:
        with Path(args.report).open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
