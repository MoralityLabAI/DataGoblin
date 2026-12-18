"""Independent exact research-work curriculum; no model-authored input or labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from fractions import Fraction as Q
from pathlib import Path

FAMILIES = ("accounting", "trace_geometry", "optimizer_guard", "calibration", "sign_test", "decision")
SPLITS = ("train", "dev", "ood")
SEEDS = {"train": 300101, "dev": 300102, "ood": 300103}
CUSTODY = {"teacher_data_included": False, "training_admission": "pending_independent_review"}
TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TOKENIZER_VOCAB = 49152


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha(x):
    return hashlib.sha256(canonical(x).encode("utf-8")).hexdigest()


def exact(q):
    return str(Q(q))


def draw(family, split, rng):
    tier = SPLITS.index(split)
    if family == "accounting":
        d = rng.choice(((16, 32), (48,), (64,))[tier])
        k = rng.randint(1, min(4, tier+2))
        n = rng.randint(max(k, 2), (6, 9, 12)[tier])
        word = list(range(k)) + [rng.randrange(k) for _ in range(n-k)]
        rng.shuffle(word)
        return {"width": d, "modules": k, "word": word, "last_k": rng.randint(1, n),
                "batch": rng.randint(1, 32), "batches": rng.randint(1, 1000)}
    if family == "trace_geometry":
        denom = (16, 24, 32)[tier]
        return {"norm_ratio": exact(Q(rng.randint(1, 8*denom), denom)),
                "cosine": exact(Q(rng.randint(-denom, denom), denom)),
                "weight_cap": exact(rng.choice((Q(1, 8), Q(1, 4), Q(1, 2), Q(1)))),
                "norm_cap": exact(Q(rng.randint(1, denom), denom)),
                "descent_floor": exact(1-Q(rng.randint(1, denom), 2*denom))}
    if family == "optimizer_guard":
        weights = ((0, 1, 2, 4), (0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 6, 8))[tier]
        baseline = [rng.randint(-20, 100), rng.randint(-20, 100)]
        return {"grid_units": 16, "trials": [
            {"weight_units": weight, "descent": baseline[0]+(rng.randint(-30, 30) if weight else 0),
             "loss_decrease": baseline[1]+(rng.randint(-30, 30) if weight else 0)} for weight in weights]}
    if family == "calibration":
        k = (5, 8, 10)[tier]
        counts = [rng.randrange(1, 21) for _ in range(k)]
        return {"bin_counts": counts, "observed_bin": rng.randrange(k),
                "benefit_probability": exact(Q(rng.randrange(21), 20)), "benefit": rng.randrange(2)}
    if family == "sign_test":
        n = rng.randint(*((4, 8), (9, 12), (13, 16))[tier])
        return {"seed_block_deltas": [rng.randrange(-8, 9) for _ in range(n)],
                "other_p": [exact(Q(rng.randrange(1, 129), 128)) for _ in range(tier+2)]}
    if family == "decision":
        n = (8, 12, 16)[tier]
        shift = rng.choice((-10, 0, 5, 15, 25))
        return {"panel_effects": [[rng.randrange(-15, 21)+shift for _ in range(n)] for _ in range(tier+2)],
                "min_panel_mean": exact(Q(rng.randrange(1, 9), 2)),
                "minimum_positive_blocks": rng.randrange(n//2+1, n+1),
                "alpha": "1/20", "other_p": [exact(Q(rng.randrange(1, 129), 128)) for _ in range(2)]}
    raise ValueError(family)


def sign_tail(deltas):
    n = sum(x != 0 for x in deltas)
    wins = sum(x > 0 for x in deltas)
    tail = sum(math.comb(n, k) for k in range(wins, n+1))
    # Independent Pascal recurrence check (no factorials).
    row = [1]
    for _ in range(n):
        row = [a+b for a, b in zip([0, *row], [*row, 0])]
    assert tail == sum(row[wins:]) and sum(row) == 2**n
    return wins, n, Q(tail, 2**n)


def holm_for_primary(p, other):
    indexed = [(p, 0)] + [(v, i+1) for i, v in enumerate(other)]
    ordered = sorted(indexed)
    running = Q(0)
    for rank, (value, ident) in enumerate(ordered):
        running = max(running, min(Q(1), value*(len(ordered)-rank)))
        if ident == 0:
            # Equivalent max over prefix of sorted scaled p-values.
            independent = min(Q(1), max(v*(len(ordered)-j) for j, (v, _) in enumerate(ordered[:rank+1])))
            assert independent == running
            return running
    raise AssertionError("primary missing")


def solve(family, x):
    if family == "accounting":
        d, k, word, suffix = x["width"], x["modules"], x["word"], x["last_k"]
        presentations = x["batch"]*x["batches"]
        params = 326*d+32+k*(8*d*d+11*d)
        # Independent component-wise model count: embeddings, workspaces,
        # readout norm/head, MHA projections, MLP, two block norms.
        shared = 128*d+160*d+4*d+2*d+(32*d+32)
        block = (3*d*d+3*d)+(d*d+d)+(2*d*d+2*d)+(2*d*d+d)+4*d
        assert params == shared+k*block
        counts = [word[-suffix:].count(i) for i in range(k)]
        assert sum(counts) == suffix and set(word) == set(range(k))
        return {"parameters": params, "presentations": presentations,
                "forward_visits": len(word)*presentations, "gradient_visits": suffix*presentations,
                "gradient_visits_per_module_per_example": counts}, (
            f"Each physical block costs {block} parameters and the shared part costs {shared}. "
            f"Count the {k} blocks once; the execution word has {len(word)} applications. "
            f"Only its final {suffix} positions receive gradients; multiply visits by {presentations} presentations.")
    if family == "trace_geometry":
        r, c, cap, norm, eta = (Q(x[k]) for k in
                                ("norm_ratio", "cosine", "weight_cap", "norm_cap", "descent_floor"))
        bounds = [cap, norm/r]
        if c < 0:
            bounds.append((1-eta)/(-c*r))
        weight = min(bounds)
        descent = 1+weight*r*c
        assert weight >= 0 and weight <= cap and weight*r <= norm and descent >= eta
        assert weight == cap or weight*r == norm or (c < 0 and descent == eta)
        return {"weight": exact(weight), "retained_descent": exact(descent),
                "relative_aux_norm": exact(weight*r)}, (
            "Normalize by the nonzero terminal gradient norm. The norm constraint gives lambda <= norm_cap/r. "
            "For negative cosine the descent constraint gives lambda <= (1-floor)/(-r*cosine). "
            "Take the smallest active upper bound. This is a raw directional-derivative statement.")
    if family == "optimizer_guard":
        rows = x["trials"]
        ref = rows[0]
        eligible = [t["weight_units"] for t in rows
                    if t["descent"] >= ref["descent"] and t["loss_decrease"] >= ref["loss_decrease"]]
        chosen = max(eligible) if ref["descent"] > 0 and ref["loss_decrease"] >= 0 else 0
        if ref["descent"] > 0 and ref["loss_decrease"] >= 0:
            assert all(t["descent"] < ref["descent"] or t["loss_decrease"] < ref["loss_decrease"]
                       for t in rows if t["weight_units"] > chosen)
        return {"weight": exact(Q(chosen, x["grid_units"])), "eligible_grid_units": eligible,
                "reference_usable": ref["descent"] > 0 and ref["loss_decrease"] >= 0}, (
            "Compare every tested step with the same zero-weight optimizer-state reference. "
            "Select the greatest eligible weight only if reference descent is positive and its loss decrease nonnegative. "
            "The decision covers these measured steps, not future generalization.")
    if family == "calibration":
        counts, y = x["bin_counts"], x["observed_bin"]
        n, k = sum(counts), len(counts)
        cum = [Q(sum(counts[:i+1]), n) for i in range(k-1)]
        rps = sum((v-int(y <= i))**2 for i, v in enumerate(cum))/(k-1)
        check = Q(sum((sum(counts[:i+1])-n*int(y <= i))**2 for i in range(k-1)), n*n*(k-1))
        assert rps == check
        brier = (Q(x["benefit_probability"])-x["benefit"])**2
        return {"rps": exact(rps), "brier": exact(brier)}, (
            f"Normalize the {n} counts, accumulate the first {k-1} bin probabilities, "
            "subtract the observed-bin cumulative indicators, square, and average. "
            "The binary Brier score is (forecast probability - observed benefit)^2.")
    if family == "sign_test":
        wins, n, p = sign_tail(x["seed_block_deltas"])
        adjusted = holm_for_primary(p, [Q(v) for v in x["other_p"]])
        return {"positive": wins, "nonzero": n, "raw_p": exact(p), "holm_p": exact(adjusted)}, (
            f"Discard exact ties. With {wins} positive among {n} nonzero independent seed blocks, "
            "the one-sided fair-sign tail is sum(C(n,j), j=wins..n)/2^n. Sort the p-values and "
            "take the capped running maximum of Holm-scaled p-values through the primary rank.")
    if family == "decision":
        panels = x["panel_effects"]
        means = [Q(sum(panel), len(panel)) for panel in panels]
        blocks = [Q(sum(col), len(panels)) for col in zip(*panels)]
        wins, n, p = sign_tail(blocks)
        adjusted = holm_for_primary(p, [Q(v) for v in x["other_p"]])
        gates = {"effect": all(v >= Q(x["min_panel_mean"]) for v in means),
                 "sign": wins >= x["minimum_positive_blocks"], "holm": adjusted <= Q(x["alpha"])}
        return {"panel_means": [exact(v) for v in means], "positive_blocks": wins,
                "nonzero_blocks": n, "raw_p": exact(p), "holm_p": exact(adjusted),
                "gates": gates, "replicated": all(gates.values())}, (
            "Average each panel across seeds and average each common seed across panels. "
            "Apply the one-sided sign test to nonzero seed blocks and Holm adjustment to the primary p-value. "
            "All prespecified effect, sign and adjusted-p gates must pass. This is conditional on the given panels.")
    raise ValueError(family)


TASKS = {
    "accounting": "A bounded WR01 attention model has shared embeddings (128 and 160 positions), four workspace slots, a readout layer norm and 32-class head. Each physical block has standard biased multihead projections, a 2d hidden MLP, and two layer norms. The word lists physical module IDs in execution order; only the last last_k visits have gradients. Give exact parameter and visit counts, including gradient visits per module per example.",
    "trace_geometry": "For nonzero terminal and trace gradients g,h, r=||h||/||g|| and c=cos(g,h). Maximize nonnegative lambda under the supplied weight cap, lambda*r <= norm_cap and 1+lambda*r*c >= descent_floor. Give the exact feasible maximum, retained raw terminal descent and relative auxiliary norm. Assume Euclidean infinitesimal SGD.",
    "optimizer_guard": "Each trial starts at the same parameters and optimizer state. Descent and loss decrease are in common integer units; larger is better. The guard selects the greatest tested weight whose descent and loss decrease both meet or exceed the zero-weight trial, provided the reference has positive descent and nonnegative loss decrease. Otherwise select zero. Give the selected fraction, all grid units satisfying the two numerical inequalities even if the reference is unusable, and whether the reference is usable.",
    "calibration": "Normalize the integer bin counts to a probability vector. Compute normalized ranked probability score (mean squared cumulative error across all but the final bin, zero-indexed observed bin) and binary Brier score for the supplied benefit event.",
    "sign_test": "Assume independent seed-block signs under the null, excluding exact ties. Compute the one-sided exact positive-sign binomial tail and the Holm-adjusted primary p-value including the supplied other p-values.",
    "decision": "Rows are fresh data panels and columns are paired common model seeds; effects are in percentage points in the registered favorable direction. Require every panel mean to meet the threshold, the specified number of positive seed blocks (mean across panels), and Holm-adjusted one-sided sign p <= alpha. Ties are removed only for the sign test. Return all numerical gates and the replication decision.",
}


def make(family, split, payload):
    answer, reasoning = solve(family, payload)
    key = sha({"family": family, "payload": payload})
    prompt = TASKS[family] + "\nInputs: " + canonical(payload)
    return {"id": key, "family": family, "split": split, "prompt": prompt, "payload": payload}, {
        "id": key, "answer": answer, "explanation": reasoning, **CUSTODY}


def load_tokenizer(path):
    """Accept only the frozen Aleph tokenizer.json bytes."""
    from tokenizers import Tokenizer

    file = Path(path)
    if file.is_dir():
        file = file / "tokenizer.json"
    if hashlib.sha256(file.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("tokenizer does not match frozen Aleph SHA-256")
    tokenizer = Tokenizer.from_file(str(file))
    if tokenizer.get_vocab_size(with_added_tokens=True) != TOKENIZER_VOCAB:
        raise ValueError("tokenizer vocabulary mismatch")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def record_text(row, label):
    return row["prompt"]+"\n"+label["explanation"]+"\n"+canonical(label["answer"])


def generate(out, *, train=1024, dev=128, ood=128, tokenizer_path=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    prompts = set()
    tokenizer = None
    if tokenizer_path:
        tokenizer = load_tokenizer(tokenizer_path)
    manifests = []
    for split, size in (("ood", ood), ("dev", dev), ("train", train)):
        if not 1 <= size <= 100000:
            raise ValueError("bounded per-family count")
        directory = out/split
        directory.mkdir()
        token_count = 0
        hashes = {}
        byte_counts = {}
        counts = {}
        with (directory/"public.jsonl").open("x", encoding="utf-8", newline="\n") as pub, (
                directory/"gold.jsonl").open("x", encoding="utf-8", newline="\n") as gold:
            for family in FAMILIES:
                rng = random.Random(int(sha([SEEDS[split], family])[:16], 16))
                count = 0
                for _ in range(size*100):
                    payload = draw(family, split, rng)
                    row, label = make(family, split, payload)
                    if row["id"] in seen or row["prompt"] in prompts:
                        continue
                    seen.add(row["id"])
                    prompts.add(row["prompt"])
                    pub.write(canonical(row)+"\n")
                    gold.write(canonical(label)+"\n")
                    if tokenizer is not None:
                        token_count += len(tokenizer.encode(record_text(row, label), add_special_tokens=False).ids)
                    count += 1
                    if count == size:
                        break
                if count != size:
                    raise ValueError(f"unique domain exhausted for {family}/{split}: {count}")
                counts[family] = count
        for name in ("public.jsonl", "gold.jsonl"):
            data = (directory/name).read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            byte_counts[name] = len(data)
        manifest = {"schema": "dg.lsa_research_work.v1", "split": split, "seed": SEEDS[split],
                    "counts": counts, "records": sum(counts.values()), "sha256": hashes,
                    "bytes": byte_counts, "token_count": token_count if tokenizer is not None else None,
                    "token_count_scope": "prompt + explanation + canonical answer, no special tokens",
                    "tokenizer_local_supplied": tokenizer is not None,
                    "tokenizer_sha256": TOKENIZER_SHA256 if tokenizer is not None else None,
                    **CUSTODY}
        (directory/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        manifests.append(manifest)
    result = {"schema": "dg.lsa_research_work.bundle.v1", "splits": manifests,
              "unique_roots": len(seen), "unique_prompts": len(prompts), **CUSTODY}
    (out/"manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return result


def measure(out, tokenizer_path, report_path):
    """Replay-verify the corpus, then measure each split/family using frozen bytes."""
    out = Path(out)
    manifest = verify(out)
    tokenizer = load_tokenizer(tokenizer_path)
    report = {"schema": "dg.lsa_research_work.tokens.v1", "tokenizer_sha256": TOKENIZER_SHA256,
              "vocab": TOKENIZER_VOCAB, "bundle_sha256": sha(manifest),
              "scope": "prompt + explanation + canonical answer; no special tokens or packing",
              "splits": {}, **CUSTODY}
    for m in manifest["splits"]:
        split = m["split"]
        by_family = {family: {"records": 0, "tokens": 0, "max_record_tokens": 0} for family in FAMILIES}
        with (out/split/"public.jsonl").open(encoding="utf-8") as pub, (
                out/split/"gold.jsonl").open(encoding="utf-8") as gold:
            for a, b in zip(pub, gold):
                row, label = json.loads(a), json.loads(b)
                count = len(tokenizer.encode(record_text(row, label), add_special_tokens=False).ids)
                stats = by_family[row["family"]]
                stats["records"] += 1
                stats["tokens"] += count
                stats["max_record_tokens"] = max(stats["max_record_tokens"], count)
        total = sum(x["tokens"] for x in by_family.values())
        if m["token_count"] is not None and total != m["token_count"]:
            raise ValueError("stored tokenizer count mismatch")
        report["splits"][split] = {"tokens": total, "by_family": by_family}
    report["train_tokens"] = report["splits"]["train"]["tokens"]
    report["remaining_to_20m"] = max(0, 20_000_000-report["train_tokens"])
    with Path(report_path).open("x", encoding="utf-8") as dst:
        dst.write(json.dumps(report, indent=2, sort_keys=True)+"\n")
    return report


def verify(out):
    out = Path(out)
    bundle = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    seen = set()
    prompts = set()
    for m in bundle["splits"]:
        split = m["split"]
        files = {}
        for name in ("public.jsonl", "gold.jsonl"):
            raw = (out/split/name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == m["sha256"][name]
            files[name] = [json.loads(line) for line in raw.splitlines()]
        pub, gold = files["public.jsonl"], files["gold.jsonl"]
        assert len(pub) == len(gold) == m["records"]
        counts = dict.fromkeys(FAMILIES, 0)
        for row, label in zip(pub, gold):
            rebuilt, expected = make(row["family"], split, row["payload"])
            assert rebuilt == row and expected == label
            assert row["id"] not in seen and row["prompt"] not in prompts
            seen.add(row["id"])
            prompts.add(row["prompt"])
            counts[row["family"]] += 1
        assert counts == m["counts"]
    assert len(seen) == bundle["unique_roots"] == bundle["unique_prompts"]
    return bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--train", type=int, default=1024)
    p.add_argument("--dev", type=int, default=128)
    p.add_argument("--ood", type=int, default=128)
    p.add_argument("--tokenizer-path")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--measure-report")
    a = p.parse_args()
    if a.measure_report:
        if not a.tokenizer_path:
            p.error("--measure-report requires --tokenizer-path")
        print(json.dumps(measure(a.out, a.tokenizer_path, a.measure_report), indent=2, sort_keys=True))
    else:
        if not a.verify_only:
            generate(a.out, train=a.train, dev=a.dev, ood=a.ood, tokenizer_path=a.tokenizer_path)
        print(json.dumps(verify(a.out), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
