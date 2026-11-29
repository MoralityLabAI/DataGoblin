"""FG-X5.4: context-dependent causal proposals without hidden-state taps."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import psutil
import torch
from torch.nn import functional as F

from Agonist.bpd_infer.fg_x5 import accepted, prompt_panel

from . import fg_x5_carry as carry
from . import fg_x5_compact as compact
from . import fg_x5_group_runtime as group_runtime
from . import fg_x5_grouped as grouped
from . import fg_x5_rerank as rr
from . import native_backend as nb
from .engine import AlephCPU, Config, rms, rotary_table, schedule
from .fg_x5_last_prefill import LastReadoutSession
from .fg_x5_native import FrontierSession
from .fg_x5_packed import PackedRanker
from .fg_x5_policy import SurvivalPolicy, offline_survival
from .fg_x5_prefix import PrefixPolicy
from .fg_x5_prefix import calibrate as calibrate_prefix
from .fg_x5_prefix import fit_tables as fit_prefix_tables
from .serve import load_model
from .speculation import TemporalSession, greedy_speculate, lookup_draft, ordinary_greedy

H = 8
LENGTHS = (0, 1, 2, 4, 8)
ORDERS = (1, 2, 3, 4)


def fit_table(records):
    """Only full fit-root continuations; store a prefix-consistent modal path."""
    counts = defaultdict(Counter)
    for prompt, output in records:
        seq = [*prompt, *output]
        for i in range(len(prompt), len(seq)-H):
            future = tuple(seq[i+1:i+1+H])
            for k in ORDERS:
                if i+1 >= k:
                    counts[tuple(seq[i-k+1:i+1])][future] += 1
    table = {}
    for key, freq in counts.items():
        prefix = ()
        support = sum(freq.values())
        survival = []
        for j in range(H):
            choices = Counter()
            for continuation, weight in freq.items():
                if continuation[:j] == prefix:
                    choices[continuation[j]] += weight
            token = min(choices, key=lambda t: (-choices[t], t))
            prefix = (*prefix, token)
            survival.append(choices[token]/support)
        table[key] = (prefix, support, tuple(survival))
    return table


def candidate(table, history, limit, max_order=4, min_support=2):
    for k in range(min(max_order, len(history)), 0, -1):
        row = table.get(tuple(history[-k:]))
        if row is not None and row[1] >= min_support:
            return list(row[0][:limit]), f"ctx{k}"
    return [], "none"


def alternatives(table, history, limit):
    seq, source = candidate(table, history, limit)
    lookup = lookup_draft(history, limit, min_ngram=2, max_ngram=8)
    out = {}
    if seq:
        out[source] = seq
    if lookup:
        out["lookup"] = lookup
    return out


def calibrate(table, records, costs):
    """Use cal roots only. Estimate actual prefix survival for each source/length."""
    cells = defaultdict(list)
    for prompt, output in records:
        seq = [*prompt, *output]
        for i in range(len(prompt), len(seq)-H):
            for source, guesses in alternatives(table, seq[:i+1], H).items():
                for k in LENGTHS[1:]:
                    if len(guesses) >= k:
                        n = accepted(guesses[:k], seq[i+1:i+1+k])
                        cells[source, k].append(n+1)
    # A small shrinkage prior against low-count speculative arms.
    return {(source, k): (sum(vals)+4)/(len(vals)+4)/costs[k]
            for (source, k), vals in cells.items() if len(vals) >= 4}


def proposal(table, history, limit, mode, scores=None, serial_cost=None):
    if mode == "repeat":
        return [history[-1]]*limit, "repeat"
    if mode == "token_only":
        return candidate(table, history, limit, max_order=1)
    if mode == "context_fixed":
        return candidate(table, history, limit)
    if mode == "lookup":
        return lookup_draft(history, limit), "lookup"
    if mode != "adaptive":
        raise ValueError(mode)
    best, label = [], "serial"
    value = 1/serial_cost
    for source, seq in alternatives(table, history, limit).items():
        for k in LENGTHS[1:]:
            if k <= len(seq) and scores.get((source, k), 0) > value:
                value = scores[source, k]
                best, label = seq[:k], source
    return best, label


def periodic(family, phase, count):
    if family == "cycle":
        pattern = list(range(8))
    elif family == "ambiguous2":
        pattern = [v for t in range(10, 18) for v in (t, 8)]
    elif family == "ambiguous3":
        pattern = [v for t in range(20, 28) for v in (t, 9, 9)]
    else:
        raise ValueError(family)
    return [pattern[(phase+i) % len(pattern)] for i in range(count)]


FAMILIES = ("cycle", "ambiguous2", "ambiguous3")


def fixture_panel():
    rows = []
    for split, seed, count in (("fit", 701, 12), ("cal", 809, 6), ("test", 937, 9)):
        rng = random.Random(seed)
        for family in FAMILIES:
            for i in range(count):
                length = (8, 24, 64)[i % 3] if split == "test" else (8, 16, 24)[i % 3]
                phase = rng.randrange(24)
                prefix = [rng.randrange(32, 128) for _ in range(4)]
                rows.append({"root": f"ctx-{split}-{family}-{i}", "split": split,
                             "family": family, "phase": phase, "length": length,
                             "ids": [*prefix, *periodic(family, phase, length)]})
    return rows


def train_fixture(cfg):
    """Train the actual 24-visit target; fresh nuisance prefixes and phase draws."""
    torch.manual_seed(20261201)
    net = AlephCPU(cfg)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    rng = random.Random(612)
    losses = []
    for _ in range(180):
        seq = [[*[rng.randrange(32, 128) for _ in range(4)],
                *periodic(rng.choice(FAMILIES), rng.randrange(24), 25)] for _ in range(8)]
        ids = torch.tensor(seq, dtype=torch.long)
        inp = ids[:, :-1]
        x = net.embed(inp).float()
        table = rotary_table(cfg.width//cfg.heads, 0, inp.shape[1])
        for block in schedule(2, 1):
            x = net.blocks[block](x, 0, table)
        z = F.linear(rms(x, net.norm), net.embed.weight)
        loss = F.cross_entropy(z[:, 7:].reshape(-1, cfg.vocab), ids[:, 8:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return net.eval().requires_grad_(False), {
        "updates": len(losses), "first_loss": losses[0], "last_loss": losses[-1],
    }


def profile(model, pool, word, records):
    """Verifier tariff on cal prefixes; no future labels used at deployment."""
    times = defaultdict(list)
    rng = random.Random(2911)
    for prompt, continuation in records:
        with TemporalSession(model, pool, len(prompt)+H+1, word) as session:
            session.advance(prompt)
            order = list(LENGTHS)*2
            rng.shuffle(order)
            for k in order:
                block = continuation[:k+1]
                start = time.perf_counter()
                if k:
                    session.suffix_logits(block)
                else:
                    session.advance(block)
                session.rewind(len(prompt))
                times[k].append(time.perf_counter()-start)
    return {k: statistics.median(v) for k, v in times.items()}


def paired_interval(rows, arm, field="total_s", draws=500):
    grouped = defaultdict(lambda: defaultdict(float))
    for r in rows:
        grouped[r["root"]][r["arm"]] += r[field]
    roots = sorted(grouped)
    rng = random.Random(721)
    ratios = []
    for _ in range(draws):
        sample = rng.choices(roots, k=len(roots))
        ratios.append(sum(grouped[k]["ordinary"] for k in sample)
                      /sum(grouped[k][arm] for k in sample))
    ratios.sort()
    return [ratios[int(.025*draws)], ratios[int(.975*draws)]]


def summarize(rows, family=None):
    selected = [r for r in rows if family is None or r["family"] == family]
    result = {}
    for arm in sorted({r["arm"] for r in selected}):
        cells = [r for r in selected if r["arm"] == arm]
        n = sum(r["tokens"] for r in cells)
        proposed = sum(r["stats"].get("proposed_guesses", 0) for r in cells)
        accepted_n = sum(r["stats"].get("accepted_guesses", 0) for r in cells)
        result[arm] = {
            "runs": len(cells), "parity": all(r["parity"] for r in cells),
            "tps": n/sum(r["total_s"] for r in cells),
            "decode_tps": n/sum(r["stats"]["decode_seconds"] for r in cells),
            "proposed": proposed, "accepted": accepted_n,
            "acceptance": accepted_n/max(1, proposed),
            "draft_s": sum(r["stats"].get("draft_seconds", 0) for r in cells),
            "bootstrap_95": paired_interval(selected, arm),
        }
    for r in result.values():
        r["speedup"] = r["tps"]/result["ordinary"]["tps"] if r["parity"] else None
    return result


def run(a):
    torch.set_num_threads(1)
    training = None
    external = bool(a.checkpoint or a.packed_cache)
    if external:
        if not (a.packed_cache and a.sha256 and a.prompts):
            raise ValueError("native mode requires packed cache, SHA and prompt panel")
        cfg = Config.aleph_1b()
        panel = prompt_panel(a, cfg.vocab)
    else:
        cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
        panel = carry.panel() if a.fixture_kind == "carry" else fixture_panel()
    if any(len(r["ids"])+a.steps > cfg.context for r in panel):
        raise ValueError("context exceeds model bound")
    if psutil.virtual_memory().available < a.min_free_mib*2**20:
        raise MemoryError("host RAM floor")
    if external:
        model = load_model(a.checkpoint, a.sha256, a.packed_cache, cfg, a.dtype, "prepacked16")
    else:
        net, training = carry.train(cfg) if a.fixture_kind == "carry" else train_fixture(cfg)
        model = nb.NativeModelHandle(net, dtype=a.dtype, pack_mode="prepacked16")
        del net
    word = schedule(2, 1)
    rows, competence = [], defaultdict(list)
    branch_accuracies = []
    first_decisions = []
    try:
        with nb.NativePool(a.threads, "os_default") as pool:
            def guard():
                if psutil.virtual_memory().available < a.min_free_mib*2**20:
                    raise MemoryError("host RAM floor")
            records = {}
            for split in ("fit", "cal"):
                records[split] = []
                for r in panel:
                    if r["split"] == split:
                        guard()
                        out, _ = ordinary_greedy(model, pool, word, r["ids"], a.steps)
                        records[split].append((r["ids"], out))
            cue_table = carry.fit_cue_paths(records["fit"]) if not external and a.fixture_kind == "carry" else None
            table = fit_table(records["fit"])
            costs = profile(model, pool, word, records["cal"])
            scores = calibrate(table, records["cal"], costs)
            global_cells, local_cells = offline_survival(table, records["cal"], lookup_draft)
            prefix_tables = fit_prefix_tables(records["fit"])
            prefix_cal = {
                name: calibrate_prefix(tab, records["cal"], costs, lookup_draft)
                for name, tab in prefix_tables.items()
            }
            modes = ("ordinary", "repeat", "token_only", "context_fixed", "lookup", "adaptive",
                     "local_survival", "online_survival", "modal_prefix", "optimal_prefix")
            if cue_table is not None:
                modes += ("cue_history_control",)
            rerank_receipt = None
            group_calibration = None
            if a.frontier_rerank:
                def session_factory(capacity):
                    return FrontierSession(model, pool, capacity, word)

                tapped = {"fit": [], "cal": []}
                for split in tapped:
                    for prompt, ref in records[split]:
                        guard()
                        with session_factory(len(prompt)+a.steps) as ss:
                            tr = rr.collect_frontier(ss, prompt, a.steps)
                        if tr[1] != ref:
                            raise RuntimeError(f"tapped teacher parity failed on {split} root")
                        tapped[split].append(tr)
                bank, rankers, rank, examples = rr.fit_rankers(tapped["fit"])
                tapped_costs = rr.profile_tapped(session_factory, tapped["cal"])
                thresholds, grids = {}, {}
                for mode, ranker in rankers.items():
                    thresholds[mode], grids[mode] = rr.select_threshold(
                        bank, ranker, tapped["cal"], tapped_costs,
                    )
                # Untapped context model uses the same learned candidate score.
                thresholds["untapped_context"], grids["untapped_context"] = rr.select_threshold(
                    bank, rankers["context"], tapped["cal"], costs,
                )
                modes += ("tapped_serial", "rerank_untapped_context", *(
                    f"rerank_{mode}" for mode in rankers
                ))
                if a.packed_rerank:
                    modes += ("rerank_packed_context", "rerank_packed_supervised")
                if a.compact_rerank:
                    modes += ("compact_serial", "compact_context", "compact_supervised")
                if a.last_prefill:
                    modes += ("last_prefill_serial", "last_prefill_supervised")
                if a.grouped_verify:
                    modes += ("grouped_1", "grouped_2", "grouped_4", "grouped_8", "grouped_32")
                if a.group_route:
                    def group_factory(capacity):
                        return grouped.GroupedSession(
                            model, pool, capacity, word, basis=rankers["supervised"].basis, group=32,
                        )

                    cal_roots = [r["root"] for r in panel if r["split"] == "cal"]
                    group_calibration = group_runtime.profile_groups(
                        group_factory,
                        [(root, prompt, ref) for root, (prompt, ref) in
                         zip(cal_roots, records["cal"], strict=True)],
                        bank, rankers["supervised"], tapped_costs, thresholds["supervised"], guard,
                    )
                    modes += ("group_route_length", "group_route_confidence")
                rerank_receipt = {
                    "rank": rank, "fit_examples": examples, "bank_entries": len(bank),
                    "tapped_tariff": tapped_costs, "calibration_grids": grids,
                    "thresholds": {k: (v if v != float("inf") else None) for k, v in thresholds.items()},
                }
            rng = random.Random(1401)
            for r in panel:
                if r["split"] != "test":
                    continue
                prompt = r["ids"]
                family = r.get("family", "operator")
                guard()
                ref, _ = ordinary_greedy(model, pool, word, prompt, a.steps)
                if not external:
                    if a.fixture_kind == "carry":
                        gold = carry.continuation(r["bit"], a.steps)
                        branch_accuracies.append(int(ref[:2] == gold[:2]))
                    else:
                        gold = periodic(family, r["phase"]+r["length"], a.steps)
                    competence[family].append(sum(x == y for x, y in zip(ref, gold, strict=True))/a.steps)
                if cue_table is not None and a.frontier_rerank:
                    with session_factory(len(prompt)+a.steps) as ss:
                        tr = rr.collect_frontier(ss, prompt, a.steps)
                    if tr[1] != ref:
                        raise RuntimeError("tapped test teacher parity failure")
                    history = [*prompt, ref[0]]
                    cs = rr.candidates(bank, history, H)
                    # Pure reranking diagnostic: all arms choose among exactly
                    # the same full-length candidates, without cost thresholds.
                    cs = [c for c in cs if len(c.path) == H]
                    for name, ranker in rankers.items():
                        state = tr[2][0]
                        pred = ranker.predict(cs, ref[0], state)
                        best = cs[int(pred.argmax())] if cs else None
                        accepted_n = rr.accepted(best.path, ref[1:]) if best is not None else 0
                        oracle = max((rr.accepted(c.path, ref[1:]) for c in cs), default=0)
                        first_decisions.append({
                            "root": r["root"], "mode": name, "candidates": len(cs),
                            "accepted": accepted_n, "oracle": oracle,
                            "target_first_branch_correct": ref[:2] == gold[:2],
                        })
                for rep in range(a.repeats):
                    order = list(modes)
                    rng.shuffle(order)
                    for mode in order:
                        guard()
                        sources = Counter()
                        feedback = {}
                        if mode == "ordinary":
                            out, stat = ordinary_greedy(model, pool, word, prompt, a.steps)
                        elif mode == "cue_history_control":
                            def draft(history, limit):
                                return carry.cue_draft(cue_table, history, limit)

                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as ss:
                                out, stat = greedy_speculate(ss, prompt, a.steps, block_size=H+1, draft=draft)
                        elif mode in ("group_route_length", "group_route_confidence"):
                            conditioned = mode.endswith("confidence")
                            key = "confidence_routes" if conditioned else "length_routes"
                            packed_ranker = compact.ProjectedRanker(rankers["supervised"])
                            with group_factory(len(prompt)+a.steps) as ss:
                                out, stat, sources = group_runtime.decode(
                                    ss, prompt, a.steps, bank, packed_ranker, tapped_costs,
                                    thresholds["supervised"], group_calibration[key], conditioned,
                                )
                            feedback = {"cache_hits": packed_ranker.hits, "cache_misses": packed_ranker.misses,
                                        "groups": stat["group_counts"], "head_rows": stat["head_rows"]}
                        elif mode.startswith("grouped_"):
                            g = int(mode.split("_")[1])
                            packed_ranker = compact.ProjectedRanker(rankers["supervised"])
                            with grouped.GroupedSession(
                                model, pool, len(prompt)+a.steps, word,
                                basis=rankers["supervised"].basis, group=g,
                            ) as ss:
                                out, stat, sources = grouped.decode(
                                    ss, prompt, a.steps, bank, packed_ranker, tapped_costs, thresholds["supervised"],
                                )
                            feedback = {"cache_hits": packed_ranker.hits, "cache_misses": packed_ranker.misses,
                                        "head_rows": stat["head_rows"], "backbone_rows": stat["target_rows"]}
                        elif mode in ("last_prefill_serial", "last_prefill_supervised"):
                            name = "context" if mode == "last_prefill_serial" else "supervised"
                            threshold = float("inf") if mode == "last_prefill_serial" else thresholds[name]
                            packed_ranker = compact.ProjectedRanker(rankers[name])
                            with LastReadoutSession(
                                model, pool, len(prompt)+a.steps, word, basis=rankers[name].basis,
                            ) as ss:
                                out, stat, sources = compact.decode(
                                    ss, prompt, a.steps, bank, packed_ranker, tapped_costs, threshold,
                                )
                            feedback = {"cache_hits": packed_ranker.hits, "cache_misses": packed_ranker.misses,
                                        "prefill_head_rows": 1}
                        elif mode in ("compact_serial", "compact_context", "compact_supervised"):
                            name = "context" if mode == "compact_serial" else mode.removeprefix("compact_")
                            threshold = float("inf") if mode == "compact_serial" else thresholds[name]
                            packed_ranker = compact.ProjectedRanker(rankers[name])
                            with compact.CompactSession(
                                model, pool, len(prompt)+a.steps, word, basis=rankers[name].basis,
                            ) as ss:
                                out, stat, sources = compact.decode(
                                    ss, prompt, a.steps, bank, packed_ranker, tapped_costs, threshold,
                                )
                            feedback = {"cache_hits": packed_ranker.hits, "cache_misses": packed_ranker.misses}
                        elif mode in ("rerank_packed_context", "rerank_packed_supervised"):
                            name = mode.removeprefix("rerank_packed_")
                            # Fresh bounded cache per request. Same fitted coefficients
                            # and threshold as the corresponding unpacked tapped arm.
                            packed_ranker = PackedRanker(rankers[name])
                            with session_factory(len(prompt)+a.steps) as ss:
                                out, stat, sources = rr.decode(
                                    ss, prompt, a.steps, bank, packed_ranker, tapped_costs, thresholds[name],
                                )
                            feedback = {"cache_hits": packed_ranker.hits, "cache_misses": packed_ranker.misses}
                        elif mode == "rerank_untapped_context":
                            def draft(history, limit, counts=sources):
                                seq, source = rr.choose(
                                    bank, rankers["context"], history, limit, None, costs,
                                    thresholds["untapped_context"],
                                )
                                counts[source] += 1
                                return seq

                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as ss:
                                out, stat = greedy_speculate(ss, prompt, a.steps, block_size=H+1, draft=draft)
                        elif mode == "tapped_serial" or mode.startswith("rerank_"):
                            name = "context" if mode == "tapped_serial" else mode.removeprefix("rerank_")
                            threshold = float("inf") if mode == "tapped_serial" else thresholds[name]
                            with session_factory(len(prompt)+a.steps) as ss:
                                out, stat, sources = rr.decode(
                                    ss, prompt, a.steps, bank, rankers[name], tapped_costs, threshold,
                                )
                        elif mode in ("modal_prefix", "optimal_prefix"):
                            name = mode.removesuffix("_prefix")
                            policy = PrefixPolicy(prefix_tables[name], prefix_cal[name], costs, lookup_draft)
                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as ss:
                                out, stat = greedy_speculate(ss, prompt, a.steps, block_size=H+1, draft=policy)
                            sources = policy.sources
                        elif mode in ("local_survival", "online_survival"):
                            policy = SurvivalPolicy(table, global_cells, local_cells, costs, lookup_draft,
                                                    online=mode == "online_survival")
                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as ss:
                                out, stat = greedy_speculate(ss, prompt, a.steps, block_size=H+1, draft=policy)
                            if policy.online:
                                policy.observe([*prompt, *out])
                            sources = policy.sources
                            feedback = {"observations": policy.feedback,
                                        "accepted": policy.feedback_accepted,
                                        "proposed": policy.feedback_proposed}
                        else:
                            def draft(history, limit, current=mode, counts=sources):
                                seq, source = proposal(table, history, limit, current, scores, costs[0])
                                counts[source] += 1
                                return seq

                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as ss:
                                out, stat = greedy_speculate(ss, prompt, a.steps, block_size=H+1, draft=draft)
                        rows.append({"root": r["root"], "family": family, "prompt_len": len(prompt),
                                     "arm": mode, "repeat": rep, "tokens": len(out), "parity": out == ref,
                                     "total_s": stat["prefill_seconds"]+stat["decode_seconds"],
                                     "stats": stat, "sources": dict(sources), "feedback": feedback,
                                     "output_sha256": hashlib.sha256(json.dumps(out).encode()).hexdigest()})
    finally:
        model.close()
    summary = summarize(rows)
    by_family = {f: summarize(rows, f) for f in sorted({r["family"] for r in rows})}
    accuracy = {k: statistics.mean(v) for k, v in competence.items()}
    receipt = {"schema": "fg-x5.context.v4", "fixture": not external, "training": training,
               "source_sha256": a.sha256, "dtype": a.dtype, "competence": accuracy,
               "competence_gate": None if external else all(v >= .8 for v in accuracy.values()),
               "panel_sha256": hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
               "table_entries": len(table), "table_sha256": hashlib.sha256(
                   json.dumps(sorted(table.items())).encode()).hexdigest(),
               "fit_roots": [r["root"] for r in panel if r["split"] == "fit"],
               "cal_roots": [r["root"] for r in panel if r["split"] == "cal"],
               "survival_calibration": {"global_sources": len(global_cells), "local_keys": len(local_cells)},
               "prefix_table_sizes": {name: len(tab) for name, tab in prefix_tables.items()},
               "prefix_calibrated_scores": {
                   name: {f"{s}:{k}": v for (s, k), v in scores.items()}
                   for name, scores in prefix_cal.items()
               },
               "costs": costs, "calibrated_scores": {f"{s}:{k}": v for (s,k),v in scores.items()},
               "frontier_rerank": rerank_receipt,
               "group_calibration": (
                   None if group_calibration is None else
                   {k: v for k, v in group_calibration.items() if k != "rows"}
               ),
               "group_calibration_rows": [] if group_calibration is None else group_calibration["rows"],
               "fixture_kind": None if external else a.fixture_kind,
               "first_branch_accuracy": statistics.mean(branch_accuracies) if branch_accuracies else None,
               "first_decisions": first_decisions,
               "carry_interpretation_gate": (
                   None if not branch_accuracies else
                   statistics.mean(branch_accuracies) >= .8 and all(v >= .8 for v in accuracy.values())
               ),
               "summary": summary, "by_family": by_family, "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k,v in receipt.items() if k not in ("rows", "group_calibration_rows")}, indent=2))
    return 0 if all(v["parity"] for v in summary.values()) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--packed-cache", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--prompts", type=Path)
    p.add_argument("--dtype", choices=("fp32", "bf16", "q8", "q4"), default="q4")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--min-free-mib", type=int, default=1024)
    p.add_argument("--frontier-rerank", action="store_true")
    p.add_argument("--packed-rerank", action="store_true")
    p.add_argument("--compact-rerank", action="store_true")
    p.add_argument("--last-prefill", action="store_true")
    p.add_argument("--grouped-verify", action="store_true")
    p.add_argument("--group-route", action="store_true")
    p.add_argument("--fixture-kind", choices=("periodic", "carry"), default="periodic")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.group_route and not a.grouped_verify:
        p.error("--group-route requires --grouped-verify")
    if a.grouped_verify and not a.last_prefill:
        p.error("--grouped-verify requires --last-prefill")
    if a.last_prefill and not a.compact_rerank:
        p.error("--last-prefill requires --compact-rerank")
    if a.compact_rerank and not a.packed_rerank:
        p.error("--compact-rerank requires --packed-rerank")
    if a.packed_rerank and not a.frontier_rerank:
        p.error("--packed-rerank requires --frontier-rerank")
    if not 12 <= a.steps <= 128 or not 1 <= a.threads <= 16 or not 1 <= a.repeats <= 5:
        p.error("invalid budget")
    raise SystemExit(run(a))


if __name__ == "__main__":
    main()
