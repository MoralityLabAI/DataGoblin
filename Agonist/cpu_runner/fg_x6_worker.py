"""FG-X6 confirmation and CPU scaling operation; all target weights frozen."""
from __future__ import annotations

import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from Agonist.bpd_infer.fg_x5 import fit_head

from . import native_backend as nb
from .engine import schedule
from .fg_x5_10_panel import panel_hash, validate_panel
from .fg_x5_10_worker import (
    cap_guard,
    emit,
    fixture_rows,
    open_model,
    summarize_rows,
    supported_isas,
    token_hash,
    write_json,
)
from .fg_x5_context import calibrate, fit_table, proposal
from .fg_x5_host import bucket, conservative_ratio
from .fg_x5_native import FrontierSession
from .fg_x5_native import decode as ridge_decode
from .fg_x5_native import trace as neural_trace
from .fg_x6_draft import (
    LENGTHS,
    FixedAdapterPolicy,
    LongPolicy,
    OnlineLongPolicy,
    SuffixIndex,
    accepted,
    calibrate_candidates,
    candidates,
    fit_adapter,
    fit_context,
)
from .fg_x6_panel import make_confirmation
from .fg_x6_timing import anchor_summary, bracket_group, groups, timed_call
from .speculation import TemporalSession, greedy_speculate, ordinary_greedy

PRESETS = {
    "smoke": (32, 64, 1, 80),
    "standard": (64, 96, 2, 160),
    "full": (128, 128, 3, 240),
}
PRIMARY = ("ordinary", "fused_adaptive", "long_adaptive", "adapter_only", "adapter_hybrid",
           "frontier_adapter", "adapter_fixed", "frontier_fixed4", "ridge_known",
           "mlp_serial", "mlp_long", "long_online", "long_burst", "long_online_burst", "host_gate", "oracle_32")
SCALE = ("ordinary", "fused_adaptive", "long_adaptive", "mlp_serial", "mlp_long", "long_online_burst", "host_gate")
ROUTABLE = ("fused_adaptive", "long_adaptive", "adapter_hybrid", "mlp_serial", "mlp_long", "long_online_burst")


def has_vnni(caps):
    return all(caps[k] for k in ("avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512vnni"))


def fit_route(rows, eligible, margin=1.03, *, anchored=False):
    """Cal-only request router, complete root/repeat pairing and conservative gain."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        grouped[row["bucket"]][row["arm"]][row["root"], row["repeat"]] = row
    route, detail = {}, {}
    for label, arms in grouped.items():
        base = arms["ordinary"]
        by_root = defaultdict(float)
        for r in base.values():
            by_root[r["root"]] += r["total_s"]
        scores, raw_scores, anchored_scores = {}, {}, {}
        for arm in eligible:
            other = arms.get(arm, {})
            if set(other) != set(base) or len(by_root) < 4:
                continue
            if not all(r["parity"] for r in [*base.values(), *other.values()]):
                continue
            times = defaultdict(float)
            for r in other.values():
                times[r["root"]] += r["total_s"]
            raw = conservative_ratio([(by_root[k], times[k]) for k in sorted(by_root)])
            raw_scores[arm] = raw
            if anchored:
                if any("bracket" not in r for r in [*base.values(), *other.values()]):
                    continue
                local_base = defaultdict(float)
                for r in other.values():
                    local_base[r["root"]] += r["bracket"]["baseline_s"]
                local = conservative_ratio([(local_base[k], times[k]) for k in sorted(by_root)])
                anchored_scores[arm] = local
                scores[arm] = min(raw, local)
            else:
                scores[arm] = raw
        best = max(scores, key=scores.get) if scores else "ordinary"
        if best != "ordinary" and scores[best] < margin:
            best = "ordinary"
        route[label] = best
        detail[label] = {"roots": len(by_root), "lower_95": scores, "raw_lower_95": raw_scores,
                         "anchored_lower_95": anchored_scores, "selected": best}
    return route, detail


def collect(model, pool, word, panel, steps, isa, config):
    records = defaultdict(list)
    states = {}
    blocked = None
    serial_times = {}
    for row in panel:
        if row["split"] == "test":
            continue
        cap_guard(config)
        prompt = row["ids"]
        ref, stats = ordinary_greedy(model, pool, word, prompt, steps, isa=isa)
        records[row["split"]].append((row["root"], prompt, ref))
        serial_times[row["root"]] = stats["decode_seconds"]/max(1, steps-1)
        if blocked is None:
            with FrontierSession(model, pool, len(prompt)+steps, word, isa=isa) as s:
                x, y = neural_trace(s, prompt, steps)
            if y != ref:
                blocked = f"frontier teacher mismatch: {row['root']}"
            else:
                states[row["root"]] = x
    return records, states, blocked, serial_times


def fit_all(records, states, blocked, updates):
    tr, cal = records["fit"], records["cal"]
    short_table = fit_table([(p, y) for _, p, y in tr])
    table = fit_context(tr)
    token = fit_adapter(tr, updates=updates)
    frontier = None if blocked else fit_adapter(tr, states=states, updates=updates)
    ridge = None if blocked else fit_head([(states[root], y) for root, _, y in tr], 8, conditioning="known")
    return {
        "short_table": short_table, "table": table, "token": token, "frontier": frontier, "ridge": ridge,
        "cal": cal, "blocked": blocked,
        "long_scores": calibrate_candidates(cal, table),
        "hybrid_scores": calibrate_candidates(cal, table, token),
        "token_scores": calibrate_candidates(cal, {}, token, only_adapter=True),
        "frontier_scores": {} if blocked else calibrate_candidates(
            cal, {}, frontier, states, only_adapter=True),
    }


def tariff(model, pool, word, artifact, steps, isa, config, *, mlp=False):
    """Cal-only accepted/rejected suffix tariffs. All costs include target verification."""
    times = defaultdict(list)
    serial = []
    overhead = defaultdict(list)
    # Bounded number of complete, independent calibration roots per pool.
    roots = artifact["cal"][:(2 if config["preset"] == "smoke" else 4)]
    for _, prompt, tokens in roots:
        cap_guard(config)
        ref, stat = ordinary_greedy(model, pool, word, prompt, steps, isa=isa, mlp_v2=mlp)
        if ref != tokens[:steps]:
            raise RuntimeError("MLP or thread-count serial parity failure")
        serial.append(stat["decode_seconds"]/max(1, steps-1))
        with TemporalSession(model, pool, len(prompt)+32, word, isa=isa, mlp_v2=mlp) as s:
            s.advance(prompt)
            for k in LENGTHS:
                for reject in (False, True):
                    ids = list(tokens[:k+1])
                    if reject:
                        ids[1] = (ids[1]+1) % s.vocab
                    start = time.perf_counter()
                    s.verify_greedy_fused(ids)
                    times[k, reject].append(time.perf_counter()-start)
                    s.rewind(len(prompt))
        for name, head, only in (("long", None, False), ("hybrid", artifact["token"], False),
                                 ("token", artifact["token"], True)):
            index = SuffixIndex()
            for i in range(min(16, len(tokens)-1)):
                history = [*prompt, *tokens[:i+1]]
                start = time.perf_counter()
                candidates(artifact["table"], index, history, 31, head, only_adapter=only)
                overhead[name].append(time.perf_counter()-start)
    costs = {0: statistics.median(serial)}
    costs.update({k: max(statistics.median(times[k, True]), statistics.median(times[k, False])) for k in LENGTHS})
    overhead = {k: statistics.median(v) for k, v in overhead.items()}
    # The original X5 controller used its own narrower table and the same compact target.
    short_costs = {0: costs[0], **{k: costs[k]+overhead["long"] for k in (1, 2, 4, 8)}}
    short_scores = calibrate(artifact["short_table"], [(p, y) for _, p, y in artifact["cal"]], short_costs)
    return {"costs": costs, "overhead": overhead, "short_scores": short_scores, "short_costs": short_costs}


def frontier_tariff(model, pool, word, artifact, steps, isa, config, costs):
    if artifact["frontier"] is None:
        return None
    times = defaultdict(list)
    overhead = []
    for _, prompt, tokens in artifact["cal"][:2]:
        cap_guard(config)
        with FrontierSession(model, pool, len(prompt)+steps, word, isa=isa) as s:
            z, x = s.prefill(prompt)
            for k in (1, 2, 3, 4, 6, 8):
                ids = tokens[:k+1]
                start = time.perf_counter()
                s.frontier(ids)
                s.rewind(len(prompt))
                times[k].append(time.perf_counter()-start)
            start = time.perf_counter()
            artifact["frontier"].candidate([*prompt, int(z.argmax())], 8, x)
            overhead.append(time.perf_counter()-start)
    return ({0: costs[0], **{k: statistics.median(v) for k, v in times.items()}}, statistics.median(overhead))


def frontier_decode(model, pool, word, prompt, steps, isa, policy):
    with FrontierSession(model, pool, len(prompt)+steps, word, isa=isa) as s:
        start = time.perf_counter()
        z, x = s.prefill(prompt)
        prefill = time.perf_counter()-start
        start = time.perf_counter()
        out = []
        proposed = matched = rounds = rows = 0
        draft_s = target_s = rollback_s = 0.
        while len(out) < steps:
            token = int(z.argmax())
            if len(out)+1 == steps:
                out.append(token)
                break
            t = time.perf_counter()
            guesses = policy.propose([*prompt, *out, token], min(8, steps-len(out)-2), x)
            draft_s += time.perf_counter()-t
            block = [token, *guesses]
            old = s.length
            t = time.perf_counter()
            logits, states = s.frontier(block)
            target_s += time.perf_counter()-t
            n = 1+accepted(guesses, logits[:-1].argmax(-1).tolist())
            t = time.perf_counter()
            if n < len(block):
                s.rewind(old+n)
            rollback_s += time.perf_counter()-t
            out.extend(block[:n])
            z, x = logits[n-1], states[n-1]
            proposed += len(guesses)
            matched += n-1
            rounds += 1
            rows += len(block)
        return out, {"prefill_seconds": prefill, "decode_seconds": time.perf_counter()-start,
                     "draft_seconds": draft_s, "target_seconds": target_s, "rollback_seconds": rollback_s,
                     "proposed_guesses": proposed, "accepted_guesses": matched, "rounds": rounds, "target_rows": rows}


def run_arm(model, pool, word, prompt, steps, isa, arm, artifact, tariffs, frontier_cost, ref=None):
    mlp = arm.startswith("mlp_")
    t = tariffs[mlp]
    if arm in ("ordinary", "mlp_serial"):
        return ordinary_greedy(model, pool, word, prompt, steps, isa=isa, mlp_v2=mlp)
    if arm == "ridge_known":
        with FrontierSession(model, pool, len(prompt)+steps, word, isa=isa) as s:
            return ridge_decode(s, prompt, steps, artifact["ridge"])
    if arm in ("frontier_adapter", "frontier_fixed4"):
        if arm == "frontier_fixed4":
            policy = FixedAdapterPolicy(artifact["frontier"], max_guesses=4)
        else:
            costs, overhead = frontier_cost
            policy = LongPolicy({}, artifact["frontier_scores"], costs, adapter=artifact["frontier"],
                                only_adapter=True, overhead=overhead)
        ids, stat = frontier_decode(model, pool, word, prompt, steps, isa, policy)
        stat.update(sources=dict(policy.sources), lengths=dict(policy.lengths))
        return ids, stat
    policy = None
    block_size = 32
    if arm == "oracle_32":
        if ref is None:
            raise ValueError("oracle reference required")

        def draft(history, limit):
            i = len(history)-len(prompt)
            return ref[i:i+limit]

    elif arm == "fused_adaptive":
        block_size = 9

        def draft(history, limit):
            return proposal(artifact["short_table"], history, limit, "adaptive", t["short_scores"],
                            t["short_costs"][0])[0]

    elif arm == "adapter_fixed":
        policy = FixedAdapterPolicy(artifact["token"])
        draft = policy
    else:
        key = ("token" if arm == "adapter_only" else "hybrid" if arm == "adapter_hybrid" else "long")
        scores = artifact[f"{key}_scores"]
        cls = OnlineLongPolicy if arm in ("long_online", "long_online_burst") else LongPolicy
        policy = cls(artifact["table"], scores, t["costs"],
                            adapter=artifact["token"] if key != "long" else None,
                            only_adapter=key == "token", overhead=t["overhead"][key])
        draft = policy
    with TemporalSession(model, pool, len(prompt)+steps, word, isa=isa, mlp_v2=mlp) as s:
        burst = 4 if arm in ("long_burst", "long_online_burst") else 1
        ids, stat = greedy_speculate(s, prompt, steps, block_size=block_size,
                                     draft=draft, compact=True, fused=True, serial_burst=burst)
    if policy is not None:
        stat.update(sources=dict(policy.sources), lengths=dict(policy.lengths))
    if isinstance(policy, OnlineLongPolicy):
        policy.observe([*prompt, *ids])
        if policy.pending is not None:
            raise RuntimeError("final feedback unresolved")
        stat.update(feedback_rounds=policy.observations, feedback_accepted=policy.observed_accepted,
                    feedback_proposed=policy.observed_proposed)
        if (stat["accepted_guesses"] != policy.observed_accepted
                or stat["proposed_guesses"] != policy.observed_proposed):
            raise RuntimeError("online verified-feedback accounting mismatch")
    return ids, stat


def measure(model, pool, word, row, steps, isa, arm, artifact, tariffs, frontier_cost, ref, repeat, route):
    start = time.perf_counter()
    selected = route.get(bucket(len(row["ids"])), "ordinary") if arm == "host_gate" else arm
    try:
        ids, stat = run_arm(model, pool, word, row["ids"], steps, isa, selected, artifact,
                            tariffs, frontier_cost, ref if selected == "oracle_32" else None)
        parity = ids == ref
        result = {"status": "complete" if parity else "mismatch", "parity": parity, "tokens": len(ids),
                  "stats": stat, "output_sha256": token_hash(ids), "reference_sha256": token_hash(ref)}
    except MemoryError:
        raise
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        result = {"status": "error", "parity": False, "tokens": 0, "stats": {},
                  "error": f"{type(exc).__name__}: {exc}"}
    return {**result, "total_s": time.perf_counter()-start, "root": row["root"], "family": row["family"],
            "bucket": bucket(len(row["ids"])), "prompt_len": len(row["ids"]), "arm": arm, "chosen": selected,
            "repeat": repeat, "steps": steps, "isa": isa}


def campaign_group(
    model, pool, word, row, steps, isa, artifact, costs, frontier_cost,
    ref, rep, route, arms, rng, config, threads, split,
):
    out = Path(config["directory"])
    order = list(arms)
    rng.shuffle(order)
    audit = config.get("timing_audit", False)

    def run(arm):
        cap_guard(config)

        def call():
            return measure(model, pool, word, row, steps, isa, arm, artifact, costs, frontier_cost, ref, rep, route)

        cell = timed_call(call) if audit else call()
        cell["threads"] = threads
        return cell

    def log(cell):
        emit(out/f"x6-{split}.jsonl", cell)

    if audit:
        return bracket_group(
            order, run, log,
            lambda anchor: emit(out/"x6-timing-anchors.jsonl", {"split": split, **anchor}),
            lambda bracket: emit(out/"x6-timing-brackets.jsonl", {"split": split, **bracket}),
        )
    cells = []
    for arm in order:
        cell = run(arm)
        log(cell)
        cells.append(cell)
    return cells


def tournament(model, pool, word, panel, steps, repeats, isa, artifact, config, threads, mlp, primary, held_refs):
    out = Path(config["directory"])
    rng = random.Random(2160+threads)
    costs = {False: tariff(model, pool, word, artifact, steps, isa, config)}
    if mlp:
        costs[True] = tariff(model, pool, word, artifact, steps, isa, config, mlp=True)
    frontier_cost = (frontier_tariff(model, pool, word, artifact, steps, isa, config, costs[False]["costs"])
                     if primary else None)
    arms = [a for a in (PRIMARY if primary else SCALE)
            if (mlp or not a.startswith("mlp_"))
            and (frontier_cost is not None or a not in ("frontier_adapter", "frontier_fixed4", "ridge_known"))]
    # Only causal, measured arms are eligible for request routing.
    routable = [a for a in ROUTABLE if a in arms]
    cal_arms = ["ordinary", *routable]
    cal_cells = []
    refs = {root: y[:steps] for root, _, y in artifact["cal"]}
    audit = config.get("timing_audit", False)
    cal_roots = [r for r in panel if r["split"] == "cal"]
    for row, rep in groups(cal_roots, repeats, rng, balanced=audit):
        cal_cells.extend(campaign_group(
            model, pool, word, row, steps, isa, artifact, costs, frontier_cost,
            refs[row["root"]], rep, {}, cal_arms, rng, config, threads, "calibration"))
    route, detail = fit_route(cal_cells, routable, anchored=audit)
    write_json(out/f"x6-route-t{threads}.json", {"route": route, "detail": detail,
        "tariffs": {str(k): {"costs": v["costs"], "overhead": v["overhead"]} for k, v in costs.items()}})
    held = [r for r in panel if r["split"] == "test"]
    expected = dict.fromkeys(arms, len(held)*repeats)
    write_json(out/f"x6-plan-t{threads}.json", {"expected": expected, "held": [r["root"] for r in held],
                                              "timing_audit": audit})
    cells = []
    for row, rep in groups(held, repeats, rng, balanced=audit):
        # Compare every thread count to the same primary-pool reference.
        ref = held_refs[row["root"]]
        cells.extend(campaign_group(
            model, pool, word, row, steps, isa, artifact, costs, frontier_cost,
            ref, rep, route, arms, rng, config, threads, "held"))
    summary = summarize_rows(cells, expected)
    anchored = anchor_summary(cells, expected) if audit else {}
    host_gate = summary["host_gate"]
    anchored_gate = anchored.get("host_gate", {})
    promotion = (host_gate["eligible"] and host_gate["lower_95_speedup"] >= 1.03
                 and all(r["parity"] for r in [*cal_cells, *cells])
                 and (not audit or (anchored_gate.get("eligible", False)
                                    and anchored_gate["lower_95_speedup"] >= 1.03)))
    result = {"threads": threads, "steps": steps, "repeats": repeats, "route": route, "summary": summary,
              "timing_audit": audit, "anchored_summary": anchored, "host_gate_panel_pass": promotion,
              "calibration_parity": all(r["parity"] for r in cal_cells),
              "held_parity": all(r["parity"] for r in cells),
              "frozen_reference_hashes": {root: token_hash(ids) for root, ids in held_refs.items()},
              "blocked": {"mlp": None if mlp else "VNNI unavailable or explicit non-VNNI ISA",
                          "frontier": artifact["blocked"] if primary else "not in scaling panel"}}
    write_json(out/f"x6-summary-t{threads}.json", result)
    if not result["held_parity"] or not result["calibration_parity"]:
        raise RuntimeError("FG-X6 parity gate failed; retained receipts")
    if audit and not all(r["eligible"] for r in anchored.values()):
        raise RuntimeError("incomplete timing brackets; retained receipts")


def model_worker(config):
    torch.set_num_threads(1)
    caps = nb.cpu_caps()
    out = Path(config["directory"])
    cap_guard(config)
    model, cfg, identity = open_model(config, caps)
    isa = config["isa"]
    if isa == "best_available":
        isa = "auto" if has_vnni(caps) else "avx2" if caps["avx2"] and caps["fma"] else "scalar"
    mlp = has_vnni(caps) and isa in ("auto", "avx512")
    try:
        if isa not in supported_isas(caps):
            raise ValueError("requested ISA unsupported")
        if max([config["threads"], *config.get("thread_sweep", [])]) > caps["logical_cpus"]:
            raise ValueError("requested thread sweep exceeds detected logical CPUs")
        steps, teacher_steps, repeats, updates = PRESETS[config["preset"]]
        panel = fixture_rows() if config["fixture"] else make_confirmation(Path(config["tokenizer"]), config["preset"])
        validate_panel(panel, cfg.vocab)
        if any(len(r["ids"])+teacher_steps > cfg.context for r in panel):
            raise ValueError("context bound")
        write_json(out/"identity.json", {**identity, "primary_isa": isa, "caps": caps,
                                         "packed_bytes": model.total_bytes, "fixture": config["fixture"]})
        write_json(out/"panel.json", {"sha256": panel_hash(panel), "rows": panel})
        word = schedule(2, 1)
        start = time.perf_counter()
        with nb.NativePool(config["threads"], "os_default") as pool:
            records, states, blocked, _ = collect(model, pool, word, panel, teacher_steps, isa, config)
        artifact = fit_all(records, states, blocked, updates)
        write_json(out/"x6-fit.json", {"seconds": time.perf_counter()-start, "context_keys": len(artifact["table"]),
                                      "token": artifact["token"].receipt, "frontier": (
                                          None if blocked else artifact["frontier"].receipt),
                                      "frontier_blocked": blocked,
                                      "fit_roots": [r[0] for r in records["fit"]],
                                      "cal_roots": [r[0] for r in records["cal"]]})
        for name in ("token", "frontier"):
            fitted = artifact[name]
            if fitted is None:
                continue
            # These are local experimental adapter weights, never pushed with receipts.
            save_file({k: v.detach().cpu().contiguous() for k, v in fitted.model.state_dict().items()},
                      str(out/f"x6-adapter-{name}.safetensors"))
            write_json(out/f"x6-adapter-{name}.json", {
                "token_map": fitted.token_map, "output_ids": fitted.output_ids,
                "receipt": fitted.receipt, "source_sha256": identity.get("source_sha256"),
                "panel_sha256": panel_hash(panel), "fit_roots": [r[0] for r in records["fit"]],
                "teacher_steps": teacher_steps,
            })
        del records, states
        # Generate one immutable held reference per root using the primary pool.
        # These are used only for parity and diagnostic oracle, never fitting or routing.
        held_refs = {}
        with nb.NativePool(config["threads"], "os_default") as pool:
            for row in panel:
                if row["split"] == "test":
                    cap_guard(config)
                    held_refs[row["root"]], _ = ordinary_greedy(model, pool, word, row["ids"], steps, isa=isa)
        write_json(out/"x6-frozen-reference.json", {
            "threads": config["threads"], "isa": isa, "steps": steps,
            "hashes": {root: token_hash(ids) for root, ids in held_refs.items()},
        })
        # Primary pool first, then explicit operator-authorized thread counts, sequentially.
        for threads in dict.fromkeys([config["threads"], *config.get("thread_sweep", [])]):
            cap_guard(config)
            print(f"FG-X6 threads={threads} steps={steps}", flush=True)
            with nb.NativePool(threads, "os_default") as pool:
                tournament(model, pool, word, panel, steps, repeats, isa, artifact, config,
                           threads, mlp, threads == config["threads"], held_refs)
    finally:
        model.close()
