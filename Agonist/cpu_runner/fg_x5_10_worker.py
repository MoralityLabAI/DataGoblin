"""FG-X5.10: one frozen CPU-only real-checkpoint qualification worker.

Invoked by fg_x5_10. Each worker owns exactly one packed checkpoint. All
evaluations use the same fixed K=2 target and precision within an ISA arm.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import psutil
import torch

from Agonist.bpd_infer.fg_x5 import fit_controller, fit_geometry, fit_head, token_draft

from . import fg_x5_integrated as frontier_study
from . import native_backend as nb
from .engine import Config, schedule
from .fg_x5_10_panel import make_panel, panel_hash, validate_panel
from .fg_x5_context import calibrate, fit_table, proposal, train_fixture
from .fg_x5_host import bucket, conservative_ratio, fit_router, paired_fixture_panel, select_route
from .fg_x5_native import FrontierSession
from .fg_x5_native import decode as neural_decode
from .fg_x5_native import profile as neural_profile
from .fg_x5_native import trace as neural_trace
from .fg_x5_policy import CompiledScores, CompiledSurvivalPolicy, offline_survival
from .serve import check_packed_header, digest, load_model
from .speculation import TemporalSession, greedy_speculate, lookup_draft, ordinary_greedy

PRESETS = {
    "smoke": {"steps": (16,), "repeats": 1, "blocks": (3, 9, 17), "profile_roots": 1, "kernel_reps": 2},
    "standard": {"steps": (32, 64), "repeats": 2, "blocks": (2, 3, 5, 9, 17, 32),
                 "profile_roots": 2, "kernel_reps": 3},
    "full": {"steps": (32, 64, 128), "repeats": 3, "blocks": (2, 3, 5, 9, 17, 32),
             "profile_roots": 3, "kernel_reps": 5},
}
KNOWN_SHA = {
    "100m": "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991",
    "step1179": "a4b9e997b934c2fbc6e929830dcf61aed01163cd35076c9127e6653c57de4afb",
}


def emit(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
        f.flush()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def cap_guard(config):
    if psutil.virtual_memory().available < config["min_free_mib"]*2**20:
        raise MemoryError("available RAM floor breached")
    if psutil.Process().memory_info().rss > config["max_rss_gib"]*2**30:
        raise MemoryError("worker RSS limit breached")


def supported_isas(caps):
    modes = ["scalar"]
    if caps["avx2"] and caps["fma"]:
        modes.append("avx2")
    if all(caps[key] for key in ("avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512vnni")):
        modes.append("avx512")
    return [*modes, "auto"]


def kernel_worker(config):
    """Pinned synthetic projection and memory-bandwidth measurements, not model TPS."""
    out = Path(config["directory"])
    preset = PRESETS[config["preset"]]
    caps = nb.cpu_caps()
    modes = supported_isas(caps)
    shapes = ((17, 65), (257, 193)) if config["fixture"] else (
        (2048, 2048), (2048, 8960), (8960, 2048), (49152, 2048),
    )
    batches = (1, 4) if config["fixture"] else (1, 2, 3, 4, 8, 9, 17, 32)
    rng = random.Random(7104)
    raw = out/"kernels.jsonl"
    with nb.NativePool(config["threads"], "os_default") as pool:
        for n, k in shapes:
            for batch in batches:
                order = list(modes)
                rng.shuffle(order)
                for isa in order:
                    cap_guard(config)
                    r = nb.bench_gemm(pool, batch, n, k, dtype="q4", pack_mode="prepacked16",
                                      isa=isa, iters=preset["kernel_reps"])
                    emit(raw, {"shape": [n, k], "batch": batch, "isa": isa, **r})
        bandwidth = []
        for size in ((1, 8) if config["fixture"] else (8, 64, 256)):
            cap_guard(config)
            bandwidth.append({"working_set_mib": size, "gb_s": nb.bench_mem_bw(pool, size*2**20, 3)})
    write_json(out/"kernel_summary.json", {"caps": caps, "isas": modes, "bandwidth": bandwidth,
                                           "synthetic": True, "threads": config["threads"]})


def open_model(config, caps):
    out = Path(config["directory"])
    if config["fixture"]:
        cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
        net, training = train_fixture(cfg)
        model = nb.NativeModelHandle(net, dtype="q4", pack_mode="prepacked16")
        return model, cfg, {"training": training, "fixture": True}
    cfg = Config.aleph_1b()
    label, sha, source, packed = config["model"]
    source = None if source == "-" else Path(source)
    packed = out/"model-q4.alephp" if packed == "-" else Path(packed)
    if source is not None and not source.is_file():
        raise FileNotFoundError(f"source not found: {source}")
    if source is None and not packed.is_file():
        raise FileNotFoundError("neither source nor packed cache exists")
    if source is not None and digest(source) != sha:
        raise ValueError("checkpoint SHA mismatch")
    # Packed v1 headers require AVX512 VNNI for P16 Q4 even when using the
    # explicitly qualified AVX2 kernel. Permit portable loading only in this
    # experiment on capable AVX2 CPUs; still check geometry and payload SHA.
    portable = packed.is_file() and "avx512" not in supported_isas(caps) and "avx2" in supported_isas(caps)
    if portable:
        check_packed_header(packed, sha, cfg, "q4", "prepacked16")
        model = nb.NativeModelHandle.load_packed(packed, cfg, expected_source_sha256=sha,
                                                 dtype="q4", pack_mode="prepacked16", strict_isa=False)
    else:
        model = load_model(source, sha, packed, cfg, "q4", "prepacked16")
    return model, cfg, {"label": label, "source_sha256": sha, "source_bytes_verified": source is not None,
                        "packed_sha256": digest(packed), "portable_experimental_load": portable,
                        "fixture": False}


def fixture_rows():
    grouped = defaultdict(list)
    for row in paired_fixture_panel():
        grouped[row["family"], row["split"]].append(row)
    return [row for group in grouped.values() for row in group[:2]]


def references(model, pool, word, rows, steps, isa, config):
    result = {}
    for row in rows:
        cap_guard(config)
        ids, stat = ordinary_greedy(model, pool, word, row["ids"], steps, isa=isa)
        result[row["root"]] = (ids, stat)
    return result


def fit_artifacts(model, pool, word, panel, refs, steps, isa, config):
    records = {split: [(r["ids"], refs[r["root"]][0]) for r in panel if r["split"] == split]
               for split in ("fit", "cal")}
    table = fit_table(records["fit"])
    traces = defaultdict(list)
    blocked = None
    # A frontier teacher must reproduce the ordinary target's trajectory.
    for row in panel:
        if row["split"] == "test":
            continue
        cap_guard(config)
        with FrontierSession(model, pool, len(row["ids"])+steps, word, isa=isa) as session:
            states, tokens = neural_trace(session, row["ids"], steps)
        if tokens != refs[row["root"]][0]:
            blocked = f"frontier teacher mismatch on {row['root']}"
            break
        traces[row["split"]].append((states, tokens))
    artifact = {"table": table, "records": records, "neural_blocked": blocked, "heads": {}, "basis": None}
    if blocked is None:
        tr = traces["fit"]
        artifact["heads"] = {
            "token": fit_head(tr, 8, conditioning="token_only"),
            "known": fit_head(tr, 8, conditioning="known"),
            "blind": fit_head(tr, 8),
            "pca": fit_head(tr, 8, basis_kind="pca", conditioning="known"),
            "full": fit_head(tr, 8, basis_kind="full", conditioning="known"),
        }
        artifact["basis"] = fit_geometry(tr, 8)
        artifact["cal_traces"] = traces["cal"]
    if config.get("frontier_study"):
        artifact["frontier_blocked"] = blocked
        if blocked is None:
            try:
                artifact["frontier"] = frontier_study.fit(panel, traces)
            except ValueError as exc:
                artifact["frontier_blocked"] = str(exc)
    return artifact


def cost_profile(model, pool, word, records, ref_stats, isa, table, config):
    """Measured compact accepted/rejected suffix tariff and fused serial baseline."""
    timings = defaultdict(list)
    draft_timings = []
    for prompt, tokens in records:
        cap_guard(config)
        with TemporalSession(model, pool, len(prompt)+10, word, isa=isa) as session:
            session.advance(prompt)
            for guesses in (1, 2, 4, 8):
                # Exact teacher prefix and a first-guessed-token rejection.
                for reject in (False, True):
                    block = list(tokens[:guesses+1])
                    if reject:
                        block[1] = (block[1]+1) % session.vocab
                    start = time.perf_counter()
                    session.verify_greedy(block)
                    timings[guesses, reject].append(time.perf_counter()-start)
                    session.rewind(len(prompt))
            for i in range(min(8, len(tokens))):
                history = [*prompt, *tokens[:i+1]]
                start = time.perf_counter()
                proposal(table, history, 8, "context_fixed")
                lookup_draft(history, 8)
                draft_timings.append(time.perf_counter()-start)
    # Per-step fused C loop, rather than the much slower Python single-step call.
    serial = statistics.median(s["decode_seconds"]/max(1, s["emitted_tokens"]-1) for s in ref_stats)
    overhead = statistics.median(draft_timings)
    costs = {0: serial}
    for k in (1, 2, 4, 8):
        costs[k] = max(statistics.median(timings[k, False]), statistics.median(timings[k, True]))+overhead
    return costs, {"fused_serial_seconds_per_fed_token": serial, "proposal_proxy_seconds": overhead,
                   "suffix_medians": {f"{k}:{r}": statistics.median(v) for (k, r), v in timings.items()}}


def calibrate_artifacts(model, pool, word, panel, refs, artifact, steps, isa, config):
    records = [(p, y[:steps]) for p, y in artifact["records"]["cal"]]
    cal_rows = [r for r in panel if r["split"] == "cal"]
    costs, cost_detail = cost_profile(model, pool, word, records,
                                      [refs[r["root"]][1] for r in cal_rows], isa, artifact["table"], config)
    scores = calibrate(artifact["table"], records, costs)
    g, loc = offline_survival(artifact["table"], records, lookup_draft)
    compiled = CompiledScores(g, loc, costs)
    result = {"costs": costs, "cost_detail": cost_detail, "scores": scores, "g": g, "loc": loc,
              "compiled": compiled, "controllers": {}}
    if artifact["neural_blocked"] is None:
        profiles = []
        for row in cal_rows[:PRESETS[config["preset"]]["profile_roots"]]:
            cap_guard(config)
            with FrontierSession(model, pool, len(row["ids"])+steps, word, isa=isa) as s:
                profiles.append(neural_profile(s, row["ids"], artifact["heads"]["known"]))
        nc = {k: statistics.median([r[k] for r in profiles]) for k in range(5)}
        nc[0] = costs[0]
        cal = [(x[:steps], y[:steps]) for x, y in artifact["cal_traces"]]
        h, b = artifact["heads"]["known"], artifact["basis"]
        result["controllers"] = {
            "neural_logit": fit_controller(cal, h, b, nc, geometry=False),
            "neural_bpd": fit_controller(cal, h, b, nc),
            "neural_shuffled_gate": fit_controller(cal, h, b, nc, shuffle=True),
            "neural_rlt": fit_controller(cal, h, b, nc, bellman=True),
        }
    return result


def arm_names(preset, steps, include_frontier=False):
    arms = ["ordinary", "compact_lookup", "lookup_full", "compact_adaptive", "adaptive_full",
            "token_table", "token_only", "compiled_local", "compiled_online", "host_gate", "neural_known",
            "fused_adaptive", "fused_lookup", "fused_compiled_local",
            "neural_full", "neural_blind", "neural_pca", "neural_logit", "neural_bpd",
            "neural_shuffled_gate", "neural_rlt"]
    if include_frontier:
        arms.extend(frontier_study.ARMS)
    # Lookup/diagnostic oracle sweep uses blocks including the known token.
    blocks = [b for b in PRESETS[preset]["blocks"] if b <= steps]
    return [*arms, *(f"lookup_b{b}" for b in blocks if b != 9), *(f"oracle_b{b}" for b in blocks)]


def run_arm(model, pool, word, prompt, steps, isa, arm, artifact, cal, reference=None, route=None):
    if arm.startswith("rr_"):
        if artifact.get("frontier_blocked") or "frontier" not in artifact:
            raise RuntimeError(artifact.get("frontier_blocked") or "frontier fit unavailable")
        if cal.get("frontier_blocked") or "frontier" not in cal:
            raise RuntimeError(cal.get("frontier_blocked") or "frontier calibration unavailable")
        return frontier_study.run_arm(model, pool, word, prompt, steps, isa, arm,
                                      artifact["frontier"], cal["frontier"])
    if arm == "host_gate":
        arm = select_route(route, len(prompt))
    selected = arm
    fused = arm.startswith("fused_")
    if fused:
        arm = {"fused_adaptive": "compact_adaptive", "fused_lookup": "compact_lookup",
               "fused_compiled_local": "compiled_local"}[arm]
    if arm == "ordinary":
        out, stats = ordinary_greedy(model, pool, word, prompt, steps, isa=isa)
        return out, stats, arm
    if arm.startswith("neural_"):
        if artifact["neural_blocked"] is not None:
            raise RuntimeError(artifact["neural_blocked"])
        kind = {"neural_full": "full", "neural_blind": "blind", "neural_pca": "pca"}.get(arm, "known")
        with FrontierSession(model, pool, len(prompt)+steps, word, isa=isa) as s:
            out, stats = neural_decode(s, prompt, steps, artifact["heads"][kind], artifact["basis"],
                                       cal["controllers"].get(arm))
        return out, stats, arm
    block = 9
    compact = arm not in ("lookup_full", "adaptive_full")
    policy = None
    if arm.startswith("oracle_b"):
        if reference is None:
            raise ValueError("diagnostic oracle requires reference")
        block = int(arm.removeprefix("oracle_b"))

        def draft(history, limit):
            i = len(history)-len(prompt)
            return reference[i:i+limit]

    elif arm.startswith("lookup") or arm == "compact_lookup":
        block = int(arm.removeprefix("lookup_b")) if arm.startswith("lookup_b") else 9
        draft = lookup_draft
    elif arm == "token_only":
        block = 5
        if artifact["neural_blocked"] is not None:
            raise RuntimeError(artifact["neural_blocked"])

        def draft(history, limit):
            return token_draft(artifact["heads"]["token"], history, limit)

    elif arm == "token_table":
        def draft(history, limit):
            return proposal(artifact["table"], history, limit, "token_only")[0]

    elif arm.startswith("compiled_"):
        policy = CompiledSurvivalPolicy(artifact["table"], cal["g"], cal["loc"], cal["costs"], lookup_draft,
                                        online=arm == "compiled_online", compiled=cal["compiled"])
        draft = policy
    elif arm in ("compact_adaptive", "adaptive_full"):
        def draft(history, limit):
            return proposal(artifact["table"], history, limit, "adaptive", cal["scores"], cal["costs"][0])[0]

    else:
        raise ValueError(arm)
    with TemporalSession(model, pool, len(prompt)+steps, word, isa=isa) as s:
        out, stats = greedy_speculate(s, prompt, steps, block_size=block, draft=draft,
                                       compact=compact, fused=fused)
    if policy is not None and policy.online:
        policy.observe([*prompt, *out])
        stats["online_feedback"] = policy.feedback
    return out, stats, selected


def measured(model, pool, word, row, steps, isa, arm, artifact, cal, ref, repeat, route=None):
    start = time.perf_counter()
    try:
        out, stats, chosen = run_arm(model, pool, word, row["ids"], steps, isa, arm, artifact, cal,
                                      reference=ref if arm.startswith("oracle_") else None, route=route)
        elapsed = time.perf_counter()-start
        parity = out == ref
        first = next((i for i, (x, y) in enumerate(zip(out, ref, strict=False)) if x != y),
                     None if len(out) == len(ref) else min(len(out), len(ref)))
        return {"status": "complete" if parity else "mismatch", "parity": parity, "tokens": len(out),
                "total_s": elapsed, "stats": stats, "output_sha256": token_hash(out),
                "reference_sha256": token_hash(ref), "first_difference": first, "chosen": chosen}
    except MemoryError:
        raise
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        blocked = (
            ((arm.startswith("neural_") or arm == "token_only") and artifact["neural_blocked"])
            or (arm.startswith("rr_") and (artifact.get("frontier_blocked") or cal.get("frontier_blocked")))
        )
        return {"status": "blocked" if blocked else "error",
                "parity": False, "tokens": 0, "total_s": time.perf_counter()-start,
                "stats": {}, "error": f"{type(exc).__name__}: {exc}"}


def summarize_rows(rows, expected):
    """Pair root/repeat cells exactly; incomplete arms cannot claim speedup."""
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    base = {(r["root"], r["repeat"]): r for r in by_arm["ordinary"]}
    result = {}
    for arm in expected:
        cells = by_arm[arm]
        ok = (len(cells) == len(base) == expected[arm] and len(base) > 0
              and len({(r["root"], r["repeat"]) for r in cells}) == len(cells)
              and all(r["parity"] and r["status"] == "complete" for r in cells)
              and all(r["parity"] and r["status"] == "complete" for r in base.values())
              and all((r["root"], r["repeat"]) in base for r in cells))
        proposed = sum(r["stats"].get("proposed_guesses", 0) for r in cells)
        acc = sum(r["stats"].get("accepted_guesses", 0) for r in cells)
        root_times = defaultdict(lambda: [0., 0.])
        if ok:
            for r in cells:
                pair = root_times[r["root"]]
                pair[0] += base[r["root"], r["repeat"]]["total_s"]
                pair[1] += r["total_s"]
        pairs = list(root_times.values())
        speed = sum(a for a, _ in pairs)/sum(b for _, b in pairs) if pairs else None
        result[arm] = {"planned": expected[arm], "observed": len(cells),
                       "parity_runs": sum(r["parity"] for r in cells), "eligible": ok,
                       "speedup": speed, "lower_95_speedup": conservative_ratio(pairs) if pairs else None,
                       "acceptance": acc/proposed if proposed else None, "accepted": acc, "proposed": proposed,
                       "request_tps": sum(r["tokens"] for r in cells)/sum(r["total_s"] for r in cells) if ok else None,
                       "decode_tps": sum(r["tokens"] for r in cells)/sum(r["stats"]["decode_seconds"]
                                                                        for r in cells) if ok else None,
                       "draft_s": sum(r["stats"].get("draft_seconds", 0) for r in cells),
                       "target_s": sum(r["stats"].get("target_seconds", 0) for r in cells),
                       "rollback_s_reported": sum(r["stats"].get("rollback_seconds", 0) for r in cells),
                       "target_rows": (sum(r["stats"]["target_rows"] for r in cells)
                                       if cells and all("target_rows" in r["stats"] for r in cells) else None),
                       "head_rows": (sum(r["stats"]["head_rows"] for r in cells)
                                     if cells and all("head_rows" in r["stats"] for r in cells) else None),
                       "diagnostic_oracle": arm.startswith("oracle_")}
    return result


def pareto(summary):
    """Non-dominated deployable arms by throughput and draft acceptance."""
    cells = [(k, v) for k, v in summary.items() if v["eligible"] and not v["diagnostic_oracle"]
             and v["acceptance"] is not None]
    return [k for k, v in cells if not any(
        w["speedup"] >= v["speedup"] and w["acceptance"] >= v["acceptance"] and
        (w["speedup"] > v["speedup"] or w["acceptance"] > v["acceptance"]) for _, w in cells)]


def profile_target(model, pool, word, row, isa):
    with TemporalSession(model, pool, len(row["ids"])+9, word, isa=isa) as s:
        z = s.advance(row["ids"])
        first = z.argmax(-1)
        return s.inner.profile_decode(first, 8)


def suffix_profiles(model, pool, word, row, isa, config):
    """Profile identical accepted/rejected suffixes, including KV validity scan."""
    prompt = row["ids"]
    ref, _ = ordinary_greedy(model, pool, word, prompt, 32, isa=isa)
    result = []
    for block_size in (2, 5, 9, 17, 32):
        for reject in (False, True):
            ids = list(ref[:block_size])
            if reject:
                ids[1] = (ids[1]+1) % model.cfg.vocab
            expected = None
            for fused in (False, True):
                cap_guard(config)
                with TemporalSession(model, pool, len(prompt)+32, word, isa=isa) as s:
                    s.advance(prompt)
                    committed, nxt, ns = s.profile_verify_greedy(ids, fused=fused)
                current = (committed, nxt)
                if expected is None:
                    expected = current
                if current != expected:
                    raise RuntimeError("profiled fused verifier mismatch")
                result.append({"block": block_size, "forced_reject": reject, "fused": fused,
                               "committed": committed, "next": nxt, "phase_ns": ns})
    return result


def isa_audit(model, pool, word, row, caps, config):
    """Same-ISA output parity; cross-ISA differences are diagnostic only."""
    rows = []
    auto, _ = ordinary_greedy(model, pool, word, row["ids"], 8, isa="auto")
    for isa in supported_isas(caps):
        cap_guard(config)
        start = time.perf_counter()
        ref, stats = ordinary_greedy(model, pool, word, row["ids"], 8, isa=isa)
        total = time.perf_counter()-start
        with TemporalSession(model, pool, len(row["ids"])+8, word, isa=isa) as s:
            def draft(history, limit, ref=ref):
                i = len(history)-len(row["ids"])
                return ref[i:i+limit]

            ids, spec = greedy_speculate(s, row["ids"], 8, block_size=5, draft=draft, compact=True)
        rows.append({"isa": isa, "ordinary_total_s": total, "ordinary": stats,
                     "diagnostic_oracle": spec, "same_isa_parity": ids == ref,
                     "cross_isa_auto_match": ref == auto, "output_sha256": token_hash(ref)})
    return rows


def model_worker(config):
    torch.set_num_threads(1)
    caps = nb.cpu_caps()
    out = Path(config["directory"])
    cap_guard(config)
    model, cfg, identity = open_model(config, caps)
    isa = config["isa"]
    if isa == "best_available":
        isa = "auto" if "avx512" in supported_isas(caps) else (
            "avx2" if "avx2" in supported_isas(caps) else "scalar")
    if isa not in supported_isas(caps):
        model.close()
        raise ValueError("requested ISA unsupported")
    failures = 0
    try:
        write_json(out/"identity.json", {**identity, "caps": caps, "primary_isa": isa,
                                         "packed_bytes": model.total_bytes, "threads": config["threads"],
                                         "dtype": "q4", "schedule": list(schedule(2, 1))})
        preset = PRESETS[config["preset"]]
        panel = fixture_rows() if config["fixture"] else make_panel(Path(config["tokenizer"]), config["preset"])
        validate_panel(panel, cfg.vocab)
        if any(len(r["ids"])+max(preset["steps"]) > cfg.context for r in panel):
            raise ValueError("context limit")
        write_json(out/"panel.json", {"sha256": panel_hash(panel), "rows": panel})
        word = schedule(2, 1)
        rng = random.Random(7105)
        with nb.NativePool(config["threads"], "os_default") as pool:
            cal_roots = [r for r in panel if r["split"] == "cal"]
            audit = isa_audit(model, pool, word, cal_roots[0], caps, config)
            write_json(out/"isa_audit.json", audit)
            if not all(r["same_isa_parity"] for r in audit):
                raise RuntimeError("same-ISA verification mismatch")
            profiles = []
            for row in cal_roots[:preset["profile_roots"]]:
                cap_guard(config)
                profiles.append({"root": row["root"], "profile": profile_target(model, pool, word, row, isa)})
            write_json(out/"target_profiles.json", profiles)
            write_json(out/"suffix_profiles.json", suffix_profiles(model, pool, word, cal_roots[0], isa, config))
            # Train on fit roots and calibrate on cal roots, once on the largest budget.
            start = time.perf_counter()
            max_steps = max(preset["steps"])
            teacher = references(model, pool, word, [r for r in panel if r["split"] != "test"],
                                 max_steps, isa, config)
            artifact = fit_artifacts(model, pool, word, panel, teacher, max_steps, isa, config)
            write_json(out/"fit.json", {"seconds": time.perf_counter()-start, "fit_roots": [
                r["root"] for r in panel if r["split"] == "fit"], "neural_blocked": artifact["neural_blocked"],
                "table_entries": len(artifact["table"]), "heads": list(artifact["heads"]),
                "frontier_enabled": config.get("frontier_study", False),
                "frontier_blocked": artifact.get("frontier_blocked"),
                "frontier_rank": artifact.get("frontier", {}).get("rank"),
                "frontier_examples": artifact.get("frontier", {}).get("examples")})
            for steps in preset["steps"]:
                print(f"FG-X5.10 {config['label']} steps={steps}", flush=True)
                cap_guard(config)
                # Measure the fused baseline at the actual length used by this policy.
                refs = references(model, pool, word, cal_roots, steps, isa, config)
                cal = calibrate_artifacts(model, pool, word, panel, refs, artifact, steps, isa, config)
                if config.get("frontier_study"):
                    if artifact.get("frontier_blocked"):
                        cal["frontier_blocked"] = artifact["frontier_blocked"]
                    else:
                        cal["frontier"] = frontier_study.calibrate(
                            model, pool, word, steps, isa, artifact["frontier"], refs,
                            lambda: cap_guard(config),
                        )
                    write_json(out/f"frontier-route-{steps}.json", cal["frontier"]["receipt"]
                               if "frontier" in cal else {"status": "blocked", "reason": cal["frontier_blocked"]})
                cal_rows = []
                for row in cal_roots:
                    for repeat in range(preset["repeats"]):
                        order = ["ordinary", "compact_adaptive", "compact_lookup"]
                        rng.shuffle(order)
                        for arm in order:
                            cap_guard(config)
                            cell = measured(model, pool, word, row, steps, isa, arm, artifact, cal,
                                            refs[row["root"]][0], repeat)
                            cell.update(root=row["root"], bucket=bucket(len(row["ids"])), arm=arm,
                                        repeat=repeat, steps=steps)
                            cal_rows.append(cell)
                            failures += int(not cell["parity"])
                            emit(out/"calibration.jsonl", cell)
                route, detail = fit_router(cal_rows)
                write_json(out/f"route-{steps}.json", {"route": route, "detail": detail,
                    "costs": cal["costs"], "cost_detail": cal["cost_detail"]})
                held = [r for r in panel if r["split"] == "test"]
                arms = arm_names(config["preset"], steps, config.get("frontier_study", False))
                expected = {arm: len(held)*preset["repeats"] for arm in arms}
                write_json(out/f"plan-{steps}.json", {"expected": expected, "test_roots": [r["root"] for r in held]})
                cells = []
                for row in held:
                    cap_guard(config)
                    ref, _ = ordinary_greedy(model, pool, word, row["ids"], steps, isa=isa)
                    for repeat in range(preset["repeats"]):
                        order = list(arms)
                        rng.shuffle(order)
                        for arm in order:
                            cap_guard(config)
                            cell = measured(model, pool, word, row, steps, isa, arm, artifact, cal, ref, repeat, route)
                            cell.update(root=row["root"], family=row["family"], prompt_len=len(row["ids"]),
                                        arm=arm, repeat=repeat, steps=steps, isa=isa)
                            cells.append(cell)
                            failures += int(cell["status"] in ("mismatch", "error"))
                            emit(out/"held.jsonl", cell)
                summary = summarize_rows(cells, expected)
                indexed = {(r["root"], r["repeat"], r["arm"]): r for r in cells}
                accounting = {}
                for original, fused in (("compact_adaptive", "fused_adaptive"),
                                        ("compact_lookup", "fused_lookup"),
                                        ("compiled_local", "fused_compiled_local")):
                    pairs = [(r, indexed[r["root"], r["repeat"], fused])
                             for r in cells if r["arm"] == original]
                    keys = ("rounds", "proposed_guesses", "accepted_guesses", "target_rows", "committed_rows")
                    accounting[fused] = all(
                        a["parity"] and b["parity"] and all(a["stats"].get(k) == b["stats"].get(k) for k in keys)
                        for a, b in pairs)
                    failures += int(not accounting[fused])
                by_family = {}
                for family in sorted({r["family"] for r in held}):
                    group = [r for r in cells if r["family"] == family]
                    count = sum(r["family"] == family for r in held)*preset["repeats"]
                    by_family[family] = summarize_rows(group, dict.fromkeys(arms, count))
                write_json(out/f"summary-{steps}.json", {"summary": summary, "pareto": pareto(summary),
                                                         "by_family": by_family, "fused_accounting_parity": accounting})
    finally:
        model.close()
    if failures:
        raise RuntimeError(f"{failures} failed measurement cells; raw receipts retained")
