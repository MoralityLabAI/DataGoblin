"""AFG-04: draft depth, learning rate and initialization on the native checkpoint.

Cell A sweeps learning rate at every readout depth with the
identity-compatible start, then decodes serial, suffix repetition and
the untrained and trained fixed-depth drafters, writes the router
dataset and profiles labelled decodes. Cell B compares random,
identity-compatible, SVD and BPD-guided starts at the learning rate cell
A selected per depth and decodes two depths. FP32 only; every decoded
output must equal the independently checked greedy reference.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

import afg03_checkpoint as A
import afg04_lib as L
import afg08_campaign as G
import native_cache as N
import torch

SCHEMA = "aleph.direct_a.afg04.v1"
PANEL_SCHEMA = "aleph.afg04.token_panel.v1"
SPLITS = ("train", "cal", "dev")
BOUNDS = {"train": (8, 32), "cal": (4, 16), "dev": (4, 24)}
DEFAULT = dict(cell="a", steps=64, max_new=8, repeats=3, threads=2, wall_seconds=3540, allocator_gib=10.,
               precision="fp32", device="cuda:0", depths=[2, 4, 6, 8, 12, 14], lrs=list(L.LRS),
               inits=list(L.INITS), mode="deep", lr_by_depth=None, decode_depths=None, profile_prompts=2,
               router=True, quality=False, checkpoint_tokens=10_000_000)
FIXTURE = dict(steps=4, repeats=2, threads=1, device="cpu", depths=[2, 6, 14], lrs=[1e-4, 1e-3],
               profile_prompts=1, wall_seconds=1800)
PROFILE_DEPTHS = (2, 6, 14)
BPD_DRAWS = 32


def source_manifest():
    here = Path(__file__).resolve().parent
    return {**A.source_manifest(), **{n: N.file_sha(here/n) for n in (
        "afg04_lib.py", "afg04_depth.py", "AFG04_PROTOCOL.md", "afg07_quality.py", "afg08_campaign.py",
        "afg08_checkpoints.json")}}


def validate_config(cfg):
    if set(cfg) != set(DEFAULT):
        raise ValueError("invalid run config")
    for key, lo, hi in (("steps", 1, 256), ("max_new", 8, 16), ("repeats", 1, 3), ("threads", 1, 8),
                        ("wall_seconds", 60, 7200), ("profile_prompts", 0, 4)):
        if type(cfg[key]) is not int or not lo <= cfg[key] <= hi:
            raise ValueError(f"invalid {key}")
    if cfg["cell"] not in ("a", "b") or cfg["precision"] != "fp32" or cfg["mode"] not in L.KV_MODES:
        raise ValueError("cell, precision (FP32 only after the AFG-03 BF16 failure) or KV mode")
    if cfg["device"] not in ("cpu", "cuda:0") or not 5 <= cfg["allocator_gib"] <= 12:
        raise ValueError("device or allocator bound")
    if cfg["checkpoint_tokens"] not in G.TOKENS or type(cfg["quality"]) is not bool:
        raise ValueError("checkpoint token count or quality flag")
    if (not cfg["depths"] or cfg["depths"] != sorted(set(cfg["depths"]))
            or any(x not in L.SCHEDULES for x in cfg["depths"])):
        raise ValueError("depths")
    if not cfg["lrs"] or any(x not in L.LRS for x in cfg["lrs"]) or not cfg["inits"] or any(
            x not in L.INITS for x in cfg["inits"]) or "identity" not in cfg["inits"]:
        raise ValueError("learning rates or initializations")
    if cfg["cell"] == "b":
        lbd = cfg["lr_by_depth"]
        if (not isinstance(lbd, dict) or set(lbd) != {str(x) for x in cfg["depths"]}
                or any(v not in L.LRS for v in lbd.values())):
            raise ValueError("cell B needs the cell A learning rate for every depth")
        if not cfg["decode_depths"] or any(x not in cfg["depths"] for x in cfg["decode_depths"]):
            raise ValueError("cell B decode depths")
    elif cfg["lr_by_depth"] is not None or cfg["decode_depths"] is not None:
        raise ValueError("cell A selects its own learning rates")


def group_digest(group):
    return N.digest(["aleph.afg04.group", group])


def parse_panel(data, vocab, *, fixture=False):
    if (not isinstance(data, dict) or set(data) != {"schema", "tokenizer_sha256", "rows", "sealed_test"}
            or data["schema"] != PANEL_SCHEMA or data["tokenizer_sha256"] != A.TOKENIZER
            or not isinstance(data["rows"], list) or len(data["rows"]) > 96):
        raise ValueError("token panel schema")
    sealed = data["sealed_test"]
    if (not isinstance(sealed, dict) or set(sealed) != {"file_sha256", "root_digests", "group_digests"}
            or not all(isinstance(x, str) and len(x) == 64 for x in
                       [sealed["file_sha256"], *sealed["root_digests"], *sealed["group_digests"]])):
        raise ValueError("sealed test commitment")
    sealed_roots, sealed_groups = set(sealed["root_digests"]), set(sealed["group_digests"])
    by = {s: [] for s in SPLITS}
    groups, seen = {}, set()
    for r in data["rows"]:
        if (not isinstance(r, dict) or set(r) != {"split", "group", "ids"} or r["split"] not in SPLITS
                or not isinstance(r["group"], str) or not 1 <= len(r["group"]) <= 128
                or not isinstance(r["ids"], list) or not 8 <= len(r["ids"]) <= 32
                or any(type(t) is not int or not 0 <= t < vocab for t in r["ids"])):
            raise ValueError("invalid token panel row")
        split, group, ids = r["split"], r["group"], r["ids"]
        if groups.setdefault(group, split) != split:
            raise ValueError("source group crosses split")
        if tuple(ids) in seen:
            raise ValueError("duplicate prompt")
        seen.add(tuple(ids))
        root = N.digest([A.PANEL_SCHEMA, ids])
        if root in sealed_roots or group_digest(group) in sealed_groups:
            raise ValueError("open row overlaps the sealed test split")
        by[split].append({"root": root, "group": group, "ids": ids})
    for split, (lo, hi) in BOUNDS.items():
        if not lo <= len(by[split]) <= hi:
            raise ValueError(f"{split} row count")
    for i, s in enumerate(SPLITS):
        for other in SPLITS[i+1:]:
            for a in by[s]:
                for b in by[other]:
                    n = min(len(a["ids"]), len(b["ids"]))
                    if a["ids"][:n] == b["ids"][:n]:
                        raise ValueError("cross-split prefix containment")
    return by, {"panel_hash": N.digest(data), "split_hashes": {s: N.digest(by[s]) for s in SPLITS},
                "root_counts": {s: len(by[s]) for s in SPLITS},
                "group_counts": {s: len({w["group"] for w in by[s]}) for s in SPLITS}, "groups": len(groups),
                "sealed_test": {"file_sha256": sealed["file_sha256"], "roots": len(sealed_roots),
                                "groups": len(sealed_groups)}, "fixture": fixture}


def fixture_panel():
    rows, sealed = [], []
    for split, n in (("train", 4), ("cal", 2), ("dev", 3), ("test", 2)):
        rng = random.Random(f"{SCHEMA}:{split}")
        for g in range(n):
            for _ in range(2):
                row = {"split": split, "group": f"fixture-{split}-{g}", "ids": [rng.randrange(64) for _ in range(8)]}
                (sealed if split == "test" else rows).append(row)
    return {"schema": PANEL_SCHEMA, "tokenizer_sha256": A.TOKENIZER, "rows": rows,
            "sealed_test": {"file_sha256": N.digest(sealed),
                            "root_digests": sorted(N.digest([A.PANEL_SCHEMA, r["ids"]]) for r in sealed),
                            "group_digests": sorted({group_digest(r["group"]) for r in sealed})}}


def save_adapter(out, name, adapter):
    folder = out/"adapters"
    folder.mkdir(exist_ok=True)
    path = folder/(name.replace(":", "_")+".pt")
    torch.save(adapter.state_dict(), path)
    return {"artifact": f"adapters/{path.name}", "artifact_sha256": N.file_sha(path)}


def select_lr(fits, depth):
    """Highest final held-out mean accepted length; ties go to the lower learning rate."""
    mine = [f for f in fits if f["depth"] == depth and f["init"]["method"] == "identity"]

    def final(f):
        held = f["heldout"].get(str(f["updates"]))
        return held["mean_accepted"] if held else -1
    return min(mine, key=lambda f: (-final(f), f["lr"]))["lr"]


def fit_arm(d, banks, cfg, deadline, depth, init, lr, out, fit_obs, adapters):
    word = L.SCHEDULES[depth]
    name = f"d{depth}:{init}:lr{lr:g}"
    deadline.cool(f"fit:{name}")
    a = L.make_adapter(d)
    attribution_seconds = None
    attribution = None
    if init == "bpd":
        t = time.perf_counter()
        rng = random.Random(511)
        bank = banks["train"]
        draws = []
        for _ in range(BPD_DRAWS):
            i = rng.randrange(len(bank))
            draws.append((i, rng.randrange(bank[i]["prompt_length"], len(bank[i]["seq"])-N.BLOCK+1)))
        attribution = L.bpd_attribution(d, bank, word, cfg["mode"], a, draws)
        attribution_seconds = time.perf_counter()-t
    info = L.init_adapter(d, a, word, init, attribution)
    del attribution
    receipt, obs = L.fit(d, a, banks["train"], banks["cal"], word, cfg["mode"], lr, cfg["steps"], deadline)
    fit_obs[name] = {**obs, "bpd_attribution_seconds": attribution_seconds, "memory": A.memory(d.device)}
    adapters[name] = a
    return {"name": name, "depth": depth, "word": list(word), "mode": cfg["mode"], "init": info, **receipt,
            **save_adapter(out, name, a)}


def policy_for(name, depth, mode, adapter):
    return L.Policy(name, "draft", L.SCHEDULES[depth], mode, adapter)


def group_units(rows_by_policy, walls_by_policy, serial="serial"):
    """Per source document: median-over-repeats wall, emitted, accepted, drafted, verifier calls."""
    out = {}
    for policy, rows in rows_by_policy.items():
        walls = [statistics.median(x) for x in zip(*walls_by_policy[policy], strict=True)]
        units = {}
        for r, wall, base in zip(rows, walls, [statistics.median(x) for x in zip(
                *walls_by_policy[serial], strict=True)], strict=True):
            u = units.setdefault(r["group"], {"wall": 0., "serial_wall": 0., "emitted": 0, "accepted": 0,
                                              "drafted": 0, "verify_calls": 0})
            u["wall"] += wall
            u["serial_wall"] += base
            u["emitted"] += r["work"]["emitted_tokens"]
            u["accepted"] += r["work"]["accepted_prefix"]
            u["drafted"] += r["work"]["draft_tokens"]
            u["verify_calls"] += r["work"]["target_calls"]
        out[policy] = units
    return out


def confidence(rows_by_policy, walls_by_policy, fits, group_of):
    units = group_units(rows_by_policy, walls_by_policy)
    dev = {}
    for policy, u in units.items():
        dev[policy] = {"speedup_over_serial": L.cluster_bootstrap(u, L.ratio("serial_wall", "wall")),
                       "tokens_per_ms": L.cluster_bootstrap(
                           u, lambda xs: sum(x["emitted"] for x in xs)/sum(1e3*x["wall"] for x in xs)),
                       "emitted_per_verifier_call": L.cluster_bootstrap(u, L.ratio("emitted", "verify_calls"))}
        if any(x["drafted"] for x in u.values()):
            dev[policy]["accepted_per_drafted"] = L.cluster_bootstrap(u, L.ratio("accepted", "drafted"))
    held = {}
    for f in fits:
        final = f["heldout"].get(str(f["updates"]))
        if not final or "per_root" not in final:
            continue
        g = {}
        for root, (acc, n) in final["per_root"].items():
            slot = g.setdefault(group_of[root], {"accepted": 0, "drafts": 0})
            slot["accepted"] += acc
            slot["drafts"] += n
        held[f["name"]] = L.cluster_bootstrap(g, L.ratio("accepted", "drafts"))
    return {"unit": "source document group", "development": dev, "heldout_cal_mean_accepted": held}


def run(out, data, data_sha, cfg, *, checkpoint=None, fixture=False):
    validate_config(cfg)
    deadline = A.Deadline(cfg["wall_seconds"])
    out.mkdir(parents=True, exist_ok=False)
    stage = "input"
    observations = {}
    d = qualification_prompts = None
    started = time.perf_counter()
    context = {"source_manifest": source_manifest(), "config": cfg, "data_sha256": data_sha,
               "checkpoint_tokens": None if fixture else cfg["checkpoint_tokens"]}
    try:
        by, panel_receipt = parse_panel(data, 64 if fixture else 49152, fixture=fixture)
        context["panel"] = panel_receipt
        A.atomic_json(out/"input_panel.json", data)
        group_of = {w["root"]: w["group"] for s in SPLITS for w in by[s]}
        stage = "device"
        device, hardware = A.setup_device(cfg)
        observations["hardware"] = hardware
        if device.type == "cuda":
            deadline.thermal = A.ThermalGate(deadline)
            observations["gpu_at_start"] = deadline.reading()
        stage = "checkpoint"
        t = time.perf_counter()
        if fixture:
            model, checkpoint_sha = N.mini_model(), None
        else:
            model, checkpoint_sha = G.load_for_run(checkpoint, cfg["checkpoint_tokens"], device)
        context["checkpoint_sha256"] = checkpoint_sha
        model = model.to(device).eval().requires_grad_(False)
        d = N.Decoder(model, torch.float32)
        target_hash = N.tensor_hash(model)
        observations["load"] = {"seconds": time.perf_counter()-t, "memory": A.memory(device)}
        stage = "parity"
        qualification_prompts = [w["ids"] for w in by["cal"][:2]]
        qualification = N.qualify(d, qualification_prompts, n=cfg["max_new"])
        instrumented = L.check_instrumented(d, qualification_prompts)
        stage = "teacher"
        t = time.perf_counter()
        refs, reference_receipt = A.teacher_references(d, by, cfg["max_new"], deadline)
        banks, bank_work = {}, {}
        for split in SPLITS:
            bank, work, timing = A.teacher_bank(d, by[split], refs[split], deadline)
            for e in bank:
                e["group"] = group_of[e["root"]]
            banks[split], bank_work[split] = bank, {**work, **timing}
        host_kv = sum(w["host_kv_bytes"] for w in bank_work.values())
        if host_kv > A.HOST_CACHE_CAP:
            raise ValueError("teacher host KV banks exceed the registered 256 MiB cap")
        draft_equivalence = L.check_draft_equivalence(d, banks["train"], L.make_adapter(d))
        observations["teacher"] = {"seconds": time.perf_counter()-t, "banks": bank_work, "host_kv_bytes": host_kv,
                                   "memory": A.memory(device)}
        stable = {"schema": SCHEMA, "cell": cfg["cell"], "status": "fixture_only" if fixture else "native_checkpoint",
                  "fixture": fixture, "checkpoint_sha256": checkpoint_sha,
                  "target_weights_hash": target_hash, "source_manifest": context["source_manifest"],
                  "data_sha256": data_sha, "panel": panel_receipt, "config": cfg, "qualification": qualification,
                  "instrumented_append": instrumented, "draft_equivalence": draft_equivalence,
                  "teacher": reference_receipt, "teacher_streams_sha256": N.digest(refs),
                  "teacher_host_kv_bytes": host_kv, "fits": [], "cells": []}
        A.atomic_json(out/"progress.json", {"status": "qualified", "stage": stage, "target_hash": target_hash})

        stage = "fit"
        fit_obs, adapters = {}, {}
        if cfg["cell"] == "a":
            for depth in cfg["depths"]:
                for lr in cfg["lrs"]:
                    stable["fits"].append(fit_arm(d, banks, cfg, deadline, depth, "identity", lr, out,
                                                  fit_obs, adapters))
            lr_by_depth = {str(depth): select_lr(stable["fits"], depth) for depth in cfg["depths"]}
            decode_depths = cfg["depths"]
            inits = ["identity"]
        else:
            lr_by_depth = cfg["lr_by_depth"]
            for depth in cfg["depths"]:
                for init in cfg["inits"]:
                    stable["fits"].append(fit_arm(d, banks, cfg, deadline, depth, init, lr_by_depth[str(depth)],
                                                  out, fit_obs, adapters))
            decode_depths = cfg["decode_depths"]
            inits = cfg["inits"]
        stable["lr_by_depth"] = lr_by_depth
        if len({f["initial_hash"] for f in stable["fits"] if f["init"]["method"] == "identity"}) != 1 or len(
                {f["draws_sha256"] for f in stable["fits"] if f["updates"] == cfg["steps"]}) > 1:
            raise AssertionError("arms differ in identity start or (prefix, cut) draws")
        observations["fit"] = fit_obs

        stage = "calibration"
        untrained = {}
        policies = [L.Policy("serial", "serial"), L.Policy("repeat", "repeat")]
        for depth in decode_depths:
            name = f"d{depth}:untrained"
            untrained[name] = L.make_adapter(d).eval().requires_grad_(False)
            policies.append(policy_for(name, depth, cfg["mode"], untrained[name]))
            for init in inits:
                key = f"d{depth}:{init}:lr{lr_by_depth[str(depth)]:g}"
                policies.append(policy_for(key, depth, cfg["mode"], adapters[key]))
        hashes = {p.name: N.tensor_hash(p.adapter) for p in policies if p.adapter is not None}
        observations["call_costs"] = L.call_costs(d, banks["cal"][0], [p for p in policies if p.kind == "draft"])
        for p in policies:
            lengths = (0,) if p.kind == "serial" else (1, 2, 4)
            cal = {str(k): L.evaluate(d, p, k, by["cal"], refs["cal"], cfg["max_new"], deadline)[0] for k in lengths}
            chosen = min(lengths, key=lambda k: (cal[str(k)]["tariff"], k))
            stable["cells"].append({"policy": p.name, "kind": p.kind, "word": list(p.word) if p.word else None,
                                    "adapter_hash": hashes.get(p.name), "calibration": cal, "selected_length": chosen})
        order = [p.name for p in policies]
        best = min(stable["cells"], key=lambda c: (c["calibration"][str(c["selected_length"])]["tariff"],
                                                   order.index(c["policy"])))
        stable["cal_selected_policy"] = best["policy"]

        stage = "development"
        trace, rows_by_policy, walls_by_policy = [], {}, {}
        observations["decode"] = {}
        for p, cell in zip(policies, stable["cells"], strict=True):
            k = cell["selected_length"]
            L.evaluate(d, p, k, by["cal"][:1], refs["cal"], cfg["max_new"], deadline)
            timings, reference = [], None
            for _ in range(cfg["repeats"]):
                s, rows, t = L.evaluate(d, p, k, by["dev"], refs["dev"], cfg["max_new"], deadline, timed=True)
                if reference is None:
                    reference = (s, rows)
                elif reference != (s, rows):
                    raise AssertionError("timed repeat changed decode decisions or work")
                timings.append(t)
            cell["development"] = reference[0]
            rows_by_policy[p.name] = reference[1]
            walls_by_policy[p.name] = [t["row_wall_seconds"] for t in timings]
            for row in reference[1]:
                r = {"schema": SCHEMA+".development", "split": "dev", "target_hash": target_hash,
                     "adapter_hash": hashes.get(p.name), **row, "training_ready": False}
                r["receipt_hash"] = N.digest(r)
                trace.append(r)
            observations["decode"][p.name] = {
                "samples": timings,
                "median_tokens_per_second": statistics.median(t["tokens_per_second"] for t in timings),
                "median_wall_seconds": statistics.median(t["wall_seconds"] for t in timings)}
        base = observations["decode"]["serial"]["median_tokens_per_second"]
        for v in observations["decode"].values():
            v["speedup_over_serial"] = v["median_tokens_per_second"]/base

        router_rows = []
        if cfg["cell"] == "a" and cfg["router"]:
            stage = "router_dataset"
            router_rows = router_dataset(d, banks, [p for p in policies if p.kind == "draft"], deadline)
        if cfg["profile_prompts"]:
            stage = "profile"
            chosen = [p for p in policies if p.kind != "draft" or (
                p.name.endswith(f"lr{lr_by_depth[p.name.split(':')[0][1:]]:g}")
                and int(p.name.split(":")[0][1:]) in PROFILE_DEPTHS and ":identity:" in p.name)]
            ks = {c["policy"]: c["selected_length"] for c in stable["cells"]}
            observations["profile"] = L.profile(d, chosen, ks, by["cal"][:cfg["profile_prompts"]], refs["cal"],
                                                cfg["max_new"])

        if cfg["quality"]:
            stage = "quality"
            import afg07_quality as Q
            stable["quality"], observations["quality"] = Q.measure(d, by["cal"]+by["dev"], by["dev"], deadline)

        stage = "final_identity"
        d.frozen()
        if N.tensor_hash(model) != target_hash or any(N.tensor_hash(p.adapter) != hashes[p.name]
                                                      for p in policies if p.adapter is not None):
            raise AssertionError("target or adapter mutated")
        path = out/"development_rollouts.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as f:
            for row in trace:
                f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
        stable["trace_sha256"] = N.file_sha(path)
        if router_rows:
            rpath = out/"router_dataset.jsonl"
            with rpath.open("x", encoding="utf-8", newline="\n") as f:
                for row in router_rows:
                    f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
            stable["router_dataset_sha256"] = N.file_sha(rpath)
            stable["router_dataset_rows"] = len(router_rows)
        observations["statistics"] = confidence(rows_by_policy, walls_by_policy, stable["fits"], group_of)
        observations["walls_by_policy"] = walls_by_policy
        observations["final_memory"] = A.memory(device)
        observations["overall_peak_memory"] = A.overall_memory(observations)
        observations["elapsed_seconds"] = time.perf_counter()-started
        if deadline.thermal is not None:
            observations["thermal"] = deadline.thermal.receipt()
        result = {"stable": stable, "observations": observations}
        A.atomic_json(out/"report.json", result)
        A.atomic_json(out/"progress.json", {"status": "complete", "stage": stage})
        return result
    except Exception as error:
        failure = {"status": "blocked", "stage": stage, "error_type": type(error).__name__,
                   "reason": str(error)[:2000], "elapsed_seconds": time.perf_counter()-started,
                   "receipt": getattr(error, "receipt", None), "failed_prompt": getattr(error, "failed_prompt", None)}
        if isinstance(error, AssertionError) and d is not None and stage in ("parity", "teacher"):
            probe = [failure["failed_prompt"]["ids"]] if failure["failed_prompt"] else qualification_prompts
            try:
                failure["parity_probe"] = A.parity_probe(d, probe, cfg["max_new"])
            except Exception as probe_error:  # diagnostic only
                failure["parity_probe"] = {"error": f"{type(probe_error).__name__}: {str(probe_error)[:500]}"}
        if d is not None:
            observations["overall_peak_memory"] = A.overall_memory({**observations, "at_failure": A.memory(d.device)})
        if deadline.thermal is not None:
            observations["thermal"] = deadline.thermal.receipt()
            observations["gpu_at_failure"] = deadline.reading()
        A.atomic_json(out/"progress.json", {**failure, "context": context, "observations": observations})
        raise


@torch.no_grad()
def router_dataset(d, banks, policies, deadline):
    """Per legal cut of every teacher stream: decode-time features and each drafter's verified acceptance at k=4."""
    rows = []
    for split in SPLITS:
        for e in banks[split]:
            deadline.cool(f"router:{split}")
            z, _ = d.append(e["seq"][:-1])
            logp = torch.log_softmax(z[0], -1)
            top = torch.topk(z[0], 2, dim=-1).values
            margin = (top[:, 0]-top[:, 1]).tolist()
            entropy = (-(logp.exp()*logp).sum(-1)).tolist()
            for cut in range(e["prompt_length"], len(e["seq"])-N.BLOCK+1):
                seq = e["seq"]
                run = 1
                while run < cut and seq[cut-1-run] == seq[cut-1]:
                    run += 1
                guess = A.repeat(seq[:cut], N.BLOCK)
                # Decode-time features only: the newest verifier logits available before drafting at this
                # cut are at position cut-2 (they predicted the last committed token seq[cut-1]).
                rows.append({"split": split, "group": e["group"], "root": e["root"], "cut": cut,
                             "position": cut-e["prompt_length"], "prompt_length": e["prompt_length"],
                             "last_token": seq[cut-1], "run_length": run,
                             "margin": margin[cut-2], "entropy": entropy[cut-2],
                             "teacher": seq[cut:cut+N.BLOCK],
                             "repeat_accepted": next((j for j in range(N.BLOCK) if guess[j] != seq[cut+j]), N.BLOCK),
                             "accepted": {}})
    index = {(r["root"], r["cut"]): r for r in rows}
    for p in policies:
        for split in SPLITS:
            deadline.cool(f"router:{p.name}")
            for root, cut, acc in L.teacher_forced(d, p.adapter, banks[split], p.word, p.mode, keep_cuts=True)["cuts"]:
                index[(root, cut)]["accepted"][p.name] = acc
    return rows


def stable_for_replay(result):
    s = result["stable"]
    return {**s, "fits": [{k: v for k, v in f.items() if k != "artifact_sha256"} for f in s["fits"]]}


def audit_report(out):
    """Weight-free audit: digests, receipts, aggregates, every selection rule and the grouped intervals."""
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    progress = json.loads((out/"progress.json").read_text(encoding="utf-8"))
    s, obs = report["stable"], report["observations"]
    if progress["status"] != "complete" or s["source_manifest"] != source_manifest():
        raise ValueError("incomplete run or source mismatch")
    data = json.loads((out/"input_panel.json").read_text(encoding="utf-8"))
    by, panel = parse_panel(data, 64 if s["fixture"] else 49152, fixture=s["fixture"])
    if panel != s["panel"]:
        raise ValueError("panel receipt")
    group_of = {w["root"]: w["group"] for split in SPLITS for w in by[split]}
    with torch.device("meta"):
        target = N.mini_model() if s["fixture"] else N.full_model()
    for f in s["fits"]:
        if N.file_sha(out/f["artifact"]) != f["artifact_sha256"]:
            raise ValueError("adapter file digest")
        with torch.device("cpu"):
            m = N.DraftAdapter(target, 4)
        m.load_state_dict(torch.load(out/f["artifact"], map_location="cpu", weights_only=True), strict=True)
        if N.tensor_hash(m) != f["weights_hash"] or len(f["losses"]) != f["updates"]:
            raise ValueError("adapter tensor digest or loss log")
        if L.failed_fit(f["status"], f["losses"]) != f["failed_fit"]:
            raise ValueError("failed-fit flag")
    if s["cell"] == "a":
        for depth in s["config"]["depths"]:
            if s["lr_by_depth"][str(depth)] != select_lr(s["fits"], depth):
                raise ValueError("learning rate selection")
    path = out/"development_rollouts.jsonl"
    if N.file_sha(path) != s["trace_sha256"]:
        raise ValueError("trace digest")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    dev_roots = [w["root"] for w in by["dev"]]
    rows_by_policy = {}
    for cell in s["cells"]:
        mine = [r for r in rows if r["policy"] == cell["policy"]]
        if [r["root"] for r in mine] != dev_roots:
            raise ValueError("trace coverage")
        for r in mine:
            obj = dict(r)
            bound = obj.pop("receipt_hash")
            if (N.digest(obj) != bound or r["training_ready"] is not False or not r["greedy_parity"]
                    or r["draft_length"] != cell["selected_length"] or r["target_hash"] != s["target_weights_hash"]):
                raise ValueError("trace receipt")
        if A.aggregate(mine) != cell["development"]:
            raise ValueError("development aggregate")
        lengths = [int(k) for k in cell["calibration"]]
        if cell["selected_length"] != min(lengths, key=lambda k: (cell["calibration"][str(k)]["tariff"], k)):
            raise ValueError("CAL length selection")
        rows_by_policy[cell["policy"]] = mine
    order = [c["policy"] for c in s["cells"]]
    best = min(s["cells"], key=lambda c: (c["calibration"][str(c["selected_length"])]["tariff"],
                                          order.index(c["policy"])))
    if best["policy"] != s["cal_selected_policy"]:
        raise ValueError("CAL policy selection")
    outputs = {}
    for r in rows:
        if outputs.setdefault(r["root"], r["output"]) != r["output"]:
            raise ValueError("policies disagree on greedy output")
    if s.get("router_dataset_sha256") and N.file_sha(out/"router_dataset.jsonl") != s["router_dataset_sha256"]:
        raise ValueError("router dataset digest")
    if confidence(rows_by_policy, obs["walls_by_policy"], s["fits"], group_of) != obs["statistics"]:
        raise ValueError("grouped confidence intervals")
    if "quality" in s:
        import afg07_quality as Q
        Q.audit_quality(s["quality"])
    for o in obs["decode"].values():
        if len(o["samples"]) != s["config"]["repeats"] or statistics.median(
                t["tokens_per_second"] for t in o["samples"]) != o["median_tokens_per_second"]:
            raise ValueError("timing summary")
        if not math.isclose(o["speedup_over_serial"], o["median_tokens_per_second"]/obs["decode"]["serial"][
                "median_tokens_per_second"], rel_tol=1e-12):
            raise ValueError("speedup summary")
    return {"status": "audited_receipts", "cell": s["cell"], "fixture": s["fixture"], "fits": len(s["fits"]),
            "policies": len(s["cells"]), "development_rollouts": len(rows), "greedy_mismatches": 0,
            "cal_selected_policy": s["cal_selected_policy"], "lr_by_depth": s["lr_by_depth"],
            "target_reloaded": False}


def audit_fixture(out):
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    s = report["stable"]
    if not s["fixture"] or s["status"] != "fixture_only":
        raise ValueError("refit replay is only for the small fixture")
    summary = audit_report(out)
    data = json.loads((out/"input_panel.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="afg04-audit-") as folder:
        replay = run(Path(folder)/"replay", data, s["data_sha256"], s["config"], fixture=True)
        if stable_for_replay(replay) != stable_for_replay(report):
            raise ValueError("fixture refit/selection/greedy replay")
    return {**summary, "status": "audited_fixture_replay"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--data-sha256")
    p.add_argument("--out", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--audit-fixture", type=Path)
    p.add_argument("--audit-report", type=Path)
    p.add_argument("--cell", choices=("a", "b"), default="a")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default=DEFAULT["device"])
    p.add_argument("--lr-by-depth", type=json.loads)
    p.add_argument("--decode-depths", type=json.loads)
    for k in ("steps", "max_new", "repeats", "threads", "wall_seconds", "profile_prompts"):
        p.add_argument("--"+k.replace("_", "-"), type=int, default=DEFAULT[k])
    p.add_argument("--allocator-gib", type=float, default=DEFAULT["allocator_gib"])
    p.add_argument("--no-router", action="store_true")
    p.add_argument("--quality", action="store_true")
    p.add_argument("--checkpoint-tokens", type=int, default=DEFAULT["checkpoint_tokens"])
    a = p.parse_args()
    if a.audit_fixture:
        print(json.dumps(audit_fixture(a.audit_fixture), sort_keys=True))
        return
    if a.audit_report:
        print(json.dumps(audit_report(a.audit_report), sort_keys=True))
        return
    if not a.out:
        p.error("--out is required")
    cfg = {**DEFAULT, "cell": a.cell, "device": a.device, "allocator_gib": a.allocator_gib,
           "lr_by_depth": a.lr_by_depth, "decode_depths": a.decode_depths, "router": not a.no_router,
           "quality": a.quality, "checkpoint_tokens": a.checkpoint_tokens,
           **{k: getattr(a, k) for k in ("steps", "max_new", "repeats", "threads", "wall_seconds", "profile_prompts")}}
    if a.fixture:
        if a.execute or a.checkpoint or a.data:
            p.error("fixture does not accept production inputs")
        cfg.update(FIXTURE)
        if a.cell == "b":
            cfg.update(lr_by_depth={str(x): 1e-3 for x in FIXTURE["depths"]}, decode_depths=[6, 14], quality=True)
        data = fixture_panel()
        sha = N.digest(data)
    else:
        if not a.execute or not a.checkpoint or not a.data or not a.data_sha256:
            p.error("real checkpoint requires --execute, --checkpoint, --data and --data-sha256")
        if a.data.stat().st_size > 1024*1024:
            raise ValueError("token panel file exceeds 1 MiB")
        sha = N.file_sha(a.data)
        if sha != a.data_sha256:
            raise ValueError("operator token-panel hash mismatch")
        data = json.loads(a.data.read_text(encoding="utf-8"))
    try:
        r = run(a.out, data, sha, cfg, checkpoint=a.checkpoint, fixture=a.fixture)
    except A.ThermalPause as error:
        print(json.dumps({"status": "thermal_pause", "reason": str(error)[:500]}, sort_keys=True))
        sys.exit(A.PAUSE_EXIT)
    print(json.dumps({"status": r["stable"]["status"], "cell": cfg["cell"], "lr_by_depth": r["stable"]["lr_by_depth"],
                      "cal_selected_policy": r["stable"]["cal_selected_policy"],
                      "decode": {k: round(v["speedup_over_serial"], 4)
                                 for k, v in r["observations"]["decode"].items()}},
                     sort_keys=True))


if __name__ == "__main__":
    main()
