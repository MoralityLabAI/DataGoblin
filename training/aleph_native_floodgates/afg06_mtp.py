"""AFG-06: compact recurrent states feeding parallel multi-token prediction heads on the native checkpoint.

The frozen target exposes hidden states at chosen visits (end of core pass 1 is visit 10, end of core pass 2 is
visit 20, after the coda is visit 23). Each captured state is compacted with a PCA fitted on train teacher-stream
hidden states; the known newest token is compacted with a PCA of the tied embedding rows. J = 4 tiny heads map
that code to the target width and read out through the frozen tied head, so a draft costs head multiply-accumulates
and no block visits. Drafts are verified by the same 24-visit target word as every other policy, so every output
must equal the independent greedy reference. FP32 only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import afg03_checkpoint as A
import afg04_depth as D
import afg04_lib as L
import afg08_campaign as G
import native_cache as N
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = "aleph.direct_a.afg06.v1"
SPLITS = D.SPLITS
J = 4
CAPTURE_VISITS = (10, 20, 23)
KS = (1, 2, 4)
SEED_HEADS = 6061
DEFAULT = dict(steps=256, batch=32, max_new=8, repeats=3, threads=2, wall_seconds=3540, allocator_gib=10.,
               precision="fp32", device="cuda:0", rank=64, capture=[10, 20], lrs=[1e-4, 3e-4, 1e-3],
               checkpoint_tokens=10_000_000)
FIXTURE = dict(steps=24, batch=16, repeats=2, threads=1, device="cpu", rank=8, lrs=[1e-3], wall_seconds=1800)


def source_manifest():
    return {**D.source_manifest(), "afg06_mtp.py": N.file_sha(Path(__file__).resolve())}


def validate_config(cfg):
    if set(cfg) != set(DEFAULT):
        raise ValueError("invalid run config")
    for key, lo, hi in (("steps", 4, 4096), ("batch", 1, 256), ("max_new", 8, 16), ("repeats", 1, 3),
                        ("threads", 1, 8), ("wall_seconds", 60, 7200), ("rank", 1, 256)):
        if type(cfg[key]) is not int or not lo <= cfg[key] <= hi:
            raise ValueError(f"invalid {key}")
    if cfg["precision"] != "fp32":
        raise ValueError("FP32 only after the AFG-03 BF16 failure")
    if cfg["checkpoint_tokens"] not in G.TOKENS:
        raise ValueError("checkpoint token count")
    if cfg["device"] not in ("cpu", "cuda:0") or not 5 <= cfg["allocator_gib"] <= 12:
        raise ValueError("device or allocator bound")
    cap = cfg["capture"]
    if not isinstance(cap, list) or not cap or cap != sorted(set(cap)) or any(x not in CAPTURE_VISITS for x in cap):
        raise ValueError("capture visits")
    lrs = cfg["lrs"]
    if (not isinstance(lrs, list) or not lrs or lrs != sorted(set(lrs))
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < 1 for x in lrs)):
        raise ValueError("learning rates")


# ---------------------------------------------------------------- compact states and heads

def pca(x, r):
    """Mean and top-r principal directions of the rows of x; each direction's largest-magnitude entry is positive."""
    x = x.detach().float().cpu()
    if x.shape[0] < r or x.shape[1] < r:
        raise ValueError("fewer samples or features than the PCA rank")
    mean = x.mean(0)
    c = x-mean
    if c.shape[0] > c.shape[1]:
        c = torch.linalg.qr(c, mode="r").R
    vh = torch.linalg.svd(c, full_matrices=False).Vh[:r]
    big = vh.abs().argmax(-1)
    sign = torch.sign(vh[torch.arange(r), big])
    return mean, vh*sign[:, None]


def buffers_hash(state):
    h = hashlib.sha256()
    for name in sorted(state):
        x = state[name].detach().cpu().contiguous()
        h.update(str((name, x.dtype, tuple(x.shape))).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def rms(x):
    return max(float(x.square().mean().sqrt()), 1e-6)


class MTP(nn.Module):
    """Frozen PCA buffers plus J trainable heads; the target readout is passed in, never owned."""
    def __init__(self, visits, rank, width, vocab, heads=J):
        super().__init__()
        self.visits, self.rank, self.width, self.vocab = tuple(visits), rank, width, vocab
        nv = len(self.visits)
        self.x_dim = (nv+1)*rank
        self.register_buffer("proj", torch.zeros(nv, rank, width))
        self.register_buffer("mu", torch.zeros(nv, width))
        self.register_buffer("inv", torch.ones(nv))
        self.register_buffer("etab", torch.zeros(vocab, rank))
        torch.manual_seed(SEED_HEADS)
        self.heads = nn.ModuleList(nn.Linear(self.x_dim, width) for _ in range(heads))

    @torch.no_grad()
    def fit_compact(self, hidden, embed):
        """hidden: visit -> [n, width] train teacher-stream states; embed: [vocab, width] tied embedding."""
        for i, v in enumerate(self.visits):
            h = hidden[v].float().cpu()
            mean, comp = pca(h, self.rank)
            self.proj[i], self.mu[i] = comp, mean
            self.inv[i] = 1./rms((h-mean) @ comp.T)
        e = embed.detach().float().cpu()
        mean, comp = pca(e, self.rank)
        code = (e-mean) @ comp.T
        self.etab.copy_(code/rms(code))

    def code(self, hidden, tokens):
        """hidden: visit -> [T, width] at the newest position; tokens: [T] the known next token."""
        parts = [((hidden[v]-self.mu[i]) @ self.proj[i].T)*self.inv[i] for i, v in enumerate(self.visits)]
        return torch.cat([*parts, self.etab[tokens]], dim=-1)

    def logits(self, target, x, k=None):
        """[..., k, vocab]: head j reads out the token at position p+2+j through the frozen tied head."""
        k = len(self.heads) if k is None else k
        u = torch.stack([self.heads[j](x) for j in range(k)], dim=-2)
        return N.native.dense(N.native.norm(u, target.norm), target.embed.weight, torch.float32)

    def macs(self, k):
        nv = len(self.visits)
        return nv*self.rank*self.width+k*(self.x_dim*self.width+self.width*self.vocab)


@torch.no_grad()
def collect(d, rows, refs, capture):
    """One instrumented append per teacher stream: hidden states for positions 0..len-2 at the capture visits."""
    out = []
    for w in rows:
        seq = refs[w["root"]]
        _, _, hidden = L.append_instrumented(d, seq[:-1], capture=tuple(capture))
        out.append({"root": w["root"], "group": w["group"], "seq": seq, "prompt_length": len(w["ids"]),
                    "hidden": {v: hidden[v][0] for v in capture}})
    return out


@torch.no_grad()
def make_samples(d, mtp, streams):
    """(x, targets) at every decode-time state: p = len(tokens)-2 with all J later tokens in the stream."""
    xs, ys, roots = [], [], []
    for s in streams:
        seq = s["seq"]
        ps = list(range(s["prompt_length"]-2, len(seq)-J-1))
        if not ps:
            continue
        idx = torch.tensor(ps, device=d.device)
        hid = {v: s["hidden"][v][idx] for v in mtp.visits}
        tok = torch.tensor([seq[p+1] for p in ps], device=d.device)
        xs.append(mtp.code(hid, tok))
        ys.append(torch.tensor([seq[p+2:p+2+J] for p in ps], device=d.device))
        roots += [s["root"]]*len(ps)
    if not xs:
        raise ValueError("no usable multi-token samples")
    return torch.cat(xs), torch.cat(ys), roots


@torch.no_grad()
def heldout(mtp, target, x, y, roots, *, per_root):
    """Teacher-forced acceptance: longest prefix of the J head guesses that matches the teacher stream."""
    z = mtp.logits(target, x)
    match = z.argmax(-1) == y
    acc = match.long().cumprod(1).sum(1).tolist()
    ce = float(F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1)))
    out = {"drafts": len(acc), "mean_accepted": sum(acc)/len(acc), "mean_ce": ce,
           "survival": [sum(a > j for a in acc) for j in range(J)],
           "head_top1": [float(v) for v in match.float().mean(0)]}
    if per_root:
        slot = {}
        for r, a in zip(roots, acc, strict=True):
            s = slot.setdefault(r, [0, 0])
            s[0] += a
            s[1] += 1
        out["per_root"] = slot
    return out


def fit_heads(d, mtp, train, cal, lr, cfg, deadline):
    """AdamW with clipping; fixed (random.Random(438)) minibatch draws; CAL acceptance at updates 0, mid and end."""
    x, y = train[0], train[1]
    params = list(mtp.heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(438)
    before = N.tensor_hash(mtp)
    steps, marks = cfg["steps"], (0, cfg["steps"]//2)
    draws, losses, norms, held = [], [], [], {}
    status = "ok"
    start = time.monotonic()
    for step in range(steps):
        if step in marks:
            held[str(step)] = heldout(mtp, d.model, cal[0], cal[1], cal[2], per_root=False)
        deadline.check()
        idx = [rng.randrange(len(x)) for _ in range(cfg["batch"])]
        z = mtp.logits(d.model, x[idx])
        loss = F.cross_entropy(z.reshape(-1, d.vocab), y[idx].reshape(-1))
        if not torch.isfinite(loss):
            status = "nonfinite_loss"
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, L.CLIP)
        opt.step()
        d.frozen()
        losses.append(float(loss.detach()))
        norms.append(float(norm))
        draws.append(idx)
    A.sync(d.device)
    mtp.eval().requires_grad_(False)
    held[str(len(losses))] = heldout(mtp, d.model, cal[0], cal[1], cal[2], per_root=True)
    first, last = L.loss_windows(losses)
    receipt = {"initial_hash": before, "weights_hash": N.tensor_hash(mtp), "lr": lr, "updates": len(losses),
               "status": status, "losses": losses, "grad_norms_preclip": norms, "draws_sha256": N.digest(draws),
               "loss_first_window_mean": statistics.fmean(first) if first else None,
               "loss_last_window_mean": statistics.fmean(last) if last else None,
               "failed_fit": L.failed_fit(status, losses), "heldout": held,
               "work": {"train_samples": len(x), "cal_samples": len(cal[0]),
                        "head_train_macs": len(losses)*cfg["batch"]*mtp.macs(J)}}
    return receipt, {"seconds": time.monotonic()-start}


def select_lr(fits):
    """Highest final CAL mean accepted length; ties go to the lower learning rate."""
    def final(f):
        held = f["heldout"].get(str(f["updates"]))
        return held["mean_accepted"] if held else -1
    return min(fits, key=lambda f: (-final(f), f["lr"]))["lr"]


def save_heads(out, name, mtp):
    folder = out/"heads"
    folder.mkdir(exist_ok=True)
    path = folder/(name.replace(":", "_")+".pt")
    torch.save(mtp.state_dict(), path)
    return {"artifact": f"heads/{path.name}", "artifact_sha256": N.file_sha(path)}


# ---------------------------------------------------------------- drafting and exact decoding

class MTPPolicy:
    def __init__(self, name, mtp):
        self.name, self.kind, self.mtp = name, "mtp", mtp


@torch.no_grad()
def mtp_decode(d, p, k, w, n):
    """Draft k <= J tokens from the newest hidden state with the heads, verify with one target append."""
    mtp = p.mtp
    if type(k) is not int or not 1 <= k <= len(mtp.heads):
        raise ValueError("invalid MTP draft length")
    tokens = list(w["ids"])
    _, cache, hidden = L.append_instrumented(d, tokens[:-1], capture=mtp.visits)
    newest = {v: hidden[v][0, -1] for v in mtp.visits}      # position p = len(tokens)-2
    work = Counter()
    work["prefill_token_block_visits"] = (len(tokens)-1)*len(N.TARGET_WORD)
    work["peak_committed_kv_bytes"] = cache.bytes
    steps = []
    limit = len(tokens)+n
    while len(tokens) < limit:
        remaining = limit-len(tokens)
        width = min(k, remaining)
        x = mtp.code({v: h[None] for v, h in newest.items()}, torch.tensor([tokens[-1]], device=d.device))
        guesses = mtp.logits(d.model, x, width)[0].argmax(-1).tolist()
        work["draft_calls"] += 1
        work["head_macs"] += mtp.macs(width)
        z, provisional, hidden = L.append_instrumented(d, [tokens[-1], *guesses], cache, capture=mtp.visits)
        predictions = z[0].argmax(-1).tolist()
        accepted = 0
        while accepted < width and guesses[accepted] == predictions[accepted]:
            accepted += 1
        emitted = [*guesses[:accepted], predictions[accepted]][:remaining]
        before = len(tokens)-1
        tokens = tokens+emitted
        cache = d.crop(provisional, len(tokens)-1)
        d.validate_cache(cache, tokens[:-1])
        newest = {v: hidden[v][0, accepted] for v in mtp.visits}
        r = {"draft": guesses, "target_predictions": predictions, "accepted_prefix": accepted, "emitted": emitted,
             "cache_before": before, "cache_provisional": len(provisional.tokens), "cache_after": len(tokens)-1,
             "discarded_positions": len(provisional.tokens)-(len(tokens)-1),
             "target_block_token_visits": len(N.TARGET_WORD)*(width+1), "provisional_kv_bytes": provisional.bytes,
             "committed_kv_bytes": cache.bytes, "draft_block_token_visits": 0, "head_macs": mtp.macs(width)}
        steps.append(r)
        work["target_calls"] += 1
        work["target_token_block_visits"] += r["target_block_token_visits"]
        work["draft_token_block_visits"] += 0
        work["serialized_block_calls"] += len(N.TARGET_WORD)
        work["emitted_tokens"] += len(emitted)
        work["draft_tokens"] += width
        work["accepted_prefix"] += accepted
        work["discarded_positions"] += r["discarded_positions"]
        work["peak_provisional_kv_bytes"] = max(work["peak_provisional_kv_bytes"], r["provisional_kv_bytes"])
        work["peak_committed_kv_bytes"] = max(work["peak_committed_kv_bytes"], r["committed_kv_bytes"])
    if work["emitted_tokens"] != n or cache.tokens != tuple(tokens[:-1]):
        raise AssertionError("decode token or cache conservation")
    return {"root": w["root"], "group": w["group"], "policy": p.name, "draft_length": k, "steps": steps,
            "output": tokens[len(w["ids"]):], "work": dict(work), "tariff": A.tariff(work)}


def evaluate_mtp(d, p, k, rows, refs, n, deadline, *, timed=False):
    """L.evaluate for an MTP policy: exact-greedy check per row, per-row timing when timed."""
    deadline.cool(f"{'development' if timed else 'calibration'}:{p.name}:{k}")
    A.reset_peaks(d.device)
    A.sync(d.device)
    before = deadline.reading() if timed else None
    out, walls = [], []
    wall = time.perf_counter()
    for w in rows:
        deadline.check()
        if timed:
            A.sync(d.device)
        t = time.perf_counter()
        out.append(mtp_decode(d, p, k, w, n))
        if timed:
            A.sync(d.device)
        walls.append(time.perf_counter()-t)
    A.sync(d.device)
    wall = time.perf_counter()-wall
    after = deadline.reading() if timed else None
    for r, w in zip(out, rows, strict=True):
        expected = refs[w["root"]][len(w["ids"]):]
        if r["root"] != w["root"] or r["output"] != expected:
            error = AssertionError(f"exact greedy mismatch: {p.name}, {r['root']}")
            error.receipt = {"policy": p.name, "draft_length": k, "root": w["root"], "output": r["output"],
                             "reference": expected, "first_divergence": A.first_divergence(r["output"], expected),
                             "steps": r["steps"]}
            raise error
        r["greedy_parity"] = True
    d.frozen()
    s = A.aggregate(out)
    timing = None
    if timed:
        timing = {"wall_seconds": wall, "row_wall_seconds": walls,
                  "tokens_per_second": s["work"]["emitted_tokens"]/wall, "memory": A.memory(d.device),
                  "gpu_before": before, "gpu_after": after,
                  "power_capped": bool((before or {}).get("power_capped") or (after or {}).get("power_capped"))}
    return s, out, timing


def evaluate_any(d, p, k, rows, refs, n, deadline, *, timed=False):
    if isinstance(p, MTPPolicy):
        return evaluate_mtp(d, p, k, rows, refs, n, deadline, timed=timed)
    return L.evaluate(d, p, k, rows, refs, n, deadline, timed=timed)


# ---------------------------------------------------------------- runner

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
        by, panel_receipt = D.parse_panel(data, 64 if fixture else 49152, fixture=fixture)
        context["panel"] = panel_receipt
        write_json(out/"input_panel.json", data)
        group_of = {w["root"]: w["group"] for s in SPLITS for w in by[s]}
        stage = "device"
        device, hardware = A.setup_device(cfg)
        observations["hardware"] = hardware
        if device.type == "cuda":
            deadline.thermal = A.ThermalGate(deadline)
            observations["gpu_at_start"] = deadline.reading()
        stage = "checkpoint"
        t = time.perf_counter()
        model, checkpoint_sha = ((N.mini_model(), None) if fixture
                                 else G.load_for_run(checkpoint, cfg["checkpoint_tokens"], device))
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
        observations["teacher"] = {"seconds": time.perf_counter()-t, "memory": A.memory(device)}
        stage = "compact"
        t = time.perf_counter()
        capture = cfg["capture"]
        streams = {s: collect(d, by[s], refs[s], capture) for s in ("train", "cal")}
        width = model.embed.embedding_dim
        template = MTP(capture, cfg["rank"], width, d.vocab).to(device)
        template.fit_compact({v: torch.cat([s["hidden"][v] for s in streams["train"]]) for v in capture},
                             model.embed.weight)
        compact_state = {k: v.clone() for k, v in template.state_dict().items() if not k.startswith("heads.")}
        train = make_samples(d, template, streams["train"])
        cal = make_samples(d, template, streams["cal"])
        compact_receipt = {"visits": list(capture), "rank": cfg["rank"], "width": width, "x_dim": template.x_dim,
                           "train_samples": len(train[0]), "cal_samples": len(cal[0]),
                           "head_parameters": sum(p.numel() for p in template.heads.parameters()),
                           "head_macs_per_call": {str(k): template.macs(k) for k in KS},
                           "compact_hash": buffers_hash(compact_state)}
        del template
        observations["compact"] = {"seconds": time.perf_counter()-t, "memory": A.memory(device)}
        stable = {"schema": SCHEMA, "status": "fixture_only" if fixture else "native_checkpoint",
                  "fixture": fixture, "checkpoint_sha256": checkpoint_sha,
                  "target_weights_hash": target_hash, "source_manifest": context["source_manifest"],
                  "data_sha256": data_sha, "panel": panel_receipt, "config": cfg, "qualification": qualification,
                  "instrumented_append": instrumented, "teacher": reference_receipt,
                  "teacher_streams_sha256": N.digest(refs), "compact": compact_receipt, "fits": [], "cells": []}
        write_json(out/"progress.json", {"status": "qualified", "stage": stage, "target_hash": target_hash})

        stage = "fit"
        fit_obs, models = {}, {}
        for lr in cfg["lrs"]:
            name = f"mtp:lr{lr:g}"
            deadline.cool(f"fit:{name}")
            mtp = MTP(capture, cfg["rank"], width, d.vocab).to(device)
            mtp.load_state_dict(compact_state, strict=False)
            receipt, obs = fit_heads(d, mtp, train, cal, lr, cfg, deadline)
            fit_obs[name] = {**obs, "memory": A.memory(device)}
            models[name] = mtp
            stable["fits"].append({"name": name, **receipt, **save_heads(out, name, mtp)})
        if len({f["initial_hash"] for f in stable["fits"]}) != 1 or len(
                {f["draws_sha256"] for f in stable["fits"] if f["updates"] == cfg["steps"]}) > 1:
            raise AssertionError("arms differ in initialization or minibatch draws")
        selected = select_lr(stable["fits"])
        stable["selected_lr"] = selected
        observations["fit"] = fit_obs
        mtp_name = f"mtp:lr{selected:g}"
        selected_model = models[mtp_name]
        observations["head_call"] = {
            str(k): L.time_calls(d, lambda k=k: selected_model.logits(d.model, train[0][:1], k), 16) for k in KS}

        stage = "calibration"
        policies = [L.Policy("serial", "serial"), L.Policy("repeat", "repeat"), MTPPolicy(mtp_name, selected_model)]
        hashes = {mtp_name: N.tensor_hash(selected_model)}
        for p in policies:
            lengths = (0,) if p.kind == "serial" else KS
            cal_rows = {str(k): evaluate_any(d, p, k, by["cal"], refs["cal"], cfg["max_new"], deadline)[0]
                        for k in lengths}
            chosen = min(lengths, key=lambda k: (cal_rows[str(k)]["tariff"], k))
            stable["cells"].append({"policy": p.name, "kind": p.kind, "head_hash": hashes.get(p.name),
                                    "calibration": cal_rows, "selected_length": chosen})
        order = [p.name for p in policies]
        best = min(stable["cells"], key=lambda c: (c["calibration"][str(c["selected_length"])]["tariff"],
                                                   order.index(c["policy"])))
        stable["cal_selected_policy"] = best["policy"]

        stage = "development"
        trace, rows_by_policy, walls_by_policy = [], {}, {}
        observations["decode"] = {}
        for p, cell in zip(policies, stable["cells"], strict=True):
            k = cell["selected_length"]
            evaluate_any(d, p, k, by["cal"][:1], refs["cal"], cfg["max_new"], deadline)
            timings, reference = [], None
            for _ in range(cfg["repeats"]):
                s, rows, t = evaluate_any(d, p, k, by["dev"], refs["dev"], cfg["max_new"], deadline, timed=True)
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
                     "head_hash": hashes.get(p.name), **row, "training_ready": False}
                r["receipt_hash"] = N.digest(r)
                trace.append(r)
            observations["decode"][p.name] = {
                "samples": timings,
                "median_tokens_per_second": statistics.median(t["tokens_per_second"] for t in timings),
                "median_wall_seconds": statistics.median(t["wall_seconds"] for t in timings)}
        base = observations["decode"]["serial"]["median_tokens_per_second"]
        for v in observations["decode"].values():
            v["speedup_over_serial"] = v["median_tokens_per_second"]/base

        stage = "final_identity"
        d.frozen()
        if N.tensor_hash(model) != target_hash or N.tensor_hash(selected_model) != hashes[mtp_name]:
            raise AssertionError("target or heads mutated")
        for f in stable["fits"]:
            if N.tensor_hash(models[f["name"]]) != f["weights_hash"]:
                raise AssertionError("fitted heads mutated")
        path = out/"development_rollouts.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as f:
            for row in trace:
                f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
        stable["trace_sha256"] = N.file_sha(path)
        observations["statistics"] = D.confidence(rows_by_policy, walls_by_policy, stable["fits"], group_of)
        observations["walls_by_policy"] = walls_by_policy
        observations["final_memory"] = A.memory(device)
        observations["overall_peak_memory"] = A.overall_memory(observations)
        observations["elapsed_seconds"] = time.perf_counter()-started
        if deadline.thermal is not None:
            observations["thermal"] = deadline.thermal.receipt()
        result = {"stable": stable, "observations": observations}
        write_json(out/"report.json", result)
        write_json(out/"progress.json", {"status": "complete", "stage": stage})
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
        write_json(out/"progress.json", {**failure, "context": context, "observations": observations})
        raise


def write_json(path, obj):
    """Atomic JSON write with LF line endings on every platform."""
    tmp = path.with_suffix(path.suffix+".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


# ---------------------------------------------------------------- audit

def stable_for_replay(result):
    s = result["stable"]
    plain = {**s, "fits": [{k: v for k, v in f.items() if k != "artifact_sha256"} for f in s["fits"]]}
    return json.loads(json.dumps(plain, sort_keys=True))


def audit_report(out):
    """Weight-free audit: digests, receipts, aggregates, selection rules and the grouped intervals."""
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    progress = json.loads((out/"progress.json").read_text(encoding="utf-8"))
    s, obs = report["stable"], report["observations"]
    if progress["status"] != "complete" or s["source_manifest"] != source_manifest():
        raise ValueError("incomplete run or source mismatch")
    data = json.loads((out/"input_panel.json").read_text(encoding="utf-8"))
    by, panel = D.parse_panel(data, 64 if s["fixture"] else 49152, fixture=s["fixture"])
    if panel != s["panel"]:
        raise ValueError("panel receipt")
    group_of = {w["root"]: w["group"] for split in SPLITS for w in by[split]}
    c = s["compact"]
    for f in s["fits"]:
        if N.file_sha(out/f["artifact"]) != f["artifact_sha256"]:
            raise ValueError("heads file digest")
        m = MTP(c["visits"], c["rank"], c["width"], 64 if s["fixture"] else 49152)
        m.load_state_dict(torch.load(out/f["artifact"], map_location="cpu", weights_only=True), strict=True)
        if N.tensor_hash(m) != f["weights_hash"] or len(f["losses"]) != f["updates"]:
            raise ValueError("heads tensor digest or loss log")
        if L.failed_fit(f["status"], f["losses"]) != f["failed_fit"]:
            raise ValueError("failed-fit flag")
    if select_lr(s["fits"]) != s["selected_lr"]:
        raise ValueError("learning rate selection")
    path = out/"development_rollouts.jsonl"
    if N.file_sha(path) != s["trace_sha256"] or b"\r" in path.read_bytes():
        raise ValueError("trace digest or line endings")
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
                    or r["draft_length"] != cell["selected_length"] or r["target_hash"] != s["target_weights_hash"]
                    or any(st["draft_block_token_visits"] for st in r["steps"])):
                raise ValueError("trace receipt")
        if A.aggregate(mine) != cell["development"]:
            raise ValueError("development aggregate")
        lengths = [int(k) for k in cell["calibration"]]
        if cell["selected_length"] != min(lengths, key=lambda k: (cell["calibration"][str(k)]["tariff"], k)):
            raise ValueError("CAL length selection")
        rows_by_policy[cell["policy"]] = mine
    order = [x["policy"] for x in s["cells"]]
    best = min(s["cells"], key=lambda x: (x["calibration"][str(x["selected_length"])]["tariff"],
                                          order.index(x["policy"])))
    if best["policy"] != s["cal_selected_policy"]:
        raise ValueError("CAL policy selection")
    outputs = {}
    for r in rows:
        if outputs.setdefault(r["root"], r["output"]) != r["output"]:
            raise ValueError("policies disagree on greedy output")
    if D.confidence(rows_by_policy, obs["walls_by_policy"], s["fits"], group_of) != obs["statistics"]:
        raise ValueError("grouped confidence intervals")
    for o in obs["decode"].values():
        if len(o["samples"]) != s["config"]["repeats"] or statistics.median(
                t["tokens_per_second"] for t in o["samples"]) != o["median_tokens_per_second"]:
            raise ValueError("timing summary")
    return {"status": "audited_receipts", "fixture": s["fixture"], "fits": len(s["fits"]),
            "policies": len(s["cells"]), "development_rollouts": len(rows), "greedy_mismatches": 0,
            "cal_selected_policy": s["cal_selected_policy"], "selected_lr": s["selected_lr"],
            "target_reloaded": False}


def audit_fixture(out):
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    s = report["stable"]
    if not s["fixture"] or s["status"] != "fixture_only":
        raise ValueError("refit replay is only for the small fixture")
    summary = audit_report(out)
    data = json.loads((out/"input_panel.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="afg06-audit-") as folder:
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
    p.add_argument("--device", choices=("cpu", "cuda:0"), default=DEFAULT["device"])
    p.add_argument("--capture", type=json.loads, default=DEFAULT["capture"])
    p.add_argument("--lrs", type=json.loads, default=DEFAULT["lrs"])
    for k in ("steps", "batch", "max_new", "repeats", "threads", "wall_seconds", "rank"):
        p.add_argument("--"+k.replace("_", "-"), type=int, default=DEFAULT[k])
    p.add_argument("--allocator-gib", type=float, default=DEFAULT["allocator_gib"])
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
    cfg = {**DEFAULT, "device": a.device, "allocator_gib": a.allocator_gib, "capture": a.capture, "lrs": a.lrs,
           "checkpoint_tokens": a.checkpoint_tokens,
           **{k: getattr(a, k) for k in ("steps", "batch", "max_new", "repeats", "threads", "wall_seconds", "rank")}}
    if a.fixture:
        if a.execute or a.checkpoint or a.data:
            p.error("fixture does not accept production inputs")
        cfg.update(FIXTURE)
        data = D.fixture_panel()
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
    s = r["stable"]
    print(json.dumps({"status": s["status"], "selected_lr": s["selected_lr"],
                      "cal_selected_policy": s["cal_selected_policy"],
                      "cal_mean_accepted": {f["name"]: f["heldout"][str(f["updates"])]["mean_accepted"]
                                            for f in s["fits"]},
                      "decode": {k: round(v["speedup_over_serial"], 4)
                                 for k, v in r["observations"]["decode"].items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
