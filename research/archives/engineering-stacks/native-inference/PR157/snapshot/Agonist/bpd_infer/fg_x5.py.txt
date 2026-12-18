"""FG-X5: parallel continuation proposals with an unchanged full-depth target."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

H = 4
LENGTHS = (0, 1, 2, 4)


def ridge(x, y, lam=1.0):
    """Affine ridge, using the smaller of primal and dual systems."""
    x, y = x.float(), y.float()
    xm, ym = x.mean(0), y.mean(0)
    x, y = x - xm, y - ym
    if x.shape[0] < x.shape[1]:
        w = x.T @ torch.linalg.solve(x @ x.T + lam * torch.eye(len(x)), y)
    else:
        w = torch.linalg.solve(x.T @ x + lam * torch.eye(x.shape[1]), x.T @ y)
    return w, ym - xm @ w


def fit_head(traces, rank, basis_kind="supervised", seed=1401, conditioning="none"):
    """Fit on root-disjoint teacher trajectories; shortlist comes only from train."""
    rows = [(x[i], ids[i + 1:i + H + 1], ids[i])
            for x, ids in traces for i in range(len(ids) - H)]
    x = torch.stack([r[0] for r in rows])
    vocab = sorted(t for t, _ in Counter(t for _, ids, _ in rows for t in ids).most_common(128))
    y = torch.tensor([[vocab.index(t) if t in vocab else len(vocab) for t in ids] for _, ids, _ in rows])
    # Out-of-shortlist teacher IDs are an extra discarded class, not dropped examples.
    y = F.one_hot(y, len(vocab) + 1)[..., :-1].float().flatten(1)
    xc = x - x.mean(0)
    if basis_kind == "full":
        basis = None
    elif basis_kind == "supervised":
        cross = xc.T @ (y - y.mean(0))
        basis = torch.linalg.svd(cross, full_matrices=False).U[:, :rank].contiguous()
    elif basis_kind == "pca":
        basis = torch.linalg.svd(xc, full_matrices=False).Vh[:rank].T.contiguous()
    elif basis_kind == "random":
        g = torch.Generator().manual_seed(seed)
        basis = torch.linalg.qr(torch.randn(x.shape[1], rank, generator=g)).Q
    elif basis_kind == "shuffled":
        g = torch.Generator().manual_seed(seed)
        cross = xc.T @ (y[torch.randperm(len(y), generator=g)] - y.mean(0))
        basis = torch.linalg.svd(cross, full_matrices=False).U[:, :rank].contiguous()
    else:
        raise ValueError(basis_kind)
    if conditioning not in ("none", "known", "token_only", "shuffled"):
        raise ValueError(conditioning)
    token_map = {}
    z = x if basis is None else x @ basis
    if conditioning != "none":
        keys = [r[2] for r in rows]
        frequent = [t for t, _ in Counter(keys).most_common(128)]
        token_map = {t: i for i, t in enumerate(frequent)}
        if conditioning == "shuffled":
            g = torch.Generator().manual_seed(seed+1)
            keys = [keys[i] for i in torch.randperm(len(keys), generator=g).tolist()]
        codes = F.one_hot(torch.tensor([token_map.get(t, len(token_map)) for t in keys]),
                          len(token_map)+1).float()
        # Unit-scale token indicator, with a separate unknown bucket.
        z = codes if conditioning == "token_only" else torch.cat((z, codes), dim=1)
    w, b = ridge(z, y)
    head = {"basis": basis, "w": w.contiguous(), "b": b, "vocab": vocab,
            "condition": conditioning, "token_map": token_map}
    if conditioning != "none":
        count = len(token_map)+1
        # Fold the bias into the categorical lookup; no runtime one-hot tensor.
        head["token_bias"] = (w[-count:] + b).contiguous()
        head["state_w"] = w[:-count].contiguous()
        if conditioning == "token_only":
            ids = head["token_bias"].reshape(count, H, len(vocab)).argmax(-1).tolist()
            head["token_predictions"] = [[vocab[i] for i in row] for row in ids]
    return head


def predict(head, x, fused=True, known_token=None):
    """Only the target's current argmax may condition future guesses."""
    if head.get("condition") == "repeat":
        if known_token is None:
            raise ValueError("known token required")
        return [known_token]*H, torch.zeros(H)
    mode = head.get("condition", "none")
    vocab = head["vocab"]
    if mode != "none":
        if known_token is None:
            raise ValueError("known token required")
        mapping = head["token_map"]
        b = head["token_bias"][mapping.get(known_token, len(mapping))]
        if mode == "token_only":
            scores = b.reshape(H, len(vocab))
            ids = head["token_predictions"][mapping.get(known_token, len(mapping))]
            top = scores.topk(min(2, len(vocab)), dim=-1).values
            return list(ids), top[:, 0]-top[:, -1]
        w = head["state_w"]
    else:
        w, b = head["w"], head["b"]
    z = x if head["basis"] is None else x @ head["basis"]
    if fused:
        scores = (z @ w + b).reshape(H, len(vocab))
    else:
        n = len(vocab)
        scores = torch.stack([z @ w[:, j*n:(j+1)*n] + b[j*n:(j+1)*n] for j in range(H)])
    ids = [vocab[i] for i in scores.argmax(-1).tolist()]
    top = scores.topk(min(2, len(vocab)), dim=-1).values
    margins = top[:, 0] - top[:, -1]
    return ids, margins


def token_draft(head, history, limit):
    """CPU-only categorical continuation: zero extra target passes or tensor ops."""
    if not history or limit <= 0:
        return []
    token = history[-1]
    if head.get("condition") == "repeat":
        return [token] * min(H, limit)
    if head.get("condition") != "token_only":
        raise ValueError("requires a token-only head")
    mapping = head["token_map"]
    return head["token_predictions"][mapping.get(token, len(mapping))][:limit]


def features(x, margins, bpd_basis, geometry):
    """Logit-only control vs extra recurrence-delta geometry."""
    if not geometry:
        return margins
    shallow, delta = x.chunk(2)
    energy = (delta @ bpd_basis).square().sum() / delta.square().sum().clamp_min(1e-12)
    ratio = delta.norm() / shallow.norm().clamp_min(1e-12)
    cosine = F.cosine_similarity(shallow, delta, dim=0)
    return torch.cat((margins, torch.stack((energy, ratio, cosine))))


def accepted(guesses, gold):
    n = 0
    for a, b in zip(guesses, gold, strict=False):
        if a != b:
            break
        n += 1
    return n


def fit_controller(traces, head, basis, costs, geometry=True, bellman=False, shuffle=False):
    """Fit acceptance or finite-horizon cost-to-go on calibration roots only."""
    xs, ys = [], []
    for states, tokens in traces:
        n = len(tokens)
        # Calibration labels may inspect futures; deployed policy receives only x and margins.
        value = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            guesses, margins = predict(head, states[i], known_token=tokens[i])
            row = features(states[i], margins, basis, geometry)
            q, advances = [], []
            for length in LENGTHS:
                bounded = min(length, n-i-1)
                a = 1 + accepted(guesses[:bounded], tokens[i+1:i+1+bounded])
                advances.append(a)
                q.append(costs[bounded] + value[i+a])
            value[i] = min(q)
            if i + H < n:
                xs.append(row)
                ys.append(q if bellman else advances)
    x, y = torch.stack(xs), torch.tensor(ys)
    if shuffle:
        g = torch.Generator().manual_seed(20261129)
        x[:, H:] = x[torch.randperm(len(x), generator=g), H:]
    scale = x.std(0, unbiased=False).clamp_min(1e-5)
    mean = x.mean(0)
    w, b = ridge((x-mean)/scale, y)
    return {"w": w, "b": b, "mean": mean, "scale": scale,
            "geometry": geometry, "bellman": bellman, "costs": costs}


def choose(controller, x, margins, basis, limit):
    f = features(x, margins, basis, controller["geometry"])
    pred = ((f-controller["mean"])/controller["scale"]) @ controller["w"] + controller["b"]
    eligible = [i for i, length in enumerate(LENGTHS) if length <= limit]
    if controller["bellman"]:
        idx = min(eligible, key=lambda i: float(pred[i]))
    else:
        idx = max(eligible, key=lambda i: min(1+LENGTHS[i], max(1., float(pred[i])))
                  / controller["costs"][LENGTHS[i]])
    return LENGTHS[idx]


@torch.inference_mode()
def chunk(backend, ids, caches=None, pos=0, last_only=False):
    """The existing exact causal operator, with taps at the two core frontiers."""
    model, spec = backend.model, backend.spec
    x = model.embed(torch.tensor([ids], dtype=torch.long, device=backend.device))
    fresh, shallow, deep = [], None, None
    schedule = spec.schedule_for_k(2)
    for i, physical in enumerate(schedule):
        x, c = backend._run_block_exact(
            model.blocks[physical], x, start_pos=pos,
            kv_cache=None if caches is None else caches[i],
        )
        fresh.append(c)
        if i == spec.core_end-1:
            shallow = x[0].float().clone()
        if i == spec.core_end-1+spec.core_block_count:
            deep = x[0].float().clone()
    if last_only:
        x, shallow, deep = x[:, -1:], shallow[-1:], deep[-1:]
    logits = F.linear(model.norm(x), model.embed.weight)[0].float()
    state = torch.cat((shallow, deep-shallow), dim=-1).cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite target")
    return logits, fresh, state


def trace(backend, prompt, steps):
    z, cache, x = chunk(backend, prompt, last_only=True)
    states, tokens = [], []
    for i in range(steps):
        t = int(z[-1].argmax())
        states.append(x[-1])
        tokens.append(t)
        if i+1 < steps:
            z, cache, x = chunk(backend, [t], cache, len(prompt)+i)
    return torch.stack(states), tokens


def fit_geometry(traces, rank):
    """BPD-style predictive delta support: contrast future token continuations.

    Uses only fit roots. This is a supervised recurrence-delta proxy, not a
    causal BPD read/write intervention or an autonomous compressed recurrence.
    """
    rows = [(x[i].chunk(2)[1], ids[i+1])
            for x, ids in traces for i in range(len(ids)-1)]
    d = torch.stack([a for a, _ in rows])
    vocab = sorted(set(t for _, t in rows))
    y = F.one_hot(torch.tensor([vocab.index(t) for _, t in rows]), len(vocab)).float()
    cross = (d-d.mean(0)).T @ (y-y.mean(0))
    return torch.linalg.svd(cross, full_matrices=False).U[:, :rank].contiguous()


def profile_costs(backend, prompt, head, repeats=3):
    z, cache, x = chunk(backend, prompt, last_only=True)
    token = int(z[-1].argmax())
    guess, _ = predict(head, x[-1], known_token=token)
    costs = {}
    for length in range(H+1):
        block = [token, *guess[:length]]
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            if length:
                predict(head, x[-1], known_token=token)
            chunk(backend, block, cache, len(prompt))
            timings.append(time.perf_counter()-start)
        costs[length] = statistics.median(timings)
    return costs


def decode(backend, prompt, steps, head=None, basis=None, controller=None, fused=True):
    start = time.perf_counter()
    z, cache, x = chunk(backend, prompt, last_only=True)
    prefill = time.perf_counter()-start
    pos, output = len(prompt), []
    proposed = matched = calls = target_rows = 0
    proposal_s = target_s = rollback_s = 0.
    lengths = Counter()
    start = time.perf_counter()
    while len(output) < steps:
        token = int(z[-1].argmax())
        if steps-len(output) == 1:
            output.append(token)
            break
        limit = min(H, steps-len(output)-2)
        t = time.perf_counter()
        guesses = []
        if head is not None and limit:
            guesses, margins = predict(head, x[-1], fused=fused, known_token=token)
            n = limit if controller is None else choose(controller, x[-1], margins, basis, limit)
            guesses = guesses[:n]
        proposal_s += time.perf_counter()-t
        block = [token, *guesses]
        t = time.perf_counter()
        logits, new_cache, states = chunk(backend, block, cache, pos)
        target_s += time.perf_counter()-t
        calls += 1
        target_rows += len(block)
        a = 1 + accepted(guesses, logits[:-1].argmax(-1).tolist())
        proposed += len(guesses)
        matched += a-1
        output.extend(block[:a])
        pos += a
        lengths[len(guesses)] += 1
        t = time.perf_counter()
        cache = backend._truncate_caches(new_cache, pos) if a < len(block) else new_cache
        rollback_s += time.perf_counter()-t
        z, x = logits[a-1:a], states[a-1:a]
        if backend.watchdog is not None:
            backend.watchdog.check("fg_x5_round")
    elapsed = time.perf_counter()-start
    return {"ids": output, "prefill_s": prefill, "decode_s": elapsed,
            "proposal_s": proposal_s, "target_s": target_s, "rollback_s": rollback_s,
            "proposed": proposed, "accepted": matched, "target_calls": calls,
            "target_rows": target_rows, "lengths": dict(lengths)}


def prompt_panel(args, vocab):
    if args.prompts:
        rows = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
        if len({r["root"] for r in rows}) != len(rows):
            raise ValueError("duplicate roots")
        for r in rows:
            if r["split"] not in ("fit", "cal", "test") or not r["ids"]:
                raise ValueError("invalid prompt record")
        if len({tuple(r["ids"]) for r in rows}) != len(rows):
            raise ValueError("duplicate token sequences across roots")
    else:
        rows = []
        for split, seed, count in (("fit", 1101, 10), ("cal", 2202, 5), ("test", 3303, 5)):
            rng = random.Random(seed)
            for i in range(count):
                rows.append({"root": f"{split}-{i}", "split": split,
                             "ids": [rng.randrange(vocab) for _ in range(12)]})
    if any(any(type(t) is not int or not 0 <= t < vocab for t in r["ids"]) for r in rows):
        raise ValueError("invalid token")
    if any(sum(r["split"] == s for r in rows) < 2 for s in ("fit", "cal", "test")):
        raise ValueError("each split requires at least two roots")
    return rows


def run(args):
    from .algebra import StateSpaceSpec
    from .backend import AgonistBPDInferenceBackend, build_tiny_native_aleph, load_native_aleph_checkpoint
    from .watchdog import RAMWatchdog

    torch.set_num_threads(args.threads)
    watch = RAMWatchdog(max_rss_gib=args.max_rss_gib, min_free_ram_gib=args.min_free_ram_gib,
                        max_wall_seconds=args.max_wall_seconds)
    if args.checkpoint:
        if not args.sha256 or not args.prompts:
            raise ValueError("native mode requires immutable SHA and operator prompt panel")
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        model, sha = load_native_aleph_checkpoint(args.checkpoint, expected_sha256=args.sha256,
                                                  dtype=dtype, watchdog=watch)
        spec = StateSpaceSpec.aleph_1b()
    else:
        dtype = torch.float32
        model, sha = build_tiny_native_aleph(width=32, vocab=128, core_ff=128, seed=1401), "fixture"
        spec = StateSpaceSpec.tiny_aleph(width=32, vocab=128)
    backend = AgonistBPDInferenceBackend(model, spec, dtype=dtype, watchdog=watch)
    panel = prompt_panel(args, spec.vocab)
    if any(len(r["ids"])+args.steps > spec.context_limit for r in panel):
        raise ValueError("context bound")
    trace_sets = {}
    for split in ("fit", "cal"):
        trace_sets[split] = [trace(backend, r["ids"], args.steps) for r in panel if r["split"] == split]
        watch.check("fg_x5_trace")
    tr, cal = trace_sets["fit"], trace_sets["cal"]
    heads = {name: fit_head(tr, args.rank, name) for name in
             ("full", "supervised", "pca", "random", "shuffled")}
    geometry = fit_geometry(tr, args.rank)
    h = heads["supervised"]
    known = fit_head(tr, args.rank, conditioning="known")
    token_only = fit_head(tr, args.rank, conditioning="token_only")
    shuffled_token = fit_head(tr, args.rank, conditioning="shuffled")
    cost_rows = [profile_costs(backend, r["ids"], h) for r in panel if r["split"] == "cal"]
    costs = {i: statistics.median([row[i] for row in cost_rows]) for i in range(H+1)}
    controllers = {
        "logit_gate": fit_controller(cal, h, geometry, costs, geometry=False),
        "bpd_gate": fit_controller(cal, h, geometry, costs),
        "shuffled_gate": fit_controller(cal, h, geometry, costs, shuffle=True),
        "rlt_bellman": fit_controller(cal, h, geometry, costs, bellman=True),
    }
    arms = [("serial_tapped", None, None, True),
            ("parallel_full", heads["full"], None, True),
            ("compact_pca", heads["pca"], None, True),
            ("compact_random", heads["random"], None, True),
            ("compact_shuffled", heads["shuffled"], None, True),
            ("compact_supervised_unfused", h, None, False),
            ("compact_supervised_fused", h, None, True)]
    arms += [(name, h, ctrl, True) for name, ctrl in controllers.items()]
    arms += [("known_repeat", {"condition": "repeat"}, None, True),
             ("known_only", token_only, None, True),
             ("known_shuffled", shuffled_token, None, True),
             ("known_compact", known, None, True)]
    known_cost_rows = [profile_costs(backend, r["ids"], known)
                       for r in panel if r["split"] == "cal"]
    known_costs = {i: statistics.median([row[i] for row in known_cost_rows]) for i in range(H+1)}
    arms += [("known_logit_gate", known, fit_controller(cal, known, geometry, known_costs, geometry=False), True),
             ("known_bpd_gate", known, fit_controller(cal, known, geometry, known_costs), True),
             ("known_rlt", known, fit_controller(cal, known, geometry, known_costs, bellman=True), True)]
    rows = []
    rng = random.Random(1401)
    for r in panel:
        if r["split"] != "test":
            continue
        reference = backend.greedy_decode_serial(r["ids"], k=2, max_new_tokens=args.steps)
        for rep in range(args.repeats):
            order = list(arms)
            rng.shuffle(order)
            for name, head, ctrl, fused in order:
                result = decode(backend, r["ids"], args.steps, head, geometry, ctrl, fused)
                result.update(arm=name, root=r["root"], repeat=rep,
                              parity=result["ids"] == reference["generated_ids"],
                              ordinary_serial_wall_ms=reference["wall_ms"])
                rows.append(result)
    summary = {}
    for name, *_ in arms:
        cells = [r for r in rows if r["arm"] == name]
        total = sum(r["prefill_s"]+r["decode_s"] for r in cells)
        n = sum(len(r["ids"]) for r in cells)
        summary[name] = {
            "runs": len(cells), "parity": all(r["parity"] for r in cells),
            "end_to_end_tps": n/total,
            "decode_tps": n/sum(r["decode_s"] for r in cells),
            "draft_s": sum(r["proposal_s"] for r in cells),
            "target_s": sum(r["target_s"] for r in cells),
            "accepted": sum(r["accepted"] for r in cells),
            "proposed": sum(r["proposed"] for r in cells),
            "target_calls": sum(r["target_calls"] for r in cells),
        }
    baseline = summary["serial_tapped"]["end_to_end_tps"]
    for s in summary.values():
        s["speedup_vs_tapped"] = s["end_to_end_tps"]/baseline if s["parity"] else None
    receipt = {"schema": "fg-x5.v2", "checkpoint": sha, "fixture": not bool(args.checkpoint),
               "dtype": str(dtype), "rank": args.rank, "steps": args.steps,
               "fit_roots": [r["root"] for r in panel if r["split"] == "fit"],
               "cal_roots": [r["root"] for r in panel if r["split"] == "cal"],
               "panel_sha256": hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
               "cost_s": costs, "known_cost_s": known_costs, "summary": summary, "rows": rows,
               "scope": "greedy only; fixture not competent; BPD delta proxy; RLT fitted Bellman proxy"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))
    return 0 if all(s["parity"] for s in summary.values()) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--prompts", type=Path)
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-rss-gib", type=float, default=8.)
    p.add_argument("--min-free-ram-gib", type=float, default=1.)
    p.add_argument("--max-wall-seconds", type=float, default=1800.)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 8 <= a.steps <= 128 or not 1 <= a.rank <= 16 or not 1 <= a.repeats <= 5 or a.threads < 1:
        p.error("invalid budget")
    raise SystemExit(run(a))


if __name__ == "__main__":
    main()
