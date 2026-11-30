"""FG-X5 on the real Rust temporal suffix verifier, with same-target frontier taps."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from Agonist.bpd_infer.fg_x5 import (
    H,
    accepted,
    choose,
    fit_controller,
    fit_geometry,
    fit_head,
    predict,
    prompt_panel,
    token_draft,
)

from . import native_backend as nb
from .engine import AlephCPU, Config, rms, rotary_table, schedule
from .serve import load_model
from .speculation import TemporalSession, greedy_speculate, ordinary_greedy


class FrontierSession(TemporalSession):
    def frontier(self, ids):
        ids = self._ids(ids)
        if len(ids) > 32:
            raise ValueError("suffix too long")
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip, fp = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float)
        fn = self.lib.aleph_session_suffix_frontier
        fn.argtypes = [vp, vp, vp, ip, i32, fp, fp, i32]
        fn.restype = i32
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        logits = np.empty((len(ids), self.vocab), dtype=np.float32)
        states = np.empty((len(ids), 2*self.model.cfg.width), dtype=np.float32)
        rc = fn(self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
                len(ids), logits.ctypes.data_as(fp), states.ctypes.data_as(fp), self.inner.isa)
        if rc:
            raise ValueError(f"native frontier rejected ({rc})")
        self.inner.length += len(ids)
        z, x = torch.from_numpy(logits), torch.from_numpy(states)
        if not torch.isfinite(z).all() or not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite native suffix")
        return z, x

    def prefill(self, prompt):
        for i in range(0, len(prompt), 32):
            z, x = self.frontier(prompt[i:i+32])
        return z[-1], x[-1]


def trace(session, prompt, steps):
    z, x = session.prefill(prompt)
    states, tokens = [], []
    for i in range(steps):
        t = int(z.argmax())
        states.append(x)
        tokens.append(t)
        if i+1 < steps:
            zs, xs = session.frontier([t])
            z, x = zs[-1], xs[-1]
    return torch.stack(states), tokens


def profile(session, prompt, head):
    z, x = session.prefill(prompt)
    costs = {}
    for n in range(H+1):
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            guesses, _ = predict(head, x, known_token=int(z.argmax()))
            session.frontier([int(z.argmax()), *guesses[:n]])
            session.rewind(len(prompt))
            samples.append(time.perf_counter()-start)
        costs[n] = statistics.median(samples)
    return costs


def decode(session, prompt, steps, head=None, basis=None, controller=None, fused=True):
    t = time.perf_counter()
    z, x = session.prefill(prompt)
    prefill = time.perf_counter()-t
    t0 = time.perf_counter()
    out, proposed, acc, rounds, rows = [], 0, 0, 0, 0
    draft_s = target_s = rollback_s = 0.
    while len(out) < steps:
        tok = int(z.argmax())
        if len(out)+1 == steps:
            out.append(tok)
            break
        limit = min(H, steps-len(out)-2)
        t = time.perf_counter()
        guesses = []
        if head is not None and limit:
            guesses, margins = predict(head, x, fused=fused, known_token=tok)
            n = limit if controller is None else choose(controller, x, margins, basis, limit)
            guesses = guesses[:n]
        draft_s += time.perf_counter()-t
        block = [tok, *guesses]
        old = session.length
        t = time.perf_counter()
        logits, states = session.frontier(block)
        target_s += time.perf_counter()-t
        a = 1+accepted(guesses, logits[:-1].argmax(-1).tolist())
        t = time.perf_counter()
        if a < len(block):
            session.rewind(old+a)
        rollback_s += time.perf_counter()-t
        out.extend(block[:a])
        # Critically, only use a verified frontier, never the rejected tail.
        z, x = logits[a-1], states[a-1]
        proposed += len(guesses)
        acc += a-1
        rows += len(block)
        rounds += 1
    return out, {"prefill_seconds": prefill, "decode_seconds": time.perf_counter()-t0,
                 "draft_seconds": draft_s, "target_seconds": target_s,
                 "rollback_seconds": rollback_s, "proposed_guesses": proposed,
                 "accepted_guesses": acc, "rounds": rounds, "target_rows": rows}


def cycle_ids(start, count):
    base = start // 8 * 8
    return [base+(start-base+i) % 8 for i in range(count)]


def cycle_panel():
    """New nuisance contexts for each split; shared known cycle transition law."""
    rows = []
    for split, seed, count in (("fit", 713, 16), ("cal", 811, 8), ("test", 919, 8)):
        rng = random.Random(seed)
        for i in range(count):
            rows.append({"root": f"cycle-{split}-{i}", "split": split,
                         "ids": [rng.randrange(32, 128) for _ in range(4)]+cycle_ids(i % 32, 8)})
    return rows


def train_cycle_fixture(cfg):
    """Real, bounded native-topology teacher training on fresh synthetic sequences."""
    torch.manual_seed(20261129)
    net = AlephCPU(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    rng = random.Random(613)
    word = schedule(2, 1)
    losses = []
    for _ in range(120):
        seq = [[rng.randrange(32, 128) for _ in range(4)]+cycle_ids(rng.randrange(32), 13)
               for _ in range(8)]
        ids = torch.tensor(seq, dtype=torch.long)
        inp = ids[:, :-1]
        x = net.embed(inp).float()
        table = rotary_table(cfg.width // cfg.heads, 0, inp.shape[1])
        for physical in word:
            x = net.blocks[physical](x, 0, table)
        z = torch.nn.functional.linear(rms(x, net.norm), net.embed.weight)
        loss = torch.nn.functional.cross_entropy(z[:, 4:].reshape(-1, cfg.vocab),
                                                  ids[:, 5:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        losses.append(float(loss.detach()))
    return net.eval().requires_grad_(False), {"updates": len(losses), "first_loss": losses[0],
                                               "final_loss": losses[-1]}


def run(a):
    torch.set_num_threads(1)
    training = None
    if a.checkpoint or a.packed_cache:
        if a.trained_fixture:
            raise ValueError("trained fixture cannot use external checkpoints")
        if not (a.sha256 and a.prompts and a.packed_cache):
            raise ValueError("native mode requires checkpoint digest, prompt panel and packed path")
        cfg = Config.aleph_1b()
        model = load_model(a.checkpoint, a.sha256, a.packed_cache, cfg, a.dtype, "prepacked16")
    else:
        torch.manual_seed(2911)
        cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
        if a.trained_fixture:
            net, training = train_cycle_fixture(cfg)
        else:
            net = AlephCPU(cfg).eval().requires_grad_(False)
        model = nb.NativeModelHandle(net, dtype=a.dtype, pack_mode="prepacked16")
        del net
    word = schedule(2, 1)
    panel = cycle_panel() if a.trained_fixture else prompt_panel(a, cfg.vocab)
    if any(len(r["ids"])+a.steps > cfg.context for r in panel):
        raise ValueError("context bound")
    rows = []
    competence = []
    try:
        with nb.NativePool(a.threads, "os_default") as pool:
            def session(prompt):
                if psutil.virtual_memory().available < a.min_free_mib*2**20:
                    raise MemoryError("RAM floor breached")
                return FrontierSession(model, pool, len(prompt)+a.steps, word)
            traces = {}
            for split in ("fit", "cal"):
                traces[split] = []
                for r in panel:
                    if r["split"] == split:
                        with session(r["ids"]) as s:
                            traces[split].append(trace(s, r["ids"], a.steps))
            tr, cal = traces["fit"], traces["cal"]
            heads = {kind: fit_head(tr, a.rank, kind)
                     for kind in ("full", "supervised", "pca", "random", "shuffled")}
            b = fit_geometry(tr, a.rank)
            h = heads["supervised"]
            known = fit_head(tr, a.rank, conditioning="known")
            token_only = fit_head(tr, a.rank, conditioning="token_only")
            shuffled_token = fit_head(tr, a.rank, conditioning="shuffled")
            profiles = []
            for r in panel:
                if r["split"] == "cal":
                    with session(r["ids"]) as s:
                        profiles.append(profile(s, r["ids"], h))
            costs = {i: statistics.median([p[i] for p in profiles]) for i in range(H+1)}
            controls = {"bpd": fit_controller(cal, h, b, costs),
                        "logit_only": fit_controller(cal, h, b, costs, geometry=False),
                        "shuffled_gate": fit_controller(cal, h, b, costs, shuffle=True),
                        "rlt": fit_controller(cal, h, b, costs, bellman=True)}
            arms = [("ordinary", None, None, True), ("lookup", None, None, True),
                    ("frontier_serial", None, None, True),
                    ("compact_unfused", h, None, False)]
            arms += [(k, v, None, True) for k, v in heads.items()]
            arms += [(k, h, v, True) for k, v in controls.items()]
            arms += [("known_repeat_native", {"condition": "repeat"}, None, True),
                     ("known_only_native", token_only, None, True),
                     ("known_repeat", {"condition": "repeat"}, None, True),
                     ("known_only", token_only, None, True),
                     ("known_shuffled", shuffled_token, None, True),
                     ("known_compact", known, None, True)]
            known_profiles = []
            for r in panel:
                if r["split"] == "cal":
                    with session(r["ids"]) as ss:
                        known_profiles.append(profile(ss, r["ids"], known))
            known_costs = {i: statistics.median([p[i] for p in known_profiles]) for i in range(H+1)}
            arms += [("known_logit_gate", known, fit_controller(cal, known, b, known_costs, geometry=False), True),
                     ("known_bpd_gate", known, fit_controller(cal, known, b, known_costs), True),
                     ("known_rlt", known, fit_controller(cal, known, b, known_costs, bellman=True), True)]
            rng = random.Random(1401)
            for r in panel:
                if r["split"] != "test":
                    continue
                prompt = r["ids"]
                ref, _ = ordinary_greedy(model, pool, word, prompt, a.steps)
                if a.trained_fixture:
                    expected = cycle_ids(prompt[-1], a.steps+1)[1:]
                    competence.append(sum(x == y for x, y in zip(ref, expected, strict=True))/a.steps)
                for rep in range(a.repeats):
                    order = list(arms)
                    rng.shuffle(order)
                    for name, head, ctl, fused in order:
                        if name == "ordinary":
                            out, stat = ordinary_greedy(model, pool, word, prompt, a.steps)
                        elif name == "lookup":
                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as s:
                                out, stat = greedy_speculate(s, prompt, a.steps, block_size=H+1)
                        elif name in ("known_repeat_native", "known_only_native"):
                            # The cheap path does not tap frontiers or invoke Torch heads.
                            def draft(history, limit, fitted=head):
                                return token_draft(fitted, history, limit)

                            with TemporalSession(model, pool, len(prompt)+a.steps, word) as s:
                                out, stat = greedy_speculate(s, prompt, a.steps, block_size=H+1, draft=draft)
                        else:
                            with session(prompt) as s:
                                out, stat = decode(s, prompt, a.steps, head, b, ctl, fused)
                        rows.append({"root": r["root"], "arm": name, "repeat": rep,
                                     "parity": out == ref, "tokens": len(out), "stats": stat})
    finally:
        model.close()
    summary = {}
    for name, *_ in arms:
        cells = [r for r in rows if r["arm"] == name]
        tokens = sum(r["tokens"] for r in cells)
        elapsed = sum(r["stats"]["prefill_seconds"]+r["stats"]["decode_seconds"] for r in cells)
        decode_elapsed = sum(r["stats"]["decode_seconds"] for r in cells)
        summary[name] = {"parity": all(r["parity"] for r in cells), "runs": len(cells),
                         "tps": tokens/elapsed, "decode_tps": tokens/decode_elapsed,
                         "proposed": sum(r["stats"].get("proposed_guesses", 0) for r in cells),
                         "accepted": sum(r["stats"].get("accepted_guesses", 0) for r in cells)}
    for s in summary.values():
        s["speedup"] = s["tps"]/summary["ordinary"]["tps"] if s["parity"] else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump({"schema": "fg-x5.native.v2", "dtype": a.dtype, "sha256": a.sha256,
                   "fixture": not bool(a.checkpoint or a.packed_cache),
                   "training": training, "cycle_accuracy": statistics.mean(competence) if competence else None,
                   "panel_sha256": hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
                   "fit_roots": [r["root"] for r in panel if r["split"] == "fit"],
                   "cal_roots": [r["root"] for r in panel if r["split"] == "cal"],
                   "summary": summary, "rows": rows}, f, indent=2, allow_nan=False)
    print(json.dumps({"training": training, "cycle_accuracy": statistics.mean(competence) if competence else None,
                      "summary": summary}, indent=2))
    return 0 if all(s["parity"] for s in summary.values()) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--trained-fixture", action="store_true")
    p.add_argument("--packed-cache", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--prompts", type=Path)
    p.add_argument("--dtype", choices=("fp32", "bf16", "q8", "q4"), default="q4")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--min-free-mib", type=int, default=1024)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 8 <= a.steps <= 128 or not 1 <= a.rank <= 16 or not 1 <= a.repeats <= 5 or a.threads < 1:
        p.error("invalid budget")
    raise SystemExit(run(a))


if __name__ == "__main__":
    main()
