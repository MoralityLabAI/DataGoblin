"""FG-X5.7: compact frontier-conditioned accepted-prefix reranking.

All candidate banks, projections and regressors fit on fit roots. Cal roots
choose the speculation threshold. The target remains unchanged.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .fg_x5_prefix import LENGTHS, ORDERS, H, accepted, prefix_counts
from .speculation import lookup_draft

HASH_DIM = 12
MODES = ("context", "supervised", "pca", "random", "shuffled_basis")
THRESHOLDS = (1.0, 1.1, 1.25, 1.5, math.inf)


@dataclass(frozen=True)
class Candidate:
    path: tuple[int, ...]
    order: int
    prior: float
    support: int


def fit_bank(records, top=3):
    """Store top coherent empirical prefix paths for every supported length."""
    counts = defaultdict(Counter)
    for prompt, out, _ in records:
        seq = [*prompt, *out]
        for i in range(len(prompt), len(seq)-H):
            future = tuple(seq[i+1:i+1+H])
            for order in ORDERS:
                if i+1 >= order:
                    counts[tuple(seq[i-order+1:i+1])][future] += 1
    bank = {}
    for key, freq in counts.items():
        support = sum(freq.values())
        if support < 2:
            continue
        pc = prefix_counts(freq, H)
        bank[key] = {}
        for length in LENGTHS:
            paths = [
                (sum(pc[p[:j]] for j in range(1, length+1)), p)
                for p in pc if len(p) == length
            ]
            paths.sort(key=lambda p: (-p[0], p[1]))
            bank[key][length] = tuple(
                Candidate(p, len(key), score/support/length, support) for score, p in paths[:top]
            )
    return bank


def candidates(bank, history, limit):
    """Deduplicate paths; prefer the longest supported conditioning context."""
    seen = set()
    out = []
    for order in range(min(4, len(history)), 0, -1):
        row = bank.get(tuple(history[-order:]), {})
        for length in LENGTHS:
            if length <= limit:
                for c in row.get(length, ()):
                    if c.path not in seen:
                        seen.add(c.path)
                        out.append(c)
    lookup = tuple(lookup_draft(history, limit))
    for length in LENGTHS:
        if length <= len(lookup) and lookup[:length] not in seen:
            out.append(Candidate(lookup[:length], 0, 0.0, 0))
    return out


def path_code(path):
    """Deterministic bounded positional hashing; collision is intentional."""
    code = np.zeros(HASH_DIM, dtype=np.float64)
    for j, tok in enumerate(path):
        code[(int(tok)*131 + j*17) % HASH_DIM] += 1/math.sqrt(len(path))
    return code


def base_features(c, known):
    size = len(c.path)
    source = np.eye(5)[c.order]
    length = np.eye(4)[LENGTHS.index(size)]
    code = path_code(c.path)
    known_code = path_code((known,))
    return np.concatenate((
        source, length, [c.prior, math.log1p(c.support), size/H, float(c.path[0] == known)],
        code, known_code,
    ))


@dataclass
class Ranker:
    basis: np.ndarray | None
    center: np.ndarray | None
    scale: np.ndarray | None
    w: np.ndarray
    bias: float

    def features(self, cs, known, state):
        base = np.stack([base_features(c, known) for c in cs])
        if self.basis is None:
            return base
        if state is None:
            raise ValueError("frontier required")
        delta = np.asarray(state, dtype=np.float64)[len(state)//2:]
        z = (delta @ self.basis - self.center)/self.scale
        code = np.stack([path_code(c.path) for c in cs])
        interaction = (z[None, :, None]*code[:, None, :]).reshape(len(cs), -1)
        return np.concatenate((base, np.broadcast_to(z, (len(cs), len(z))), interaction), axis=1)

    def predict(self, cs, known, state):
        if not cs:
            return np.empty(0)
        pred = self.features(cs, known, state) @ self.w + self.bias
        return np.clip(pred, 0, [len(c.path) for c in cs])


def fit_affine(x, y, lam=1.0):
    xm, ym = x.mean(0), y.mean()
    xc = x-xm
    w = np.linalg.solve(xc.T @ xc + lam*np.eye(x.shape[1]), xc.T @ (y-ym))
    return w, float(ym-xm@w)


def fit_rankers(records, rank=4, seed=1401):
    """Cross-fit candidate banks by whole fit root; one final bank for deployment."""
    if len(records) < 2:
        raise ValueError("need multiple fit roots")
    rng = np.random.default_rng(seed)
    ds, ys, examples = [], [], []
    for i, (prompt, out, states) in enumerate(records):
        if len(states) != len(out):
            raise ValueError("misaligned trace")
        bank = fit_bank([r for j, r in enumerate(records) if i != j])
        for t in range(len(out)-H):
            state = states[t]
            future = tuple(out[t+1:t+1+H])
            ds.append(state[len(state)//2:])
            ys.append(path_code(future))
            cs = candidates(bank, [*prompt, *out[:t+1]], H)
            if cs:
                examples.append((cs, out[t], state, [accepted(c.path, future) for c in cs]))
    if not examples:
        raise ValueError("no supported fit candidates")
    d, y = np.asarray(ds, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    dc, yc = d-d.mean(0), y-y.mean(0)
    rank = min(rank, dc.shape[0], dc.shape[1], HASH_DIM)
    if rank < 1:
        raise ValueError("rank unavailable")
    random, _ = np.linalg.qr(rng.normal(size=(dc.shape[1], rank)))
    bases = {
        "context": None,
        "supervised": np.linalg.svd(dc.T @ yc, full_matrices=False)[0][:, :rank],
        "pca": np.linalg.svd(dc, full_matrices=False)[2][:rank].T,
        "random": random[:, :rank],
        "shuffled_basis": np.linalg.svd(dc.T @ yc[rng.permutation(len(yc))], full_matrices=False)[0][:, :rank],
    }
    rankers = {}
    labels = np.concatenate([np.asarray(ex[3]) for ex in examples])
    for mode, basis in bases.items():
        center = scale = None
        if basis is not None:
            z = d @ basis
            center, scale = z.mean(0), z.std(0).clip(1e-6)
        scorer = Ranker(basis, center, scale, np.empty(0), 0.0)
        x = np.concatenate([scorer.features(cs, known, state) for cs, known, state, _ in examples])
        scorer.w, scorer.bias = fit_affine(x, labels)
        rankers[mode] = scorer
    return fit_bank(records), rankers, rank, len(labels)


def choose_scored(bank, ranker, history, limit, state, costs, threshold):
    """Return the frozen proposal and its predicted accepted-guess count."""
    if limit < 1 or math.isinf(threshold):
        return (), "serial", 0.0
    cs = candidates(bank, history, limit)
    if not cs:
        return (), "serial", 0.0
    preds = ranker.predict(cs, history[-1], state)
    ratios = [(1+p)/costs[len(c.path)] for p, c in zip(preds, cs, strict=True)]
    best = max(range(len(cs)), key=ratios.__getitem__)
    if ratios[best] <= threshold/costs[0]:
        return (), "serial", 0.0
    c = cs[best]
    return c.path, f"ctx{c.order}:{len(c.path)}", float(preds[best])


def choose(bank, ranker, history, limit, state, costs, threshold):
    path, source, _ = choose_scored(bank, ranker, history, limit, state, costs, threshold)
    return path, source


def select_threshold(bank, ranker, records, costs):
    """Calibrate on complete greedy traces, not test labels.

    Replay accepted prefix advancement and charge the tapped verifier tariff
    plus measured proposal call time. Calibration is a proxy for runtime.
    """
    rows = []
    for threshold in THRESHOLDS:
        elapsed = 0.0
        proposed = matched = rounds = 0
        for prompt, out, states in records:
            i = 0
            while i < len(out)-1:
                limit = min(H, len(out)-i-2)
                t = time.perf_counter()
                path, _ = choose(bank, ranker, [*prompt, *out[:i+1]], limit, states[i], costs, threshold)
                elapsed += time.perf_counter()-t + costs[len(path)]
                count = accepted(path, out[i+1:])
                proposed += len(path)
                matched += count
                rounds += 1
                i += 1+count
        rows.append({
            "threshold": None if math.isinf(threshold) else threshold,
            "estimated_seconds": elapsed, "proposed": proposed, "accepted": matched, "rounds": rounds,
        })
    best = min(rows, key=lambda r: (r["estimated_seconds"], r["proposed"]))
    return math.inf if best["threshold"] is None else best["threshold"], rows


def collect_frontier(session, prompt, steps):
    """Capture one greedy path with the existing tapped native session."""
    z, state = session.prefill(prompt)
    states, tokens = [], []
    for i in range(steps):
        token = int(z.argmax())
        states.append(state.numpy().copy())
        tokens.append(token)
        if i+1 < steps:
            logits, xs = session.frontier([token])
            z, state = logits[-1], xs[-1]
    return list(prompt), tokens, np.stack(states)


def profile_tapped(session_factory, records):
    """Measure actual tapped suffix+rollback tariff on calibration roots."""
    samples = defaultdict(list)
    for prompt, out, _ in records:
        with session_factory(len(prompt)+H+1) as session:
            session.prefill(prompt)
            for k in (0, 4, 1, 8, 2, 2, 8, 1, 4, 0):
                start = time.perf_counter()
                session.frontier(out[:k+1])
                session.rewind(len(prompt))
                samples[k].append(time.perf_counter()-start)
    return {k: statistics.median(v) for k, v in samples.items()}


def decode(session, prompt, steps, bank, ranker, costs, threshold):
    """Only accepted frontier rows survive a verification round."""
    start = time.perf_counter()
    z, state = session.prefill(prompt)
    prefill = time.perf_counter()-start
    start = time.perf_counter()
    out, sources = [], Counter()
    proposed = matched = rounds = target_rows = 0
    draft_s = 0.0
    while len(out) < steps:
        token = int(z.argmax())
        if len(out)+1 == steps:
            out.append(token)
            break
        limit = min(H, steps-len(out)-2)
        t = time.perf_counter()
        path, source = choose(
            bank, ranker, [*prompt, *out, token], limit, state.numpy(), costs, threshold,
        )
        draft_s += time.perf_counter()-t
        sources[source] += 1
        block = [token, *path]
        old = session.length
        logits, xs = session.frontier(block)
        n = 1+accepted(path, logits[:-1].argmax(-1).tolist())
        if n < len(block):
            session.rewind(old+n)
        out.extend(block[:n])
        z, state = logits[n-1], xs[n-1]
        proposed += len(path)
        matched += n-1
        rounds += 1
        target_rows += len(block)
    return out, {
        "prefill_seconds": prefill, "decode_seconds": time.perf_counter()-start,
        "draft_seconds": draft_s, "proposed_guesses": proposed, "accepted_guesses": matched,
        "rounds": rounds, "target_rows": target_rows,
    }, sources
