"""FG-X6: prefix-safe long causal proposals and frozen-teacher continuation adapters."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch
from torch import nn

MAX_GUESSES = 31
LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 31)
ORDERS = (1, 2, 3, 4, 6, 8)
ADAPTER_H = 8
HISTORY = 8


@dataclass(frozen=True)
class Candidate:
    source: str
    quality: int
    ids: tuple[int, ...]


class SuffixIndex:
    """Incremental index over committed history plus the known next token only."""

    def __init__(self, max_order=16):
        self.max_order = max_order
        self.history = []
        self.ends = {}

    def update(self, history):
        if len(history) < len(self.history) or history[:len(self.history)] != self.history:
            raise ValueError("nonmonotonic committed history")
        for end in range(len(self.history)+1, len(history)+1):
            for k in range(2, min(self.max_order, end)+1):
                key = tuple(history[end-k:end])
                latest, _ = self.ends.get(key, (None, None))
                self.ends[key] = (end, latest)
        self.history.extend(history[len(self.history):])

    def match(self, max_order=None):
        n = len(self.history)
        for k in range(min(max_order or self.max_order, n), 1, -1):
            key = tuple(self.history[n-k:n])
            latest, previous = self.ends.get(key, (None, None))
            if latest == n and previous is not None:
                return k, previous
        return 0, None

    def candidates(self, limit):
        k, end = self.match()
        if end is None or not limit:
            return []
        suffix = tuple(self.history[end:])
        literal = suffix[:limit]
        period = (suffix * math.ceil(limit/len(suffix)))[:limit]
        quality = 0 if k <= 3 else 1 if k <= 7 else 2
        result = [Candidate("copy", quality, literal)]
        if len(period) > len(literal):
            result.append(Candidate("periodic", quality, period))
        return result


def fit_context(records):
    """Train-only variable-length modal prefix paths; short tails are censored."""
    counts = defaultdict(Counter)
    for _, prompt, tokens in records:
        history = [*prompt, *tokens]
        for i in range(len(prompt), len(history)-1):
            future = tuple(history[i+1:i+1+MAX_GUESSES])
            for k in ORDERS:
                if i+1 >= k:
                    counts[tuple(history[i-k+1:i+1])][future] += 1
    result = {}
    for key, freq in counts.items():
        prefix = ()
        support = sum(freq.values())
        if support < 2:
            continue
        for j in range(MAX_GUESSES):
            next_counts = Counter()
            for path, weight in freq.items():
                if len(path) > j and path[:j] == prefix:
                    next_counts[path[j]] += weight
            if not next_counts:
                break
            prefix = (*prefix, min(next_counts, key=lambda t: (-next_counts[t], t)))
        if prefix:
            result[key] = (prefix, support)
    return result


def contextual(table, history, limit):
    candidates = []
    seen = set()
    for k in reversed(ORDERS):
        value = table.get(tuple(history[-k:])) if len(history) >= k else None
        if value is None:
            continue
        path, support = value
        path = path[:limit]
        if path and path not in seen:
            seen.add(path)
            quality = int(k >= 4)+int(support >= 8)
            candidates.append(Candidate("context", quality, path))
        if len(candidates) >= 2:
            break
    return candidates


def accepted(guesses, target):
    n = 0
    for x, y in zip(guesses, target, strict=False):
        if x != y:
            break
        n += 1
    return n


class ContinuationAdapter(nn.Module):
    """Fit-only learned token context and optional low-rank frontier residual."""

    def __init__(self, input_vocab, output_vocab, state_dim=0, rank=32):
        super().__init__()
        self.embedding = nn.Embedding(input_vocab, 16)
        self.state_dim = state_dim
        self.state_proj = nn.Linear(state_dim, rank) if state_dim else None
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_scale", torch.ones(state_dim))
        self.net = nn.Sequential(
            nn.Linear(HISTORY*16 + (rank if state_dim else 0), 96),
            nn.GELU(),
            nn.Linear(96, ADAPTER_H*output_vocab),
        )
        self.output_vocab = output_vocab

    def forward(self, context, state=None):
        z = self.embedding(context).flatten(1)
        if self.state_proj is not None:
            x = (state-self.state_mean)/self.state_scale
            z = torch.cat((z, self.state_proj(x)), dim=1)
        return self.net(z).reshape(-1, ADAPTER_H, self.output_vocab)


def encode_history(mapping, history):
    tail = [mapping.get(t, 0) for t in history[-HISTORY:]]
    return [0]*(HISTORY-len(tail))+tail


@dataclass
class FittedAdapter:
    model: ContinuationAdapter
    token_map: dict
    output_ids: list
    receipt: dict

    @torch.inference_mode()
    def candidate(self, history, limit, state=None):
        if limit <= 0:
            return None
        x = torch.tensor([encode_history(self.token_map, history)], dtype=torch.long)
        z = state.float().reshape(1, -1) if state is not None else None
        logits = self.model(x, z)[0]
        probs = logits.softmax(-1)
        confidence, idx = probs.max(-1)
        out = []
        for t in idx[:min(limit, ADAPTER_H)].tolist():
            if t == len(self.output_ids):
                break
            out.append(self.output_ids[t])
        if not out:
            return None
        quality = min(3, int(float(confidence[0])*4))
        return Candidate("frontier" if self.model.state_dim else "adapter", quality, tuple(out))


def fit_adapter(records, *, states=None, updates=160, seed=361):
    """AdamW CE fit on frozen target trajectories; no calibration/test labels."""
    if updates < 1:
        raise ValueError("positive adapter updates required")
    count = Counter(t for _, prompt, tokens in records for t in [*prompt, *tokens])
    token_map = {t: i+1 for i, (t, _) in enumerate(count.most_common(1024))}
    outputs = Counter(t for _, _, tokens in records for t in tokens)
    output_ids = [t for t, _ in outputs.most_common(512)]
    output_map = {t: i for i, t in enumerate(output_ids)}
    xs, ys, zs = [], [], []
    for root, prompt, tokens in records:
        for i in range(len(tokens)-1):
            xs.append(encode_history(token_map, [*prompt, *tokens[:i+1]]))
            y = [output_map.get(t, len(output_ids)) for t in tokens[i+1:i+1+ADAPTER_H]]
            ys.append(y+[-100]*(ADAPTER_H-len(y)))
            if states is not None:
                if len(states[root]) != len(tokens):
                    raise ValueError("frontier/teacher alignment")
                zs.append(states[root][i].float())
    if not xs:
        raise ValueError("no fit labels")
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    z = torch.stack(zs) if states is not None else None
    torch.manual_seed(seed)
    model = ContinuationAdapter(len(token_map)+1, len(output_ids)+1, 0 if z is None else z.shape[1])
    if z is not None:
        model.state_mean.copy_(z.mean(0))
        model.state_scale.copy_(z.std(0, unbiased=False).clamp_min(1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed+1)
    losses = []
    for _ in range(updates):
        ids = torch.randint(len(x), (min(96, len(x)),), generator=rng)
        logits = model(x[ids], None if z is None else z[ids])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), y[ids].flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        losses.append(float(loss.detach()))
    if not all(math.isfinite(v) for v in losses):
        raise FloatingPointError("nonfinite adapter training")
    model.eval().requires_grad_(False)
    receipt = {"updates": updates, "fit_rows": len(x), "first_loss": losses[0], "last_loss": losses[-1],
               "state_dim": model.state_dim, "input_vocab": len(token_map), "output_vocab": len(output_ids),
               "params": sum(p.numel() for p in model.parameters())}
    return FittedAdapter(model, token_map, output_ids, receipt)


def candidates(table, index, history, limit, adapter=None, state=None, *, only_adapter=False):
    if only_adapter:
        out = []
    else:
        index.update(history)
        out = [*index.candidates(limit), *contextual(table, history, limit)]
    if adapter is not None:
        proposal = adapter.candidate(history, limit, state)
        if proposal is not None:
            out.append(proposal)
    return out


def calibrate_candidates(records, table, adapter=None, states=None, *, only_adapter=False):
    """Calibration positions are charged once per candidate prefix with full label support."""
    cells = defaultdict(lambda: [0, 0, set()])
    for root, prompt, tokens in records:
        index = SuffixIndex()
        for i in range(len(tokens)-1):
            history = [*prompt, *tokens[:i+1]]
            gold = tokens[i+1:i+1+MAX_GUESSES]
            state = None if states is None else states[root][i]
            for c in candidates(table, index, history, len(gold), adapter, state, only_adapter=only_adapter):
                n = accepted(c.ids, gold)
                for k in LENGTHS:
                    if k > len(c.ids):
                        break
                    for quality in (c.quality, -1):
                        row = cells[c.source, quality, k]
                        row[0] += 1+min(n, k)
                        row[1] += 1
                        row[2].add(root)
    return {k: (v[0], v[1], len(v[2])) for k, v in cells.items()}


def choose_candidate(items, calibration, costs, *, overhead=0., margin=1.02):
    """Use calibration-only expected prefix progress, including zero proposal fallback."""
    best = 1/costs[0]*margin
    choice = ()
    source = "serial"
    for item in items:
        for k in LENGTHS:
            if k > len(item.ids):
                break
            row = calibration.get((item.source, item.quality, k))
            if row is None or row[1] < 4 or row[2] < 2:
                row = calibration.get((item.source, -1, k))
            if row is None or row[1] < 4 or row[2] < 2:
                continue
            total, n, _ = row
            score = ((total+4)/(n+4))/(costs[k]+overhead)
            if score > best:
                best = score
                choice = item.ids[:k]
                source = item.source
    return list(choice), source


class LongPolicy:
    def __init__(self, table, calibration, costs, *, adapter=None, only_adapter=False, overhead=0.):
        self.table, self.calibration, self.costs = table, calibration, costs
        self.adapter, self.only_adapter, self.overhead = adapter, only_adapter, overhead
        self.index = SuffixIndex()
        self.sources = Counter()
        self.lengths = Counter()

    def propose(self, history, limit, state=None):
        items = candidates(self.table, self.index, history, limit, self.adapter, state,
                           only_adapter=self.only_adapter)
        ids, source = choose_candidate(items, self.calibration, self.costs, overhead=self.overhead)
        self.sources[source] += 1
        self.lengths[len(ids)] += 1
        return ids

    def __call__(self, history, limit):
        return self.propose(history, limit)


class FixedAdapterPolicy:
    """Ungated control, charging the exact same adapter and target interface."""

    def __init__(self, adapter, max_guesses=8):
        self.adapter = adapter
        self.max_guesses = max_guesses
        self.sources = Counter()
        self.lengths = Counter()

    def propose(self, history, limit, state=None):
        candidate = self.adapter.candidate(history, min(limit, self.max_guesses), state)
        ids = [] if candidate is None else list(candidate.ids)
        self.sources["serial" if candidate is None else candidate.source] += 1
        self.lengths[len(ids)] += 1
        return ids

    def __call__(self, history, limit):
        return self.propose(history, limit)


class OnlineLongPolicy(LongPolicy):
    """Within-request survival adjustment, based exclusively on verified history.

    The frozen calibration prior has weight eight. Each selected proposal
    supplies one observation for each attempted length; no unattempted suffix
    or rejected token is ever recycled as if accepted.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback = {}
        self.pending = None
        self.observations = 0
        self.observed_accepted = 0
        self.observed_proposed = 0

    def observe(self, history):
        if self.pending is None:
            return
        pos, item, guesses = self.pending
        actual = history[pos:pos+len(guesses)]
        n = accepted(guesses, actual)
        # A visible mismatch determines the rejected tail; an incomplete
        # matching prefix needs more evidence.
        if n == len(actual) and len(actual) < len(guesses):
            return
        for k in LENGTHS:
            if k > len(guesses):
                break
            key = (item.source, item.quality, k)
            row = self.feedback.setdefault(key, [0, 0])
            row[0] += 1+min(n, k)
            row[1] += 1
        self.observations += 1
        self.observed_accepted += n
        self.observed_proposed += len(guesses)
        self.pending = None

    def propose(self, history, limit, state=None):
        self.observe(history)
        if self.pending is not None:
            raise RuntimeError("previous proposal feedback unresolved")
        items = candidates(self.table, self.index, history, limit, self.adapter, state,
                           only_adapter=self.only_adapter)
        best = 1/self.costs[0]*1.02
        chosen = None
        guesses = ()
        for item in items:
            for k in LENGTHS:
                if k > len(item.ids):
                    break
                row = self.calibration.get((item.source, item.quality, k))
                if row is None or row[1] < 4 or row[2] < 2:
                    row = self.calibration.get((item.source, -1, k))
                if row is None or row[1] < 4 or row[2] < 2:
                    continue
                total, n, _ = row
                prior = (total+4)/(n+4)
                progress, count = self.feedback.get((item.source, item.quality, k), (0, 0))
                mean = (8*prior+progress)/(8+count)
                score = mean/(self.costs[k]+self.overhead)
                if score > best:
                    best, chosen, guesses = score, item, item.ids[:k]
        self.sources["serial" if chosen is None else chosen.source] += 1
        self.lengths[len(guesses)] += 1
        if chosen is not None:
            self.pending = (len(history), chosen, guesses)
        return list(guesses)
