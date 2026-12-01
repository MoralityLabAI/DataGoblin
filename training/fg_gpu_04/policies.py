"""Phase E: FG-X6 controller GPU port + LDT policy distillation from actual GPU timing receipts.

Reuses the exact FG-X6 controller structure from PR #159 (86d67f70):
  - Incremental SuffixIndex (literal + overlapping periodic copy up to 31 guesses)
  - Train-only variable-length modal context table
  - Calibrated LongPolicy & OnlineLongPolicy (within-request survival updates, prior weight 8)

Distills an LDT policy choosing (draft_width, recurrent_depth, elastic_refinement)
directly from actual measured RTX 5080 timing receipts and counterfactual acceptance tables.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from .adapters import ShallowDraftAdapter, draft_forward
from .engine import NativeGPUFloodgatesEngine, StaticKVCache

X6_LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 31)
X6_ORDERS = (1, 2, 3, 4, 6, 8)
LDT_WIDTHS = (0, 2, 4, 8, 16, 32)
LDT_FEATURES = (
    "pos_norm",
    "suffix_order",
    "run_len",
    "log1p_run",
    "logit_margin",
    "logit_entropy",
    "has_context_hit",
)


@dataclass(frozen=True)
class Candidate:
    source: str
    quality: int
    ids: tuple[int, ...]


class SuffixIndex:
    """Exact PR #159 (86d67f70) incremental causal suffix index over committed history."""

    def __init__(self, max_order: int = 16):
        self.max_order = max_order
        self.history: list[int] = []
        self.ends: dict[tuple[int, ...], tuple[int | None, int | None]] = {}

    def update(self, history: list[int]) -> None:
        if len(history) < len(self.history) or history[:len(self.history)] != self.history:
            raise ValueError("nonmonotonic committed history")
        for end in range(len(self.history) + 1, len(history) + 1):
            for k in range(2, min(self.max_order, end) + 1):
                key = tuple(history[end - k:end])
                latest, _ = self.ends.get(key, (None, None))
                self.ends[key] = (end, latest)
        self.history.extend(history[len(self.history):])

    def match(self, max_order: int | None = None) -> tuple[int, int | None]:
        n = len(self.history)
        for k in range(min(max_order or self.max_order, n), 1, -1):
            key = tuple(self.history[n - k:n])
            latest, previous = self.ends.get(key, (None, None))
            if latest == n and previous is not None:
                return k, previous
        return 0, None

    def candidates(self, limit: int) -> list[Candidate]:
        k, end = self.match()
        if end is None or limit <= 0:
            return []
        suffix = tuple(self.history[end:])
        literal = suffix[:limit]
        period = (suffix * math.ceil(limit / len(suffix)))[:limit]
        quality = 0 if k <= 3 else 1 if k <= 7 else 2
        result = [Candidate("copy", quality, literal)]
        if len(period) > len(literal):
            result.append(Candidate("periodic", quality, period))
        return result


def fit_context_table(records: list[tuple[str, list[int], list[int]]], max_guesses: int = 32) -> dict:
    """Fit-only variable-length modal prefix table (PR #159 FG-X6.2)."""
    counts: dict[tuple[int, ...], Counter] = defaultdict(Counter)
    for _, prompt, tokens in records:
        history = [*prompt, *tokens]
        for i in range(len(prompt), len(history) - 1):
            future = tuple(history[i + 1:i + 1 + max_guesses])
            for k in X6_ORDERS:
                if i + 1 >= k:
                    counts[tuple(history[i - k + 1:i + 1])][future] += 1
    result = {}
    for key, freq in counts.items():
        support = sum(freq.values())
        if support < 2:
            continue
        prefix: tuple[int, ...] = ()
        for j in range(max_guesses):
            next_c: Counter = Counter()
            for path, w in freq.items():
                if len(path) > j and path[:j] == prefix:
                    next_c[path[j]] += w
            if not next_c:
                break
            prefix = (*prefix, min(next_c, key=lambda t: (-next_c[t], t)))
        if prefix:
            result[key] = (prefix, support)
    return result


def context_candidates(table: dict, history: list[int], limit: int) -> list[Candidate]:
    out: list[Candidate] = []
    seen = set()
    for k in reversed(X6_ORDERS):
        val = table.get(tuple(history[-k:])) if len(history) >= k else None
        if val is None:
            continue
        path, support = val
        path = path[:limit]
        if path and path not in seen:
            seen.add(path)
            quality = int(k >= 4) + int(support >= 8)
            out.append(Candidate("context", quality, path))
        if len(out) >= 2:
            break
    return out


def _accepted_prefix(guesses: tuple[int, ...] | list[int], gold: list[int]) -> int:
    n = 0
    for x, y in zip(guesses, gold, strict=False):
        if x != y:
            break
        n += 1
    return n


def calibrate_x6(
    cal_records: list[tuple[str, list[int], list[int]]],
    context_table: dict,
) -> dict[tuple[str, int, int], tuple[int, int, int]]:
    """Calibration-only expected prefix progress table (exact FG-X6.2 rules)."""
    cells: dict[tuple[str, int, int], list] = defaultdict(lambda: [0, 0, set()])
    for root, prompt, tokens in cal_records:
        index = SuffixIndex()
        for i in range(len(tokens) - 1):
            history = [*prompt, *tokens[:i + 1]]
            gold = tokens[i + 1:i + 1 + 31]
            index.update(history)
            items = [*index.candidates(len(gold)), *context_candidates(context_table, history, len(gold))]
            for c in items:
                n = _accepted_prefix(c.ids, gold)
                for k in X6_LENGTHS:
                    if k > len(c.ids):
                        break
                    for q in (c.quality, -1):
                        row = cells[(c.source, q, k)]
                        row[0] += 1 + min(n, k)
                        row[1] += 1
                        row[2].add(root)
    return {k: (v[0], v[1], len(v[2])) for k, v in cells.items()}


class X6GPUController:
    """Port of FG-X6 OnlineLongPolicy onto the GPU verifier."""

    def __init__(
        self,
        context_table: dict,
        calibration: dict,
        verify_costs_ms: dict[int, float],
        *,
        online: bool = True,
    ):
        self.context_table = context_table
        self.calibration = calibration
        self.verify_costs_ms = verify_costs_ms
        self.online = online
        self.index = SuffixIndex()
        self.feedback: dict[tuple[str, int, int], list[int]] = {}
        self.pending = None
        self.sources: Counter = Counter()
        self.widths: Counter = Counter()

    def _cost(self, k: int) -> float:
        if k in self.verify_costs_ms:
            return self.verify_costs_ms[k]
        ks = sorted(self.verify_costs_ms)
        if k <= ks[0]:
            return self.verify_costs_ms[ks[0]]
        if k >= ks[-1]:
            return self.verify_costs_ms[ks[-1]]
        lo = max(x for x in ks if x <= k)
        hi = min(x for x in ks if x >= k)
        c0, c1 = self.verify_costs_ms[lo], self.verify_costs_ms[hi]
        return c0 + (c1 - c0) * (k - lo) / max(hi - lo, 1)

    def _observe(self, history: list[int]) -> None:
        if not self.online or self.pending is None:
            return
        pos, item, guesses = self.pending
        actual = history[pos:pos + len(guesses)]
        n = _accepted_prefix(guesses, actual)
        if n == len(actual) and len(actual) < len(guesses):
            return
        for k in X6_LENGTHS:
            if k > len(guesses):
                break
            row = self.feedback.setdefault((item.source, item.quality, k), [0, 0])
            row[0] += 1 + min(n, k)
            row[1] += 1
        self.pending = None

    def make_proposer(self, device: torch.device):
        self.index = SuffixIndex()
        self.feedback = {}
        self.pending = None

        def propose(host_hist, rem, _cache, _last_tok, _margin, _entropy):
            hist = host_hist[0]
            self._observe(hist)
            self.index.update(hist)
            limit = min(rem, 31)
            if limit <= 0:
                return 0, None
            items = [*self.index.candidates(limit), *context_candidates(self.context_table, hist, limit)]
            best = (1.0 / self._cost(0)) * 1.02
            chosen = None
            guesses: tuple[int, ...] = ()
            for item in items:
                for k in X6_LENGTHS:
                    if k > len(item.ids):
                        break
                    row = self.calibration.get((item.source, item.quality, k))
                    if row is None or row[1] < 4 or row[2] < 2:
                        row = self.calibration.get((item.source, -1, k))
                    if row is None or row[1] < 4 or row[2] < 2:
                        continue
                    total, n, _ = row
                    prior = (total + 4.0) / (n + 4.0)
                    prog, cnt = self.feedback.get((item.source, item.quality, k), (0, 0))
                    mean = (8.0 * prior + prog) / (8.0 + cnt) if self.online else prior
                    score = mean / self._cost(k)
                    if score > best:
                        best, chosen, guesses = score, item, item.ids[:k]
            self.sources["serial" if chosen is None else chosen.source] += 1
            self.widths[len(guesses)] += 1
            if not guesses:
                return 0, None
            if self.online:
                self.pending = (len(hist), chosen, guesses)
            return len(guesses), torch.tensor([list(guesses)], device=device, dtype=torch.long)

        return propose


def _trailing_run(hist: list[int]) -> int:
    run = 1
    while run < len(hist) and hist[-1 - run] == hist[-1]:
        run += 1
    return run


@dataclass
class LDTAction:
    name: str
    width: int
    depth: int       # 0 = suffix/context, 4 = shallow adapter
    elastic: int     # 0 = standard verify, 1 = elastic fallback / serial burst
    cost_ms: float


class DistilledLDTPolicy:
    """Distilled GPU-timing-aware LDT policy choosing (width, depth, elastic)."""

    def __init__(self, actions: list[LDTAction], mean: list[float], std: list[float],
                 weight: list[list[float]], bias: list[float], l2: float):
        self.actions = actions
        self.mean = mean
        self.std = std
        self.weight = weight
        self.bias = bias
        self.l2 = l2

    def choose(self, feats: list[float]) -> LDTAction:
        x = [(f - m) / s for f, m, s in zip(feats, self.mean, self.std, strict=True)]
        scores = [b + sum(xi * self.weight[i][a] for i, xi in enumerate(x)) for a, b in enumerate(self.bias)]
        return self.actions[scores.index(max(scores))]

    def to_receipt(self) -> dict:
        return {
            "features": list(LDT_FEATURES),
            "actions": [
                {"name": a.name, "width": a.width, "depth": a.depth, "elastic": a.elastic,
                 "cost_ms": round(a.cost_ms, 4)}
                for a in self.actions
            ],
            "selected_l2": self.l2,
            "mean": [round(x, 6) for x in self.mean],
            "std": [round(x, 6) for x in self.std],
            "bias": [round(x, 6) for x in self.bias],
        }


def distill_ldt_policy(
    fit_trajectories: list[dict],
    cal_trajectories: list[dict],
    context_table: dict,
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter | None,
    verify_ms: dict[int, float],
    draft_ms: dict[int, float],
) -> tuple[DistilledLDTPolicy, dict]:
    """Distill LDT policy on actual GPU timing receipts (verify_ms + draft_ms)."""
    def v_cost(w: int) -> float:
        if w in verify_ms:
            return verify_ms[w]
        ks = sorted(verify_ms)
        lo = max((x for x in ks if x <= w), default=ks[0])
        hi = min((x for x in ks if x >= w), default=ks[-1])
        if lo == hi:
            return verify_ms[lo]
        return verify_ms[lo] + (verify_ms[hi] - verify_ms[lo]) * (w - lo) / (hi - lo)

    actions = [
        LDTAction("serial_elastic", 0, 0, 1, v_cost(0)),
        LDTAction("suffix_w2", 2, 0, 0, v_cost(2) + 0.05),
        LDTAction("suffix_w4", 4, 0, 0, v_cost(4) + 0.05),
        LDTAction("suffix_w8", 8, 0, 0, v_cost(8) + 0.06),
        LDTAction("suffix_w16", 16, 0, 0, v_cost(16) + 0.08),
        LDTAction("suffix_w32", 32, 0, 0, v_cost(32) + 0.10),
    ]
    if adapter is not None:
        for w in (2, 4, 8):
            actions.append(LDTAction(f"shallow_d4_w{w}", w, 4, 0, v_cost(w) + draft_ms.get(w, 1.5)))

    def collect_rows(trajs: list[dict]) -> tuple[list[list[float]], list[list[float]]]:
        feats_list, util_list = [], []
        for tr in trajs:
            seq = tr["full_ids"]
            plen = tr["prompt_len"]
            margins = tr["margins"]
            entropies = tr["entropies"]
            idx = SuffixIndex()
            for pos_i in range(len(seq) - plen - 1):
                cut = plen + pos_i
                hist = seq[:cut]
                idx.update(hist)
                m_order, _ = idx.match()
                scands = idx.candidates(32)
                ccands = context_candidates(context_table, hist, 32)
                best_seq = scands[-1].ids if scands else (ccands[0].ids if ccands else (hist[-1],) * 32)
                gold = seq[cut:cut + 32]
                suf_acc = _accepted_prefix(best_seq, gold)
                ad_acc = 0
                if adapter is not None and pos_i % 2 == 0 and len(gold) >= 8:
                    anc = torch.tensor([[seq[cut - 1]]], device=engine.device, dtype=torch.long)
                    with torch.inference_mode():
                        z = draft_forward(engine, anc, tr["cache"], cut - 1, adapter, 8)
                    ad_acc = _accepted_prefix(z[0].argmax(dim=-1).tolist(), gold[:8])

                feats = [
                    float(pos_i) / 64.0,
                    float(m_order),
                    float(_trailing_run(hist)),
                    math.log1p(_trailing_run(hist)),
                    float(margins[pos_i]),
                    float(entropies[pos_i]),
                    1.0 if ccands else 0.0,
                ]
                utils = []
                for act in actions:
                    if act.width == 0:
                        em = 1.0
                    elif act.depth == 0:
                        em = 1.0 + min(suf_acc, act.width)
                    else:
                        em = 1.0 + min(ad_acc, act.width)
                    utils.append(em / act.cost_ms)
                feats_list.append(feats)
                util_list.append(utils)
        return feats_list, util_list

    xf, uf = collect_rows(fit_trajectories)
    xc, uc = collect_rows(cal_trajectories)
    x_fit = torch.tensor(xf, dtype=torch.float64)
    u_fit = torch.tensor(uf, dtype=torch.float64)
    x_cal = torch.tensor(xc, dtype=torch.float64)
    u_cal = torch.tensor(uc, dtype=torch.float64)

    mean = x_fit.mean(0)
    std = x_fit.std(0, unbiased=False).clamp_min(1e-6)
    xn_fit = (x_fit - mean) / std
    xn_cal = (x_cal - mean) / std
    scale = u_fit.mean().clamp_min(1e-12)

    best_pol = None
    best_cal_score = -1.0
    cal_grid = {}
    for l2 in (0.0, 1e-3, 1e-2, 1e-1):
        torch.manual_seed(0)
        w_p = torch.zeros((xn_fit.shape[1], len(actions)), dtype=torch.float64, requires_grad=True)
        b_p = torch.zeros((len(actions),), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([w_p, b_p], lr=0.05)
        for _ in range(400):
            opt.zero_grad()
            probs = torch.softmax(xn_fit @ w_p + b_p, dim=-1)
            loss = -(probs * u_fit).sum(dim=-1).mean() / scale + l2 * (w_p * w_p).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            picks = (xn_cal @ w_p + b_p).argmax(dim=-1)
            cal_u = float(u_cal.gather(1, picks[:, None]).mean().item())
        cal_grid[str(l2)] = round(cal_u, 6)
        if cal_u > best_cal_score:
            best_cal_score = cal_u
            best_pol = DistilledLDTPolicy(
                actions, mean.tolist(), std.tolist(), w_p.detach().tolist(), b_p.detach().tolist(), l2
            )

    assert best_pol is not None
    # Compute offline cal summaries: LDT vs best fixed action vs oracle
    cal_fixed = {a.name: round(float(u_cal[:, i].mean().item()), 6) for i, a in enumerate(actions)}
    cal_oracle = round(float(u_cal.max(dim=-1).values.mean().item()), 6)
    summary = {
        "fit_rows": len(xf),
        "cal_rows": len(xc),
        "cal_utility_by_l2": cal_grid,
        "cal_ldt_tok_per_ms": round(best_cal_score, 6),
        "cal_fixed_tok_per_ms": cal_fixed,
        "cal_oracle_tok_per_ms": cal_oracle,
        "policy": best_pol.to_receipt(),
    }
    return best_pol, summary


def make_ldt_proposer(
    policy: DistilledLDTPolicy,
    context_table: dict,
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter | None,
    action_counter: Counter,
):
    """Build live GPU decode proposer from the distilled LDT policy."""
    index = SuffixIndex()
    step_count = [0]

    def propose(host_hist, rem, cache: StaticKVCache, last_tok: torch.Tensor, margin: float, entropy: float):
        hist = host_hist[0]
        index.update(hist)
        m_order, _ = index.match()
        ccands = context_candidates(context_table, hist, min(rem, 32))
        feats = [
            float(step_count[0]) / 64.0,
            float(m_order),
            float(_trailing_run(hist)),
            math.log1p(_trailing_run(hist)),
            float(margin),
            float(entropy),
            1.0 if ccands else 0.0,
        ]
        step_count[0] += 1
        act = policy.choose(feats)
        action_counter[act.name] += 1
        w = min(act.width, rem)
        if w <= 0:
            return 0, None
        if act.depth == 4 and adapter is not None:
            z = draft_forward(engine, last_tok, cache, cache.length, adapter, w)
            return w, z.argmax(dim=-1)
        scands = index.candidates(w)
        if scands:
            ids = list(scands[-1].ids[:w])
        elif ccands:
            ids = list(ccands[0].ids[:w])
        else:
            ids = [hist[-1]] * w
        if len(ids) < w:
            ids = (ids + [ids[-1]] * w)[:w]
        return w, torch.tensor([ids], device=engine.device, dtype=torch.long)

    return propose
