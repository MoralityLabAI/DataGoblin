"""AFG-05: learned draft-depth router and cost-aware drafter objective on the frozen native decoder.

Three parts share one cost model measured by AFG-04 `L.call_costs`:

* an offline router study: a multinomial logistic router over arms (serial, suffix repetition and every
  trained or untrained drafter at draft length 1, 2 and 4) trained to maximize expected tokens per ms on the
  AFG-04 router dataset, with CAL-selected L2, fixed-arm and per-row-oracle baselines, and source-document
  cluster-bootstrap intervals on the dev split;
* `routed_decode`, exact greedy decoding that picks an arm every round from decode-time features;
* a cost-aware post-training objective (`cost_aware_loss`, `mixture_loss`, `fit_cost_aware`) whose
  acceptance term is the expected verified accepted length under teacher forcing on the target's own
  greedy streams.

The offline metric is per-round utility, sum of emitted tokens over sum of modeled per-round cost, and is
not a decoded speed. Decoded speed is only what `evaluate_routed` measures on a device.

Run `--fixture --out DIR` for the CPU fixture, `--audit-fixture DIR` to replay it and require identical
stable parts, `--offline --router-dataset PATH --report PATH --out DIR` to fit and evaluate the router
from a real AFG-04 cell A output without weights.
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
from collections import Counter
from pathlib import Path

import afg03_checkpoint as A
import afg04_depth as D
import afg04_lib as L
import native_cache as N
import torch
from torch.nn import functional as F

SCHEMA = "aleph.direct_a.afg05.v1"
SPLITS = ("train", "cal", "dev")
KS = (1, 2, 4)
L2_GRID = (0.0, 1e-3, 1e-2, 1e-1)
FEATURES = ("position", "prompt_length", "run_length", "log1p_run_length", "margin", "entropy")
ROUTER_STEPS = 500
ROUTER_LR = 0.05
METRIC = "offline per-round utility: sum emitted tokens / sum modeled per-round cost (not decoded speed)"
FIXTURE = dict(depths=[2, 6, 14], steps=4, lr=1e-3, max_new=8, threads=1, device="cpu", precision="fp32",
               wall_seconds=1800, cost_aware_steps=4, lam_ce=1.0, cost_reps=4, mode="deep")


def source_manifest():
    return {**D.source_manifest(), "afg05_router.py": N.file_sha(Path(__file__).resolve())}


def rounded(x, digits=9):
    """Recursively round floats so stable receipts do not carry last-bit noise."""
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    return x


# ---------------------------------------------------------------- cost model

def verify_ms(model, width):
    """Measured verifier median at this width, else linear interpolation (or extrapolation) between neighbours."""
    table = model["verify"]
    if width in table:
        return table[width]
    widths = sorted(table)
    if len(widths) < 2:
        raise ValueError("cost model needs at least two measured verify widths")
    lo = max((w for w in widths if w < width), default=None)
    hi = min((w for w in widths if w > width), default=None)
    if lo is None:
        lo, hi = widths[0], widths[1]
    elif hi is None:
        lo, hi = widths[-2], widths[-1]
    return max(0.0, table[lo]+(table[hi]-table[lo])*(width-lo)/(hi-lo))


def cost_model(call_costs):
    """Medians in ms from an AFG-04 `observations["call_costs"]` block."""
    verify = {int(k): float(v["median_ms"]) for k, v in call_costs["verify"].items()}
    draft = {k: float(v["median_ms"]) for k, v in call_costs["draft"].items()}
    names = []
    for key in draft:
        name, _, k = key.rpartition(":")
        if int(k) in KS and name not in names:
            names.append(name)
    drafters = [n for n in names if all(f"{n}:{k}" in draft for k in KS)]
    return {"verify": verify, "draft": draft, "drafters": drafters}


def build_arms(model, drafters):
    """Ordered arms with their per-round cost in ms: serial, repeat@k, then every drafter@k."""
    arms = [{"name": "serial", "kind": "serial", "k": 0, "drafter": None, "cost_ms": verify_ms(model, 1)}]
    for k in KS:
        arms.append({"name": f"repeat@{k}", "kind": "repeat", "k": k, "drafter": None,
                     "cost_ms": verify_ms(model, k+1)})
    for name in drafters:
        for k in KS:
            arms.append({"name": f"{name}@{k}", "kind": "draft", "k": k, "drafter": name,
                         "cost_ms": verify_ms(model, k+1)+model["draft"][f"{name}:{k}"]})
    if any(not a["cost_ms"] > 0 for a in arms):
        raise ValueError("arm cost must be positive")
    return arms


def nominal_call_costs(names):
    """Fixed synthetic costs so the fixture's stable parts do not depend on host timing."""
    return {"verify": {w: {"median_ms": ms} for w, ms in (("1", 10.), ("2", 11.), ("3", 12.), ("5", 14.))},
            "draft": {f"{n}:{k}": {"median_ms": 1.0+0.4*int(n.split(":")[0][1:])*(1+0.1*k)}
                      for n in names for k in KS}, "crop": None}


# ---------------------------------------------------------------- offline utility

def emitted_tokens(row, arm):
    """Tokens one round emits under this arm on this row.

    emitted = 1 + min(accepted_at_4, k). Acceptance is prefix-closed, so for k < 4 the dataset's k=4 draft
    (or k=4 repetition guess) restricted to its first k positions gives the acceptance. For a drafter this
    is an approximation: a k-position draft call attends to a different mask length than the k=4 call that
    produced the dataset.
    """
    if arm["kind"] == "serial":
        return 1
    accepted = row["repeat_accepted"] if arm["kind"] == "repeat" else row["accepted"][arm["drafter"]]
    return 1+min(accepted, arm["k"])


def row_features(r):
    return feature_vector(r["position"], r["prompt_length"], r["run_length"], r["margin"], r["entropy"])


def feature_vector(position, prompt_length, run_length, margin, entropy):
    return [float(position), float(prompt_length), float(run_length), math.log1p(run_length),
            float(margin), float(entropy)]


class Router:
    """Multinomial logistic router: softmax over arms of standardized features times weights plus bias."""

    def __init__(self, arm_names, mean, std, weight, bias):
        self.arm_names, self.mean, self.std, self.weight, self.bias = list(arm_names), mean, std, weight, bias

    def scores(self, feats):
        x = [(f-m)/s for f, m, s in zip(feats, self.mean, self.std, strict=True)]
        return [b+sum(xi*self.weight[i][a] for i, xi in enumerate(x)) for a, b in enumerate(self.bias)]

    def choose(self, feats):
        s = self.scores(feats)
        return s.index(max(s))

    def to_json(self):
        return {"arms": self.arm_names, "features": list(FEATURES), "mean": self.mean, "std": self.std,
                "weight": self.weight, "bias": self.bias}

    @classmethod
    def from_json(cls, obj):
        return cls(obj["arms"], obj["mean"], obj["std"], obj["weight"], obj["bias"])


class RoundRobinRouter:
    """Cycles through every arm; used to exercise every decode path under the parity check."""

    def __init__(self, arm_names):
        self.arm_names, self.count = list(arm_names), 0

    def choose(self, feats):
        self.count += 1
        return (self.count-1) % len(self.arm_names)


def train_router(x, u, l2, steps=ROUTER_STEPS, lr=ROUTER_LR):
    """Full-batch Adam on -mean_rows(sum_arm softmax(xW+b)*U/scale) + l2*||W||^2, float64 CPU, seed 0.

    x holds standardized features [n, F]; u holds per-arm utility (tokens per ms) [n, A].
    """
    torch.manual_seed(0)
    scale = u.mean().clamp_min(1e-12)
    w = torch.zeros(x.shape[1], u.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(u.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = -(torch.softmax(x@w+b, dim=1)*u).sum(1).mean()/scale+l2*(w*w).sum()
        loss.backward()
        opt.step()
    return w.detach(), b.detach(), float(loss.detach())


def rate(emitted, cost):
    return sum(emitted)/sum(cost)


def study_tables(rows, arms):
    """Per split: raw features, emitted tokens [n][A], groups."""
    out = {}
    for split in SPLITS:
        mine = [r for r in rows if r["split"] == split]
        out[split] = {"rows": mine, "feats": [row_features(r) for r in mine],
                      "emitted": [[emitted_tokens(r, a) for a in arms] for r in mine],
                      "groups": [r["group"] for r in mine]}
    return out


def routed_totals(router, table, costs):
    idx = [router.choose(f) for f in table["feats"]]
    return idx, [table["emitted"][i][a] for i, a in enumerate(idx)], [costs[a] for a in idx]


def offline_study(rows, call_costs, *, resamples=10000):
    """Train and evaluate the router on one cost model; every number is a deterministic function of the inputs."""
    model = cost_model(call_costs)
    drafters = [n for n in model["drafters"] if all(n in r["accepted"] for r in rows)]
    arms = build_arms(model, drafters)
    names, costs = [a["name"] for a in arms], [a["cost_ms"] for a in arms]
    tab = study_tables(rows, arms)
    if any(not tab[s]["rows"] for s in SPLITS):
        raise ValueError("router dataset needs train, cal and dev rows")
    xt = torch.tensor(tab["train"]["feats"], dtype=torch.float64)
    mean = xt.mean(0)
    std = xt.std(0, unbiased=False)
    std = torch.where(std < 1e-12, torch.ones_like(std), std)
    ut = torch.tensor(tab["train"]["emitted"], dtype=torch.float64)/torch.tensor(costs, dtype=torch.float64)
    fits, cal_rate = {}, {}
    for l2 in L2_GRID:
        w, b, loss = train_router((xt-mean)/std, ut, l2)
        router = Router(names, mean.tolist(), std.tolist(), w.tolist(), b.tolist())
        _, e, c = routed_totals(router, tab["cal"], costs)
        fits[l2], cal_rate[l2] = (router, loss), rate(e, c)
    selected = min(L2_GRID, key=lambda v: (-cal_rate[v], v))
    router, train_loss = fits[selected]

    def fixed_rate(split, a):
        return rate([e[a] for e in tab[split]["emitted"]], [costs[a]]*len(tab[split]["emitted"]))
    best = max(range(len(arms)), key=lambda a: (fixed_rate("cal", a), -a))

    def oracle(table):
        idx = [max(range(len(arms)), key=lambda a: (e[a]/costs[a], -a)) for e in table["emitted"]]
        return idx, [table["emitted"][i][a] for i, a in enumerate(idx)], [costs[a] for a in idx]
    cal = tab["cal"]
    cal_report = {"router": cal_rate[selected], "serial": fixed_rate("cal", 0), "best_fixed": fixed_rate("cal", best),
                  "oracle": rate(oracle(cal)[1], oracle(cal)[2])}
    dev = tab["dev"]
    r_idx, r_e, r_c = routed_totals(router, dev, costs)
    _, o_e, o_c = oracle(dev)
    units = {}
    for i, g in enumerate(dev["groups"]):
        u = units.setdefault(g, dict.fromkeys(("e", "c", "se", "sc", "fe", "fc", "oe", "oc"), 0.))
        u["e"] += r_e[i]
        u["c"] += r_c[i]
        u["se"] += dev["emitted"][i][0]
        u["sc"] += costs[0]
        u["fe"] += dev["emitted"][i][best]
        u["fc"] += costs[best]
        u["oe"] += o_e[i]
        u["oc"] += o_c[i]
    ci = {"router": L.cluster_bootstrap(units, L.ratio("e", "c"), resamples),
          "serial": L.cluster_bootstrap(units, L.ratio("se", "sc"), resamples),
          "best_fixed": L.cluster_bootstrap(units, L.ratio("fe", "fc"), resamples),
          "oracle": L.cluster_bootstrap(units, L.ratio("oe", "oc"), resamples),
          "router_over_serial": L.cluster_bootstrap(
              units, lambda xs: (sum(x["e"] for x in xs)/sum(x["c"] for x in xs))/(
                  sum(x["se"] for x in xs)/sum(x["sc"] for x in xs)), resamples),
          "router_over_best_fixed": L.cluster_bootstrap(
              units, lambda xs: (sum(x["e"] for x in xs)/sum(x["c"] for x in xs))/(
                  sum(x["fe"] for x in xs)/sum(x["fc"] for x in xs)), resamples)}
    share = Counter(names[a] for a in r_idx)
    result = {"metric": METRIC, "features": list(FEATURES), "arms": names,
              "arm_cost_ms": dict(zip(names, costs, strict=True)),
              "drafters": drafters, "rows": {s: len(tab[s]["rows"]) for s in SPLITS},
              "groups": {s: len(set(tab[s]["groups"])) for s in SPLITS},
              "l2_grid": list(L2_GRID), "cal_tokens_per_ms_by_l2": {str(v): cal_rate[v] for v in L2_GRID},
              "selected_l2": selected, "train_loss": train_loss, "best_fixed_arm_on_cal": names[best],
              "cal": cal_report, "dev": {"tokens_per_ms": ci, "arm_share": dict(sorted(share.items())),
                                         "fixed_arm_tokens_per_ms": {n: fixed_rate("dev", a)
                                                                    for a, n in enumerate(names)}},
              "router": router.to_json()}
    return rounded(result), router


# ---------------------------------------------------------------- online routed decoding

class Arm:
    def __init__(self, name, kind, k, policy=None):
        self.name, self.kind, self.k, self.policy = name, kind, k, policy


def online_arms(arm_names, policies):
    """Decode arms in router order; `policies` maps drafter name to its L.Policy."""
    out = []
    for name in arm_names:
        if name == "serial":
            out.append(Arm(name, "serial", 0))
            continue
        base, _, k = name.rpartition("@")
        if base == "repeat":
            out.append(Arm(name, "repeat", int(k)))
        else:
            out.append(Arm(name, "draft", int(k), policies[base]))
    return out


def run_length(tokens):
    run = 1
    while run < len(tokens) and tokens[-1-run] == tokens[-1]:
        run += 1
    return run


def logit_stats(row):
    top = torch.topk(row, 2).values
    logp = torch.log_softmax(row, -1)
    return float(top[0]-top[1]), float(-(logp.exp()*logp).sum())


@torch.no_grad()
def routed_decode(d, router, arms, w, n):
    """Greedy decode where every round the router picks serial, repetition or a drafter at depth k.

    Features use only decode-time state: tokens committed so far, and the verifier logits that predicted the
    newest committed token (prefill for round one, the previous verify or serial call afterwards).
    """
    if list(router.arm_names) != [a.name for a in arms]:
        raise ValueError("router arms differ from decode arms")
    tokens = list(w["ids"])
    prompt = len(tokens)
    z0, cache = d.append(tokens[:-1])
    newest = z0[0, -1]
    work = Counter()
    work["prefill_token_block_visits"] = (len(tokens)-1)*len(N.TARGET_WORD)
    work["peak_committed_kv_bytes"] = cache.bytes
    steps, choices = [], []
    limit = prompt+n
    while len(tokens) < limit:
        remaining = limit-len(tokens)
        margin, entropy = logit_stats(newest)
        arm = arms[router.choose(feature_vector(len(tokens)-prompt, prompt, run_length(tokens), margin, entropy))]
        choices.append(arm.name)
        draft_work = 0
        if arm.kind == "serial":
            z, cache = d.append([tokens[-1]], cache)
            emitted = [int(z[0, -1].argmax())]
            tokens.extend(emitted)
            newest = z[0, -1]
            r = {"draft": [], "accepted_prefix": 0, "emitted": emitted, "discarded_positions": 0,
                 "target_block_token_visits": len(N.TARGET_WORD), "provisional_kv_bytes": cache.bytes,
                 "committed_kv_bytes": cache.bytes}
        else:
            width = min(arm.k, remaining)
            if arm.kind == "repeat":
                guesses = A.repeat(tokens, width)
                work["host_repeat_calls"] += 1
            else:
                p = arm.policy
                z = L.draft(d, tokens[-1], tokens[:-1], cache, p.adapter, width, p.word, p.mode)
                guesses = z[0].argmax(-1).tolist()
                work["draft_calls"] += 1
                draft_work = (width+1)*len(p.word)
            d.validate_cache(cache, tokens[:-1])
            z, provisional = d.append([tokens[-1], *guesses], cache)
            predictions = z[0].argmax(-1).tolist()
            accepted = 0
            while accepted < len(guesses) and guesses[accepted] == predictions[accepted]:
                accepted += 1
            emitted = [*guesses[:accepted], predictions[accepted]][:remaining]
            before = len(tokens)-1
            tokens = tokens+emitted
            newest = z[0, len(emitted)-1]
            cache = d.crop(provisional, len(tokens)-1)
            d.validate_cache(cache, tokens[:-1])
            r = {"draft": list(guesses), "target_predictions": predictions, "accepted_prefix": accepted,
                 "emitted": emitted, "cache_before": before, "cache_provisional": len(provisional.tokens),
                 "cache_after": len(tokens)-1, "discarded_positions": len(provisional.tokens)-(len(tokens)-1),
                 "target_block_token_visits": len(N.TARGET_WORD)*(len(guesses)+1),
                 "provisional_kv_bytes": provisional.bytes, "committed_kv_bytes": cache.bytes}
        r["draft_block_token_visits"] = draft_work
        r["arm"] = arm.name
        steps.append(r)
        work["target_calls"] += 1
        work["target_token_block_visits"] += r["target_block_token_visits"]
        work["draft_token_block_visits"] += draft_work
        work["serialized_block_calls"] += len(N.TARGET_WORD)+(len(arm.policy.word) if draft_work else 0)
        work["emitted_tokens"] += len(r["emitted"])
        work["draft_tokens"] += len(r["draft"])
        work["accepted_prefix"] += r["accepted_prefix"]
        work["discarded_positions"] += r["discarded_positions"]
        work["peak_provisional_kv_bytes"] = max(work["peak_provisional_kv_bytes"], r["provisional_kv_bytes"])
        work["peak_committed_kv_bytes"] = max(work["peak_committed_kv_bytes"], r["committed_kv_bytes"])
    if work["emitted_tokens"] != n or cache.tokens != tuple(tokens[:-1]):
        raise AssertionError("routed decode token or cache conservation")
    return {"root": w["root"], "group": w["group"], "policy": "routed", "draft_length": None, "steps": steps,
            "choices": choices, "output": tokens[prompt:], "work": dict(work), "tariff": A.tariff(work)}


def evaluate_routed(d, router, arms, rows, refs, n, deadline, *, timed=False):
    """Per-row timed routed decoding; every output must equal the independent greedy reference."""
    deadline.cool(f"{'development' if timed else 'calibration'}:routed")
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
        out.append(routed_decode(d, router, arms, w, n))
        if timed:
            A.sync(d.device)
        walls.append(time.perf_counter()-t)
    A.sync(d.device)
    wall = time.perf_counter()-wall
    after = deadline.reading() if timed else None
    for r, w in zip(out, rows, strict=True):
        expected = refs[w["root"]][len(w["ids"]):]
        if r["root"] != w["root"] or r["output"] != expected:
            error = AssertionError(f"exact greedy mismatch: routed, {r['root']}")
            error.receipt = {"policy": "routed", "root": w["root"], "output": r["output"], "reference": expected,
                             "first_divergence": A.first_divergence(r["output"], expected), "steps": r["steps"],
                             "choices": r["choices"]}
            raise error
        r["greedy_parity"] = True
    d.frozen()
    s = A.aggregate(out)
    s["arm_choices"] = dict(sorted(Counter(c for r in out for c in r["choices"]).items()))
    timing = None
    if timed:
        timing = {"wall_seconds": wall, "row_wall_seconds": walls,
                  "tokens_per_second": s["work"]["emitted_tokens"]/wall, "memory": A.memory(d.device),
                  "gpu_before": before, "gpu_after": after,
                  "power_capped": bool((before or {}).get("power_capped") or (after or {}).get("power_capped"))}
    return s, out, timing


# ---------------------------------------------------------------- cost-aware objective

def expected_acceptance(z, y):
    """E[a] = sum_j s_j with p_j = softmax(z_j)[y_j] and s_j = prod_{i<=j} p_i; z is [k, V] or [1, k, V]."""
    z = z.reshape(-1, z.shape[-1])
    p = torch.softmax(z, -1).gather(1, y.reshape(-1, 1)).squeeze(1)
    return torch.cumprod(p, 0).sum()


def cost_aware_loss(z, y, draft_ms, verify_ms, lam_ce):
    """-log((1+E[a])/(draft_ms+verify_ms)) + lam_ce*CE, in log tokens-per-ms units."""
    ea = expected_acceptance(z, y)
    gain = torch.log1p(ea)-math.log(draft_ms+verify_ms)
    return -gain+lam_ce*F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1))


def mixture_loss(zs, y, costs, router_logits, lam_ce=0.0):
    """-log(sum_d pi_d (1+E[a_d]) / sum_d pi_d cost_d) with pi = softmax(router_logits); optional CE per depth."""
    pi = torch.softmax(router_logits, -1)
    gains = torch.stack([1+expected_acceptance(z, y) for z in zs])
    costs = torch.as_tensor(costs, dtype=gains.dtype, device=gains.device)
    loss = -(torch.log((pi*gains).sum())-torch.log((pi*costs).sum()))
    if lam_ce:
        ce = torch.stack([F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1)) for z in zs])
        loss = loss+lam_ce*(pi*ce).sum()
    return loss


def fit_cost_aware(d, adapter, bank, heldout, word, mode, lr, steps, deadline, draft_ms, verify_ms, lam_ce=1.0):
    """L.fit with the cost-aware loss: same draws (Random(438)), AdamW, clip 1.0, held-out acceptance."""
    before = N.tensor_hash(adapter)
    params = list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(438)
    draws, losses, norms, expected, held, work, timer = [], [], [], [], {}, Counter(), Counter()
    status = "ok"
    start = time.monotonic()
    for step in range(steps+1):
        if step in L.HELDOUT_AT or step == steps:
            result = L.teacher_forced(d, adapter, heldout, word, mode, timer=timer)
            if step != steps:
                del result["per_root"]
            held[str(step)] = result
        if step == steps:
            break
        deadline.check()
        i = rng.randrange(len(bank))
        e = bank[i]
        cut = rng.randrange(e["prompt_length"], len(e["seq"])-N.BLOCK+1)
        cache = A.prefix_cache(d, e, cut, timer)
        z = L.draft(d, e["seq"][cut-1], e["seq"][:cut-1], cache, adapter, N.BLOCK, word, mode)
        y = torch.tensor(e["seq"][cut:cut+N.BLOCK], device=d.device, dtype=torch.long)
        loss = cost_aware_loss(z, y, draft_ms, verify_ms, lam_ce)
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
        expected.append(float(expected_acceptance(z.detach(), y)))
        draws.append([i, cut])
        work["draft_train_token_block_visits"] += (N.BLOCK+1)*len(word)
        work["logical_prefix_kv_bytes"] += cache.bytes
    A.sync(d.device)
    adapter.eval().requires_grad_(False)
    first, last = L.loss_windows(losses)
    return {"initial_hash": before, "weights_hash": N.tensor_hash(adapter), "lr": lr, "updates": len(losses),
            "status": status, "objective": {"kind": "cost_aware", "draft_ms": draft_ms, "verify_ms": verify_ms,
                                            "lam_ce": lam_ce},
            "losses": losses, "expected_acceptance": expected, "grad_norms_preclip": norms,
            "draws_sha256": N.digest(draws),
            "loss_first_window_mean": statistics.fmean(first) if first else None,
            "loss_last_window_mean": statistics.fmean(last) if last else None,
            "failed_fit": L.failed_fit(status, losses), "heldout": held, "work": dict(work)}, {
            "seconds": time.monotonic()-start, "host_to_device_seconds": timer["host_to_device_seconds"]}


# ---------------------------------------------------------------- dataset i/o

def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
    return N.file_sha(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def check_dataset(rows):
    need = {"split", "group", "root", "cut", "position", "prompt_length", "run_length", "margin", "entropy",
            "repeat_accepted", "accepted"}
    if not rows or any(not need <= set(r) or r["split"] not in SPLITS for r in rows):
        raise ValueError("router dataset schema")


# ---------------------------------------------------------------- fixture

def run_fixture(out):
    cfg = FIXTURE
    out.mkdir(parents=True, exist_ok=False)
    deadline = A.Deadline(cfg["wall_seconds"])
    stage, observations, started = "input", {}, time.perf_counter()
    d = None
    try:
        data = D.fixture_panel()
        data_sha = N.digest(data)
        by, panel = D.parse_panel(data, 64, fixture=True)
        A.atomic_json(out/"input_panel.json", data)
        group_of = {w["root"]: w["group"] for s in SPLITS for w in by[s]}
        stage = "device"
        device, hardware = A.setup_device(cfg)
        observations["hardware"] = hardware
        stage = "checkpoint"
        model = N.mini_model().to(device).eval().requires_grad_(False)
        d = N.Decoder(model, torch.float32)
        target_hash = N.tensor_hash(model)
        stage = "parity"
        qualification = N.qualify(d, [w["ids"] for w in by["cal"][:2]], n=cfg["max_new"])
        stage = "teacher"
        refs, reference_receipt = A.teacher_references(d, by, cfg["max_new"], deadline)
        banks = {}
        for split in SPLITS:
            banks[split], _, _ = A.teacher_bank(d, by[split], refs[split], deadline)
            for e in banks[split]:
                e["group"] = group_of[e["root"]]
        stage = "drafters"
        policies, fits, hashes = {}, [], {}
        for depth in cfg["depths"]:
            word = L.SCHEDULES[depth]
            policies[f"d{depth}:untrained"] = L.Policy(
                f"d{depth}:untrained", "draft", word, cfg["mode"], L.make_adapter(d).eval().requires_grad_(False))
            name = f"d{depth}:identity:lr{cfg['lr']:g}"
            adapter = L.make_adapter(d)
            receipt, fit_obs = L.fit(d, adapter, banks["train"], banks["cal"], word, cfg["mode"], cfg["lr"],
                                     cfg["steps"], deadline)
            observations.setdefault("fit", {})[name] = fit_obs
            fits.append({"name": name, "depth": depth, "word": list(word), **receipt})
            policies[name] = L.Policy(name, "draft", word, cfg["mode"], adapter)
        hashes = {n: N.tensor_hash(p.adapter) for n, p in policies.items()}
        draft_policies = list(policies.values())
        stage = "router_dataset"
        rows = D.router_dataset(d, banks, draft_policies, deadline)
        dataset_sha = write_jsonl(out/"router_dataset.jsonl", rows)
        stage = "call_costs"
        measured = L.call_costs(d, banks["cal"][0], draft_policies, reps=cfg["cost_reps"])
        observations["call_costs"] = measured
        nominal = nominal_call_costs(list(policies))
        stage = "router_offline"
        study, router = offline_study(rows, nominal)
        observations["router_measured"], _ = offline_study(rows, measured)
        stage = "routed_decode"
        arms = online_arms(router.arm_names, policies)
        s_routed, rows_routed, timing = evaluate_routed(d, router, arms, by["dev"], refs["dev"], cfg["max_new"],
                                                        deadline, timed=True)
        observations["routed_timing"] = timing
        cycler = RoundRobinRouter(router.arm_names)
        s_cycle, _, cycle_timing = evaluate_routed(d, cycler, arms, by["dev"], refs["dev"], cfg["max_new"],
                                                   deadline, timed=True)
        observations["round_robin_timing"] = cycle_timing
        if set(s_cycle["arm_choices"]) != set(router.arm_names):
            raise AssertionError("round-robin check did not cover every arm")
        stage = "cost_aware"
        depth = cfg["depths"][1]
        base = f"d{depth}:identity:lr{cfg['lr']:g}"
        word = L.SCHEDULES[depth]
        verify_nominal = verify_ms(cost_model(nominal), N.BLOCK+1)
        draft_nominal = nominal["draft"][f"{base}:{N.BLOCK}"]["median_ms"]
        adapter = L.make_adapter(d)
        ca_receipt, ca_obs = fit_cost_aware(d, adapter, banks["train"], banks["cal"], word, cfg["mode"], cfg["lr"],
                                            cfg["cost_aware_steps"], deadline, draft_nominal, verify_nominal,
                                            cfg["lam_ce"])
        observations["cost_aware_fit"] = ca_obs
        mixture = mixture_check(d, banks["train"][0], policies, cfg, nominal, verify_nominal)
        stage = "final_identity"
        d.frozen()
        if N.tensor_hash(model) != target_hash or any(N.tensor_hash(p.adapter) != hashes[n]
                                                      for n, p in policies.items()):
            raise AssertionError("target or adapter mutated")
        stable = {"schema": SCHEMA, "status": "fixture_only", "fixture": True, "target_weights_hash": target_hash,
                  "source_manifest": source_manifest(), "data_sha256": data_sha, "panel": panel, "config": cfg,
                  "qualification": qualification, "teacher": reference_receipt,
                  "teacher_streams_sha256": N.digest(refs), "fits": fits, "adapter_hashes": hashes,
                  "router_dataset_sha256": dataset_sha, "router_dataset_rows": len(rows),
                  "router_nominal": study,
                  "routed_dev": {"aggregate": s_routed, "choices": [r["choices"] for r in rows_routed]},
                  "round_robin_dev": {"arm_choices": s_cycle["arm_choices"], "greedy_mismatches": 0,
                                      "work": s_cycle["work"]},
                  "cost_aware_fit": ca_receipt, "mixture_check": mixture}
        observations["elapsed_seconds"] = time.perf_counter()-started
        observations["overall_peak_memory"] = A.overall_memory(observations)
        result = {"stable": stable, "observations": observations}
        A.atomic_json(out/"report.json", result)
        A.atomic_json(out/"progress.json", {"status": "complete", "stage": stage})
        return result
    except Exception as error:
        failure = {"status": "blocked", "stage": stage, "error_type": type(error).__name__,
                   "reason": str(error)[:2000], "elapsed_seconds": time.perf_counter()-started,
                   "receipt": getattr(error, "receipt", None)}
        A.atomic_json(out/"progress.json", {**failure, "observations": observations})
        raise


@torch.no_grad()
def _drafts_at(d, entry, cut, policies):
    cache = A.prefix_cache(d, entry, cut)
    return [L.draft(d, entry["seq"][cut-1], entry["seq"][:cut-1], cache, p.adapter, N.BLOCK, p.word, p.mode)
            for p in policies]


def mixture_check(d, entry, policies, cfg, nominal, verify_nominal):
    """A router concentrated on one depth must reproduce that depth's cost-aware gain term."""
    cut = entry["prompt_length"]
    chosen = [policies[f"d{depth}:identity:lr{cfg['lr']:g}"] for depth in cfg["depths"]]
    zs = _drafts_at(d, entry, cut, chosen)
    y = torch.tensor(entry["seq"][cut:cut+N.BLOCK], device=d.device, dtype=torch.long)
    costs = [verify_nominal+nominal["draft"][f"{p.name}:{N.BLOCK}"]["median_ms"] for p in chosen]
    peaked = torch.tensor([60.0]+[0.0]*(len(zs)-1))
    got = float(mixture_loss(zs, y, costs, peaked))
    want = float(cost_aware_loss(zs[0], y, costs[0]-verify_nominal, verify_nominal, 0.0))
    uniform = float(mixture_loss(zs, y, costs, torch.zeros(len(zs))))
    if abs(got-want) > 1e-6 or not math.isfinite(uniform):
        raise AssertionError("mixture loss disagrees with the single-depth cost-aware loss")
    return rounded({"peaked_matches_single_depth": True, "uniform_mixture_loss": uniform})


def audit_fixture(out):
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    progress = json.loads((out/"progress.json").read_text(encoding="utf-8"))
    s = report["stable"]
    if progress["status"] != "complete" or not s["fixture"] or s["status"] != "fixture_only":
        raise ValueError("incomplete run or not the fixture")
    if s["source_manifest"] != source_manifest():
        raise ValueError("source mismatch")
    if N.file_sha(out/"router_dataset.jsonl") != s["router_dataset_sha256"]:
        raise ValueError("router dataset digest")
    with tempfile.TemporaryDirectory(prefix="afg05-audit-") as folder:
        replay = run_fixture(Path(folder)/"replay")
    if replay["stable"] != s:
        raise ValueError("fixture replay differs in stable parts")
    return {"status": "audited_fixture_replay", "stable_sha256": N.digest(s),
            "dev_router_over_serial": s["router_nominal"]["dev"]["tokens_per_ms"]["router_over_serial"]["point"],
            "greedy_mismatches": s["routed_dev"]["aggregate"]["greedy_mismatches"]}


# ---------------------------------------------------------------- offline from a real AFG-04 output

def run_offline(dataset_path, report_path, out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    rows = read_jsonl(dataset_path)
    check_dataset(rows)
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    study, _ = offline_study(rows, report["observations"]["call_costs"])
    stable = {"schema": SCHEMA, "status": "offline_router", "source_manifest": source_manifest(),
              "router_dataset_sha256": N.file_sha(dataset_path), "afg04_report_sha256": N.file_sha(report_path),
              "afg04_data_sha256": report["stable"].get("data_sha256"), "router": study}
    result = {"stable": stable, "observations": {"elapsed_seconds": time.perf_counter()-started}}
    A.atomic_json(out/"report.json", result)
    A.atomic_json(out/"progress.json", {"status": "complete", "stage": "offline"})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--audit-fixture", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--router-dataset", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.audit_fixture:
        print(json.dumps(audit_fixture(a.audit_fixture), sort_keys=True))
        return
    if not a.out:
        p.error("--out is required")
    if a.fixture == a.offline:
        p.error("choose exactly one of --fixture and --offline")
    try:
        if a.fixture:
            r = run_fixture(a.out)
            dev = r["stable"]["router_nominal"]["dev"]["tokens_per_ms"]
            print(json.dumps({"status": r["stable"]["status"], "arms": len(r["stable"]["router_nominal"]["arms"]),
                              "selected_l2": r["stable"]["router_nominal"]["selected_l2"],
                              "dev_router_over_serial": dev["router_over_serial"]["point"],
                              "dev_oracle_tokens_per_ms": dev["oracle"]["point"],
                              "routed_arm_choices": r["stable"]["routed_dev"]["aggregate"]["arm_choices"],
                              "round_robin_arms": len(r["stable"]["round_robin_dev"]["arm_choices"]),
                              "cost_aware_failed_fit": r["stable"]["cost_aware_fit"]["failed_fit"]},
                             sort_keys=True))
        else:
            if not a.router_dataset or not a.report:
                p.error("--offline needs --router-dataset and --report")
            r = run_offline(a.router_dataset, a.report, a.out)
            dev = r["stable"]["router"]["dev"]["tokens_per_ms"]
            print(json.dumps({"status": r["stable"]["status"], "selected_l2": r["stable"]["router"]["selected_l2"],
                              "dev_router": dev["router"], "dev_serial": dev["serial"],
                              "dev_router_over_serial": dev["router_over_serial"]}, sort_keys=True))
    except A.ThermalPause as error:
        print(json.dumps({"status": "thermal_pause", "reason": str(error)[:500]}, sort_keys=True))
        sys.exit(A.PAUSE_EXIT)


if __name__ == "__main__":
    main()
