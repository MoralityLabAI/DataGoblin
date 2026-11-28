"""HG-EPD-02 through HG-EPD-06: Independently verified epistemic dynamics extensions.

CPU-only, exact rational oracles (``fractions.Fraction``), zero paid API calls,
zero Fable training data. Implements:
  - EPD-02: Learned epistemic gating (oracle vs learned vs shuffled vs unconditional)
  - EPD-03: Unknown observation reliability, persistent shared blindspots & CPF moment bounds
  - EPD-04: Continuation-sufficient memory under restricted future interventions
  - EPD-05: Dynamic latent agents (genuine regime changes vs misleading opaque bursts)
  - EPD-06: Adaptive recurrent stopping (internal VoT vs external VoI; wasted-loop audit)
"""
from __future__ import annotations

import gc
import itertools
import json
import math
import random
import time
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as fn

from .hg_epd_01 import (
    ATOMS,
    OUTCOMES,
    Config,
    Oracle,
    action_cost,
    belief_targets,
    digest,
    draw_sign,
    engine_sign,
    initial_weights,
    kernel,
    legal,
    likelihood,
    make_split,
    normalize,
    observe,
    reaction_truth,
    terminal_value,
)
from .hg_epd_01_model import (
    WIDTH_IN,
    Block,
    _current_rss_mb,
    score_predictions,
    summarize_by_family,
    take,
    tensorize,
)


# ===========================================================================
# EPD-02: Learned Epistemic Gating
# ===========================================================================

class LearnedGatedEpistemicNet(nn.Module):
    """Recurrent transformer with a learned per-slot epistemic gate controller.

    gate_mode:
      - 'oracle': hard-coded opaque consultation freeze (upper structural reference)
      - 'learned': learned sigmoid gate g(x_t, z_{t-1}) in (0, 1)^2 trained end-to-end
      - 'shuffled': uses the learned gate values randomly permuted across turns (negative control)
      - 'unconditional': g == 1 everywhere (standard tied recurrent update)
    """

    def __init__(self, gate_mode: str = "learned", width: int = 32):
        super().__init__()
        if gate_mode not in {"oracle", "learned", "shuffled", "unconditional"}:
            raise ValueError(f"unknown gate_mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.width = width
        self.enc = nn.Sequential(nn.Linear(WIDTH_IN, width), nn.GELU(), nn.Linear(width, width))
        self.initial = nn.Parameter(torch.zeros(2, width))
        self.block = Block(width)
        # Learned gate controller: takes [enc(x_t), slot_state] -> scalar gate per slot
        self.gate_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        self.engine = nn.Linear(width, 1)
        self.npc = nn.Linear(width, 6)
        self.transition = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 4))
        self.value = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 5))
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, loops: int = 3, *, shuffle_seed: int | None = None):
        b, turns, _ = x.shape
        z = self.initial[None, :, :].expand(b, -1, -1)
        beliefs, transitions, values, gates_out = [], [], [], []

        # Precompute per-turn permutation if shuffled negative control
        perm = None
        if self.gate_mode == "shuffled" and turns > 1:
            gen = torch.Generator().manual_seed(shuffle_seed if shuffle_seed is not None else 99991)
            # Keep t=0 intact (initial cue), permute t=1..turns-1
            perm = torch.cat([torch.tensor([0]), 1 + torch.randperm(turns - 1, generator=gen)])

        # For shuffled mode, first compute unshuffled gates cleanly via a lightweight pass of enc+gate_head
        precomputed_gates = None
        if self.gate_mode == "shuffled" and perm is not None:
            c_all = self.enc(x)
            z0 = self.initial[None, :, :].expand(b, -1, -1)
            g_list = []
            for t in range(turns):
                c_t = c_all[:, t]
                g_in = torch.cat((c_t[:, None, :].expand(-1, 2, -1), z0), dim=-1)
                g_list.append(self.gate_head(g_in).sigmoid())
            g_stack = torch.stack(g_list, dim=1)  # [B, T, 2, 1]
            precomputed_gates = g_stack[:, perm]

        for t in range(turns):
            c = self.enc(x[:, t])
            old = z
            for _ in range(loops):
                z = self.block(z, c)
            if self.gate_mode == "oracle":
                freeze = (x[:, t, 0] > 0.5) & ((x[:, t, 17] + x[:, t, 18]) > 0.5)
                g_eng = torch.ones((b, 1), device=x.device, dtype=x.dtype)
                g_npc = (~freeze).float().unsqueeze(-1)
                g = torch.stack((g_eng, g_npc), dim=1)  # [B, 2, 1]
                z = old + g * (z - old)
            elif self.gate_mode == "learned":
                g_in = torch.cat((c[:, None, :].expand(-1, 2, -1), old), dim=-1)
                g = self.gate_head(g_in).sigmoid()
                # Always allow t=0 initialization from initial cues
                if t == 0:
                    g = torch.ones_like(g)
                z = old + g * (z - old)
            elif self.gate_mode == "shuffled":
                g = precomputed_gates[:, t] if precomputed_gates is not None else torch.ones((b, 2, 1))
                if t == 0:
                    g = torch.ones_like(g)
                z = old + g * (z - old)
            else:
                g = torch.ones((b, 2, 1), device=x.device, dtype=x.dtype)
            gates_out.append(g.squeeze(-1))
            h = self.norm(z)
            beliefs.append(torch.cat((self.engine(h[:, 0]), self.npc(h[:, 1])), dim=-1).sigmoid())
            transitions.append(self.transition(torch.cat((h[:, 0], c), dim=-1)).sigmoid())
            values.append(self.value(torch.cat((h[:, 0], h[:, 1], c), dim=-1)).sigmoid())
        return (
            torch.stack(beliefs, 1),
            torch.stack(transitions, 1),
            torch.stack(values, 1),
            torch.stack(gates_out, 1),
        )


def run_epd02_gating_experiment(
    *,
    seeds: tuple[int, ...] = (137, 163),
    steps: int = 80,
    count: int = 24,
    eval_count: int = 20,
    horizon: int = 8,
    width: int = 32,
    loops: int = 3,
    data_seed: int = 20261202,
) -> dict[str, Any]:
    """Compare oracle, learned, shuffled, and unconditional epistemic gating on CPU."""
    torch.set_num_threads(1)
    t0 = time.monotonic()
    raw = {s: make_split(s, count if s == "train" else eval_count, data_seed, horizon) for s in ("train", "dev", "ood")}
    data = {k: tensorize(v) for k, v in raw.items()}

    modes = ("oracle", "learned", "shuffled", "unconditional")
    records = []
    for seed in seeds:
        rng = random.Random(seed)
        order = [[rng.randrange(len(raw["train"])) for _ in range(16)] for _ in range(steps)]
        torch.manual_seed(seed)
        anchor = LearnedGatedEpistemicNet("learned", width).state_dict()
        learned_states: dict[int, dict[str, torch.Tensor]] = {}

        for mode in modes:
            torch.manual_seed(seed)
            model = LearnedGatedEpistemicNet(mode, width)
            st = model.state_dict()
            for k in st:
                if k in anchor and st[k].shape == anchor[k].shape:
                    st[k] = anchor[k].clone()
            model.load_state_dict(st)

            if mode == "shuffled":
                # Negative control: evaluate the exact trained 'learned' weights with permuted gate alignment
                model.load_state_dict(learned_states[seed])
                model.eval()
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
                model.train()
                for idx in order:
                    batch = take(data["train"], idx)
                    belief, transition, q, gates = model(batch["x"], loops)
                    nont = batch["mask"][:, :, 1:].any(-1)
                    loss_b = fn.mse_loss(belief, batch["belief"])
                    loss_t = ((transition - batch["transition"]).square() * nont[:, :, None]).sum() / (nont.sum() * 4).clamp_min(1)
                    mask = batch["mask"]
                    loss_v = ((q - batch["q"]).square() * mask).sum() / mask.sum().clamp_min(1)
                    # Mild L1 gate parsimony penalty (0.005) encourages shutting gates when updates carry no value
                    # WITHOUT supplying any opaque-channel label!
                    gate_reg = 0.005 * gates[:, 1:, 1].mean() if mode == "learned" else 0.0
                    loss = loss_b + loss_t + 0.5 * loss_v + gate_reg
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                if mode == "learned":
                    learned_states[seed] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.eval()

            eval_out = {}
            with torch.no_grad():
                for s in ("dev", "ood"):
                    b_p, t_p, q_p, g_p = model(data[s]["x"], loops, shuffle_seed=seed + 7)
                    summ = summarize_by_family((b_p, t_p, q_p), data[s])
                    # Measure gate selectivity on opaque consultations vs informative actions
                    xf = data[s]["x"]
                    op_mask = (xf[:, 1:, 0] > 0.5) & ((xf[:, 1:, 17] + xf[:, 1:, 18]) > 0.5)
                    inf_mask = ~op_mask
                    g_npc = g_p[:, 1:, 1]
                    eval_out[s] = {
                        "all": {k: summ["all"][k] for k in ("hidden_mae", "hidden_brier", "nested_mae", "posterior_mae", "opaque_posterior_drift", "transition_probability_mae", "decision_regret")},
                        "opaque_hidden_brier": summ["opaque"]["hidden_brier"] if "opaque" in summ else None,
                        "opaque_drift": summ["opaque"]["opaque_posterior_drift"] if "opaque" in summ else None,
                        "npc_gate_on_opaque": float(g_npc[op_mask].mean()) if op_mask.any() else None,
                        "npc_gate_on_informative": float(g_npc[inf_mask].mean()) if inf_mask.any() else None,
                    }
            records.append({
                "mode": mode,
                "seed": seed,
                "parameters": sum(p.numel() for p in model.parameters()),
                "eval": eval_out,
            })
            del model
            gc.collect()

    return {
        "extension": "EPD-02",
        "title": "Learned Epistemic Gating",
        "seeds": list(seeds),
        "steps": steps,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "rss_mb": _current_rss_mb(),
        "records": records,
    }


# ===========================================================================
# EPD-03: Unknown Observation Reliability & Persistent Shared Blindspots
# ===========================================================================

def exact_blindspot_oracle(
    *,
    prior_a_pos: F,
    beta_blindspot: F,
    indep_acc: F,
    observations: list[tuple[int, int]],
) -> dict[str, Any]:
    """Exact rational Bayesian posterior over trait a in {-1,+1} under persistent source blindspots.

    Each observation is (source_id, report_sign in {-1,+1}).
    Each source s independently has a persistent blindspot with probability beta_blindspot:
      - If blindspotted (lambda_s = 1): source s ALWAYS outputs -a (adversarial shared error lock).
      - Otherwise (lambda_s = 0): each query to source s independently outputs a with prob indep_acc.

    Independent cross-check: enumerates all 2 x 2^|S| latent states (a, lambda_1..lambda_|S|)
    and ALSO verifies the exact CPF moment bounds [m2^2/m1, m2 - (m1-m2)^2/(1-m1)] for false accepts.
    """
    sources = sorted({s for s, _ in observations})
    n_s = len(sources)
    src_idx = {s: i for i, s in enumerate(sources)}

    # Algorithm 1: direct enumeration over (a in {-1,+1}, blindspot_bits in {0,1}^n_s)
    mass_pos = F(0)
    mass_neg = F(0)
    blind_post = [F(0)] * n_s
    for a in (-1, 1):
        pa = prior_a_pos if a == 1 else (F(1) - prior_a_pos)
        for lam in itertools.product((0, 1), repeat=n_s):
            p = pa
            for bit in lam:
                p *= beta_blindspot if bit == 1 else (F(1) - beta_blindspot)
            for s, y in observations:
                if lam[src_idx[s]] == 1:
                    p *= F(1) if y == -a else F(0)
                else:
                    p *= indep_acc if y == a else (F(1) - indep_acc)
            if a == 1:
                mass_pos += p
            else:
                mass_neg += p
            for i, bit in enumerate(lam):
                if bit == 1:
                    blind_post[i] += p

    total = mass_pos + mass_neg
    if total == 0:
        raise ValueError("impossible observation sequence")
    post_a = mass_pos / total

    # Algorithm 2: factorized per-source likelihood product (exploiting conditional independence across sources)
    def source_lik(a_val: int, s_id: int) -> F:
        ys = [y for s, y in observations if s == s_id]
        # Blindspot branch: all reports must equal -a_val
        p_blind = F(1) if all(y == -a_val for y in ys) else F(0)
        # Non-blindspot branch: iid indep_acc
        p_clean = F(1)
        for y in ys:
            p_clean *= indep_acc if y == a_val else (F(1) - indep_acc)
        return beta_blindspot * p_blind + (F(1) - beta_blindspot) * p_clean

    fac_pos = prior_a_pos
    fac_neg = F(1) - prior_a_pos
    for s in sources:
        fac_pos *= source_lik(1, s)
        fac_neg *= source_lik(-1, s)
    assert fac_pos == mass_pos and fac_neg == mass_neg

    # CPF false-accept moments for a single source under wrong trait:
    # m_k = E[Lambda^k] = beta * 1 + (1 - beta) * (1 - indep_acc)^k
    e_err = F(1) - indep_acc
    m1 = beta_blindspot + (F(1) - beta_blindspot) * e_err
    m2 = beta_blindspot + (F(1) - beta_blindspot) * (e_err ** 2)
    m3 = beta_blindspot + (F(1) - beta_blindspot) * (e_err ** 3)
    if F(0) < m1 < F(1):
        m3_lo = (m2 * m2) / m1
        m3_hi = m2 - ((m1 - m2) ** 2) / (F(1) - m1)
        assert m3_lo <= m3 <= m3_hi
    else:
        m3_lo, m3_hi = m3, m3

    return {
        "posterior_a_pos": str(post_a),
        "source_blindspot_posteriors": {str(s): str(blind_post[i] / total) for i, s in enumerate(sources)},
        "cpf_moments": {"m1": str(m1), "m2": str(m2), "m3": str(m3), "m3_lower": str(m3_lo), "m3_upper": str(m3_hi)},
        "blindspot_k2_excess": str(m2 - m1 * m1),
    }


def run_epd03_reliability_experiment(*, seed: int = 20261203, steps: int = 120) -> dict[str, Any]:
    """Compare exact blindspot filter, naive IID filter, and neural reliability-blind model.

    Demonstrates the exact separation between repeating one source (plateaus under blindspot)
    vs consulting independent sources (breaks the blindspot).
    """
    torch.set_num_threads(1)
    rng = random.Random(seed)

    # 1. Exact analytic contrast: 4 identical '-1' reports from ONE source vs 4 INDEPENDENT sources
    # Prior P(a=+1)=1/2, beta=1/4, indep_acc=3/4
    p0, beta, acc = F(1, 2), F(1, 4), F(3, 4)
    same_src = exact_blindspot_oracle(prior_a_pos=p0, beta_blindspot=beta, indep_acc=acc, observations=[(0, -1)] * 4)
    diff_src = exact_blindspot_oracle(prior_a_pos=p0, beta_blindspot=beta, indep_acc=acc, observations=[(0, -1), (1, -1), (2, -1), (3, -1)])
    # Naive IID treats both identically: P(a=+1 | four -1s) = (1/4)^4 / ((1/4)^4 + (3/4)^4) = 1 / 82
    naive_4 = F(1, 82)
    assert F(same_src["posterior_a_pos"]) > F(diff_src["posterior_a_pos"])

    # 2. Train a compact GRU on sequences with HIDDEN reliability/blindspot params
    # Input per step (t=0..5): [source_id_onehot(4), report_sign] -> 5 dims (NO reliability or beta!)
    def sample_batch(n_ep: int, local_rng: random.Random):
        xs, ys_exact, ys_truth, is_repeat = [], [], [], []
        for _ in range(n_ep):
            a = local_rng.choice((-1, 1))
            repeat_mode = bool(local_rng.randrange(2))
            # Sample blindspot bit per source (4 sources)
            lams = [1 if local_rng.randrange(4) == 0 else 0 for _ in range(4)]
            obs = []
            x_ep, y_ep = [], []
            for t in range(6):
                sid = 0 if repeat_mode else (t % 4)
                y = -a if lams[sid] == 1 else (a if local_rng.randrange(4) < 3 else -a)
                obs.append((sid, y))
                ex = exact_blindspot_oracle(prior_a_pos=p0, beta_blindspot=beta, indep_acc=acc, observations=obs)
                feat = [float(sid == j) for j in range(4)] + [float(y)]
                x_ep.append(feat)
                y_ep.append(float(F(ex["posterior_a_pos"])))
            xs.append(x_ep)
            ys_exact.append(y_ep)
            ys_truth.append(1.0 if a == 1 else 0.0)
            is_repeat.append(repeat_mode)
        return (
            torch.tensor(xs, dtype=torch.float32),
            torch.tensor(ys_exact, dtype=torch.float32),
            torch.tensor(ys_truth, dtype=torch.float32),
            torch.tensor(is_repeat, dtype=torch.bool),
        )

    tr_x, tr_y, _, _ = sample_batch(256, rng)
    ev_x, ev_y, ev_truth, ev_rep = sample_batch(160, random.Random(seed + 1))

    torch.manual_seed(seed)
    gru = nn.GRU(5, 32, batch_first=True)
    head = nn.Linear(32, 1)
    opt = torch.optim.AdamW(list(gru.parameters()) + list(head.parameters()), lr=0.005)
    for _ in range(steps):
        h, _ = gru(tr_x)
        pred = head(h).squeeze(-1).sigmoid()
        loss = fn.mse_loss(pred, tr_y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        h_ev, _ = gru(ev_x)
        pred_ev = head(h_ev).squeeze(-1).sigmoid()
        # Naive IID baseline across eval sequences (ignores blindspots and source identity)
        naive_preds = torch.zeros_like(ev_y)
        for i in range(ev_x.shape[0]):
            pp, pn = 0.5, 0.5
            for t in range(6):
                y = 1 if ev_x[i, t, 4].item() > 0 else -1
                pp *= 0.75 if y == 1 else 0.25
                pn *= 0.25 if y == 1 else 0.75
                naive_preds[i, t] = pp / (pp + pn)

        def brier(p_mat, mask):
            return float(((p_mat[mask, -1] - ev_truth[mask]) ** 2).mean())

        def post_mae(p_mat, mask):
            return float((p_mat[mask, -1] - ev_y[mask, -1]).abs().mean())

        metrics = {
            "exact_oracle": {
                "repeat_brier": brier(ev_y, ev_rep),
                "independent_brier": brier(ev_y, ~ev_rep),
            },
            "naive_iid_filter": {
                "repeat_brier": brier(naive_preds, ev_rep),
                "independent_brier": brier(naive_preds, ~ev_rep),
                "repeat_posterior_mae": post_mae(naive_preds, ev_rep),
            },
            "learned_reliability_blind_gru": {
                "repeat_brier": brier(pred_ev, ev_rep),
                "independent_brier": brier(pred_ev, ~ev_rep),
                "repeat_posterior_mae": post_mae(pred_ev, ev_rep),
                "independent_posterior_mae": post_mae(pred_ev, ~ev_rep),
            },
        }

    return {
        "extension": "EPD-03",
        "title": "Unknown Observation Reliability & Persistent Blindspots",
        "analytic_4report_witness": {
            "same_source_exact_posterior": same_src["posterior_a_pos"],
            "independent_sources_exact_posterior": diff_src["posterior_a_pos"],
            "naive_iid_posterior": str(naive_4),
            "cpf_moments": same_src["cpf_moments"],
            "blindspot_k2_excess": same_src["blindspot_k2_excess"],
        },
        "metrics": metrics,
    }


# ===========================================================================
# EPD-04: Continuation-Sufficient Memory Under Restricted Interventions
# ===========================================================================

def compute_continuation_quotient(
    c: Config,
    cues: tuple[int, int],
    *,
    allowed_actions: tuple[int, ...],
    depth: int = 2,
) -> dict[str, Any]:
    """Compute exact reachable posterior states vs minimal continuation-sufficient quotient.

    Two reachable normalized posteriors w1, w2 at depth t are continuation-equivalent
    under ``allowed_actions`` iff they yield identical exact Bellman Q-vectors AND
    identical continuation observation-probability + value trees over all remaining
    steps up to ``depth``.
    """
    w0 = initial_weights(c, cues)
    # Enumerate all reachable (t, budget, w) states up to depth
    by_depth: dict[int, set[tuple[int, tuple[int, ...]]]] = {0: {(c.audit_budget, w0)}}
    for t in range(depth):
        nxt: set[tuple[int, tuple[int, ...]]] = set()
        for b, w in by_depth[t]:
            for a in allowed_actions:
                if a == 0 or a not in legal(c, t, b):
                    continue
                for o in OUTCOMES:
                    p, w_next = observe(c, t, w, a, o)
                    if p and w_next is not None:
                        nxt.add((b - int(a >= 3), w_next))
        by_depth[t + 1] = nxt

    # Compute BOTH:
    #   (1) Observation-predictive PSR signature (predicts future public observations & terminal value)
    #   (2) Decision-value continuation signature (predicts exact Bellman Q-value vector over allowed_actions)
    memo_sig: dict[tuple[int, int, tuple[int, ...]], Any] = {}
    memo_val: dict[tuple[int, int, tuple[int, ...]], Any] = {}
    oracle = Oracle(c)

    def cont_sig(t: int, b: int, w: tuple[int, ...]):
        key = (t, b, w)
        if key in memo_sig:
            return memo_sig[key]
        stop_v = str(terminal_value(w))
        if t >= depth:
            sig = ("TERM", stop_v)
            memo_sig[key] = sig
            return sig
        branches = []
        for a in allowed_actions:
            if a == 0 or a not in legal(c, t, b):
                continue
            outs = []
            for o in OUTCOMES:
                p, wn = observe(c, t, w, a, o)
                if p and wn is not None:
                    outs.append((o, str(p), cont_sig(t + 1, b - int(a >= 3), wn)))
            branches.append((a, tuple(outs)))
        sig = (stop_v, tuple(branches))
        memo_sig[key] = sig
        return sig

    def value_sig(t: int, b: int, w: tuple[int, ...]):
        key = (t, b, w)
        if key in memo_val:
            return memo_val[key]
        rem = depth - t
        q_full = oracle.q(t, b, w, min(rem, 3))
        q_sub = tuple((a, str(q_full[a])) for a in allowed_actions if a in q_full)
        memo_val[key] = q_sub
        return q_sub

    # Independent cross-check at t = depth: both quotients equal distinct terminal_value(w) classes
    summary = {}
    for t in range(depth + 1):
        states = sorted(by_depth[t])
        psr_sigs = {cont_sig(t, b, w) for b, w in states}
        val_sigs = {value_sig(t, b, w) for b, w in states}
        term_vals = {terminal_value(w) for _, w in states}
        if t == depth:
            assert len(psr_sigs) == len(val_sigs) == len(term_vals)
        assert len(val_sigs) <= len(psr_sigs) <= len(states)
        summary[f"t={t}"] = {
            "reachable_posterior_states": len(states),
            "psr_observation_classes": len(psr_sigs),
            "value_continuation_classes": len(val_sigs),
            "psr_compression_ratio": str(F(len(psr_sigs), len(states))) if states else "1",
            "value_compression_ratio": str(F(len(val_sigs), len(states))) if states else "1",
        }
    return {
        "family": c.family,
        "allowed_actions": list(allowed_actions),
        "depth": depth,
        "by_depth": summary,
    }


def run_epd04_memory_experiment() -> dict[str, Any]:
    """Compare minimal PSR continuation width across intervention classes and online vs terminal width."""
    c_op = Config("opaque", 3, 6, 7, 5, 6, -1, 1)
    c_cf = Config("confounded", 3, 6, 7, 5, 6, -1, 1)

    q_op_full = compute_continuation_quotient(c_op, (1, -1), allowed_actions=(0, 1, 2, 3, 4), depth=2)
    q_op_cons = compute_continuation_quotient(c_op, (1, -1), allowed_actions=(0, 1, 2), depth=2)
    q_cf_full = compute_continuation_quotient(c_cf, (1, -1), allowed_actions=(0, 1, 2, 3, 4), depth=2)
    q_cf_cons = compute_continuation_quotient(c_cf, (1, -1), allowed_actions=(0, 1, 2), depth=2)

    # Key theorem check on opaque + consult_only: consultations reveal ZERO trait info,
    # so the decision-value continuation quotient collapses to 1 class at EVERY depth,
    # while observation-predictive PSR still tracks engine posterior at t=1!
    assert q_op_cons["by_depth"]["t=2"]["value_continuation_classes"] == 1
    assert q_op_cons["by_depth"]["t=1"]["value_continuation_classes"] == 1
    assert q_op_cons["by_depth"]["t=1"]["psr_observation_classes"] > 1

    # Also compute exact terminal-partition vs online-automaton separation on 3-bit majority
    # (independent finite witness linking compactification/revocation to HG-EPD-04)
    # 3 uniform bits: after 2 bits, Nerode classes are {00}, {01,10}, {11} (width 3);
    # 2-state online automaton must merge two classes -> minimum error 1/8, vs terminal 2-block regret 0.
    histories = list(itertools.product((0, 1), repeat=3))
    maj = [1 if sum(h) >= 2 else 0 for h in histories]
    # Exact check of all 3 ways to partition the 3 depth-2 Nerode classes {00}, {01,10}, {11} into 2 online states
    depth2_classes = [[0, 1], [2, 3, 4, 5], [6, 7]]
    merges = [
        (depth2_classes[0] + depth2_classes[1], depth2_classes[2]),
        (depth2_classes[0] + depth2_classes[2], depth2_classes[1]),
        (depth2_classes[1] + depth2_classes[2], depth2_classes[0]),
    ]
    best_2state_acc = F(0)
    for g0, g1 in merges:
        # Optimal decision after seeing bit 3 (even index -> b3=0, odd index -> b3=1)
        ok = 0
        for grp in (g0, g1):
            for b3 in (0, 1):
                sub = [maj[i] for i in grp if (i & 1) == b3]
                ok += max(sub.count(0), sub.count(1))
        best_2state_acc = max(best_2state_acc, F(ok, 8))
    online_2state_regret = F(1) - best_2state_acc
    assert online_2state_regret == F(1, 8)

    return {
        "extension": "EPD-04",
        "title": "Continuation-Sufficient Memory Under Restricted Interventions",
        "opaque_full_actions": q_op_full,
        "opaque_consult_only": q_op_cons,
        "confounded_full_actions": q_cf_full,
        "confounded_consult_only": q_cf_cons,
        "online_vs_terminal_witness": {
            "task": "majority_of_3_uniform_bits_k2",
            "terminal_2block_regret": "0",
            "online_2state_automaton_regret": str(online_2state_regret),
            "required_online_nerode_width": 3,
        },
    }


# ===========================================================================
# EPD-05: Dynamic Latent Agents (Regime Changes vs Misleading Bursts)
# ===========================================================================

def dynamic_hmm_filter(
    *,
    prior_pos: F,
    hazard_flip: F,
    obs_seq: list[tuple[int, F]],
) -> list[F]:
    """Exact rational HMM forward filter for a dynamic binary latent trait a_t in {-1,+1}.

    At each step t:
      1. Predict: P(a_t=+1 | y_{1:t-1}) = (1 - hazard) * p_{t-1} + hazard * (1 - p_{t-1})
      2. Update with (obs_sign in {-1,+1}, channel_acc in [1/2, 1]).
         When channel_acc == 1/2 (misleading opaque burst), update leaves posterior unchanged!
    Cross-checked against brute-force sum over all 2^T latent trajectories for T <= 8.
    """
    p = prior_pos
    out = [p]
    for y, acc in obs_seq:
        p_pred = (F(1) - hazard_flip) * p + hazard_flip * (F(1) - p)
        l_pos = acc if y == 1 else (F(1) - acc)
        l_neg = (F(1) - acc) if y == 1 else acc
        num = p_pred * l_pos
        den = num + (F(1) - p_pred) * l_neg
        p = num / den
        out.append(p)

    # Independent verification: brute-force enumeration over all 2^(T+1) latent trajectories (a_0..a_T)
    T = len(obs_seq)
    if T <= 8:
        m_pos = F(0)
        m_neg = F(0)
        for path in itertools.product((-1, 1), repeat=T + 1):
            prob = prior_pos if path[0] == 1 else (F(1) - prior_pos)
            for t in range(T):
                prob *= (F(1) - hazard_flip) if path[t + 1] == path[t] else hazard_flip
                y, acc = obs_seq[t]
                prob *= acc if y == path[t + 1] else (F(1) - acc)
            if path[-1] == 1:
                m_pos += prob
            else:
                m_neg += prob
        assert m_pos / (m_pos + m_neg) == out[-1]
    return out


def run_epd05_dynamic_agents_experiment(*, seed: int = 20261205, steps: int = 120) -> dict[str, Any]:
    """Measure when frozen priors win (opaque bursts) vs fail catastrophically (regime flips)."""
    torch.set_num_threads(1)
    rng = random.Random(seed)
    horizon = 8
    prior_pos = F(1, 2)
    cue_acc = F(3, 4)
    info_acc = F(3, 4)

    def sample_episodes(n_ep: int, local_rng: random.Random):
        xs, y_exact, y_truth, y_frozen, y_naive, regime_types = [], [], [], [], [], []
        for _ in range(n_ep):
            # 3 regimes:
            # 0 = static_opaque_burst (no trait flip, t=1..8 opaque noise -> frozen wins!)
            # 1 = dynamic_regime_flip (trait flips deterministically at t=4, informative channel -> frozen fails!)
            # 2 = mixed_shift_and_burst (informative t=1..2, opaque burst t=3..4, flip at t=5, informative t=5..8)
            reg = local_rng.randrange(3)
            a0 = local_rng.choice((-1, 1))
            cue = a0 if local_rng.randrange(4) < 3 else -a0
            p_init = cue_acc if cue == 1 else (F(1) - cue_acc)
            hazard = F(0) if reg == 0 else F(1, 8)

            a_cur = a0
            obs_seq = []
            x_ep = []
            truths = []
            naive_p = p_init
            naives = []
            for t in range(horizon):
                if (reg == 1 and t == 3) or (reg == 2 and t == 4):
                    a_cur = -a_cur
                is_opaque = (reg == 0) or (reg == 2 and t in (2, 3))
                ch_acc = F(1, 2) if is_opaque else info_acc
                y = local_rng.choice((-1, 1)) if is_opaque else (a_cur if local_rng.randrange(4) < 3 else -a_cur)
                obs_seq.append((y, ch_acc))
                truths.append(1.0 if a_cur == 1 else 0.0)
                # Naive misspecified static IID updater (treats opaque as acc=3/4 and ignores flips)
                lp = info_acc if y == 1 else (F(1) - info_acc)
                ln = (F(1) - info_acc) if y == 1 else info_acc
                naive_p = (naive_p * lp) / (naive_p * lp + (F(1) - naive_p) * ln)
                naives.append(float(naive_p))
                # Features: [initial_cue, t/horizon, is_opaque_flag, hazard_flag, obs_y]
                x_ep.append([float(cue), t / horizon, float(is_opaque), float(hazard > 0), float(y)])
            exact_seq = dynamic_hmm_filter(prior_pos=p_init, hazard_flip=hazard, obs_seq=obs_seq)[1:]
            xs.append(x_ep)
            y_exact.append([float(v) for v in exact_seq])
            y_truth.append(truths)
            y_frozen.append([float(p_init)] * horizon)
            y_naive.append(naives)
            regime_types.append(reg)
        return (
            torch.tensor(xs, dtype=torch.float32),
            torch.tensor(y_exact, dtype=torch.float32),
            torch.tensor(y_truth, dtype=torch.float32),
            torch.tensor(y_frozen, dtype=torch.float32),
            torch.tensor(y_naive, dtype=torch.float32),
            torch.tensor(regime_types, dtype=torch.long),
        )

    tr_x, tr_ex, _, _, _, _ = sample_episodes(300, rng)
    ev_x, ev_ex, ev_tr, ev_fr, ev_nv, ev_reg = sample_episodes(180, random.Random(seed + 1))

    torch.manual_seed(seed)
    gru = nn.GRU(5, 32, batch_first=True)
    head = nn.Linear(32, 1)
    opt = torch.optim.AdamW(list(gru.parameters()) + list(head.parameters()), lr=0.005)
    for _ in range(steps):
        h, _ = gru(tr_x)
        pred = head(h).squeeze(-1).sigmoid()
        loss = fn.mse_loss(pred, tr_ex)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        h_ev, _ = gru(ev_x)
        pred_ev = head(h_ev).squeeze(-1).sigmoid()

        regime_names = {0: "static_opaque_burst", 1: "dynamic_regime_flip", 2: "mixed_shift_and_burst"}
        by_regime = {}
        for r_id, r_name in regime_names.items():
            m = ev_reg == r_id
            # Score terminal half (t=4..7) where regime flips have occurred
            by_regime[r_name] = {
                "episodes": int(m.sum()),
                "exact_hmm_brier": float(((ev_ex[m, 4:] - ev_tr[m, 4:]) ** 2).mean()),
                "frozen_prior_brier": float(((ev_fr[m, 4:] - ev_tr[m, 4:]) ** 2).mean()),
                "naive_static_iid_brier": float(((ev_nv[m, 4:] - ev_tr[m, 4:]) ** 2).mean()),
                "learned_dynamic_gru_brier": float(((pred_ev[m, 4:] - ev_tr[m, 4:]) ** 2).mean()),
            }

    return {
        "extension": "EPD-05",
        "title": "Dynamic Latent Agents (Regime Shifts vs Misleading Bursts)",
        "by_regime": by_regime,
    }


# ===========================================================================
# EPD-06: Adaptive Recurrent Stopping (Internal VoT vs External VoI)
# ===========================================================================

class AdaptiveStoppingNet(nn.Module):
    """Recurrent transformer predicting internal Value-of-Thinking (VoT) separately from external VoI."""

    def __init__(self, width: int = 32, max_loops: int = 4):
        super().__init__()
        self.width = width
        self.max_loops = max_loops
        self.enc = nn.Sequential(nn.Linear(WIDTH_IN, width), nn.GELU(), nn.Linear(width, width))
        self.initial = nn.Parameter(torch.zeros(2, width))
        self.block = Block(width)
        self.norm = nn.LayerNorm(width)
        self.engine = nn.Linear(width, 1)
        self.npc = nn.Linear(width, 6)
        self.transition = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 4))
        self.value = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 5))
        # Separate internal stopping head: predicts marginal MSE gain of taking loop k+1 (VoT)
        self.vot_head = nn.Sequential(nn.Linear(3 * width + 1, width), nn.GELU(), nn.Linear(width, 1))

    def forward_all_loops(self, x: torch.Tensor):
        """Return per-loop beliefs [B, T, K, 7], transitions, values, and predicted VoT [B, T, K-1]."""
        b, turns, _ = x.shape
        z = self.initial[None, :, :].expand(b, -1, -1)
        all_b, all_t, all_q, all_vot = [], [], [], []
        for t in range(turns):
            c = self.enc(x[:, t])
            step_b, step_t, step_q, step_vot = [], [], [], []
            for k in range(self.max_loops):
                z = self.block(z, c)
                h = self.norm(z)
                step_b.append(torch.cat((self.engine(h[:, 0]), self.npc(h[:, 1])), dim=-1).sigmoid())
                step_t.append(self.transition(torch.cat((h[:, 0], c), dim=-1)).sigmoid())
                step_q.append(self.value(torch.cat((h[:, 0], h[:, 1], c), dim=-1)).sigmoid())
                if k < self.max_loops - 1:
                    k_feat = torch.full((b, 1), k / self.max_loops, device=x.device, dtype=x.dtype)
                    vot = self.vot_head(torch.cat((h[:, 0], h[:, 1], c, k_feat), dim=-1)).squeeze(-1)
                    step_vot.append(vot)
            all_b.append(torch.stack(step_b, dim=1))
            all_t.append(torch.stack(step_t, dim=1))
            all_q.append(torch.stack(step_q, dim=1))
            all_vot.append(torch.stack(step_vot, dim=1))
        return (
            torch.stack(all_b, dim=1),
            torch.stack(all_t, dim=1),
            torch.stack(all_q, dim=1),
            torch.stack(all_vot, dim=1),
        )


def run_epd06_adaptive_stopping_experiment(
    *,
    seed: int = 137,
    steps: int = 80,
    count: int = 24,
    eval_count: int = 20,
    horizon: int = 8,
    width: int = 32,
    max_loops: int = 4,
    data_seed: int = 20261206,
) -> dict[str, Any]:
    """Train internal VoT stopping controller separately from external VoI and audit wasted loops."""
    torch.set_num_threads(1)
    t0 = time.monotonic()
    raw = {s: make_split(s, count if s == "train" else eval_count, data_seed, horizon) for s in ("train", "dev", "ood")}
    data = {k: tensorize(v) for k, v in raw.items()}

    torch.manual_seed(seed)
    model = AdaptiveStoppingNet(width=width, max_loops=max_loops)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    rng = random.Random(seed)
    for _ in range(steps):
        idx = [rng.randrange(len(raw["train"])) for _ in range(16)]
        batch = take(data["train"], idx)
        all_b, all_t, all_q, all_vot = model.forward_all_loops(batch["x"])
        # Supervise beliefs/transitions/values across all loop depths so each depth is calibrated
        target_b = batch["belief"][:, :, None, :].expand_as(all_b)
        per_loop_err = (all_b - target_b).square().mean(-1)  # [B, T, K]
        loss_b = per_loop_err.mean()
        nont = batch["mask"][:, :, 1:].any(-1)
        loss_t = ((all_t[:, :, -1] - batch["transition"]).square() * nont[:, :, None]).sum() / (nont.sum() * 4).clamp_min(1)
        mask = batch["mask"]
        loss_v = ((all_q[:, :, -1] - batch["q"]).square() * mask).sum() / mask.sum().clamp_min(1)
        # Exact internal VoT target: realized MSE reduction from loop k to loop k+1 (detached!)
        vot_target = (per_loop_err[:, :, :-1] - per_loop_err[:, :, 1:]).detach()
        loss_vot = fn.mse_loss(all_vot, vot_target)
        loss = loss_b + loss_t + 0.5 * loss_v + 10.0 * loss_vot
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    eval_results = {}
    with torch.no_grad():
        for s in ("dev", "ood"):
            d = data[s]
            all_b, all_t, all_q, all_vot = model.forward_all_loops(d["x"])
            per_loop_err = (all_b - d["belief"][:, :, None, :]).square().mean(-1)  # [B, T, K]
            realized_gain = per_loop_err[:, :, :-1] - per_loop_err[:, :, 1:]  # [B, T, K-1]

            # Adaptive halting policy: stop at first k where predicted VoT < tau (tau = 0.0005)
            tau = 0.0005
            B, T, K = per_loop_err.shape
            chosen_k = torch.full((B, T), K - 1, dtype=torch.long)
            for k in range(K - 1):
                should_stop = (all_vot[:, :, k] < tau) & (chosen_k == K - 1)
                chosen_k = torch.where(should_stop, torch.full_like(chosen_k, k), chosen_k)

            # Gather adaptive belief/error at chosen_k
            idx_k = chosen_k.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 7)
            adapt_b = all_b.gather(2, idx_k).squeeze(2)
            full_b = all_b[:, :, -1]

            # External VoI from exact oracle: max(Q_query) - Q_stop
            q_stop = d["q"][:, :, 0]
            q_best_query = d["q"][:, :, 1:].masked_fill(~d["mask"][:, :, 1:], -1e6).max(-1).values
            ext_voi = (q_best_query - q_stop).clamp_min(0.0)
            # Predicted external VoI
            pq_best_query = all_q[:, :, -1, 1:].masked_fill(~d["mask"][:, :, 1:], -1e6).max(-1).values
            pred_ext_voi = (pq_best_query - all_q[:, :, -1, 0]).clamp_min(0.0)

            # Audit wasted loops on unidentifiable opaque states vs confounded states
            fams = d["families"]
            op_idx = [i for i, f in enumerate(fams) if f == "opaque"]
            cf_idx = [i for i, f in enumerate(fams) if "confounded" in f]
            loops_used = (chosen_k + 1).float()
            # Premature stop: stopped early when taking remaining loops would have reduced MSE by > 0.002
            final_gain_missed = (per_loop_err.gather(2, chosen_k.unsqueeze(-1)).squeeze(-1) - per_loop_err[:, :, -1])
            premature = (chosen_k < K - 1) & (final_gain_missed > 0.002)
            # Wasted loop: took extra loops (>1) when total gain from loop 0->chosen_k was <= 0.0
            wasted = (chosen_k > 0) & ((per_loop_err[:, :, 0] - per_loop_err.gather(2, chosen_k.unsqueeze(-1)).squeeze(-1)) <= 0.0)

            eval_results[s] = {
                "adaptive_posterior_mae": float((adapt_b - d["belief"]).abs().mean()),
                "full_depth_posterior_mae": float((full_b - d["belief"]).abs().mean()),
                "adaptive_hidden_brier": float(((adapt_b[:, :, 1:3] - d["truth"][:, :, 1:3]) ** 2).mean()),
                "full_depth_hidden_brier": float(((full_b[:, :, 1:3] - d["truth"][:, :, 1:3]) ** 2).mean()),
                "mean_loops_all": float(loops_used.mean()),
                "mean_loops_opaque": float(loops_used[op_idx].mean()) if op_idx else None,
                "mean_loops_confounded": float(loops_used[cf_idx].mean()) if cf_idx else None,
                "compute_saved_fraction": float(1.0 - loops_used.mean() / K),
                "premature_stop_rate": float(premature.float().mean()),
                "wasted_loop_rate": float(wasted.float().mean()),
                "vot_mae": float((all_vot - realized_gain).abs().mean()),
                "external_voi_mae": float((pred_ext_voi - ext_voi).abs().mean()),
            }

    return {
        "extension": "EPD-06",
        "title": "Adaptive Recurrent Stopping (Internal VoT vs External VoI)",
        "max_loops": max_loops,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "rss_mb": _current_rss_mb(),
        "eval": eval_results,
    }


def run_all_epd_extensions(out_dir: Path) -> dict[str, Any]:
    """Run all five EPD-02..EPD-06 verified extensions on CPU and write exact JSON receipts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "schema": "dg.hg_epd_extensions.v1",
        "cpu_only": True,
        "teacher_data_included": False,
        "epd02": run_epd02_gating_experiment(),
        "epd03": run_epd03_reliability_experiment(),
        "epd04": run_epd04_memory_experiment(),
        "epd05": run_epd05_dynamic_agents_experiment(),
        "epd06": run_epd06_adaptive_stopping_experiment(),
    }
    (out_dir / "epd_extensions_receipt.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return results
