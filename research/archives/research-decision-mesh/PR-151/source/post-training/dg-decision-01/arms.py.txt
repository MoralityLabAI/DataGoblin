"""Tournament arms A-K as pure functions of logged model calls (``calls.Table``).

A stage is (decision, cum_cpu_s, cum_tokens, cum_calls). Decision -1 means declined (only the learned router may
decline outside the abstain family). Arms return the full realized stage path so budget-truncated ("anytime")
comparisons under matched CPU-second, token or call budgets are exact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from calls import Table
from menu_envs import FAMILIES, Task

DECLINE_REGRET = 0.5  # pre-registered utility of an explicit decline outside the abstain family
DEPTHS = (1, 2, 4)


@dataclass
class Stage:
    decision: int
    cpu: float
    tokens: int
    calls: int
    tag: str = ""


def probs(lp) -> np.ndarray:
    p = np.exp(np.asarray(lp) - max(lp))
    return p / p.sum()


def conf(lp) -> tuple[float, float, float]:
    p = probs(lp)
    s = np.sort(p)[::-1]
    ent = float(-(p * np.log(p + 1e-12)).sum() / math.log(len(p)))
    return float(s[0]), float(s[0] - s[1]), ent


def argmax(lp) -> int:
    return int(np.argmax(lp))


def js(lp_a, lp_b) -> float:
    p, q = probs(lp_a), probs(lp_b)
    m = (p + q) / 2
    kl_p = (p * np.log((p + 1e-12) / (m + 1e-12))).sum()
    kl_q = (q * np.log((q + 1e-12) / (m + 1e-12))).sum()
    return float(0.5 * kl_p + 0.5 * kl_q)


class Path:
    """Accumulates cost over calls."""

    def __init__(self):
        self.stages: list[Stage] = []
        self.cpu = 0.0
        self.tok = 0
        self.n = 0

    def add(self, rows, decision: int, tag: str = ""):
        for r in rows if isinstance(rows, list) else [rows]:
            self.cpu += r["cpu"]
            self.tok += r["tokens"]
            self.n += 1
        self.stages.append(Stage(decision, self.cpu, self.tok, self.n, tag))


def regret_of(task: Task, d: int) -> float:
    if d == -1:
        return DECLINE_REGRET if task.abstain is None else task.regret(task.abstain)
    return task.regret(d)


def arm_A(T: Table, t: Task) -> list[Stage]:
    p = Path()
    c = T.call("dg", t, 0, 2)
    p.add(c, argmax(c["lp"]), "dg2")
    return p.stages


def arm_B(T: Table, t: Task, tau: float) -> list[Stage]:
    p = Path()
    for r in DEPTHS:
        c = T.call("dg", t, 0, r)
        p.add(c, argmax(c["lp"]), f"dg{r}")
        if conf(c["lp"])[1] >= tau:
            break
    return p.stages


def arm_C(T: Table, t: Task) -> list[Stage]:
    p = Path()
    c = T.call("liquid", t, 0)
    p.add(c, argmax(c["lp"]), "liq")
    return p.stages


def _two(T: Table, t: Task, model: str, depth) -> list[Stage]:
    p = Path()
    a = T.call(model, t, 0, depth)
    p.add(a, argmax(a["lp"]), "att1")
    b = T.call(model, t, 1, depth)
    p.add(b, argmax(np.asarray(a["lp"]) + np.asarray(b["lp"])), "att2")
    return p.stages


def arm_D(T, t):
    return _two(T, t, "dg", 2)


def arm_E(T, t):
    return _two(T, t, "liquid", None)


def arm_F(T, t):
    p = Path()
    a = T.call("dg", t, 0, 2)
    d = argmax(a["lp"])
    p.add(a, d, "dg_propose")
    b = T.call("liquid", t, 0, None, prop=d, variant="crit")
    p.add(b, argmax(b["lp"]), "liq_critic")
    return p.stages


def arm_G(T, t):
    p = Path()
    a = T.call("liquid", t, 0)
    d = argmax(a["lp"])
    p.add(a, d, "liq_propose")
    b = T.call("dg", t, 0, 2, prop=d, variant="crit")
    p.add(b, argmax(b["lp"]), "dg_critic")
    return p.stages


def pair_features(t: Task, a, b, hist: dict | None = None) -> np.ndarray:
    ca, cb = conf(a["lp"]), conf(b["lp"])
    fam = np.zeros(len(FAMILIES))
    fam[FAMILIES.index(t.family)] = 1
    agree = float(argmax(a["lp"]) == argmax(b["lp"]))
    h = hist or {}
    hf = [h.get(("dg", t.family), 0.5), h.get(("liquid", t.family), 0.5)]
    return np.concatenate([fam, [*ca, *cb, a["mass"], b["mass"], agree, js(a["lp"], b["lp"]),
                                 hf[0] - hf[1], math.log(a["tokens"] + 1)]])


class Selector:
    """Arm H: learned selection between independent DG and Liquid proposals (no oracle fields in inputs)."""

    def __init__(self):
        self.mu = self.sd = self.clf = None

    def fit(self, T: Table, tasks: list[Task], hist=None, weights=None):
        X, y, w = [], [], []
        for i, t in enumerate(tasks):
            a, b = T.call("dg", t, 0, 2), T.call("liquid", t, 0)
            ra, rb = t.regret(argmax(a["lp"])), t.regret(argmax(b["lp"]))
            if abs(ra - rb) < 1e-9:
                continue
            X.append(pair_features(t, a, b, hist))
            y.append(int(rb < ra))
            w.append(1.0 if weights is None else weights[i])
        if not X:
            self.const = 1
            self.clf = None
            return
        X = np.array(X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        if len(set(y)) < 2:
            self.const = y[0] if y else 1
            self.clf = None
        else:
            Z = (X - self.mu) / self.sd
            yv = np.array(y, dtype=float)
            wv = np.array(w, dtype=float)
            wt = np.zeros(Z.shape[1])
            b = 0.0
            for _ in range(200):
                p = 1.0 / (1.0 + np.exp(-np.clip(Z @ wt + b, -30.0, 30.0)))
                err = (p - yv) * wv
                wt -= 0.1 * (Z.T @ err / len(yv) + 0.5 * wt / len(yv))
                b -= 0.1 * float(err.mean())
            self.clf = (wt, b)

    def p_liquid(self, t, a, b, hist=None) -> float:
        if self.clf is None:
            return float(self.const)
        wt, bias = self.clf
        x = (pair_features(t, a, b, hist) - self.mu) / self.sd
        return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x @ wt + bias))))))


def arm_H(T, t, sel: Selector, hist=None):
    p = Path()
    a = T.call("dg", t, 0, 2)
    p.add(a, argmax(a["lp"]), "dg")
    b = T.call("liquid", t, 0)
    p.add(b, argmax(b["lp"]), "liq")
    pick = argmax(b["lp"]) if sel.p_liquid(t, a, b, hist) >= 0.5 else argmax(a["lp"])
    p.stages.append(Stage(pick, p.cpu, p.tok, p.n, "select"))
    return p.stages


def arm_I(T, t, max_rounds: int = 3):
    """Iterative mutual repair: DG proposes, then Liquid/DG alternately critique until two consecutive agree."""
    p = Path()
    a = T.call("dg", t, 0, 2)
    cur = argmax(a["lp"])
    p.add(a, cur, "dg_propose")
    who = "liquid"
    for rnd in range(max_rounds):
        c = T.call(who, t, 0, 2 if who == "dg" else None, prop=cur, variant="crit")
        new = argmax(c["lp"])
        p.add(c, new, f"{who}_repair{rnd}")
        if new == cur:
            break
        cur = new
        who = "dg" if who == "liquid" else "liquid"
    return p.stages


def at_budget(stages: list[Stage], budget: float, axis: str = "cpu") -> Stage | None:
    best = None
    for s in stages:
        if getattr(s, axis) <= budget:
            best = s
    return best


def evaluate(stages_by_task: dict, tasks: list[Task]) -> dict:
    reg = np.array([regret_of(t, stages_by_task[t.root][-1].decision) for t in tasks])
    cpu = np.array([stages_by_task[t.root][-1].cpu for t in tasks])
    tok = np.array([stages_by_task[t.root][-1].tokens for t in tasks])
    n = np.array([stages_by_task[t.root][-1].calls for t in tasks])
    return {"regret": float(reg.mean()), "accuracy": float((reg < 1e-9).mean()), "cpu": float(cpu.mean()),
            "tokens": float(tok.mean()), "calls": float(n.mean())}


def evaluate_at(stages_by_task: dict, tasks: list[Task], budget: float, axis: str, random_regret: dict) -> dict:
    reg = []
    for t in tasks:
        s = at_budget(stages_by_task[t.root], budget, axis)
        reg.append(random_regret[t.root] if s is None else regret_of(t, s.decision))
    return {"regret": float(np.mean(reg)), "accuracy": float((np.array(reg) < 1e-9).mean())}


def random_regret_of(t: Task) -> float:
    [i for i in range(t.n) if t.utilities[i] != -100.0]
    return float(np.mean([t.regret(i) for i in range(t.n)]))
