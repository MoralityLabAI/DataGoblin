"""SelfModels-inspired competence controller: per-(node, action) outcome regressors + cost-aware policy.

Inputs are model-visible confidence signals, DG recurrent-state changes (readout trajectory across recurrence depths,
a BPD-inspired observable, not a BPD decomposition), cross-model disagreement, leave-one-out historical verified
success, estimated CPU cost and prior failed attempts. Oracle utilities/regrets appear only as regression targets.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
from arms import Path, Stage, argmax, conf, js, regret_of
from calls import Table
from menu_envs import FAMILIES, Task


class _Ridge:
    """Minimal weighted Ridge regressor in pure NumPy (no sklearn dependency)."""

    def __init__(self, alpha: float = 8.0):
        self.alpha = alpha
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        ws = w / max(w.sum(), 1e-12)
        mx = (ws[:, None] * X).sum(0)
        my = float((ws * y).sum())
        sw = np.sqrt(w)[:, None]
        Xw = (X - mx) * sw
        yw = (y - my) * sw[:, 0]
        A = Xw.T @ Xw + self.alpha * np.eye(X.shape[1])
        self.w = np.linalg.solve(A, Xw.T @ yw)
        self.b = my - float(mx @ self.w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

NODES = ("N0", "N1", "N2", "NL0", "NL1", "NL2")
ACTIONS = {
    "N0": ("STOP", "DG2", "LIQ", "CRIT", "RETRIEVE", "ABSTAIN"),
    "N1": ("STOP", "DG4", "LIQ", "CRIT", "RETRIEVE", "ABSTAIN"),
    "N2": ("STOP", "LIQ", "CRIT", "RETRIEVE", "ABSTAIN"),
}
for _n in ("NL0", "NL1", "NL2"):
    ACTIONS[_n] = ("FINAL_LIQ", "FINAL_DG", "CRITBACK", "ABSTAIN")
DEPTH_OF = {"N0": 1, "N1": 2, "N2": 4}


def dg_calls(T: Table, t: Task, upto: int) -> list[dict]:
    return [T.call("dg", t, 0, r) for r in (1, 2, 4) if r <= upto]


def node_state(T: Table, t: Task, node: str):
    base = node[-1]
    depth = {"0": 1, "1": 2, "2": 4}[base]
    dgs = dg_calls(T, t, depth)
    liq = T.call("liquid", t, 0) if node.startswith("NL") else None
    return dgs, liq


def features(t: Task, dgs: list[dict], liq: dict | None, hist: dict, node: str) -> np.ndarray:
    fam = np.zeros(len(FAMILIES))
    fam[FAMILIES.index(t.family)] = 1
    cur = dgs[-1]
    c = conf(cur["lp"])
    # recurrent-state change across depths
    changes = [js(a["lp"], b["lp"]) for a, b in itertools.pairwise(dgs)]
    flips = sum(argmax(a["lp"]) != argmax(b["lp"]) for a, b in itertools.pairwise(dgs))
    feat = [*c, cur["mass"], math.log(cur["tokens"] + 1), len(dgs), float(np.mean(changes)) if changes else 0.0,
            float(max(changes)) if changes else 0.0, float(flips), c[1] * (changes[-1] if changes else 0.0)]
    if liq is not None:
        cl = conf(liq["lp"])
        feat += [*cl, liq["mass"], float(argmax(liq["lp"]) != argmax(cur["lp"])), js(liq["lp"], cur["lp"]),
                 cl[1] - c[1]]
    else:
        feat += [0.0] * 7
    feat += [hist.get(("dg", t.family), 0.5), hist.get(("liquid", t.family), 0.5), hist.get(("repair", t.family), 0.0)]
    nodes = np.zeros(len(NODES))
    nodes[NODES.index(node)] = 1
    return np.concatenate([fam, feat, nodes])


def apply_action(T: Table, t: Task, node: str, action: str, dgs, liq, store=None):
    """Returns (decision, added_rows, next_node|None, new_dgs, new_liq)."""
    cur_dec = argmax(dgs[-1]["lp"])
    if action == "STOP":
        return cur_dec, [], None, dgs, liq
    if action == "ABSTAIN":
        return -1, [], None, dgs, liq
    if action == "RETRIEVE":
        cert = store.lookup(t) if store is not None else None
        return (cert if cert is not None else cur_dec), [], None, dgs, liq
    if action == "DG2":
        r = T.call("dg", t, 0, 2)
        return argmax(r["lp"]), [r], "N1", [*dgs, r], liq
    if action == "DG4":
        r = T.call("dg", t, 0, 4)
        return argmax(r["lp"]), [r], "N2", [*dgs, r], liq
    if action == "LIQ":
        r = T.call("liquid", t, 0)
        return argmax(r["lp"]), [r], "NL" + node[-1], dgs, r
    if action == "CRIT":
        r = T.call("liquid", t, 0, None, prop=cur_dec, variant="crit")
        return argmax(r["lp"]), [r], None, dgs, liq
    if action == "FINAL_LIQ":
        return argmax(liq["lp"]), [], None, dgs, liq
    if action == "FINAL_DG":
        return cur_dec, [], None, dgs, liq
    if action == "CRITBACK":
        r = T.call("dg", t, 0, 2, prop=argmax(liq["lp"]), variant="crit")
        return argmax(r["lp"]), [r], None, dgs, liq
    raise ValueError(action)


def history(T: Table, tasks: list[Task]) -> dict:
    """Family-level verified success of each model, and verified repair rate (critic fixes a wrong proposal)."""
    out: dict = {}
    by = defaultdict(list)
    for t in tasks:
        by[t.family].append(t)
    for fam, ts in by.items():
        out[("dg", fam)] = float(np.mean([t.regret(argmax(T.call("dg", t, 0, 2)["lp"])) < 1e-9 for t in ts]))
        out[("liquid", fam)] = float(np.mean([t.regret(argmax(T.call("liquid", t, 0)["lp"])) < 1e-9 for t in ts]))
        rep = []
        for t in ts:
            d = argmax(T.call("dg", t, 0, 2)["lp"])
            if t.regret(d) > 1e-9:
                rep.append(t.regret(argmax(T.call("liquid", t, 0, None, prop=d, variant="crit")["lp"])) < 1e-9)
        out[("repair", fam)] = float(np.mean(rep)) if rep else 0.0
    return out


def loo_history(T: Table, tasks: list[Task]) -> dict[int, dict]:
    """Leave-one-task-out family history so a task's own verified label never enters its own features."""
    hit: dict[int, dict] = {}
    by = defaultdict(list)
    for t in tasks:
        by[t.family].append(t)
    for fam, ts in by.items():
        dgc = {t.root: float(t.regret(argmax(T.call("dg", t, 0, 2)["lp"])) < 1e-9) for t in ts}
        lqc = {t.root: float(t.regret(argmax(T.call("liquid", t, 0)["lp"])) < 1e-9) for t in ts}
        for t in ts:
            n = len(ts) - 1
            hit[t.root] = {("dg", fam): (sum(dgc.values()) - dgc[t.root]) / n if n else 0.5,
                           ("liquid", fam): (sum(lqc.values()) - lqc[t.root]) / n if n else 0.5,
                           ("repair", fam): 0.0}
    return hit


class Router:
    def __init__(self, alpha: float = 8.0):
        self.alpha = alpha
        self.models: dict = {}
        self.mu: dict = {}
        self.sd: dict = {}
        self.cost: dict = {}
        self.hist: dict = {}

    def fit(self, T: Table, tasks: list[Task], weights: np.ndarray | None = None, store=None, hist_loo=None):
        self.hist = history(T, tasks)
        data = defaultdict(lambda: ([], [], []))
        costs = defaultdict(list)
        for i, t in enumerate(tasks):
            w = 1.0 if weights is None else float(weights[i])
            hist = hist_loo[t.root] if hist_loo else self.hist
            for node in NODES:
                dgs, liq = node_state(T, t, node)
                x = features(t, dgs, liq, hist, node)
                for a in ACTIONS[node[:2] if node.startswith("N") and not node.startswith("NL") else node]:
                    if a == "RETRIEVE" and (store is None or store.lookup(t, exclude=t.root) is None):
                        continue
                    st = store.view_excluding(t.root) if (a == "RETRIEVE" and store is not None) else store
                    dec, rows, *_ = apply_action(T, t, node, a, dgs, liq, st)
                    X, Y, W = data[(node, a)]
                    X.append(x)
                    Y.append(regret_of(t, dec))
                    W.append(w)
                    costs[(t.family, node, a)].append(sum(r["cpu"] for r in rows))
        for key, (X, Y, W) in data.items():
            X = np.array(X)
            self.mu[key], self.sd[key] = X.mean(0), X.std(0) + 1e-6
            m = _Ridge(alpha=self.alpha)
            m.fit((X - self.mu[key]) / self.sd[key], np.array(Y), sample_weight=np.array(W))
            self.models[key] = m
        self.cost = {k: float(np.mean(v)) for k, v in costs.items()}
        self.fam_cost = defaultdict(list)
        for (_fam, node, a), v in costs.items():
            self.fam_cost[(node, a)].extend(v)
        self.fam_cost = {k: float(np.mean(v)) for k, v in self.fam_cost.items()}

    def predict(self, node: str, a: str, x: np.ndarray) -> float:
        key = (node, a)
        z = (x - self.mu[key]) / self.sd[key]
        return float(np.clip(self.models[key].predict(z[None])[0], 0.0, 1.0))

    def est_cost(self, t: Task, node: str, a: str) -> float:
        return self.cost.get((t.family, node, a), self.fam_cost.get((node, a), 0.0))

    def run(self, T: Table, t: Task, lam: float, store=None, allow=None, hist=None) -> tuple[list[Stage], list[dict]]:
        """Execute the policy; returns realized stages and a per-step trace (predictions, no oracle fields)."""
        path = Path()
        dgs = [T.call("dg", t, 0, 1)]
        path.add(dgs, argmax(dgs[0]["lp"]), "dg1")
        node, liq, trace = "N0", None, []
        hist = hist or self.hist
        for _ in range(6):
            dgs_n, liq_n = dgs, liq
            x = features(t, dgs_n, liq_n, hist, node)
            best = None
            for a in ACTIONS[node[:2] if not node.startswith("NL") else node]:
                if allow is not None and a not in allow:
                    continue
                if a == "RETRIEVE" and (store is None or store.lookup(t) is None):
                    continue
                key = (node, a)
                if key not in self.models:
                    continue
                pr = self.predict(node, a, x)
                score = pr + lam * self.est_cost(t, node, a)
                if best is None or score < best[0]:
                    best = (score, a, pr)
            _, a, pr = best
            dec, rows, nxt, dgs, liq = apply_action(T, t, node, a, dgs_n, liq_n, store)
            if rows:
                path.add(rows, dec, f"{node}:{a}")
            else:
                path.stages.append(Stage(dec, path.cpu, path.tok, path.n, f"{node}:{a}"))
            trace.append({"node": node, "action": a, "pred_regret": pr})
            if nxt is None:
                break
            node = nxt
        return path.stages, trace
