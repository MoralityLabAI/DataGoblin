"""DG-MESH-02A: frozen, abstention-matched evaluation over real logged calls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import arms as A
import controller as C
import menu_envs as M
import numpy as np
from calls import Table

LAMBDAS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
TAUS = (0.15, 0.3, 0.5, 0.7, 0.9)
THRESHOLDS = (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.01)
FRESH_OFFSET = 1000
FRESH_PER_FAMILY = 32
ARMS = ("A", "B", "C", "D", "E", "F", "G", "H", "I")


def splits():
    train = [t for g in range(3) for t in M.make_split("train", 2, 2 * g, gen=g)]
    dev = M.make_split("dev", 2)
    confirm = M.make_split("confirm", FRESH_PER_FAMILY, FRESH_OFFSET)
    old_confirm = M.make_split("confirm", 4)
    assert M.split_disjoint(train, dev, confirm, old_confirm)
    return train, dev, confirm


def decline(t, d):
    return d == -1 or (t.abstain is not None and d == t.abstain)


def loss(t, d, penalty=0.5):
    if d == -1:
        return penalty if t.abstain is None else t.regret(t.abstain)
    return t.regret(d)


def replace_decision(s, d):
    return A.Stage(d, s.cpu, s.tokens, s.calls, s.tag + ":decline")


def metrics(tasks, stages, penalty=0.5):
    s = [stages[t.root][-1] for t in tasks]
    reg = np.asarray([loss(t, v.decision, penalty) for t, v in zip(tasks, s, strict=True)])
    answered = np.asarray([not decline(t, v.decision) for t, v in zip(tasks, s, strict=True)])
    correct = reg < 1e-9
    return {
        "n": len(tasks), "regret": float(reg.mean()), "accuracy": float(correct.mean()),
        "coverage": float(answered.mean()), "answered_n": int(answered.sum()),
        "conditional_accuracy": float(correct[answered].mean()) if answered.any() else None,
        "forbidden_answer_rate": float(np.mean([
            v.decision >= 0 and t.utilities[v.decision] == M.FORBIDDEN
            for t, v in zip(tasks, s, strict=True)
        ])),
        "cpu": float(np.mean([v.cpu for v in s])),
        "tokens": float(np.mean([v.tokens for v in s])),
        "calls": float(np.mean([v.calls for v in s])),
    }


def root_loo(T, tasks):
    """Exclude every copy of the root, even with weighted/bootstrap replay."""
    unique = list({t.root: t for t in tasks}.values())
    return {t.root: C.history(T, [u for u in unique if u.root != t.root]) for t in unique}


def paths(T, t, tau, selector):
    return {
        "A": A.arm_A(T, t), "B": A.arm_B(T, t, tau), "C": A.arm_C(T, t),
        "D": A.arm_D(T, t), "E": A.arm_E(T, t), "F": A.arm_F(T, t),
        "G": A.arm_G(T, t), "H": A.arm_H(T, t, selector), "I": A.arm_I(T, t),
    }


def feature(T, t, arm, stages):
    """Use only readouts already paid for by the arm, never verifier outcomes."""
    def dg(k=0, r=2, prop=None):
        return T.call("dg", t, k, r, prop, "crit" if prop is not None else "")

    def liq(k=0, prop=None):
        return T.call("liquid", t, k, None, prop, "crit" if prop is not None else "")
    s = stages[-1]
    if arm == "A":
        rows = [dg()]
    elif arm == "B":
        rows = [dg(r=int(v.tag[2:])) for v in stages]
    elif arm == "C":
        rows = [liq()]
    elif arm == "D":
        rows = [dg(), dg(k=1)]
    elif arm == "E":
        rows = [liq(), liq(k=1)]
    elif arm == "F":
        rows = [dg(), liq(prop=stages[0].decision)]
    elif arm == "G":
        rows = [liq(), dg(prop=stages[0].decision)]
    elif arm == "H":
        rows = [dg(), liq()]
    elif arm == "I":
        rows = [dg()]
        for i, prev in enumerate(stages[:-1]):
            rows.append(liq(prop=prev.decision) if i % 2 == 0 else dg(prop=prev.decision))
    else:
        raise ValueError(arm)
    if arm in ("D", "E"):
        lp = np.sum([r["lp"] for r in rows], axis=0)
    elif arm == "H":
        lp = rows[1]["lp"] if A.argmax(rows[1]["lp"]) == s.decision else rows[0]["lp"]
    else:
        lp = rows[-1]["lp"]
    p = A.probs(lp)
    c = A.conf(lp)
    fam = [float(f == t.family) for f in M.FAMILIES]
    disagreement = float(A.argmax(rows[0]["lp"]) != A.argmax(rows[-1]["lp"]))
    return np.asarray([*fam, *c, float(p[s.decision]), rows[-1]["mass"], disagreement, s.calls])


class DeclineControl:
    def fit(self, T, tasks, arm, runs):
        x = np.asarray([feature(T, t, arm, runs[t.root][arm]) for t in tasks])
        y = np.asarray([loss(t, runs[t.root][arm][-1].decision) for t in tasks])
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        self.reg = C._Ridge(alpha=8.0).fit((x - self.mu) / self.sd, y)
        return self

    def predict(self, T, t, arm, stages):
        x = feature(T, t, arm, stages)
        return float(np.clip(self.reg.predict(((x - self.mu) / self.sd)[None])[0], 0, 1))

    def run(self, T, t, arm, stages, threshold):
        if self.predict(T, t, arm, stages) > threshold:
            return [*stages, replace_decision(stages[-1], -1)]
        return stages


def terminal_map(runs, arm):
    return {r: p[arm] for r, p in runs.items()}


def rank_policy(tasks, runs):
    m = metrics(tasks, runs)
    return round(m["regret"], 12), m["cpu"]


def fit(T, train, dev):
    tau = min(TAUS, key=lambda v: rank_policy(dev, {t.root: A.arm_B(T, t, v) for t in dev}))
    selector = A.Selector()
    selector.fit(T, train)
    train_runs = {t.root: paths(T, t, tau, selector) for t in train}
    dev_runs = {t.root: paths(T, t, tau, selector) for t in dev}
    controls = {arm: DeclineControl().fit(T, train, arm, train_runs) for arm in ARMS}
    thresholds = {}
    for arm, control in controls.items():
        thresholds[arm] = min(
            THRESHOLDS,
            key=lambda v: (*rank_policy(dev, {
                t.root: control.run(T, t, arm, dev_runs[t.root][arm], v) for t in dev
            }), -v),
        )
    router = C.Router()
    router.fit(T, train, hist_loo=root_loo(T, train))
    allowed = {a for aa in C.ACTIONS.values() for a in aa} - {"ABSTAIN", "RETRIEVE"}
    lam = min(LAMBDAS, key=lambda v: rank_policy(dev, {t.root: router.run(T, t, v)[0] for t in dev}))
    lam_forced = min(LAMBDAS, key=lambda v: rank_policy(dev, {
        t.root: router.run(T, t, v, allow=allowed)[0] for t in dev
    }))
    frozen = {"tau": tau, "lambda": lam, "lambda_forced": lam_forced, "thresholds": thresholds}
    return frozen, selector, controls, router, allowed


def oracle(T, t, raw):
    """Clairvoyant lower bound over all collected controller actions and arm stages."""
    decisions = {-1}
    for stages in raw.values():
        decisions.update(s.decision for s in stages)
    for node in C.NODES:
        dg, liq = C.node_state(T, t, node)
        for a in C.ACTIONS[node]:
            if a != "RETRIEVE":
                d, _, _, _, _ = C.apply_action(T, t, node, a, dg, liq)
                decisions.add(d)
    return min(loss(t, d) for d in decisions)


def paired_interval(tasks, left, right, seed=20261129, draws=4000):
    """Stratified root bootstrap; negative difference favors left."""
    rng = np.random.default_rng(seed)
    by = []
    for family in M.FAMILIES:
        vals = np.array([loss(t, left[t.root][-1].decision) - loss(t, right[t.root][-1].decision)
                         for t in tasks if t.family == family])
        if len(vals):
            by.append(vals[rng.integers(len(vals), size=(draws, len(vals)))])
    values = np.concatenate(by, axis=1).mean(axis=1)
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def score(T, tasks, fitted):
    frozen, selector, controls, router, allowed = fitted
    raw = {t.root: paths(T, t, frozen["tau"], selector) for t in tasks}
    runs = {arm: terminal_map(raw, arm) for arm in ARMS}
    for arm, control in controls.items():
        runs[arm + "_decline"] = {t.root: control.run(
            T, t, arm, raw[t.root][arm], frozen["thresholds"][arm]
        ) for t in tasks}
    runs["always_decline"] = {t.root: [A.Stage(-1, 0., 0, 0, "decline")] for t in tasks}
    runs["J"] = {t.root: router.run(T, t, frozen["lambda"])[0] for t in tasks}
    runs["J_forced"] = {t.root: router.run(T, t, frozen["lambda_forced"], allow=allowed)[0] for t in tasks}
    summary = {k: metrics(tasks, v) for k, v in runs.items()}
    per_family = {f: {k: metrics([t for t in tasks if t.family == f], v) for k, v in runs.items()}
                  for f in M.FAMILIES}
    sensitivity = {str(p): {k: metrics(tasks, v, p)["regret"] for k, v in runs.items()}
                   for p in (0.25, 0.5, 0.75, 1.0)}
    budgets = {}
    for axis, limits in (("cpu", (2.5, 4.5, 6.5, 9.0)), ("tokens", (120, 220)), ("calls", (1, 2, 3))):
        budgets[axis] = {}
        for limit in limits:
            truncated = {k: {t.root: [A.at_budget(v[t.root], limit, axis)
                                     or A.Stage(-1, 0., 0, 0, "budget_decline")]
                             for t in tasks} for k, v in runs.items()}
            budgets[axis][str(limit)] = {k: metrics(tasks, v) for k, v in truncated.items()}
    pairs = {k: {"delta": summary["J"]["regret"] - summary[k]["regret"],
                 "ci95": paired_interval(tasks, runs["J"], v)}
             for k, v in runs.items() if k != "J"}
    root_rows = {str(t.root): {k: {"decision": v[t.root][-1].decision,
                                   "regret": loss(t, v[t.root][-1].decision),
                                   "cpu": v[t.root][-1].cpu}
                               for k, v in runs.items()} for t in tasks}
    return {"summary": summary, "per_family": per_family, "sensitivity_fixed_policy": sensitivity,
            "paired_router_intervals": pairs, "root_rows": root_rows,
            "offline_truncated_budget_metrics": budgets,
            "expanded_oracle_regret": float(np.mean([oracle(T, t, raw[t.root]) for t in tasks]))}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allowed_table(path, tasks):
    """Discard all unrelated rows, and refuse missing root coverage."""
    roots = {t.root: t for t in tasks}
    T = Table(path)
    T.rows = {k: v for k, v in T.rows.items() if v["root"] in roots}
    if any(v["split"] != roots[v["root"]].split or v["family"] != roots[v["root"]].family
           for v in T.rows.values()):
        raise ValueError("logged split or family mismatch")
    if {v["root"] for v in T.rows.values()} != set(roots):
        raise ValueError("missing required roots")
    return T


def quarantine(source, output, train):
    from menu_envs import LABELS, perm_for

    by = {t.root: t for t in train}
    seen = set()
    counts = {"written": 0, "excluded": 0, "duplicate": 0}
    with source.open(encoding="utf-8") as src, output.open("w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            t = by.get(row["root"])
            if (t is None or row["split"] != "train" or not row["verified_correct"]
                    or row["verifier_receipt"] != t.receipt()):
                counts["excluded"] += 1
                continue
            perm = perm_for(t, 0)
            label = LABELS[perm.index(t.best())]
            chosen = row["chosen_label"]
            if chosen == "ABSTAIN" and t.abstain == t.best():
                chosen = label
            if chosen != label or row["optimal_label"] != label:
                raise ValueError("invalid verified label")
            note = ""
            if row["record_type"] == "cross_model_repair":
                note = f'A colleague proposed {row["proposed_label"]}. Check it and give your final answer. '
            row["prompt"] = t.render(perm, note)
            row["chosen_label"] = chosen
            key = (t.root, row["prompt"], chosen)
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            dst.write(json.dumps(row, sort_keys=True) + "\n")
            counts["written"] += 1
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("fit", "score", "quarantine"))
    p.add_argument("--fit-calls", type=Path)
    p.add_argument("--confirm-calls", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--dataset", type=Path)
    a = p.parse_args()
    train, dev, confirm = splits()
    if a.phase == "quarantine":
        if not a.dataset or not a.out or a.dataset.resolve() == a.out.resolve():
            p.error("quarantine requires distinct --dataset and --out")
        print(json.dumps(quarantine(a.dataset, a.out, train)))
        return
    if not a.fit_calls or not a.freeze:
        p.error("fit/score require --fit-calls and --freeze")
    T = allowed_table(a.fit_calls, train + dev)
    fitted = fit(T, train, dev)
    manifest = {"schema": "dg-mesh02.freeze.v1", "fit_calls_sha256": digest(a.fit_calls),
                "analysis_sha256": digest(Path(__file__)),
                "dependency_sha256": {p: digest(Path(__file__).with_name(p))
                                      for p in ("arms.py", "controller.py", "calls.py", "menu_envs.py")},
                "numpy_version": np.__version__,
                "fit_roots": [t.root for t in train + dev],
                "fresh_roots": [t.root for t in confirm], "policy": fitted[0]}
    if a.phase == "fit":
        with a.freeze.open("x", encoding="utf-8") as out:
            json.dump(manifest, out, indent=2, sort_keys=True)
        return
    if not a.confirm_calls or not a.out:
        p.error("score requires --confirm-calls and --out")
    if json.loads(a.freeze.read_text()) != manifest:
        raise ValueError("freeze mismatch; no confirmation scored")
    TC = allowed_table(a.confirm_calls, confirm)
    result = score(TC, confirm, fitted)
    result.update({"schema": "dg-mesh02.report.v1", "freeze_sha256": digest(a.freeze),
                   "confirm_calls_sha256": digest(a.confirm_calls)})
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
