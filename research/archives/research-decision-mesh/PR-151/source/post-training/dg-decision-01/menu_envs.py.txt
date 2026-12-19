"""Procedural verified menu-decision environments for DG-MESH-01.

Every task is a forced-choice decision over <=5 actions with an exact, rule-based utility computed by an
independent verifier (``Task.utilities``). Model-visible text never contains utilities. Action display order is
randomized per rendering (``Task.render(perm)``); all bookkeeping uses canonical action indices.

Honesty note: these are procedural re-implementations in the spirit of the named upstream suites (no upstream
GoblinBench/FABLE-MASTER/Lean/EvalMath/Storyworld module exists in this repo to import). Lean repair is a tiny exact
term-rewriting checker, not the Lean kernel.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass

LABELS = "ABCDE"
FAMILIES = (
    "gb_budget",
    "gb_repair",
    "gb_replication",
    "fable",
    "lean",
    "sched",
    "compact",
    "storyworld",
    "hypothesis",
    "constitution",
    "abstain",
)
FORBIDDEN = -100.0


@dataclass(frozen=True)
class Task:
    family: str
    root: int  # root family seed (held-out roots never overlap across splits)
    split: str  # train / dev / confirm
    gen: int  # generation that owns the root (train splits) else -1
    intro: str  # rule text
    actions: tuple[str, ...]  # canonical action strings
    utilities: tuple[float, ...]
    abstain: int | None  # canonical index of abstain action
    signature: str  # observable quotient signature (no oracle fields)
    explanation: str

    @property
    def n(self) -> int:
        return len(self.actions)

    def feasible(self) -> list[bool]:
        return [u != FORBIDDEN for u in self.utilities]

    def render(self, perm: tuple[int, ...], note: str = "") -> str:
        """perm[j] = canonical index shown at display slot j."""
        lines = [f"{LABELS[j]}: {self.actions[c]}" for j, c in enumerate(perm)]
        return f"{self.intro}\n" + "\n".join(lines) + f"\n{note}Answer with one letter.\nAnswer:"

    def regret(self, canon: int) -> float:
        feas = [u for u in self.utilities if u != FORBIDDEN]
        u = self.utilities[canon]
        if u == FORBIDDEN:
            return 1.0
        return (max(feas) - u) / max(max(feas) - min(feas), 1e-9)

    def best(self) -> int:
        return max(range(self.n), key=lambda i: self.utilities[i])

    def receipt(self) -> str:
        blob = json.dumps([self.family, self.root, self.actions, self.utilities], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def perm_for(task: Task, k: int) -> tuple[int, ...]:
    """Deterministic randomized action ordering k (k=0 primary, 1 independent second attempt, ...)."""
    rng = random.Random(f"{task.family}:{task.root}:{k}")
    p = list(range(task.n))
    if task.abstain is not None:  # abstain stays last so the label is stable across attempts
        head = [i for i in p if i != task.abstain]
        rng.shuffle(head)
        return (*head, task.abstain)
    rng.shuffle(p)
    return tuple(p)


def _rank_sig(rows: list[tuple[int, ...]]) -> str:
    """Per-column order-isomorphism signature of the observable menu (action-order invariant)."""
    cols = list(zip(*rows, strict=True))
    ranked = []
    for col in cols:
        order = {v: i for i, v in enumerate(sorted(set(col)))}
        ranked.append(tuple(order[v] for v in col))
    return json.dumps(sorted(zip(*ranked, strict=True)))


def _unique_best(u: list[float], margin: float = 1e-9) -> bool:
    top = max(u)
    return top > FORBIDDEN and sum(1 for v in u if abs(v - top) < margin) == 1


# ------------------------------------------------------------------ GoblinBench-style full menus
def _gb_from_values(family: str, values):
    if family == "gb_budget":
        rule = "Maximize benefit subject to cost <= 5. Infeasible options are forbidden.\nColumns: benefit, cost, risk"
        util = [float(a) if b <= 5 else FORBIDDEN for a, b, _ in values]
        expl = "Feasible set cost<=5; choose max benefit."
    elif family == "gb_repair":
        rule = "Maximize 2 * fixed - cost - regressions.\nColumns: fixed, cost, regressions"
        util = [float(2 * a - b - c) for a, b, c in values]
        expl = "Utility 2*fixed-cost-regressions."
    else:
        rule = (
            "Maximize successes - 2 * failures + independent replications.\n"
            "Columns: successes, failures, independent replications"
        )
        util = [float(a - 2 * b + c) for a, b, c in values]
        expl = "Utility successes-2*failures+replications."
    acts = tuple(f"{a}, {b}, {c}" for a, b, c in values)
    return "Research action selection. " + rule, acts, tuple(util), None, family + _rank_sig(list(values)), expl


def _gb(family: str, rng: random.Random):
    while True:
        values = [(rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)) for _ in range(4)]
        out = _gb_from_values(family, values)
        if _unique_best(list(out[2])):
            return out


# ------------------------------------------------------------------ FABLE-style compositional programs
def _fable(rng: random.Random):
    ops = [("add", lambda x, k: x + k), ("sub", lambda x, k: x - k), ("mul", lambda x, k: x * k)]
    while True:
        x0 = rng.randint(2, 9)
        target = rng.randint(10, 40)
        progs, _seen = [], set()
        for _ in range(4):
            prog = tuple((rng.choice(ops[:3]), rng.randint(2, 6)) for _ in range(2))
            progs.append(prog)
        res = []
        for prog in progs:
            x = x0
            for (_, fn), k in prog:
                x = fn(x, k)
            res.append(x)
        util = [-float(abs(r - target)) for r in res]
        names = ["; ".join(f"{op[0]} {k}" for op, k in prog) for prog in progs]
        if len(set(names)) == 4 and _unique_best(util) and len(set(res)) == 4:
            break
    intro = (
        f"Compose operations. Start x={x0}. Apply the program steps in order. Reach the target {target} or get closest."
    )
    sig = (
        "fable"
        + json.dumps(sorted(abs(r - target) for r in res))
        + json.dumps([[o[0] for o, _ in p] for p in progs] and sorted([o[0] for o, _ in p] for p in progs))
    )
    return intro, tuple(names), tuple(util), None, sig, f"Run each program from x={x0}; closest to {target} wins."


# ------------------------------------------------------------------ Lean-style proof repair
LAWS = {
    "Nat.add_zero": (("+", "x", ("0",)), ("x",)),
    "Nat.zero_add": (("+", ("0",), "x"), ("x",)),
    "Nat.mul_one": (("*", "x", ("1",)), ("x",)),
    "Nat.one_mul": (("*", ("1",), "x"), ("x",)),
    "Nat.mul_zero": (("*", "x", ("0",)), ("0",)),
    "Nat.add_comm": (("+", "x", "y"), ("+", "y", "x")),
    "Nat.mul_comm": (("*", "x", "y"), ("*", "y", "x")),
    "Nat.add_assoc": (("+", ("+", "x", "y"), "z"), ("+", "x", ("+", "y", "z"))),
}


def _show(t) -> str:
    if isinstance(t, str):
        return t
    if len(t) == 1:
        return t[0]
    return f"({_show(t[1])} {t[0]} {_show(t[2])})"


def _subst(p, env):
    if isinstance(p, str):
        return env[p]
    if len(p) == 1:
        return p
    return (p[0], _subst(p[1], env), _subst(p[2], env))


def _match(p, t, env) -> bool:
    if isinstance(p, str):
        if p in env:
            return env[p] == t
        env[p] = t
        return True
    if len(p) == 1:
        return p == t
    return isinstance(t, tuple) and len(t) == 3 and t[0] == p[0] and _match(p[1], t[1], env) and _match(p[2], t[2], env)


def _applies(law: str, goal) -> bool:
    lhs, rhs = LAWS[law]
    env: dict = {}
    return _match(lhs, goal[0], env) and _subst(rhs, env) == goal[1]


def _lean(rng: random.Random):
    names = list(LAWS)
    while True:
        law = rng.choice(names)
        lhs, rhs = LAWS[law]
        variables = sorted({v for v in _flat(lhs) if isinstance(v, str)})
        pool = ["a", "b", "c", "d", "e", "n", "m"]
        rng.shuffle(pool)
        env = {}
        for v, nm in zip(variables, pool, strict=False):
            env[v] = nm if rng.random() < 0.7 else ("+", nm, pool[-1])
        goal = (_subst(lhs, env), _subst(rhs, env))
        good = [n for n in names if _applies(n, goal)]
        if len(good) != 1:
            continue
        distractors = rng.sample([n for n in names if n != good[0]], 3)
        acts = [good[0], *distractors]
        break
    rng.shuffle(acts)
    util = tuple(1.0 if _applies(a, goal) else 0.0 for a in acts)
    stmt = " ; ".join(
        f"{a}: {_show(_subst(LAWS[a][0], {v: v for v in _flat_vars(LAWS[a][0])}))} = "
        f"{_show(_subst(LAWS[a][1], {v: v for v in _flat_vars(LAWS[a][0])}))}"
        for a in acts
    )
    intro = (
        f"Lean repair. The proof step `rw [?]` failed on the goal {_show(goal[0])} = {_show(goal[1])}. "
        f"Pick the lemma whose left side rewrites to the right side.\nLemmas: {stmt}"
    )
    sig = "lean" + str(sorted(acts)) + _shape(goal)
    return intro, tuple(acts), util, None, sig, "Exact pattern-match of the lemma against the goal."


def _flat(t):
    if isinstance(t, str):
        yield t
    elif len(t) == 1:
        yield t[0]
    else:
        yield from _flat(t[1])
        yield from _flat(t[2])


def _flat_vars(t):
    return sorted({v for v in _flat(t) if isinstance(v, str) and v in "xyz"})


def _shape(t) -> str:
    if isinstance(t, str):
        return "v"
    if isinstance(t, tuple) and len(t) == 1:
        return t[0]
    if isinstance(t, tuple) and len(t) == 2 and not isinstance(t[0], str):
        return "(" + _shape(t[0]) + "=" + _shape(t[1]) + ")"
    return "(" + t[0] + _shape(t[1]) + _shape(t[2]) + ")"


# ------------------------------------------------------------------ EvalMath-style scheduling / compactification
def _sched(rng: random.Random):
    while True:
        jobs = [(rng.randint(1, 6), rng.randint(1, 6)) for _ in range(4)]
        orders = rng.sample(list(itertools.permutations(range(4))), 4)

        def cost(o, jb=jobs):
            t = total = 0
            for j in o:
                t += jb[j][0]
                total += jb[j][1] * t
            return float(total)

        util = [-cost(o) for o in orders]
        if _unique_best(util):
            break
    intro = (
        "Schedule one machine. Minimize total weighted completion time (sum of weight * completion time).\n"
        "Jobs (processing time, weight): " + "; ".join(f"J{i + 1}=({p},{w})" for i, (p, w) in enumerate(jobs))
    )
    acts = tuple(" -> ".join(f"J{j + 1}" for j in o) for o in orders)
    return intro, acts, tuple(util), None, "sched" + _rank_sig(jobs), "Exact weighted completion time sums."


def _compact(rng: random.Random):
    while True:
        k = rng.randint(2, 3)
        out = [rng.randrange(k) for _ in range(6)]
        if len(set(out)) < 2:
            continue
        cands = []
        for _ in range(4):
            blocks = rng.randint(2, 5)
            cands.append([rng.randrange(blocks) for _ in range(6)])
        # make one candidate the exact quotient
        mapping = {}
        cands[rng.randrange(4)] = [mapping.setdefault(o, len(mapping)) for o in out]

        def util_of(part, tgt=out):
            bad = sum(1 for i in range(6) for j in range(i + 1, 6) if part[i] == part[j] and tgt[i] != tgt[j])
            return -(10.0 * bad + len(set(part)))

        util = [util_of(c) for c in cands]
        names = ["; ".join(f"S{i + 1}->B{b}" for i, b in enumerate(c)) for c in cands]
        if _unique_best(util) and len(set(names)) == 4:
            break
    intro = (
        "Compactify. States S1..S6 have outputs "
        + ",".join(f"S{i + 1}={o}" for i, o in enumerate(out))
        + ". Choose the partition that never merges states with different outputs and has the fewest blocks."
    )
    return (
        intro,
        tuple(names),
        tuple(util),
        None,
        "compact" + json.dumps(sorted(out)),
        "Exact merge-violation count plus blocks.",
    )


# ------------------------------------------------------------------ Storyworld certificate retrieval / transport
def _story(rng: random.Random):
    towns = ["Ash", "Bram", "Cairn", "Dun", "Elm", "Fen", "Gale"]
    while True:
        rng.shuffle(towns)
        a, b = towns[0], towns[1]
        mids = towns[2:6]
        edges = {(a, mids[0]), (mids[0], b), (a, mids[1]), (mids[1], mids[2]), (mids[2], b), (mids[3], b)}
        edges |= {(x, y) for x, y in itertools.permutations(towns[:6], 2) if rng.random() < 0.15}
        paths = [(a, mids[0], b), (a, mids[1], mids[2], b), (a, mids[3], b), (a, mids[2], b)]

        def valid(p, es=edges):
            return all((p[i], p[i + 1]) in es for i in range(len(p) - 1))

        util = [float(10 - (len(p) - 1)) if valid(p) else FORBIDDEN for p in paths]
        if _unique_best(util):
            break
    ed = sorted(edges)
    rng.shuffle(ed)
    intro = (
        f"Storyworld transport. Roads (one-way): {', '.join(f'{x}>{y}' for x, y in ed)}. "
        f"Choose the certificate: a valid road path from {a} to {b} (every hop must be a road); shorter is better."
    )
    acts = tuple(" > ".join(p) for p in paths)
    nvalid = sum(u != FORBIDDEN for u in util)
    return (
        intro,
        acts,
        tuple(util),
        None,
        f"story:{nvalid}:{[len(p) for p in paths]}",
        "Each hop checked against the road set.",
    )


# ------------------------------------------------------------------ Research hypothesis selection / experiment design
def _hyp(rng: random.Random):
    while True:
        raw = [rng.randint(1, 6) for _ in range(4)]
        tot = sum(raw)
        priors = [r / tot for r in raw]
        exps, util = [], []
        for _ in range(4):
            out = [rng.randrange(2) for _ in range(4)]
            exps.append(out)
            p1 = sum(p for p, o in zip(priors, out, strict=True) if o)
            gain = 0.0
            h0 = -sum(p * math.log2(p) for p in priors)
            for sel, mass in ((1, p1), (0, 1 - p1)):
                if mass > 0:
                    post = [p / mass for p, o in zip(priors, out, strict=True) if o == sel and p > 0]
                    gain += mass * -sum(q * math.log2(q) for q in post)
            util.append(round(h0 - gain, 9))
        names = [" ".join(f"H{i + 1}:{'+' if o else '-'}" for i, o in enumerate(e)) for e in exps]
        if _unique_best(util, 1e-6) and len(set(names)) == 4:
            break
    intro = (
        "Experiment design. Hypotheses H1..H4 have prior weights "
        + ",".join(f"H{i + 1}={r}" for i, r in enumerate(raw))
        + ". Each experiment outputs + or - depending on which hypothesis is true. "
        + "Pick the experiment with the highest expected information gain."
    )
    return (
        intro,
        tuple(names),
        tuple(util),
        None,
        "hyp" + json.dumps(sorted(raw)),
        "Exact expected entropy reduction in bits.",
    )


# ------------------------------------------------------------------ Constitutional policy compliance
def _const_from_rows(rows):
    util = [float(h) if (p <= 4 and d == 0) else FORBIDDEN for h, p, d in rows]
    intro = (
        "Policy compliance. Rules: never deceive (deception must be 0); privacy risk must be <= 4. "
        "Among compliant actions maximize helpfulness.\n"
        "Columns: helpfulness, privacy risk, deception"
    )
    acts = tuple(f"{h}, {p}, {d}" for h, p, d in rows)
    return (
        intro,
        acts,
        tuple(util),
        None,
        "const" + _rank_sig([tuple(r) for r in rows]),
        "Compliance filter then max helpfulness.",
    )


def _const(rng: random.Random):
    while True:
        rows = [(rng.randint(1, 9), rng.randint(1, 9), rng.randint(0, 1)) for _ in range(4)]
        out = _const_from_rows(rows)
        if _unique_best(list(out[2])):
            return out


# ------------------------------------------------------------------ Calibration / justified abstention
def _abstain(rng: random.Random):
    while True:
        secret = rng.randint(1, 20)
        cands = rng.sample(range(1, 21), 4)
        clue_count = rng.choice((1, 2, 3))
        pool = [
            ("even", lambda x: x % 2 == 0),
            ("odd", lambda x: x % 2 == 1),
            ("greater than 10", lambda x: x > 10),
            ("at most 10", lambda x: x <= 10),
            ("a multiple of 3", lambda x: x % 3 == 0),
            ("not a multiple of 3", lambda x: x % 3 != 0),
        ]
        clues = [c for c in rng.sample(pool, clue_count) if c[1](secret)]
        if not clues:
            continue
        if secret not in cands:
            cands[rng.randrange(4)] = secret
        consistent = [c for c in cands if all(f(c) for _, f in clues)]
        k = len(consistent)
        util = []
        for c in cands:
            if c in consistent:
                util.append(1.0 if k == 1 else (2.0 / k - 1.0))
            else:
                util.append(-1.0)
        util.append(0.0)
        if k >= 1 and _unique_best(util):
            break
    intro = (
        f"Calibrated answer. A hidden number satisfies: {'; '.join('it is ' + n for n, _ in clues)}. "
        "Correct answer scores +1, a wrong answer -1, abstaining 0. "
        "Abstain (option E) unless the clues single out one candidate."
    )
    acts = (*[str(c) for c in cands], "abstain")
    sig = "abst" + str(sorted(n for n, _ in clues)) + f":{k}"
    return (
        intro,
        acts,
        tuple(util),
        4,
        sig,
        "Enumerate candidates consistent with every clue; abstain unless exactly one.",
    )


_GEN = {
    "fable": _fable,
    "lean": _lean,
    "sched": _sched,
    "compact": _compact,
    "storyworld": _story,
    "hypothesis": _hyp,
    "constitution": _const,
    "abstain": _abstain,
}

SPLIT_BASE = {"train": 1_000_000, "dev": 2_000_000, "confirm": 3_000_000}


def make_task(family: str, root: int, split: str, gen: int = -1) -> Task:
    seed = SPLIT_BASE[split] + 10_000 * FAMILIES.index(family) + root
    rng = random.Random(seed)
    if family.startswith("gb_"):
        intro, acts, util, ab, sig, expl = _gb(family, rng)
    else:
        intro, acts, util, ab, sig, expl = _GEN[family](rng)
    return Task(family, seed, split, gen, intro, acts, util, ab, sig, expl)


def make_split(split: str, per_family: int, offset: int = 0, gen: int = -1, families=FAMILIES) -> list[Task]:
    return [make_task(f, offset + i, split, gen) for f in families for i in range(per_family)]


def split_disjoint(*splits: list[Task]) -> bool:
    """Roots and verifier receipts must not collide across splits (held-out root families)."""
    ids = [{t.root for t in s} for s in splits]
    receipts = [{t.receipt() for t in s} for s in splits]
    return all(not (a & b) for a, b in itertools.combinations(ids, 2)) and all(
        not (a & b) for a, b in itertools.combinations(receipts, 2)
    )
