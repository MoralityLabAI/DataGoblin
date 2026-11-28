"""HG-EPD-01: exact, source-independent partially observed hypergames.

The public player sees a noisy protagonist transition and a reaction. Two NPCs
have private beliefs about one another. Querying can reveal a trait, a private
signal, an engine-confounded signal, or nothing about the NPCs. Audits reveal
a trait at a cost. No Fable outputs or historical game traces enter the gym.
"""
from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

F = Fraction
SCHEMA = "dg.hg_epd01.v1"
# engine sign, NPC A trait, NPC B trait, A's private signal about B, B's about A
ATOMS = tuple(itertools.product((-1, 1), repeat=5))
ACTIONS = ("stop", "consult_a", "consult_b", "audit_a", "audit_b")
OUTCOMES = tuple(itertools.product((-1, 1), repeat=2))
FAMILIES = {
    "opaque": (0, False),
    "direct": (1, False),
    "nested": (2, False),
    "confounded": (3, False),
    "direct_shift": (1, True),
    "nested_shift": (2, True),
    "confounded_shift": (3, True),
}
ORDINARY = tuple(k for k in FAMILIES if k not in {"nested_shift", "confounded_shift"})
OOD = ("nested_shift", "confounded_shift")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(obj):
    return sha256(canonical(obj).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    family: str
    horizon: int
    engine_accuracy: int
    reaction_accuracy: int
    cue_accuracy: int
    private_accuracy: int
    shift_at: int
    audit_budget: int = 2

    def __post_init__(self):
        if self.family not in FAMILIES or not 1 <= self.horizon <= 12:
            raise ValueError("unknown family or unsupported horizon")
        if any(type(v) is not int or not 4 <= v <= 8 for v in
               (self.engine_accuracy, self.reaction_accuracy, self.cue_accuracy, self.private_accuracy)):
            raise ValueError("channel probabilities must have numerator 4..8 over denominator 8")
        if not 0 <= self.audit_budget <= 3:
            raise ValueError("unsupported audit budget")
        shifted = FAMILIES[self.family][1]
        if (shifted and not 0 < self.shift_at < self.horizon) or (not shifted and self.shift_at != -1):
            raise ValueError("invalid public engine-shift schedule")

    @property
    def mode(self):
        return FAMILIES[self.family][0]


def likelihood(bit, truth, accuracy):
    return accuracy if bit == truth else 8 - accuracy


def normalize(weights):
    g = math.gcd(*weights)
    if g <= 0:
        raise ValueError("impossible history")
    return tuple(w // g for w in weights)


def initial_weights(c, cues):
    ca, cb = cues
    if ca not in (-1, 1) or cb not in (-1, 1):
        raise ValueError("bad cue")
    return normalize(tuple(
        likelihood(sa, b, c.private_accuracy) * likelihood(sb, a, c.private_accuracy)
        * likelihood(ca, a, c.cue_accuracy) * likelihood(cb, b, c.cue_accuracy)
        for _, a, b, sa, sb in ATOMS
    ))


def legal(c, t, budget):
    if t >= c.horizon:
        return (0,)
    return (0, 1, 2, 3, 4) if budget else (0, 1, 2)


def action_cost(action):
    return F(0) if action == 0 else F(1, 8) if action >= 3 else F(1, 64)


def engine_sign(c, t, atom, action):
    e = atom[0]
    if c.shift_at >= 0 and t >= c.shift_at:
        e = -e
    return e if action in (1, 3) else -e


def reaction_truth(c, t, atom, action):
    e, a, b, sa, sb = atom
    if action >= 3:
        return (a if action == 3 else b), 8
    if c.mode == 0:
        return 1, 4
    if c.mode == 1:
        return (a if action == 1 else b), c.reaction_accuracy
    if c.mode == 2:
        return (sa if action == 1 else sb), c.reaction_accuracy
    return engine_sign(c, t, atom, action) * (a if action == 1 else b), c.reaction_accuracy


@lru_cache(maxsize=4096)
def kernel(c, t, action, outcome):
    """Joint observation likelihood, numerator over 64, for every hidden atom."""
    if action not in (1, 2, 3, 4) or outcome not in OUTCOMES:
        raise ValueError("invalid observation")
    dx, y = outcome
    ans = []
    for atom in ATOMS:
        r, q = reaction_truth(c, t, atom, action)
        ans.append(likelihood(dx, engine_sign(c, t, atom, action), c.engine_accuracy)
                   * likelihood(y, r, q))
    return tuple(ans)


def observe(c, t, w, action, outcome):
    raw = tuple(x * y for x, y in zip(w, kernel(c, t, action, outcome)))
    mass = sum(raw)
    if not mass:
        return F(0), None
    return F(mass, 64 * sum(w)), normalize(raw)


def posterior(c, cues, history):
    """Canonical information state; no action or observation after STOP."""
    w = initial_weights(c, cues)
    b = c.audit_budget
    x = 0
    for t, (action, dx, y) in enumerate(history):
        if action == 0 or action not in legal(c, t, b):
            raise ValueError("illegal history")
        p, w = observe(c, t, w, action, (dx, y))
        if not p or w is None:
            raise ValueError("zero-probability history")
        b -= int(action >= 3)
        x += dx
    return w, b, x


def independent_posterior(c, cues, history):
    """Direct atom-by-atom likelihood product, independently written."""
    ca, cb = cues

    def prob(sign, target, k):
        return F(k, 8) if sign == target else 1 - F(k, 8)

    masses = []
    for e, a, b, sa, sb in ATOMS:
        p = prob(sa, b, c.private_accuracy) * prob(sb, a, c.private_accuracy)
        p *= prob(ca, a, c.cue_accuracy) * prob(cb, b, c.cue_accuracy)
        for t, (act, dx, y) in enumerate(history):
            direction = e * (-1 if c.shift_at >= 0 and t >= c.shift_at else 1)
            if act in (2, 4):
                direction *= -1
            p *= prob(dx, direction, c.engine_accuracy)
            if act in (3, 4):
                p *= int(y == (a if act == 3 else b))
            elif c.mode == 0:
                p *= F(1, 2)
            elif c.mode == 1:
                p *= prob(y, a if act == 1 else b, c.reaction_accuracy)
            elif c.mode == 2:
                p *= prob(y, sa if act == 1 else sb, c.reaction_accuracy)
            else:
                p *= prob(y, direction * (a if act == 1 else b), c.reaction_accuracy)
        masses.append(p)
    total = sum(masses)
    if not total:
        raise ValueError("impossible history")
    return tuple(p / total for p in masses)


def probability(w, predicate):
    return F(sum(m for m, atom in zip(w, ATOMS) if predicate(atom)), sum(w))


def belief_targets(c, w):
    """Engine, traits A/B, first-order and second-order NPC belief means.

    Each NPC knows its own bit and one noisy private cue about the other.
    Its belief is formed before the game, and NPCs do not observe later public
    cues. Their first- and second-order belief values are static latent targets.
    """
    q = F(c.private_accuracy, 8)
    second_hi = q * q + (1 - q) ** 2
    p = [probability(w, lambda z, j=j: z[j] == 1) for j in range(5)]
    return (
        p[0], p[1], p[2],
        (1 - q) + (2 * q - 1) * p[3],
        (1 - q) + (2 * q - 1) * p[4],
        (1 - second_hi) + (2 * second_hi - 1) * p[1],
        (1 - second_hi) + (2 * second_hi - 1) * p[2],
    )


def transition_targets(c, t, w):
    """Probability that the next public increment is +1, for each action."""
    return tuple(F(sum(m * likelihood(1, engine_sign(c, t, z, a), c.engine_accuracy)
                       for m, z in zip(w, ATOMS)), 8 * sum(w)) for a in range(1, 5))


def terminal_value(w):
    """Expected Hamming accuracy of the Bayes-optimal two-bit report."""
    p = [probability(w, lambda z, j=j: z[j] == 1) for j in (1, 2)]
    return sum(max(v, 1-v) for v in p) / 2


class Oracle:
    """Exact finite-horizon Bellman value, including option to stop.

    Lookahead is explicitly bounded to <=3. A three-turn game is solved in
    full; longer games receive local lookahead targets, not falsely optimal
    full-horizon labels. All observations and costs are modeled exactly.
    """
    def __init__(self, c):
        self.c = c

        @lru_cache(maxsize=100000)
        def value(t, b, w, depth):
            return max(v for v in self.q(t, b, w, depth).values())

        self.value = value

    def q(self, t, b, w, depth):
        if not 0 <= depth <= 3:
            raise ValueError("lookahead cap is three")
        result = {0: terminal_value(w)}
        if depth == 0 or t >= self.c.horizon:
            return result
        for action in legal(self.c, t, b)[1:]:
            v = -action_cost(action)
            for outcome in OUTCOMES:
                p, nxt = observe(self.c, t, w, action, outcome)
                if p:
                    v += p * self.value(t + 1, b - int(action >= 3), nxt, depth - 1)
            result[action] = v
        return result


def continuation_key(c, t, budget, w, public_position):
    """Sufficient state for all declared future observations and utilities."""
    return digest([asdict(c), t, budget, normalize(w), public_position])


def draw_sign(rng, truth, accuracy):
    return truth if rng.randrange(8) < accuracy else -truth


def sample_episode(family, seed, horizon=8, *, lookahead=1):
    if family not in FAMILIES or not 2 <= horizon <= 12 or not 1 <= lookahead <= 3:
        raise ValueError("unknown family or unsupported horizon/lookahead")
    rng = random.Random(seed)
    shifted = FAMILIES[family][1]
    c = Config(family, horizon, rng.randint(5, 7), rng.randint(5, 7),
               rng.randint(5, 7), rng.randint(5, 7), horizon // 2 if shifted else -1)
    e, a, b = (rng.choice((-1, 1)) for _ in range(3))
    atom = (e, a, b, draw_sign(rng, b, c.private_accuracy), draw_sign(rng, a, c.private_accuracy))
    cues = (draw_sign(rng, a, c.cue_accuracy), draw_sign(rng, b, c.cue_accuracy))
    w = initial_weights(c, cues)
    budget, x = c.audit_budget, 0
    public, gold = [], []
    oracle = Oracle(c)
    for t in range(horizon + 1):
        acts = legal(c, t, budget)
        q = oracle.q(t, budget, w, min(lookahead, horizon-t))
        public.append({"turn": t, "position": x, "budget": budget, "legal_actions": list(acts)})
        truth = belief_targets(c, tuple(int(z == atom) for z in ATOMS))
        gold.append({"belief": [str(v) for v in belief_targets(c, w)],
                     "truth": [str(v) for v in truth],
                     "transition": [str(v) for v in transition_targets(c, t, w)],
                     "q": {str(k): str(v) for k, v in q.items()},
                     "state_key": continuation_key(c, t, budget, w, x)})
        if t == horizon:
            break
        # Behavior policy is independent of hidden state; variable consultation/audit history.
        action = rng.choice((1, 2, 1, 2, 3, 4) if budget else (1, 2))
        r, qacc = reaction_truth(c, t, atom, action)
        dx = draw_sign(rng, engine_sign(c, t, atom, action), c.engine_accuracy)
        y = draw_sign(rng, r, qacc)
        public[-1]["executed_action"] = action
        public[-1]["observation"] = [dx, y]
        p, w = observe(c, t, w, action, (dx, y))
        if not p:
            raise AssertionError("sampled impossible observation")
        budget -= int(action >= 3)
        x += dx
    root = digest([SCHEMA, family, seed, horizon])
    return ({"root_id": root, "family": family, "config": asdict(c), "cues": list(cues), "steps": public},
            {"root_id": root, "hidden_atom": list(atom), "targets": gold,
             "lookahead": lookahead, "evidence": "exact_finite_model"})


def make_split(split, count_per_family, seed=137, horizon=8, lookahead=1):
    if split not in ("train", "dev", "ood") or not 1 <= count_per_family <= 2048:
        raise ValueError("bounded public split required")
    families = OOD if split == "ood" else ORDINARY
    result = []
    for family in families:
        for i in range(count_per_family):
            # Namespaced split seed, fixed family holdout. Not a claim of sealed confirmation.
            s = int(digest([split, seed, family, i])[:15], 16)
            result.append(sample_episode(family, s, horizon, lookahead=lookahead))
    return result


def export_pack(out, split, count, seed=137, horizon=8, lookahead=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pack = make_split(split, count, seed, horizon, lookahead)
    for name, i in (("public.jsonl", 0), ("evaluator_gold.jsonl", 1)):
        with (out / name).open("x", encoding="utf-8") as f:
            for pair in pack:
                f.write(canonical(pair[i]) + "\n")
    manifest = {"schema": SCHEMA, "split": split, "root_count": len(pack),
                "families": sorted({p["family"] for p, _ in pack}),
                "seed": seed, "horizon": horizon, "lookahead": lookahead,
                "teacher_data_included": False, "training_admission": "pending_independent_review",
                "scope": "procedural finite synthetic model, not SweepWeave replay",
                "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                           (out / "public.jsonl", out / "evaluator_gold.jsonl")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def opaque_reference():
    """Closed count-law check of the independent BigInt witness, n=0..8.

    The hidden bit has prior 5/8. True reactions are fair, independently of it,
    and the misspecified filter assumes accuracy 7/8. The engine is separate,
    has fair sign and emits increments with reliability 3/4.
    """
    p = F(5, 8)
    rows = []
    for n in range(9):
        excess, public, mass = F(0), F(0), F(0)
        for k in range(n+1):
            w = F(math.comb(n,k), 2**n)
            odds = F(5,3)*F(7)**(2*k-n)
            estimate = odds/(1+odds)
            excess += w*(estimate-p)**2
            pos = F(3,4)**k*F(1,4)**(n-k)
            neg = F(1,4)**k*F(3,4)**(n-k)
            weight = F(math.comb(n,k),2)*(pos+neg)
            posterior_engine = pos/(pos+neg)
            next_prob = F(1,4)+posterior_engine/2
            public += weight*next_prob*(1-next_prob)
            mass += weight
        if mass != 1:
            raise AssertionError("invalid mixture")
        rows.append({"observations": n, "hidden_exact_brier": str(p*(1-p)),
                     "hidden_naive_brier": str(p*(1-p)+excess),
                     "hidden_excess_brier": str(excess), "public_next_brier": str(public)})
    return rows
