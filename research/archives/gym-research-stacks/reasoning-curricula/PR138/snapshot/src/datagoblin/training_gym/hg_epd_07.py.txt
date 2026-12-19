"""EPD-07: exact dynamic epistemic environment with hidden source reliability.

Independent finite synthetic data only. The observation is generated at time t
from the current hidden state. After the observation, each agent's trait flips
independently with the declared hazard; source reliability persists. STOP
reports the current traits, with no additional transition. The engine is static
unless its public sign convention reverses. All belief and Q targets are exact.
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from functools import lru_cache

from .hg_epd_01 import digest

SCHEMA = "dg.hg_epd07.v1"
# engine, trait A, trait B, reliability type A, reliability type B
ATOMS = tuple(itertools.product((-1, 1), repeat=5))
INDEX = {z: j for j, z in enumerate(ATOMS)}
OUTCOMES = tuple(itertools.product((-1, 1), repeat=2))
ACTIONS = ("stop", "consult_a", "consult_b", "audit_a", "audit_b")
ALL_ACTIONS = (0, 1, 2, 3, 4)
CONSULT_ONLY = (0, 1, 2)
# reaction mode, dynamic hazard, opaque middle turn, announced engine reversal
FAMILIES = {
    "static_opaque": (0, False, False, False),
    "static_direct": (1, False, False, False),
    "static_cross": (2, False, False, False),
    "static_confounded": (3, False, False, False),
    "dynamic_direct": (1, True, False, False),
    "dynamic_opaque_burst": (1, True, True, False),
    "dynamic_cross_shift": (2, True, True, True),
    "dynamic_confounded_shift": (3, True, True, True),
}
OOD = ("dynamic_cross_shift", "dynamic_confounded_shift")
ORDINARY = tuple(f for f in FAMILIES if f not in OOD)


@dataclass(frozen=True)
class Config:
    family: str
    horizon: int = 3
    engine_accuracy: int = 6
    cue_accuracy: int = 6
    reliability_prior: int = 6
    good_accuracy: int = 7
    bad_accuracy: int = 3
    hazard: int = 2
    audit_budget: int = 2
    allowed_actions: tuple[int, ...] = ALL_ACTIONS

    def __post_init__(self):
        if self.family not in FAMILIES or type(self.horizon) is not int or not 1 <= self.horizon <= 3:
            raise ValueError("registered family and horizon 1..3 required")
        if any(type(v) is not int or not 4 <= v <= 7 for v in
               (self.engine_accuracy, self.cue_accuracy, self.reliability_prior, self.good_accuracy)):
            raise ValueError("invalid channel probabilities")
        if type(self.bad_accuracy) is not int or not 1 <= self.bad_accuracy <= 4:
            raise ValueError("bad source accuracy must be 1..4 over 8")
        if type(self.hazard) is not int or not 0 <= self.hazard <= 4:
            raise ValueError("invalid hazard")
        if type(self.audit_budget) is not int or not 0 <= self.audit_budget <= 2:
            raise ValueError("invalid audit budget")
        if (not isinstance(self.allowed_actions, tuple)
                or self.allowed_actions != tuple(sorted(set(self.allowed_actions)))
                or not self.allowed_actions or self.allowed_actions[0] != 0
                or not set(self.allowed_actions) <= set(ALL_ACTIONS)):
            raise ValueError("canonical restricted action set including STOP required")

    def mode(self, t):
        mode, _, burst, _ = FAMILIES[self.family]
        return 0 if burst and t == 1 else mode

    def flip(self, t):
        return self.hazard if FAMILIES[self.family][1] else 0

    def direction(self, t, action):
        return (-1 if FAMILIES[self.family][3] and t >= 1 else 1) * (1 if action in (1, 3) else -1)


def config_from_public(data):
    return Config(**{**data, "allowed_actions": tuple(data["allowed_actions"])})


def likelihood(observed, truth, accuracy):
    return accuracy if observed == truth else 8 - accuracy


def normalize(w):
    if len(w) != len(ATOMS) or any(x < 0 for x in w):
        raise ValueError("bad mass vector")
    g = math.gcd(*w)
    if not g:
        raise ValueError("zero mass")
    return tuple(x // g for x in w)


def initial(c, cues):
    ca, cb = cues
    if ca not in (-1, 1) or cb not in (-1, 1):
        raise ValueError("invalid cues")
    return normalize(tuple(
        likelihood(ca, a, c.cue_accuracy) * likelihood(cb, b, c.cue_accuracy)
        * likelihood(ra, 1, c.reliability_prior) * likelihood(rb, 1, c.reliability_prior)
        for _, a, b, ra, rb in ATOMS
    ))


def legal(c, t, budget):
    if t >= c.horizon:
        return (0,)
    return tuple(a for a in c.allowed_actions if a < 3 or budget > 0)


def cost(a):
    if a not in ALL_ACTIONS:
        raise ValueError("invalid action")
    return F(0) if a == 0 else F(1, 8) if a >= 3 else F(1, 64)


def reaction(c, t, z, action):
    e, a, b, ra, rb = z
    if action == 3:
        return a, 8
    if action == 4:
        return b, 8
    mode = c.mode(t)
    if mode == 0:
        return 1, 4
    own, other, reliability = (a, b, ra) if action == 1 else (b, a, rb)
    target = other if mode == 2 else own
    if mode == 3:
        target *= e * c.direction(t, action)
    return target, c.good_accuracy if reliability == 1 else c.bad_accuracy


@lru_cache(maxsize=2048)
def obs_kernel(c, t, action, outcome):
    if action not in (1, 2, 3, 4) or outcome not in OUTCOMES:
        raise ValueError("bad observation contract")
    dx, y = outcome
    out = []
    for z in ATOMS:
        r, q = reaction(c, t, z, action)
        out.append(likelihood(dx, z[0] * c.direction(t, action), c.engine_accuracy)
                   * likelihood(y, r, q))
    return tuple(out)


# Transition neighbors for each target atom; integer numerator over 64.
NEIGHBORS = tuple(tuple((INDEX[(e, fa*a, fb*b, ra, rb)], fa == -1, fb == -1)
                        for fa, fb in itertools.product((-1, 1), repeat=2))
                  for e, a, b, ra, rb in ATOMS)


def propagate(c, t, mass):
    h = c.flip(t)
    if h == 0:
        return tuple(64 * m for m in mass)
    return tuple(sum(mass[j] * (h if fa else 8-h) * (h if fb else 8-h)
                     for j, fa, fb in neighbors) for neighbors in NEIGHBORS)


def observe(c, t, w, action, outcome):
    raw = tuple(m * q for m, q in zip(w, obs_kernel(c, t, action, outcome)))
    total = sum(raw)
    if not total:
        return F(0), None
    nxt = propagate(c, t, raw)
    if sum(nxt) != 64*total:
        raise AssertionError("transition mass not conserved")
    return F(total, 64*sum(w)), normalize(nxt)


def posterior(c, cues, history):
    w = initial(c, cues)
    budget = c.audit_budget
    for t, (a, dx, y) in enumerate(history):
        if a == 0 or a not in legal(c, t, budget):
            raise ValueError("illegal query history")
        p, w = observe(c, t, w, a, (dx, y))
        if not p:
            raise ValueError("impossible observation")
        budget -= int(a >= 3)
    return w, budget


def independent_filter(c, cues, history):
    """Independent forward enumeration in Q, explicit source -> target loops.

    Recomputes observation and transition laws directly; no call to the
    integer kernels, propagation, normalization or reaction helper.
    """
    def prob(sign, target, k):
        return F(k, 8) if sign == target else F(8-k, 8)

    ca, cb = cues
    dist = {z: F(1, 8) * prob(ca, z[1], c.cue_accuracy) * prob(cb, z[2], c.cue_accuracy)
            * prob(z[3], 1, c.reliability_prior) * prob(z[4], 1, c.reliability_prior)
            for z in ATOMS}
    mode0, dynamic, burst, reverse = FAMILIES[c.family]
    for t, (act, dx, y) in enumerate(history):
        nxt = dict.fromkeys(ATOMS, F(0))
        mode = 0 if burst and t == 1 else mode0
        hazard = F(c.hazard, 8) if dynamic else F(0)
        for (e, a, b, ra, rb), prior in dist.items():
            if not prior:
                continue
            sign = e * (-1 if reverse and t >= 1 else 1) * (1 if act in (1,3) else -1)
            if act >= 3:
                py = F(y == (a if act == 3 else b))
            elif mode == 0:
                py = F(1, 2)
            else:
                trait, other, rel = (a, b, ra) if act == 1 else (b, a, rb)
                target = other if mode == 2 else trait * sign if mode == 3 else trait
                py = prob(y, target, c.good_accuracy if rel == 1 else c.bad_accuracy)
            mass = prior * prob(dx, sign, c.engine_accuracy) * py
            for aa, bb in itertools.product((-1,1), repeat=2):
                nxt[(e, aa, bb, ra, rb)] += mass * (hazard if aa != a else 1-hazard) * (
                    hazard if bb != b else 1-hazard)
        dist = nxt
    total = sum(dist.values())
    if not total:
        raise ValueError("impossible history")
    return tuple(dist[z]/total for z in ATOMS)


def beliefs(w):
    return tuple(F(sum(m for m,z in zip(w,ATOMS) if z[j] == 1),sum(w)) for j in range(5))


def transitions(c, t, w):
    p = beliefs(w)[0]
    return tuple((p*F(c.engine_accuracy,8)+(1-p)*F(8-c.engine_accuracy,8))
                 if c.direction(t,a)==1 else
                 (p*F(8-c.engine_accuracy,8)+(1-p)*F(c.engine_accuracy,8))
                 for a in range(1,5))


def report_value(w, guess):
    ps = beliefs(w)[1:3]
    return sum(p if g==1 else 1-p for p,g in zip(ps,guess))/2


def stop_value(w):
    return sum(max(p,1-p) for p in beliefs(w)[1:3])/2


class Oracle:
    """Exact restricted-action Bellman recursion over a maximum of three turns."""
    def __init__(self, c):
        self.c = c
        self._values = lru_cache(maxsize=8192)(self._value)

    def _value(self, t, budget, w, depth):
        return max(self.q(t,budget,w,depth).values())

    def q(self, t, budget, w, depth=None):
        depth = self.c.horizon-t if depth is None else depth
        if not 0<=depth<=self.c.horizon-t:
            raise ValueError("lookahead outside remaining horizon")
        result = {0:stop_value(w)}
        if depth==0:
            return result
        for a in legal(self.c,t,budget)[1:]:
            value = -cost(a)
            for outcome in OUTCOMES:
                p,nxt = observe(self.c,t,w,a,outcome)
                if p:
                    value += p*self._values(t+1,budget-int(a>=3),nxt,depth-1)
            result[a]=value
        return result

    def close(self):
        self._values.cache_clear()


def draw(rng, truth, accuracy):
    return truth if rng.randrange(8)<accuracy else -truth


def world(family, seed):
    rng=random.Random(seed)
    c=Config(family=family,engine_accuracy=rng.randint(5,7),cue_accuracy=rng.randint(5,7),
             reliability_prior=rng.randint(4,7),good_accuracy=rng.randint(5,7),
             bad_accuracy=rng.randint(1,4),hazard=rng.choice((1,2,3)),
             audit_budget=rng.choice((1,2)),
             allowed_actions=rng.choice((ALL_ACTIONS,ALL_ACTIONS,CONSULT_ONLY)))
    e,a,b=(rng.choice((-1,1)) for _ in range(3))
    ra,rb=(draw(rng,1,c.reliability_prior) for _ in range(2))
    z=(e,a,b,ra,rb)
    cues=(draw(rng,a,c.cue_accuracy),draw(rng,b,c.cue_accuracy))
    root=digest([SCHEMA,family,seed,asdict(c)])
    return root,c,cues,z


def event(c, root, t, z, action, stream):
    """Counterfactual common random numbers: trait flips independent of action."""
    r,acc=reaction(c,t,z,action)
    rng=random.Random(int(digest([root,stream,t,action,"observation"])[:16],16))
    dx=draw(rng,z[0]*c.direction(t,action),c.engine_accuracy)
    y=draw(rng,r,acc)
    trng=random.Random(int(digest([root,stream,t,"transition"])[:16],16))
    e,a,b,ra,rb=z
    h=c.flip(t)
    nxt=(e,-a if trng.randrange(8)<h else a,-b if trng.randrange(8)<h else b,ra,rb)
    return (dx,y),nxt


def sample_episode(family, seed):
    root,c,cues,z=world(family,seed)
    rng=random.Random(seed^0x71AD)
    w=initial(c,cues)
    oracle=Oracle(c)
    public=[];gold=[]
    b=c.audit_budget
    try:
        for t in range(c.horizon+1):
            acts=legal(c,t,b)
            q=oracle.q(t,b,w)
            one=oracle.q(t,b,w,min(1,c.horizon-t))
            public.append({"t":t,"budget":b,"legal":list(acts)})
            gold.append({"belief":[str(p) for p in beliefs(w)],
                         "truth":[int(v==1) for v in z],
                         "transition":[str(p) for p in transitions(c,t,w)],
                         "q_full":{str(k):str(v) for k,v in q.items()},
                         "q_one":{str(k):str(v) for k,v in one.items()}})
            if t==c.horizon:
                break
            a=rng.choice(acts[1:])
            outcome,z=event(c,root,t,z,a,"offline")
            p,w=observe(c,t,w,a,outcome)
            if not p:
                raise AssertionError("sampled impossible outcome")
            public[-1].update({"action":a,"outcome":list(outcome)})
            b-=int(a>=3)
    finally:
        oracle.close()
    return ({"id":root,"family":family,"config":asdict(c),"cues":list(cues),"steps":public},
            {"id":root,"targets":gold,"evidence":"independent exact finite HMM and full-horizon Bellman"})


def roots(split,count,seed):
    if split not in ("train","dev","ood","policy") or not 1<=count<=128:
        raise ValueError("bounded named split")
    fams=OOD if split=="ood" else tuple(FAMILIES) if split=="policy" else ORDINARY
    return [(f,int(digest([SCHEMA,split,seed,f,i])[:15],16)) for f in fams for i in range(count)]


def dataset(split,count,seed):
    return [sample_episode(f,s) for f,s in roots(split,count,seed)]
