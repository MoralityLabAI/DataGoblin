"""ATG-13: exact rational bounds for affine categorical policy updates."""

from fractions import Fraction as F
from functools import lru_cache


def down(x, bits):
    s = 1 << bits
    return F(x.numerator * s // x.denominator, s)


def up(x, bits):
    return -down(-x, bits)


def exp_neg(x, bits):
    """Enclose exp(x) for rational x <= 0, by alternating series and squaring."""
    assert x <= 0 and bits >= 16
    if x == 0:
        return F(1), F(1)
    k = 0
    while x < -F(1, 2):
        x /= 2
        k += 1
    work = bits + k + 8
    total = term = F(1)
    j = 0
    while True:
        j += 1
        term *= x / j
        total += term
        if abs(term) <= F(1, 1 << work):
            lo, hi = sorted((total, total - term))
            break
    lo, hi = down(lo, work), up(hi, work)
    for _ in range(k):
        lo, hi = down(lo * lo, work), up(hi * hi, work)
    return down(lo, bits), up(hi, bits)


def log_unit(x, bits):
    """Enclose log(x) for 1 <= x <= 2 by the atanh series."""
    assert 1 <= x <= 2
    y = (x - 1) / (x + 1)
    power = y
    total = F(0)
    j = 1
    while True:
        total += 2 * power / j
        power *= y * y
        j += 2
        tail = 2 * power / (j * (1 - y * y))
        if tail <= F(1, 1 << (bits + 4)):
            return down(total, bits), up(total + tail, bits)


@lru_cache(maxsize=32)
def log_two(bits):
    return log_unit(F(2), bits)


def log_point(x, bits):
    assert x > 0
    k = 0
    while x < 1:
        x *= 2
        k -= 1
    while x > 2:
        x /= 2
        k += 1
    a, b = log_unit(x, bits)
    l, h = sorted(v * k for v in log_two(bits))
    return a + l, b + h


def mul(a, b):
    v = [x * y for x in a for y in b]
    return min(v), max(v)


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def scale(a, x):
    return tuple(sorted(v * x for v in a))


def moments(logits, values, bits):
    """Enclose log partition and categorical expectation, with rational logits."""
    offset = max(logits)
    e = [exp_neg(x - offset, bits) for x in logits]
    z = (sum(v[0] for v in e), sum(v[1] for v in e))
    assert z[0] >= 1
    logz = log_point(z[0], bits)[0] + offset, log_point(z[1], bits)[1] + offset
    numerator = (F(0), F(0))
    for v, w in zip(e, values, strict=True):
        numerator = add(numerator, scale(v, w))
    expectation = mul(numerator, (1 / z[1], 1 / z[0]))
    return logz, expectation


@lru_cache(maxsize=4096)
def base(logits, direction, bits):
    return moments(logits, direction, bits)


def kl(state, step, bits):
    logits, direction = state
    if not step or min(direction) == max(direction):
        return F(0), F(0)
    # Remove arbitrary action-independent shifts before subtracting partitions.
    logits = tuple(x - max(logits) for x in logits)
    direction = tuple(d - direction[0] for d in direction)
    z0, mean = base(logits, direction, bits)
    z1, _ = moments(tuple(x + step * d for x, d in zip(logits, direction, strict=True)),
                    direction, bits)
    lo, hi = subtract(subtract(z1, z0), scale(mean, step))
    return max(F(0), lo), max(F(0), hi)


def validate(states, constraints, cap):
    if not states or not constraints or cap < 0:
        raise ValueError("nonempty problem and nonnegative cap required")
    for logits, direction in states:
        if not logits or len(logits) != len(direction):
            raise ValueError("invalid state shape")
        if not all(isinstance(x, F) for x in logits + direction):
            raise TypeError("use exact Fraction inputs")
    for weights, budget in constraints:
        if len(weights) != len(states) or sum(weights) != 1 or min(weights) < 0 or budget < 0:
            raise ValueError("invalid constraint")
        if not all(isinstance(x, F) for x in (*weights, budget)):
            raise TypeError("use exact Fraction constraints")
    if not isinstance(cap, F):
        raise TypeError("use exact Fraction cap")


@lru_cache(maxsize=4096)
def variance(logits, direction, bits):
    """Positive pairwise sum, avoiding E[d^2]-E[d]^2 cancellation."""
    offset = max(logits)
    e = [exp_neg(x - offset, bits) for x in logits]
    zlo, zhi = sum(v[0] for v in e), sum(v[1] for v in e)
    lo = hi = F(0)
    for i in range(len(e)):
        for j in range(i):
            weight = (direction[i] - direction[j]) ** 2
            lo += e[i][0] * e[j][0] * weight
            hi += e[i][1] * e[j][1] * weight
    return lo / zhi**2, hi / zlo**2


def curvature(state, step, bits):
    """Cancellation-free KL bound via the tilted variance sandwich."""
    logits, direction = state
    rho = step * (max(direction) - min(direction))
    if not rho:
        return F(0), F(0)
    elo, _ = exp_neg(-rho, bits)
    if not elo:
        return F(0), None
    v, w = variance(logits, direction, bits)
    return step**2 * elo * v / 2, step**2 * w / (2 * elo)


def check_bounds(bounds, constraints):
    verdict = "inside"
    for weights, budget in constraints:
        lo = sum(w * v[0] for w, v in zip(weights, bounds, strict=True))
        if lo > budget:
            return "outside"
        if any(w and v[1] is None for w, v in zip(weights, bounds, strict=True)):
            verdict = "unknown"
        else:
            hi = sum(w * v[1] for w, v in zip(weights, bounds, strict=True) if w)
            if hi > budget:
                verdict = "unknown"
    return verdict


def classify(states, constraints, step, bits):
    # Strict monotonicity decides the zero-budget case, even at tiny steps.
    active = [min(d) != max(d) for _, d in states]
    if step > 0 and any(b == 0 and any(w > 0 and a for w, a in zip(ws, active, strict=True))
                        for ws, b in constraints):
        return "outside"
    if all(step * (max(d) - min(d)) <= F(1, 16) for _, d in states):
        verdict = check_bounds([curvature(state, step, bits) for state in states], constraints)
        if verdict != "unknown":
            return verdict
    return check_bounds([kl(state, step, bits) for state in states], constraints)


def decide(states, constraints, step, precisions):
    for bits in precisions:
        verdict = classify(states, constraints, step, bits)
        if verdict != "unknown":
            return verdict, bits
    return "unknown", precisions[-1]


def search(states, constraints, cap, *, width=F(1, 1 << 20), precisions=(32, 64, 96), steps=80):
    """Bracket maximum feasible step; unknown endpoints never count as feasible."""
    validate(states, constraints, cap)
    if width <= 0 or steps < 0 or not precisions or min(precisions) < 16:
        raise ValueError("invalid search budget")
    lo, hi, lb = F(0), cap, precisions[0]
    verdict, hb = decide(states, constraints, hi, precisions)
    if verdict == "inside":
        return (cap, cap, hb, hb, "cap")
    if verdict == "unknown":
        # hi remains a valid domain bound, but is not an infeasibility witness.
        hb = 0
    for _ in range(steps):
        if hi - lo <= width:
            break
        # If midpoint is unresolved, try points on both sides before stopping.
        for mid in ((lo + hi) / 2, (3 * lo + hi) / 4, (lo + 3 * hi) / 4):
            verdict, bits = decide(states, constraints, mid, precisions)
            if verdict == "inside":
                lo, lb = mid, bits
                break
            if verdict == "outside":
                hi, hb = mid, bits
                break
        else:
            break
    return (lo, hi, lb, hb, "bracket" if hi - lo <= width else "partial")


def verify(states, constraints, cap, certificate, width=F(1, 1 << 20)):
    """Check endpoints from scratch. Upper endpoint may be the domain cap."""
    validate(states, constraints, cap)
    lo, hi, lb, hb, status = certificate
    if not isinstance(lo, F) or not isinstance(hi, F) or lb < 16 or (hb and hb < 16):
        return False
    if not 0 <= lo <= hi <= cap or classify(states, constraints, lo, lb) != "inside":
        return False
    if status == "cap":
        return lo == hi == cap
    return (status in ("bracket", "partial") and (status != "bracket" or hi - lo <= width) and
            ((hb == 0 and hi == cap) or (hb > 0 and classify(states, constraints, hi, hb) == "outside")))


def reward_gain(logits, direction, rewards, step, bits=64):
    old = moments(logits, rewards, bits)[1]
    new = moments(tuple(x + step * d for x, d in zip(logits, direction, strict=True)), rewards, bits)[1]
    return subtract(new, old)
