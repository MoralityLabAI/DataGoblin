"""ATG-14: rational certificates for two affine policy-update coefficients."""

from fractions import Fraction as F
from functools import lru_cache
from heapq import heappop, heappush

from policy_cert import add, exp_neg, log_point, mul, scale, subtract

ZERO = (F(0), F(0))
UNIT = ((F(0), F(1)), (F(0), F(1)))


def absolute(v):
    return max(abs(v[0]), abs(v[1]))


def summed(items):
    lo = hi = F(0)
    for a, b in items:
        lo += a
        hi += b
    return lo, hi


def distribution(logits, values, bits):
    shift = max(logits)
    e = [exp_neg(z - shift, bits) for z in logits]
    lo, hi = summed(e)
    inv = (1 / hi, 1 / lo)
    logz = log_point(lo, bits)[0] + shift, log_point(hi, bits)[1] + shift
    means = [mul(summed(scale(p, v) for p, v in zip(e, row, strict=True)), inv) for row in values]
    return logz, means


@lru_cache(maxsize=16384)
def evaluate(states, point, bits):
    """Per-state KL, KL gradient, reward gain, reward gradient intervals."""
    u, v = point
    rows = []
    for z, a, b, reward in states:
        z = tuple(x - max(z) for x in z)
        a, b, reward = [tuple(x - row[0] for x in row) for row in (a, b, reward)]
        old_z, old = distribution(z, (a, b, reward), bits)
        new = tuple(x + u * y + v * w for x, y, w in zip(z, a, b, strict=True))
        new_z, mean = distribution(new, (a, b, reward, tuple(x*y for x, y in zip(a, reward, strict=True)),
                                         tuple(x*y for x, y in zip(b, reward, strict=True))), bits)
        kl = subtract(subtract(subtract(new_z, old_z), scale(old[0], u)), scale(old[1], v))
        if point == (0, 0):
            kl = ZERO
        kl = max(F(0), kl[0]), max(F(0), kl[1])
        grad = tuple(subtract(mean[i], old[i]) for i in range(2))
        gain = subtract(mean[2], old[2]) if point != (0, 0) else ZERO
        dg = tuple(subtract(mean[3+i], mul(mean[i], mean[2])) for i in range(2))
        ranges = tuple(max(row) - min(row) for row in (a, b, reward))
        rows.append((kl, grad, gain, dg, ranges))
    return tuple(rows)


def combine(rows, weights):
    return summed(scale(v, w) for v, w in zip(rows, weights, strict=True))


def quantities(states, constraints, point, bits):
    rows = evaluate(states, point, bits)
    weights = (F(1, len(rows)),) * len(rows)
    gain = combine([r[2] for r in rows], weights)
    dg = tuple(combine([r[3][j] for r in rows], weights) for j in range(2))
    kl = [combine([r[0] for r in rows], w) for w, _ in constraints]
    dk = [tuple(combine([r[1][j] for r in rows], w) for j in range(2)) for w, _ in constraints]
    return rows, gain, dg, kl, dk


def validate(states, constraints, domain, multipliers, bits):
    if not states or not constraints or bits < 16 or len(domain) != 2:
        raise ValueError("invalid problem")
    for row in states:
        if len(row) != 4 or not row[0] or any(len(x) != len(row[0]) for x in row):
            raise ValueError("invalid state")
        if not all(isinstance(x, F) for v in row for x in v):
            raise TypeError("rational input required")
    for w, b in constraints:
        if len(w) != len(states) or min(w) < 0 or sum(w) != 1 or b <= 0:
            raise ValueError("positive budgets and probability weights required")
        if not all(isinstance(x, F) for x in (*w, b)):
            raise TypeError("rational constraints required")
    if any(not isinstance(x, F) for pair in domain for x in pair) or any(a > b for a,b in domain):
        raise ValueError("invalid rational domain")
    if len(multipliers) != len(constraints) or any(not isinstance(x, F) or x < 0 for x in multipliers):
        raise ValueError("nonnegative rational multipliers required")


def midpoint(box):
    return tuple((a + b) / 2 for a, b in box)


def split(box):
    j = max(range(2), key=lambda i: box[i][1] - box[i][0])
    a, b = box[j]
    if a == b:
        return None
    m = (a + b) / 2
    return tuple(box[:j] + (p,) + box[j+1:] for p in ((a, m), (m, b)))


def feasible(kl, constraints):
    return all(v[1] <= b for v, (_, b) in zip(kl, constraints, strict=True))


def bound(states, constraints, box, multipliers, bits):
    """None upper means a convex tangent excludes the entire box."""
    center = midpoint(box)
    rows, gain, dg, kl, dk = quantities(states, constraints, center, bits)
    h = tuple((b-a)/2 for a,b in box)
    for v, g, (_, budget) in zip(kl, dk, constraints, strict=True):
        if v[0] - sum(absolute(x)*t for x,t in zip(g,h,strict=True)) > budget:
            return None, center, gain, False
    remainder = sum(r[4][2] * (h[0]*r[4][0] + h[1]*r[4][1])**2 / 8 for r in rows) / len(rows)
    upper = gain[1] + sum(absolute(x)*t for x,t in zip(dg,h,strict=True)) + remainder
    # On the feasible subset, reward <= reward - lambda*(KL-budget).
    lag, grad = gain, list(dg)
    for l, k, g, (_, budget) in zip(multipliers, kl, dk, constraints, strict=True):
        lag = subtract(lag, scale(subtract(k, (budget,budget)), l))
        grad = [subtract(a, scale(b,l)) for a,b in zip(grad,g,strict=True)]
    dual_upper = lag[1] + sum(absolute(x)*t for x,t in zip(grad,h,strict=True)) + remainder
    return min(upper, dual_upper), center, gain, feasible(kl,constraints)


def search(states, constraints, *, domain=UNIT, multipliers=None, witnesses=(), bits=40,
           tolerance=F(1, 1000), max_boxes=2000):
    """Return a feasible rational witness and a checked-cover candidate.

    Leaf paths encode repeated longest-side bisections of the entire domain.
    A budget stop yields a valid wider interval (or no feasible witness).
    """
    multipliers = (F(0),)*len(constraints) if multipliers is None else multipliers
    validate(states, constraints, domain, multipliers, bits)
    if tolerance <= 0 or max_boxes < 1:
        raise ValueError("invalid search budget")
    best, lower = None, None
    for p in (midpoint(domain), tuple(a for a,_ in domain), *witnesses):
        if len(p) != 2 or any(not isinstance(x,F) or not a <= x <= b for x,(a,b) in zip(p,domain,strict=True)):
            continue
        _, g, _, k, _ = quantities(states,constraints,p,bits)
        if feasible(k,constraints) and (lower is None or g[0] > lower):
            best, lower = p, g[0]
    heap, leaves = [], {}
    visited = 0

    def insert(path, box):
        nonlocal best, lower, visited
        upper, p, g, good = bound(states,constraints,box,multipliers,bits)
        visited += 1
        if good and (lower is None or g[0] > lower):
            best, lower = p, g[0]
        if upper is None or (lower is not None and upper <= lower+tolerance):
            leaves[path] = upper
        else:
            heappush(heap, (-upper,path,box))

    insert('',domain)
    while heap and visited+2 <= max_boxes:
        neg, path, box = heappop(heap)
        if lower is not None and -neg <= lower+tolerance:
            leaves[path] = -neg
            continue
        children = split(box)
        if children is None:
            leaves[path] = -neg
            continue
        for digit, child in zip('01',children,strict=True):
            insert(path+digit,child)
    for neg,path,_ in heap:
        leaves[path] = -neg
    uppers = [x for x in leaves.values() if x is not None]
    return {"point":best,"lower":lower,"upper":max(uppers,default=None),"leaves":tuple(sorted(leaves)),
            "visited":visited,"bits":bits,"multipliers":multipliers}


def verify(states,constraints,cert,domain=UNIT):
    """Rebuild the entire box cover and recompute each bound, ignoring search history."""
    bits, mult = cert['bits'], cert['multipliers']
    validate(states,constraints,domain,mult,bits)
    paths = cert['leaves']
    if not paths or len(set(paths)) != len(paths) or any(set(p)-set('01') for p in paths):
        return False
    ordered = sorted(paths)
    if any(b.startswith(a) for a,b in zip(ordered,ordered[1:])) or sum(F(1,2**len(p)) for p in paths) != 1:
        return False
    values = []
    for path in paths:
        box = domain
        for digit in path:
            children = split(box)
            if children is None:
                return False
            box = children[int(digit)]
        upper,*_ = bound(states,constraints,box,mult,bits)
        if upper is not None:
            values.append(upper)
    if cert['upper'] != max(values,default=None):
        return False
    p = cert['point']
    if p is None:
        return cert['lower'] is None
    if len(p)!=2 or any(not isinstance(x,F) or not a<=x<=b for x,(a,b) in zip(p,domain,strict=True)):
        return False
    _,gain,_,kl,_ = quantities(states,constraints,p,bits)
    return feasible(kl,constraints) and cert['lower']==gain[0] and cert['upper'] is not None and cert['lower']<=cert['upper']
