"""Analytic acquisition signal for integer min-marginal shifts."""
from research.spectral_algebra_08.dual import marginal, rebalance, touching, unary_bound


def delta(factors, v):
    ms = [marginal(*factors[i], v) for i in touching(factors, v)]
    if len(ms) < 2:
        return 0
    totals = [sum(int(m[x]) for m in ms) for x in range(3)]
    return min(totals) - sum(int(m.min()) for m in ms)


def selective(factors, order, limit=8, policy='gain'):
    """Choose at most limit variables using the initial exact unary gain signal."""
    if limit < 0 or policy not in ('gain', 'prefix'):
        raise ValueError('invalid selection policy')
    if policy == 'gain':
        selected = [v for gain, v in sorted((-delta(factors, v), v) for v in order) if gain < 0][:limit]
    else:
        selected = list(order[:limit])
    return rebalance(factors, selected, 1)


def counterfactual(factors, order, cap, cache):
    """Evaluate individual shifts on the same frozen residual."""
    base = cache.get(factors, order, cap)[0]
    rows = []
    for v in order:
        if len(touching(factors, v)) < 2:
            continue
        transformed, moves = rebalance(factors, (v,), 1)
        gain = delta(factors, v)
        assert unary_bound(transformed) - unary_bound(factors) == gain
        value = cache.get(transformed, order, cap)[0]
        rows.append(dict(variable=v, delta=gain, mb_gain=value-base, moves=len(moves)))
    return rows
