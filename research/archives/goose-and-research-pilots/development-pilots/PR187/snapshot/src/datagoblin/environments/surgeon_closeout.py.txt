"""Faster exact allocation and deterministic train-only certificate distillation."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

from datagoblin.environments import surgeon_allocation as a
from datagoblin.environments import surgeon_jump as j
from datagoblin.environments import surgeon_teacher as t

TRAIN_SEEDS = (100, 101, 102, 103)


def other_max(values):
    """Maximum excluding each index, including duplicate maxima."""
    i = max(range(len(values)), key=values.__getitem__)
    maximum = values[i]
    second = max((v for k, v in enumerate(values) if k != i), default=0)
    return tuple(second if k == i else maximum for k in range(len(values)))


def edit_less(base, edit, old):
    """Lexicographic comparison of two single-coordinate edits of one vector."""
    i, d = edit
    k, e = old
    for q in sorted({i, k}):
        x, y = (d if q == i else base[q]), (e if q == k else base[q])
        if x != y:
            return x < y
    return False


def fast_exact(menu, budget):
    """Threshold theorem with O(NH) work per threshold, including tie-breaking."""
    j.validate(menu)
    if type(budget) is not int or budget < 0:
        raise ValueError('invalid budget')
    best = t.evaluate(menu, (0,) * len(menu))
    for upper in sorted({v.upper for row in menu for v in row}):
        eligible = tuple(tuple(d for d, v in enumerate(row) if v.upper <= upper) for row in menu)
        if not all(eligible):
            continue
        base = tuple(min(ds, key=lambda d, row=row: (row[d].cost, d))
                     for row, ds in zip(menu, eligible, strict=True))
        levels = [row[d] for row, d in zip(menu, base, strict=True)]
        cost = sum(v.cost for v in levels)
        if cost > budget:
            continue
        lower_others = other_max([v.lower for v in levels])
        upper_others = other_max([v.upper for v in levels])
        choice, key = (0, base[0]), None
        for i, ds in enumerate(eligible):
            for d in ds:
                v = menu[i][d]
                spent = cost - levels[i].cost + v.cost
                if spent > budget:
                    continue
                low, high = max(v.lower, lower_others[i]), max(v.upper, upper_others[i])
                candidate = high - low, -low, spent
                if key is None or candidate < key or (candidate == key and edit_less(base, (i, d), choice)):
                    key, choice = candidate, (i, d)
        i, d = choice
        plan = t.evaluate(menu, (*base[:i], d, *base[i + 1:]))
        if plan.key < best.key:
            best = plan
    return best


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def domain_id(p):
    return digest([p.n, p.masks, p.weights])


def public_exclusion():
    """Known public late-campaign fixture roots, including calibration and packet audits."""
    seeds = (10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 30, 40, 41, 42, 60, 61, 70, 71, 81, 82, 90, 91)
    return {domain_id(t.fixture(n, seed, family))
            for family, n, seed in product(a.FAMILIES, (6, 7), seeds)}


def export(out):
    """Write training rows only. Future oracle costs/values stay in the label, never in input."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen, rows, excluded = set(), [], public_exclusion()
    counts = {'plans': 0, 'actions': 0, 'stops': 0, 'empty_plans': 0, 'deduplicated': 0}
    roots = set()
    for family, n, seed, h in product(a.FAMILIES, (6, 7), TRAIN_SEEDS, (2, 3)):
        p = t.fixture(n, seed, family)
        root_id = domain_id(p)
        if root_id in excluded:
            raise ValueError('public evaluation overlap')
        if (root_id, h) in seen:
            counts['deduplicated'] += 1
            continue
        seen.add((root_id, h))
        roots.add(root_id)
        base = p.base(p.support, h)
        edges = tuple(p.edges(p.support).items())
        if base[0] == base[1]:
            continue
        menu = j.direct_menu(t.make_menu(p, h, 8))
        scale = 20 * p.mass(p.support)
        optimum = t.Engine(p, 4096).solve(p.support, h, h)[0]
        for budget in a.BUDGETS:
            target = fast_exact(menu, budget - 2)
            assert target == j.exact(menu, budget - 2)
            assert j.replay(p, h, 8, menu, target)
            assert target.lower <= optimum <= target.upper
            ledger = a.Ledger(budget - 2)
            ds = [0] * len(edges)
            receipts = [row[0] for row in menu]
            # Deterministic witness-first linearization of the teacher allocation.
            order = sorted((i for i, d in enumerate(target.depths) if d),
                           key=lambda i, target=target, menu=menu: (-menu[i][target.depths[i]].lower,
                              menu[i][target.depths[i]].upper, menu[i][target.depths[i]].cost, i))
            counts['plans'] += 1
            counts['empty_plans'] += int(not order)
            plan_id = digest([root_id, h, budget])
            for step, chosen in enumerate((*order, -1)):
                low, high = a.root(receipts)
                remaining = ledger.budget - ledger.used
                options = [{'query': i, 'coordinate': coord, 'depth': d,
                            'features': a.features(p, h, edge, d, (i, ds[i]), receipts, remaining)}
                           for i, (coord, edge) in enumerate(edges) for d in range(ds[i] + 1, h + 1)]
                state = {'horizon': h, 'remaining_work': remaining,
                         'lower': low, 'upper': high, 'utility_scale': scale,
                         'depths': list(ds), 'options': options}
                if chosen < 0:
                    assert tuple(ds) == target.depths and (low, high) == (target.lower, target.upper)
                    assert ledger.used == target.cost
                    label = {'action': 'stop', 'reason': 'teacher_allocation_complete'}
                    counts['stops'] += 1
                else:
                    depth = target.depths[chosen]
                    before = ledger.used
                    bounds, _ = a.execute(p, h, chosen, depth, 8, ledger)
                    assert bounds == (menu[chosen][depth].lower, menu[chosen][depth].upper)
                    assert ledger.used - before == menu[chosen][depth].cost
                    ds[chosen] = depth
                    receipts[chosen] = t.Level(0, *bounds)
                    label = {'action': 'refine', 'query': chosen, 'depth': depth,
                             'checked_lower': bounds[0], 'checked_upper': bounds[1],
                             'transaction_work': ledger.used - before}
                    counts['actions'] += 1
                rows.append({'schema': 'surgeon-distill-v1', 'split': 'train', 'root_id': root_id,
                             'plan_id': plan_id, 'step': step, 'id': digest([plan_id, step]),
                             'family': family, 'input': state, 'label': label})
    path = out / 'train.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    manifest = {'schema': 'surgeon-distill-manifest-v1', 'split': 'train', 'roots': len(roots),
                'root_horizons': len(seen), 'public_excluded_roots': len(excluded), 'rows': len(rows),
                **counts, 'train_seeds': TRAIN_SEEDS, 'families': a.FAMILIES,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size,
                'teacher_cost_model': 'cold_separable_direct_depth', 'independent_sealed_split': False}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    manifest = export(args.out)
    print(json.dumps({**manifest, 'elapsed_seconds': perf_counter() - start}, indent=2))


if __name__ == '__main__':
    main()
