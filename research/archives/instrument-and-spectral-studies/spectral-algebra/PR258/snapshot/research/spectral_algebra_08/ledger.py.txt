"""Transactional proof coverage ledger and cold verifier for SA-08."""

import copy
import heapq
import json

from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, mini_bucket
from research.spectral_algebra_08.dual import replay


def key_of(row):
    return tuple(tuple(x) for x in row['fixed'])


def verify_node(factors, n, row, key, inherited):
    if key_of(row) != key or tuple(sorted(key)) != key:
        raise ValueError('wrong key')
    if len(dict(key)) != len(key) or any(type(v) is not int or type(x) is not int or not 0 <= v < n
                                        or not 0 <= x < 3 for v, x in key):
        raise ValueError('invalid conditioning')
    remaining = set(range(n)) - dict(key).keys()
    residual = conditioned(factors, dict(key))
    bounds = [inherited]
    if not row['evidence']:
        raise ValueError('missing evidence')
    for e in row['evidence']:
        cap, order, value = e['cap'], e['order'], e['lower']
        if cap not in (5, 7) or sorted(order) != sorted(remaining) or type(value) is not int:
            raise ValueError('invalid evidence')
        # Replay a checked objective-preserving shift; independently evaluate with reference interpreter.
        shifted = replay(residual, e.get('moves', []))
        if mini_bucket(shifted, order, cap)[0] != value:
            raise ValueError('false bound')
        bounds.append(value)
    if type(row['lower']) is not int or max(bounds) != row['lower']:
        raise ValueError('wrong inherited lower bound')
    v = row['branch']
    if v is not None and (type(v) is not int or v not in remaining):
        raise ValueError('invalid branch')
    return row['lower']


def audit(p, result):
    """Cold replay from problem, with full ternary coverage; malformed proofs fail closed."""
    try:
        if type(result['upper']) is not int or not p.verify(result['upper'], tuple(result['path'])):
            return False
        factors = Relaxation(p).factors
        records = {key_of(r): r for r in result['proof']}
        if len(records) != len(result['proof']):
            return False
        seen, leaves = set(), []

        def visit(key, inherited):
            if key in seen:
                raise ValueError('repeated record')
            seen.add(key)
            row = records[key]
            lb = verify_node(factors, p.n, row, key, inherited)
            v = row['branch']
            if v is None:
                leaves.append(lb)
            else:
                for x in range(3):
                    visit(tuple(sorted((*key, (v, x)))), lb)

        visit((), 0)
        return (seen == records.keys() and bool(leaves) and result['lower'] == min(result['upper'], min(leaves))
                and result['gap'] == result['upper'] - result['lower'])
    except (ValueError, TypeError, KeyError, IndexError, AssertionError, OverflowError):
        return False


class Ledger:
    """One problem per ledger. Verify only new evidence, commit complete branches atomically in memory."""

    def __init__(self, p, root, upper, path):
        self.p = p
        self.factors = Relaxation(p).factors
        if root['branch'] is not None or not p.verify(upper, tuple(path)):
            raise ValueError('invalid root incumbent')
        verify_node(self.factors, p.n, root, (), 0)
        self.records = {(): copy.deepcopy(root)}
        self.leaves = {(): root['lower']}
        self.heap = [(root['lower'], ())]
        self.upper, self.path = upper, tuple(path)
        self.checks = 1
        self.incumbent_checks = 1

    def commit(self, parent, v, children, upper, path):
        if parent not in self.leaves or type(v) is not int or not 0 <= v < self.p.n or v in dict(parent):
            raise ValueError('invalid parent or branch')
        expected = {tuple(sorted((*parent, (v, x)))) for x in range(3)}
        if len(children) != 3 or {key_of(r) for r in children} != expected or expected & self.records.keys():
            raise ValueError('incomplete or duplicate transaction')
        if upper > self.upper:
            raise ValueError('incumbent worsens')
        candidate = (upper, tuple(path))
        changed = candidate != (self.upper, self.path)
        if changed and not self.p.verify(*candidate):
            raise ValueError('invalid incumbent')
        for row in children:
            if row['branch'] is not None:
                raise ValueError('child must be a leaf')
            verify_node(self.factors, self.p.n, row, key_of(row), self.leaves[parent])
        # All checks completed before mutation. Serialized snapshots use atomic_write.
        stored = [copy.deepcopy(r) for r in children]
        self.records[parent]['branch'] = v
        del self.leaves[parent]
        for row in stored:
            k = key_of(row)
            self.records[k] = row
            self.leaves[k] = row['lower']
            heapq.heappush(self.heap, (row['lower'], k))
        self.upper, self.path = candidate
        self.checks += 3
        self.incumbent_checks += int(changed)

    def snapshot(self):
        while self.heap[0][1] not in self.leaves:
            heapq.heappop(self.heap)
        lower = min(self.upper, self.heap[0][0])
        # Deep copy prevents future branch writes from mutating a previously published proof.
        return dict(lower=lower, upper=self.upper, gap=self.upper-lower, path=self.path,
                    proof=copy.deepcopy(list(self.records.values())))

    def fingerprint(self):
        return json.dumps(self.snapshot(), sort_keys=True)
