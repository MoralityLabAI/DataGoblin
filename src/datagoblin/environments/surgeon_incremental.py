"""Incremental query certificates under separate record and summary limits."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from time import perf_counter

from datagoblin.environments import surgeon_adaptive as ad
from datagoblin.environments import surgeon_anytime as at
from datagoblin.environments import surgeon_bounded as sb


@dataclass(frozen=True)
class Proof:
    record: at.Record
    screened: tuple[int, ...] = ()
    admitted: tuple[int, ...] = ()


@dataclass
class State:
    base: at.Record
    record: at.Record
    legal_count: int | None = None
    screens: dict = field(default_factory=dict)
    admitted: dict = field(default_factory=dict)


def bounds(base, legal_count, summaries):
    """Unseen alternatives retain the original parent upper bound."""
    if not summaries:
        return base
    low, high, choice = 0, 0, -1
    for i in sorted(summaries):
        a, b = summaries[i]
        if a > low:
            low, choice = a, i
        high = max(high, b)
    if len(summaries) < legal_count:
        high = base.upper
    return at.Record(low, min(base.upper, high), True, choice)


def pair(domain, key, left, right):
    cost = domain.a * domain.mass(key[0])
    return left.lower + right.lower - cost, left.upper + right.upper - cost


class Incremental:
    def __init__(self, domain, capacity, summary_capacity=4096):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('positive record capacity required')
        if type(summary_capacity) is not int or summary_capacity < 0:
            raise ValueError('invalid summary capacity')
        self.domain, self.capacity, self.summary_capacity = domain, capacity, summary_capacity
        self.states, self.parents = {}, defaultdict(set)
        self.stats = Counter()
        self.reason = 'not_started'

    def grow(self, capacity, summary_capacity=None):
        if summary_capacity is None:
            summary_capacity = self.summary_capacity
        if (type(capacity) is not int or type(summary_capacity) is not int
                or capacity < self.capacity or summary_capacity < self.summary_capacity):
            raise ValueError('capacities may only grow')
        self.capacity, self.summary_capacity = capacity, summary_capacity

    def ensure(self, key):
        if key not in self.states:
            if len(self.states) >= self.capacity:
                raise RuntimeError('record cap exceeded')
            base = self.domain.base(*key)
            self.states[key] = State(base, base)
            self.stats['peak_records'] = max(self.stats['peak_records'], len(self.states))
        return self.states[key]

    def edges(self, key):
        self.stats['enumerations'] += 1
        edges = {i: (lo, hi) for i, lo, hi in self.domain.edges(*key)}
        self.states[key].legal_count = len(edges)
        return edges

    def refresh(self, key):
        state = self.states[key]
        summaries = dict(state.screens)
        for i, (lo, hi) in state.admitted.items():
            summaries[i] = pair(self.domain, key, self.states[lo].record, self.states[hi].record)
        record = bounds(state.base, state.legal_count, summaries)
        old = state.record
        assert old.lower <= record.lower <= record.upper <= old.upper
        state.record = record
        self.stats['summary_updates'] += len(summaries)
        return summaries

    def propagate(self, key):
        ancestors, pending = {key}, [key]
        while pending:
            for parent in self.parents[pending.pop()]:
                if parent not in ancestors:
                    ancestors.add(parent)
                    pending.append(parent)
        for node in sorted(ancestors, key=lambda k: k[1]):
            self.refresh(node)

    def screen(self, key, i, edge):
        if self.stats['screens'] >= self.summary_capacity:
            self.reason = 'summary_limit'
            return False
        state = self.states[key]
        if i in state.screens:
            raise ValueError('already screened')
        left, right = (self.domain.base(*child) for child in edge)
        state.screens[i] = pair(self.domain, key, left, right)
        self.stats['screens'] += 1
        self.propagate(key)
        return True

    def admit(self, key, i, edge):
        state = self.states[key]
        missing = {child for child in edge if child not in self.states}
        if len(self.states) + len(missing) > self.capacity:
            self.reason = 'state_limit'
            return False
        staged = {child: self.domain.base(*child) for child in missing}
        self.states.update({child: State(base, base) for child, base in staged.items()})
        self.stats['peak_records'] = max(self.stats['peak_records'], len(self.states))
        state.admitted[i] = edge
        for child in edge:
            self.parents[child].add(key)
        self.stats['admissions'] += 1
        self.propagate(key)
        return True

    def step(self, root):
        key = root
        while True:
            state = self.states[key]
            edges = self.edges(key)
            unseen = sorted(edges.keys() - state.screens.keys())
            if unseen:
                i = unseen[0]
                return self.screen(key, i, edges[i])
            summaries = self.refresh(key)
            # With every alternative screened, refine an optimistic query.
            i = max(summaries, key=lambda j: (summaries[j][1], summaries[j][0], -j))
            if i not in state.admitted:
                return self.admit(key, i, edges[i])
            children = state.admitted[i]
            key = max(children, key=lambda c: self.states[c].record.upper - self.states[c].record.lower)
            if self.states[key].record.upper == self.states[key].record.lower:
                raise AssertionError('optimistic query has no unresolved child')

    def refine(self, root, epsilon=Fraction(0), max_steps=None):
        epsilon = Fraction(epsilon)
        if epsilon < 0 or (max_steps is not None and (type(max_steps) is not int or max_steps < 0)):
            raise ValueError('invalid stopping budget')
        state = self.ensure(root)
        target = epsilon * self.domain.b * self.domain.mass(root[0])
        used = 0
        while state.record.upper - state.record.lower > target:
            if max_steps is not None and used >= max_steps:
                self.reason = 'step_limit'
                break
            if not self.step(root):
                break
            used += 1
            self.stats['steps'] += 1
        else:
            self.reason = 'tolerance'
        return state.record

    def certificate(self, root):
        proof, pending = {}, [root]
        while pending:
            key = pending.pop()
            if key in proof:
                continue
            state = self.states[key]
            proof[key] = Proof(state.record, tuple(sorted(state.screens)), tuple(sorted(state.admitted)))
            pending.extend(child for edge in state.admitted.values() for child in edge)
        return proof

    def policy(self, key):
        state = self.states[key]
        record = state.record
        if record.query < 0:
            return ad.Policy(recover=record.recover)
        if record.query in state.admitted:
            children = tuple(self.policy(child) for child in state.admitted[record.query])
        else:
            edge = self.edges(key)[record.query]
            children = tuple(ad.Policy(recover=self.domain.base(*child).recover) for child in edge)
        return ad.Policy(record.query, children=children)


def check(domain, root, certificate, capacity, summary_capacity):
    """Recompute every admitted and screened alternative; preserve unseen upper bounds."""
    if type(capacity) is not int or capacity < 1 or len(certificate) > capacity:
        raise ValueError('record cap exceeded')
    if type(summary_capacity) is not int or summary_capacity < 0:
        raise ValueError('invalid summary cap')
    verified, total_screens = {}, 0

    def visit(key):
        nonlocal total_screens
        if key in verified:
            return verified[key]
        if key not in certificate:
            raise ValueError('missing certificate state')
        proof = certificate[key]
        if type(proof) is not Proof or type(proof.record) is not at.Record:
            raise ValueError('invalid proof')
        record = proof.record
        if (type(record.lower) is not int or type(record.upper) is not int or type(record.query) is not int
                or type(record.expanded) is not bool or type(record.recover) is not bool
                or type(proof.screened) is not tuple or type(proof.admitted) is not tuple):
            raise ValueError('invalid record')
        base = domain.base(*key)
        if any(type(q) is not int for q in (*proof.screened, *proof.admitted)):
            raise ValueError('invalid query identifier')
        screens, admitted = set(proof.screened), set(proof.admitted)
        if (len(screens) != len(proof.screened) or len(admitted) != len(proof.admitted)
                or not admitted <= screens or (screens and base.lower == base.upper)):
            raise ValueError('invalid alternative sets')
        total_screens += len(screens)
        if total_screens > summary_capacity:
            raise ValueError('summary cap exceeded')
        edges = {i: (lo, hi) for i, lo, hi in domain.edges(*key)} if screens else {}
        if not screens <= edges.keys():
            raise ValueError('unknown query')
        summaries = {}
        for i in screens:
            children = edges[i]
            left, right = (visit(child) if i in admitted else domain.base(*child) for child in children)
            summaries[i] = pair(domain, key, left, right)
        expected = bounds(base, len(edges), summaries)
        if record != expected:
            raise ValueError('invalid interval or witness')
        verified[key] = expected
        return expected

    result = visit(root)
    if len(verified) != len(certificate):
        raise ValueError('unreachable certificate state')
    return result


def campaign():
    rows = []
    for family, width, h in (('proxy', 8, 3), ('chain', 8, 2), ('ladder', 16, 2), ('chain', 64, 1)):
        root = (0, 0), h

        def fresh(f=family, n=width):
            return sb.FactorDomain(sb.make_graph(n, f))

        domain = fresh()
        start = perf_counter()
        opt, _, exact_backups = sb.exact(domain, root)
        exact_s = perf_counter() - start
        for cap in (8, 32, 128):
            for mode in ('full', 'incremental'):
                domain = fresh()
                planner = sb.Bounded(domain, cap) if mode == 'full' else Incremental(domain, cap, 512)
                start = perf_counter()
                if mode == 'full':
                    got = planner.refine(*root, Fraction(1, 10), max_expansions=12)
                else:
                    got = planner.refine(root, Fraction(1, 10), max_steps=128)
                seconds = perf_counter() - start
                count_calls = domain.stats['counts']
                verify = fresh()
                start = perf_counter()
                cert = planner.certificate(root)
                checked = sb.check(verify, root, cert) if mode == 'full' else check(verify, root, cert, cap, 512)
                assert checked == got
                assert sb.replay(verify, root, planner.policy(root)) == got.lower
                check_s = perf_counter() - start
                assert got.lower <= opt <= got.upper and len(cert) <= cap
                scale = domain.b * domain.mass(root[0])
                rows.append({'family': family, 'width': width, 'horizon': h, 'capacity': cap, 'mode': mode,
                             'stop': planner.reason, 'records': len(cert),
                             'gap': float(Fraction(got.upper - got.lower, scale)),
                             'regret': float(Fraction(opt - got.lower, scale)), 'seconds': seconds,
                             'check_s': check_s, 'count_calls': count_calls, 'exact_s': exact_s,
                             'exact_backups': exact_backups, **planner.stats})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
