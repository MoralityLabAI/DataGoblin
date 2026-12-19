"""State-capped anytime search with an exact weighted factor-graph domain."""
from __future__ import annotations

import json
from collections import Counter, OrderedDict, defaultdict
from fractions import Fraction
from time import perf_counter

from datagoblin.environments import surgeon_anytime as at
from datagoblin.environments import surgeon_connected as sc
from datagoblin.environments import surgeon_factor as sf


class FactorDomain:
    def __init__(self, graph, penalty=Fraction(1, 20), count_capacity=4096):
        self.g = graph
        self.penalty = Fraction(penalty)
        if self.penalty < 0 or type(count_capacity) is not int or count_capacity < 0:
            raise ValueError('invalid penalty or count capacity')
        self.a, self.b = self.penalty.numerator, self.penalty.denominator
        self.capacity = count_capacity
        self.counts = OrderedDict()
        self.stats = Counter()
        self.all_bad = tuple(f for factors in graph.violations for f in factors)

    def count(self, evidence, action=-1):
        key = evidence, action
        if key in self.counts:
            self.counts.move_to_end(key)
            self.stats['count_hits'] += 1
            return self.counts[key]
        extra = () if action == -1 else self.all_bad if action == -2 else self.g.violations[action]
        value = self.g.count(*evidence, extra, self.stats)
        if self.capacity:
            if len(self.counts) == self.capacity:
                self.counts.popitem(last=False)
            self.counts[key] = value
            self.stats['count_peak'] = max(self.stats['count_peak'], len(self.counts))
        return value

    def mass(self, evidence):
        return self.count(evidence)

    def base(self, evidence, h):
        if type(h) is not int or not 0 <= h <= self.g.n:
            raise ValueError('invalid horizon')
        mass = self.mass(evidence)
        if not mass:
            raise ValueError('impossible evidence')
        bad = tuple(self.count(evidence, i) for i in range(len(self.g.violations)))
        if 0 in bad:
            value = self.b * mass
            return at.Record(value, value, recover=True)
        if not h or not any(v < mass for v in bad):
            return at.Record(0, 0)
        # Joint complement may increase induced width. Use a valid union bound on cap failure.
        try:
            recoverable = mass - self.count(evidence, -2)
        except RuntimeError as exc:
            if 'scope cap' not in str(exc):
                raise
            recoverable = min(mass, sum(mass - v for v in bad))
            self.stats['union_fallbacks'] += 1
        return at.Record(0, max(0, self.b * recoverable - self.a * mass))

    def edges(self, evidence, h):
        known, ones = evidence
        if h:
            # Disconnected nuisance components carry no conditional information about actions.
            for i in self.g.live:
                bit = 1 << i
                if known & bit:
                    continue
                lo, hi = (known | bit, ones), (known | bit, ones | bit)
                if self.mass(lo) and self.mass(hi):
                    yield i, (lo, h - 1), (hi, h - 1)

    def backup(self, key, edges, records):
        cost = self.a * self.mass(key[0])
        lower, upper, choice = 0, 0, -1
        for i, lo, hi in edges:
            low = records[lo].lower + records[hi].lower - cost
            high = records[lo].upper + records[hi].upper - cost
            if low > lower:
                lower, choice = low, i
            upper = max(upper, high)
        return at.Record(lower, min(self.base(*key).upper, upper), True, choice)


class Bounded(at.Anytime):
    """Stop before admitting an expansion exceeding the retained-record cap."""

    def __init__(self, domain, capacity, proposer=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('positive state capacity required')
        self.domain, self.capacity, self.proposer = domain, capacity, proposer
        self.records, self.graph = {}, {}
        self.parents = defaultdict(set)
        self.stats = Counter()
        self.reason = 'not_started'

    def ensure(self, key):
        if key not in self.records and len(self.records) >= self.capacity:
            raise RuntimeError('state capacity exhausted')
        result = super().ensure(key)
        self.stats['peak_records'] = max(self.stats['peak_records'], len(self.records))
        return result

    def grow(self, capacity):
        if type(capacity) is not int or capacity < self.capacity:
            raise ValueError('capacity may only grow')
        self.capacity = capacity

    def expand(self, key):
        old = self.ensure(key)
        if old.expanded or old.lower == old.upper:
            raise ValueError('state cannot be refined')
        edges = tuple(self.domain.edges(*key))
        missing = {child for edge in edges for child in edge[1:] if child not in self.records}
        if len(self.records) + len(missing) > self.capacity:
            return False
        # Evaluate prospective records before mutating the certificate DAG.
        staged = {child: self.domain.base(*child) for child in missing}
        self.records.update(staged)
        self.stats['states'] += len(staged)
        self.stats['peak_records'] = max(self.stats['peak_records'], len(self.records))
        self.graph[key] = edges
        for _, lo, hi in edges:
            self.parents[lo].add(key)
            self.parents[hi].add(key)
        self.stats['expansions'] += 1
        self.stats['edges_created'] += len(edges)
        ancestors, pending = {key}, [key]
        while pending:
            for parent in self.parents[pending.pop()]:
                if parent not in ancestors:
                    ancestors.add(parent)
                    pending.append(parent)
        for parent in sorted(ancestors, key=lambda k: k[1]):
            prior = self.records[parent]
            record = self.domain.backup(parent, self.graph[parent], self.records)
            assert prior.lower <= record.lower <= record.upper <= prior.upper
            self.records[parent] = record
            self.stats['edge_updates'] += len(self.graph[parent])
        return True

    def refine(self, s, h, epsilon=Fraction(0), max_expansions=None):
        epsilon = Fraction(epsilon)
        if epsilon < 0 or (max_expansions is not None and
                           (type(max_expansions) is not int or max_expansions < 0)):
            raise ValueError('invalid stopping budget')
        root = s, h
        record = self.ensure(root)
        target = epsilon * self.domain.b * self.domain.mass(s)
        used = 0
        while record.upper - record.lower > target:
            if max_expansions is not None and used >= max_expansions:
                self.reason = 'expansion_limit'
                break
            if not self.expand(self.frontier(root)):
                self.reason = 'state_limit'
                break
            used += 1
            record = self.records[root]
        else:
            self.reason = 'tolerance'
        return record


def check(domain, root, certificate):
    """Reconstruct all alternatives in the reachable interval DAG."""
    verified = {}

    def visit(key):
        if key in verified:
            return verified[key]
        if key not in certificate:
            raise ValueError('missing certificate state')
        record = certificate[key]
        if (type(record) is not at.Record or type(record.lower) is not int or type(record.upper) is not int
                or type(record.expanded) is not bool or type(record.recover) is not bool
                or type(record.query) is not int):
            raise ValueError('invalid record')
        base = domain.base(*key)
        if record.expanded:
            if base.lower == base.upper:
                raise ValueError('expanded closed state')
            edges = tuple(domain.edges(*key))
            for _, lo, hi in edges:
                visit(lo)
                visit(hi)
            expected = domain.backup(key, edges, verified)
        else:
            expected = base
        if record != expected:
            raise ValueError('invalid interval or witness')
        verified[key] = record
        return record

    result = visit(root)
    if len(verified) != len(certificate):
        raise ValueError('unreachable certificate state')
    return result


def replay(domain, key, policy):
    """Check lower policy on original weighted factors."""
    evidence, _ = key
    mass = domain.mass(evidence)
    if not mass:
        raise ValueError('impossible evidence')
    if policy.query == -1:
        if policy.children or (policy.recover and not any(
                domain.count(evidence, i) == 0 for i in range(len(domain.g.violations)))):
            raise ValueError('uncertified recovery')
        return domain.b * mass if policy.recover else 0
    if policy.recover or len(policy.children) != 2:
        raise ValueError('invalid policy')
    children = next((edge[1:] for edge in domain.edges(*key) if edge[0] == policy.query), None)
    if children is None:
        raise ValueError('invalid query')
    value = sum(replay(domain, child, sub) for child, sub in zip(children, policy.children, strict=True))
    return value - domain.a * mass


def exact(domain, root):
    """Full scalar DP, independent of interval search."""
    memo, stats = {}, Counter()

    def solve(key):
        if key not in memo:
            base = domain.base(*key)
            value = base.lower
            if base.upper > base.lower:
                cost = domain.a * domain.mass(key[0])
                for _, lo, hi in domain.edges(*key):
                    value = max(value, solve(lo) + solve(hi) - cost)
                    stats['backups'] += 1
            memo[key] = value
        return memo[key]

    return solve(root), len(memo), stats['backups']


def make_graph(n, family):
    if family == 'proxy':
        return sf.fixture(n, 4)[0]
    factors, _ = sc.connected(n, family)
    rules = ((0, (1, 2)), (1, (n - 1, n)))
    return sc.ScheduledGraph(n, factors, rules, mode='minscope')


def campaign():
    rows = []
    for family, n, h in (('proxy', 8, 3), ('chain', 8, 2), ('chain', 12, 2),
                         ('ladder', 16, 2), ('chain', 64, 1)):
        root = (0, 0), h
        domain = FactorDomain(make_graph(n, family))
        start = perf_counter()
        optimum, exact_states, exact_backups = exact(domain, root)
        exact_s = perf_counter() - start
        for cap in (32, 128, 512):
            domain = FactorDomain(make_graph(n, family))
            planner = Bounded(domain, cap)
            start = perf_counter()
            result = planner.refine(*root, Fraction(1, 10), max_expansions=12)
            seconds = perf_counter() - start
            stats = dict(domain.stats)
            fresh = FactorDomain(make_graph(n, family))
            start = perf_counter()
            cert = planner.certificate(root)
            assert check(fresh, root, cert) == result
            assert replay(fresh, root, planner.policy(root)) == result.lower
            check_s = perf_counter() - start
            assert result.lower <= optimum <= result.upper
            assert len(cert) <= cap and len(planner.records) <= cap
            scale = domain.b * domain.mass(root[0])
            rows.append({'family': family, 'width': n, 'horizon': h, 'capacity': cap,
                         'stop': planner.reason, 'gap': float(Fraction(result.upper - result.lower, scale)),
                         'regret': float(Fraction(optimum - result.lower, scale)), 'seconds': seconds,
                         'check_s': check_s, 'exact_s': exact_s, 'exact_states': exact_states,
                         'exact_backups': exact_backups, **planner.stats, 'domain': stats})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
