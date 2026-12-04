"""CI-12+ creative induction gym. Python 3.10+, standard library only."""
import argparse
import collections
import csv
import itertools
import json
import random
from pathlib import Path

CAP, WORK_CAP, SOURCE_COST, CHALLENGES = 1024, 200000, 16, 48
INITIAL_ARMS = ('anf', 'pair_scan', 'repair', 'source_repair', 'hybrid', 'archive', 'router')
ARMS = (*INITIAL_ARMS[:-1], 'residual', 'source_residual', 'factor_residual', 'router')
FAMILIES = ('motif', 'permuted', 'bridge', 'chain', 'dense', 'linear')


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def subsets(mask):
    s = mask
    while True:
        yield s
        if not s:
            break
        s = (s - 1) & mask


def evaluate(terms, x):
    return sum((x & t) == t for t in terms) % 2


def world(seed, family, n, price):
    rng = random.Random(seed)
    tag = rng.randrange(2)
    order = list(range(n)) if tag == 0 else list(range(0, n, 2)) + list(range(1, n, 2))
    template = [sum(1 << i for i in order[j:j+4]) for j in range(0, n, 4)]
    if family in ('permuted', 'bridge', 'unseen'):
        order = rng.sample(range(n), n)
    groups = [sum(1 << i for i in order[j:j+4]) for j in range(0, n, 4)]
    terms = {0} if rng.randrange(2) else set()
    terms.update(b for b in bits((1 << n)-1) if rng.random() < .5)
    if family in ('motif', 'permuted', 'bridge', 'unseen'):
        for group in groups:
            terms.update(s for s in subsets(group) if s.bit_count() >= 2 and rng.random() < .35)
        if family in ('bridge', 'unseen'):
            terms.add(sum(1 << i for i in rng.sample(range(n), 5 if family == 'unseen' else 3)))
    elif family == 'chain':
        order = rng.sample(range(n), n)
        terms.update((1 << a) | (1 << b) for a, b in itertools.pairwise(order))
    elif family == 'dense':
        for _ in range(n*3):
            terms.add(sum(1 << i for i in rng.sample(range(n), rng.choice((2, 3)))))
    confidence = int(rng.random() < (.85 if family == 'motif' else .25))
    return dict(seed=seed, family=family, n=n, price=price, tag=tag, confidence=confidence,
                source=sorted(template), target=sorted(terms))


class Exhausted(Exception):
    pass


class Oracle:
    def __init__(self, w):
        self.n, self.price = w['n'], w['price']
        self.tag, self.confidence = w['tag'], w['confidence']
        self._terms, self._source = tuple(w['target']), tuple(w['source'])
        self.cost, self.work = 0, 0
        self.cache, self.events = {}, []
        self.model, self.partition = set(), ()
        self.source_paid = False

    def tick(self, work=1):
        if self.work + work > WORK_CAP:
            raise Exhausted('work')
        self.work += work

    def charge(self, amount):
        if self.cost + amount > CAP:
            raise Exhausted('credits')
        self.cost += amount

    def ask(self, x):
        assert 0 <= x < 1 << self.n
        self.tick()
        if x not in self.cache:
            self.charge(self.price)
            self.cache[x] = evaluate(self._terms, x)
            self.events.append(['query', x, self.cache[x]])
        return self.cache[x]

    def acquire(self):
        if not self.source_paid:
            self.charge(SOURCE_COST)
            self.source_paid = True
            self.events.append(['source', list(self._source)])
        return self._source

    def predict(self, x):
        self.tick(max(1, len(self.model)))
        return evaluate(self.model, x)

    def diff(self, a, u, v):
        return self.ask(a) ^ self.ask(a ^ u) ^ self.ask(a ^ v) ^ self.ask(a ^ u ^ v)


def coefficients(o, masks):
    out = set()
    for m in masks:
        parity = 0
        for s in subsets(m):
            parity ^= o.ask(s)
        if parity:
            out.add(m)
    return out


def install(o, groups):
    model = coefficients(o, sorted({0} | {s for g in groups for s in subsets(g)}))
    o.model, o.partition = model, tuple(sorted(groups))
    o.events.append(['partition', list(o.partition), sorted(model)])


def challenge(o, rng):
    for _ in range(CHALLENGES):
        x = rng.randrange(1 << o.n)
        if o.predict(x) != o.ask(x):
            o.events.append(['counterexample', x])
            return x
    return None


def split_cross(o, u, v):
    a = 0
    assert o.diff(a, u, v) == 1
    while u.bit_count() > 1:
        half = sum(list(bits(u))[:u.bit_count()//2])
        if o.diff(a, half, v):
            u = half
        else:
            a ^= half
            u ^= half
    while v.bit_count() > 1:
        half = sum(list(bits(v))[:v.bit_count()//2])
        if o.diff(a, u, half):
            v = half
        else:
            a ^= half
            v ^= half
    assert o.diff(a, u, v) == 1
    o.events.append(['witness', a, u, v])
    return u, v


def anf(o, rng):
    for degree in range(1, min(o.n, 5)+1):
        masks = [sum(c) for c in itertools.combinations(list(bits((1 << o.n)-1)), degree)]
        if degree == 1:
            masks.insert(0, 0)
        new = coefficients(o, masks)
        o.model = new if degree == 1 else o.model | new
        o.partition = ()
        o.events.append(['degree', degree, sorted(o.model)])
        if challenge(o, rng) is None:
            return


def residual(o, rng):
    # Learn overlapping sparse factors by interpolating a witnessed residual subcube.
    while True:
        x = challenge(o, rng)
        if x is None:
            return
        changed = True
        while changed:
            changed = False
            for b in list(bits(x)):
                y = x ^ b
                if o.predict(y) != o.ask(y):
                    x = y
                    changed = True
        if x.bit_count() > 9:
            o.events.append(['oversize_residual', x])
            return
        axes = list(bits(x))
        masks = [sum(b for i, b in enumerate(axes) if j & (1 << i))
                 for j in range(1 << len(axes))]
        values = [o.ask(m) for m in masks]
        for i in range(len(axes)):
            for j in range(len(values)):
                if j & (1 << i):
                    o.tick()
                    values[j] ^= values[j ^ (1 << i)]
        discovered = {m for m, v in zip(masks, values, strict=True) if v} - o.model
        assert discovered
        o.model |= discovered
        o.partition = ()
        o.events.append(['subcube', x, sorted(discovered), sorted(o.model)])


def repair(o, rng, partition, fallback=False):
    install(o, partition)
    while True:
        x = challenge(o, rng)
        if x is None:
            return
        prefix = 0
        for group in o.partition:
            g = x & group
            if g and o.diff(0, prefix, g):
                u, v = split_cross(o, prefix, g)
                left = next(b for b in o.partition if b & u)
                right = next(b for b in o.partition if b & v)
                merged = left | right
                if merged.bit_count() > 7:
                    o.events.append(['oversize', merged])
                    if fallback == 'residual':
                        residual(o, rng)
                    elif fallback:
                        anf(o, rng)
                    return
                install(o, [b for b in o.partition if b not in (left, right)] + [merged])
                break
            prefix |= g
        else:
            raise AssertionError('counterexample without crossing interaction')


def pair_scan(o, rng):
    groups = list(bits((1 << o.n)-1))
    install(o, groups)
    for u, v in itertools.combinations(groups.copy(), 2):
        if any(o.diff(a, u, v) for a in (0, ((1 << o.n)-1) ^ u ^ v)):
            left = next(b for b in groups if b & u)
            right = next(b for b in groups if b & v)
            if left != right:
                groups.remove(left)
                groups.remove(right)
                groups.append(left | right)
    if max(g.bit_count() for g in groups) <= 7:
        install(o, groups)
        challenge(o, rng)
    else:
        anf(o, rng)


def key(w):
    return w['n'], w['price'], w['confidence'], w['tag']


def episode(w, arm, archive=None, routes=None):
    o = Oracle(w)
    rng = random.Random(w['seed'] ^ 0xACED)
    singleton = tuple(bits((1 << o.n)-1))
    chosen = routes.get(key(w), 'hybrid') if arm == 'router' else arm
    status = 'stopped'
    try:
        if chosen == 'anf':
            anf(o, rng)
        elif chosen == 'pair_scan':
            pair_scan(o, rng)
        else:
            initial = o.acquire() if chosen in ('source_repair', 'source_residual') else singleton
            if chosen == 'archive':
                initial = (archive or {}).get((o.n, o.tag), singleton)
            if chosen in ('residual', 'source_residual'):
                install(o, initial)
                residual(o, rng)
            else:
                fallback = (
                    'residual' if chosen == 'factor_residual' else chosen in ('hybrid', 'archive', 'source_repair')
                )
                repair(o, rng, initial, fallback=fallback)
    except Exhausted as exc:
        status = str(exc)
    return dict(seed=w['seed'], arm=arm, chosen=chosen, exact=int(o.model == set(w['target'])),
                cost=o.cost, work=o.work, queries=len(o.cache), status=status,
                model=sorted(o.model), partition=list(o.partition), events=o.events)


def worlds(start, repeats, families, used):
    out = []
    seed = start
    for family, n, price, _ in itertools.product(families, (12, 16, 20), (1, 4), range(repeats)):
        while True:
            w = world(seed, family, n, price)
            seed += 1
            identity = (n, tuple(w['target']))
            if identity not in used:
                used.add(identity)
                out.append(w)
                break
    return out


def fit_archive(train, receipts):
    hist = collections.defaultdict(collections.Counter)
    for w, r in zip(train, receipts, strict=True):
        if r['exact'] and r['partition'] and any(g.bit_count() > 1 for g in r['partition']):
            hist[w['n'], w['tag']][tuple(r['partition'])] += 1
    return {k: min(c, key=lambda p: (-c[p], p)) for k, c in hist.items()}


def fit_routes(rows):
    totals = collections.defaultdict(lambda: [0, 0, 0])
    for w, r in rows:
        if r['arm'] not in tuple(a for a in ARMS if a not in ('router', 'pair_scan')):
            continue
        s = totals[key(w), r['arm']]
        s[0] += r['exact']
        s[1] += r['cost']
        s[2] += r['work']
    return {k: min((a for kk, a in totals if kk == k),
                   key=lambda a: (-totals[k,a][0], totals[k,a][1], totals[k,a][2], a))
            for k in {k for k, _ in totals}}


def verify(w, r):
    seen = {}
    for event in r['events']:
        if event[0] == 'query':
            _, x, y = event
            z = 0
            for term in w['target']:
                if all(x & b for b in bits(term)):
                    z ^= 1
            assert x not in seen and y == z
            seen[x] = y
        elif event[0] == 'witness':
            _, a, u, v = event
            assert u.bit_count() == v.bit_count() == 1 and not u & v
            assert seen[a] ^ seen[a ^ u] ^ seen[a ^ v] ^ seen[a ^ u ^ v] == 1
        elif event[0] == 'partition':
            _, groups, model = event
            assert sum(groups) == (1 << w['n'])-1 and all(not a & b for a,b in itertools.combinations(groups,2))
            assert all(any((t & g) == t for g in groups) for t in model)
            for g in groups:
                for s in subsets(g):
                    assert evaluate(model, s) == seen[s]
        elif event[0] == 'subcube':
            _, x, new, model = event
            for m in subsets(x):
                coefficient = sum(seen[s] for s in subsets(m)) % 2
                assert (m in model) == bool(coefficient)
            assert new and all((m & x) == m and m in model for m in new)
    sources = sum(e[0] == 'source' for e in r['events'])
    assert sources <= 1 and r['cost'] == len(seen)*w['price'] + sources*SOURCE_COST <= CAP
    assert r['queries'] == len(seen) and r['work'] <= WORK_CAP
    assert r['exact'] == int(set(r['model']) == set(w['target']))


def run(out, followup=False):
    out.mkdir(parents=True, exist_ok=True)
    used = set()
    train = worlds(10000, 2, FAMILIES, used)
    test = worlds(100000, 4, (*FAMILIES, 'unseen'), used)
    arms = INITIAL_ARMS
    if followup:
        train = worlds(200000, 3, FAMILIES, used)
        test = worlds(300000, 4, (*FAMILIES, 'unseen'), used)
        arms = ARMS
    roots = [episode(w,'repair') for w in train]
    archive = fit_archive(train, roots)
    train_rows = [(w,episode(w,a,archive)) for w in train for a in arms[:-1]]
    routes = fit_routes(train_rows)
    rows = [(w,episode(w,a,archive,routes)) for w in test for a in arms]
    root_pairs = list(zip(train, roots, strict=True))
    for w,r in root_pairs+train_rows+rows:
        verify(w,r)
        assert episode(w,r['arm'],archive,routes) == r
    for name,pairs in [('archive_roots',root_pairs),('train',train_rows),('confirmation',rows)]:
        with (out/(name+'.jsonl')).open('w') as f:
            for w,r in pairs:
                f.write(json.dumps({'world':w,'receipt':r},separators=(',',':'))+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['arm','family','worlds','exact','mean_cost','mean_queries','mean_work'])
        for a,family in itertools.product(arms,('all', *FAMILIES, 'unseen')):
            rs = [r for w,r in rows if r['arm']==a and (family=='all' or w['family']==family)]
            writer.writerow([a,family,len(rs),sum(r['exact'] for r in rs),
                             *[round(sum(r[k] for r in rs)/len(rs),3) for k in ('cost','queries','work')]])
    stats = dict(train_worlds=len(train),confirmation_worlds=len(test),train_episodes=len(train_rows),
                 confirmation_episodes=len(rows),queries=sum(r['queries'] for _,r in train_rows+rows),
                 witness_count=sum(e[0]=='witness' for _,r in train_rows+rows for e in r['events']),
                 archive={str(k):v for k,v in archive.items()},routes={str(k):v for k,v in routes.items()},
                 train_cost=sum(r['cost'] for _,r in root_pairs+train_rows),
                 archive_root_episodes=len(root_pairs),
                 total_verified_queries=sum(r['queries'] for _,r in root_pairs+train_rows+rows),
                 verified=True)
    (out/'manifest.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('ci12_results'))
    parser.add_argument('--followup', action='store_true')
    args = parser.parse_args()
    run(args.out, args.followup)
