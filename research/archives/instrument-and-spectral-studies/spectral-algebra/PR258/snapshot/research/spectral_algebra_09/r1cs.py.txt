"""Explicit Boolean arithmetic R1CS over the BN254 scalar field, no prover."""
import argparse
import itertools
import json
import time

from research.spectral_algebra_01 import gym as g
from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_03.gauge import GaugeProblem

P = 21888242871839275222246405745257275088548364400416034343698204186575808495617
HALF = pow(2, -1, P)


class Circuit:
    """R1CS rows are triples of sparse linear combinations of witness wires."""
    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.n_wires = n_inputs + 1  # wire zero is the constant one
        self.rows = []
        self.ops = []
        self.claims = []
        self.and_count = self.xor_count = 0
        for i in range(1, n_inputs + 1):
            self.rows.append(([(i, 1)], [(i, 1), (0, -1)], []))

    def gate(self, op, a, b):
        z = self.n_wires
        self.n_wires += 1
        self.ops.append((op, a, b, z))
        if op == 'and':
            self.and_count += 1
            rhs = [(z, 1)]
        elif op == 'xor':
            self.xor_count += 1
            rhs = [(a, HALF), (b, HALF), (z, -HALF)]
        else:
            raise ValueError('unknown gate')
        self.rows.append(([(a, 1)], [(b, 1)], rhs))
        return z

    def parity(self, wires):
        if not wires:
            return None  # structural zero, not witness wire zero (one)
        result = wires[0]
        for w in wires[1:]:
            result = self.gate('xor', result, w)
        return result

    def bilinear(self, a, b, terms, d):
        def forms(wires, masks):
            return {m: self.parity([w for i, w in enumerate(wires) if (m >> i) & 1 and w is not None])
                    for m in sorted(masks)}
        aa = forms(a, {u for u, _, _ in terms})
        bb = forms(b, {v for _, v, _ in terms})
        products = [(self.gate('and', aa[u], bb[v]) if aa[u] is not None and bb[v] is not None else None, w)
                    for u, v, w in terms]
        return tuple(self.parity([z for z, w in products if z is not None and (w >> k) & 1]) for k in range(d))

    def convert(self, wires, columns):
        return tuple(self.parity([w for i, w in enumerate(wires) if w is not None and (columns[i] >> k) & 1])
                     for k in range(len(columns)))

    def output(self, wires):
        for w in wires:
            claim = self.n_wires
            self.n_wires += 1
            self.claims.append(claim)
            self.rows.append(([(claim, 1)] + ([] if w is None else [(w, -1)]), [(0, 1)], []))

    def witness(self, inputs, claims):
        if len(inputs) != self.n_inputs or len(claims) != len(self.claims):
            raise ValueError('wrong input or claim length')
        if any(x not in (0, 1) for x in (*inputs, *claims)):
            raise ValueError('expected bits')
        w = [1, *inputs] + [0] * (self.n_wires - self.n_inputs - 1)
        for op, a, b, z in self.ops:
            w[z] = w[a] & w[b] if op == 'and' else w[a] ^ w[b]
        for i, value in zip(self.claims, claims, strict=True):
            w[i] = value
        return w

    def check(self, w):
        if len(w) != self.n_wires or w[0] != 1 or any(type(x) is not int or not 0 <= x < P for x in w):
            return False

        def lc(row):
            return sum(w[i] * c for i, c in row) % P

        return all((lc(a) * lc(b) - lc(c)) % P == 0 for a, b, c in self.rows)


def bits(x, d):
    return tuple((x >> i) & 1 for i in range(d))


def isolated(modulus, arm):
    d = modulus.bit_length() - 1
    basis = tuple(1 << i for i in range(d))
    school = g.schoolbook(modulus, basis)
    if d == 2:
        candidates = [terms for _, terms in g.index2()[g.tensor(school, d)].values()]
    else:
        candidates = [school, g.pairwise(modulus, d)]
    terms = school if arm == 'schoolbook' else min(candidates, key=lambda t: (
        (1 if arm == 'r1cs' else 16) * len(t) + g.xor_cost(t, d), len(t), t))
    c = Circuit(2*d)
    c.output(c.bilinear(tuple(range(1, d+1)), tuple(range(d+1, 2*d+1)), terms, d))
    cases = [(bits(a, d) + bits(b, d), bits(g.mul(a, b, modulus, d), d))
             for a, b in itertools.product(range(1 << d), repeat=2)]
    return c, cases


def graph_circuit(graph, modulus, arm):
    n_inputs = -min(v for ps in graph for v in ps)
    c = Circuit(2*n_inputs)
    external = [tuple(range(2*i+1, 2*i+3)) for i in range(n_inputs)]
    weight = 1 if arm == 'r1cs' else 16
    if arm == 'schoolbook':
        path = (s.CANON,) * len(graph)
    else:
        p = GaugeProblem(graph, (modulus,) * len(graph), weight)
        v, _ = p.oracle()
        path = p.recover(v)
        assert p.verify(int(v[0][0]), path)
    nodes = []
    for i, (a, b) in enumerate(graph):
        aa, bb = (external[-j-1] if j < 0 else nodes[j] for j in (a, b))
        terms = (g.schoolbook(modulus, (1, 2)) if arm == 'schoolbook' else
                 s.choices(modulus, s.basis_at(path, a), s.basis_at(path, b), path[i], weight, True)[3])
        nodes.append(c.bilinear(aa, bb, terms, 2))
    ends = s.sinks(graph)
    for i in ends:
        c.output(c.convert(nodes[i], s.BASES[path[i]]))
    cases = []
    for inputs in itertools.product(range(4), repeat=n_inputs):
        out = []
        for a, b in graph:
            aa, bb = (inputs[-j-1] if j < 0 else out[j] for j in (a, b))
            out.append(g.mul(aa, bb, modulus, 2))
        cases.append((tuple(z for x in inputs for z in bits(x, 2)), tuple(z for i in ends for z in bits(out[i], 2))))
    return c, cases


def measure(c, cases):
    gen = check = 0.0
    for inputs, claims in cases:
        t = time.process_time()
        w = c.witness(inputs, claims)
        gen += time.process_time()-t
        t = time.process_time()
        assert c.check(w)
        check += time.process_time()-t
        # A false public output claim must fail for the original internal witness.
        bad = list(w)
        bad[c.claims[0]] ^= 1
        assert not c.check(bad)
    return dict(constraints=len(c.rows), wires=c.n_wires, products=c.and_count, xors=c.xor_count,
                witnesses=len(cases), gen_cpu=gen, check_cpu=check)


def run():
    rows = []
    for modulus in range(4, 16):
        for arm in ('schoolbook', 'rank', 'r1cs'):
            c, cases = isolated(modulus, arm)
            rows.append(dict(family='isolated', modulus=modulus, arm=arm, **measure(c, cases)))
    for name, graph in s.GRAPHS.items():
        for modulus, arm in itertools.product(range(4, 8), ('schoolbook', 'rank', 'r1cs')):
            c, cases = graph_circuit(graph, modulus, arm)
            rows.append(dict(family=name, modulus=modulus, arm=arm, **measure(c, cases)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(run(), f, indent=2)
