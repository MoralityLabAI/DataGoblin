"""Boolean CSE and multi-output parity sharing for SA-09's explicit R1CS."""
import itertools
from collections import Counter

from research.spectral_algebra_01 import gym as g
from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_03.gauge import GaugeProblem
from research.spectral_algebra_09.r1cs import Circuit, bits


class SharedCircuit(Circuit):
    def __init__(self, n_inputs):
        super().__init__(n_inputs)
        self.memo = {}

    def gate(self, op, a, b):
        if a == b:
            return a if op == 'and' else None
        key = (op, *sorted((a, b)))
        if key not in self.memo:
            self.memo[key] = super().gate(op, a, b)
        return self.memo[key]

    def parities(self, requests):
        work = [{w for w, n in Counter(w for w in r if w is not None).items() if n % 2}
                for r in requests]
        while any(len(r) > 1 for r in work):
            counts = Counter(pair for r in work for pair in itertools.combinations(sorted(r), 2))
            a, b = min(counts, key=lambda pair: (-(counts[pair] + int(('xor', *pair) in self.memo)), pair))
            z = self.gate('xor', a, b)
            for r in work:
                if a in r and b in r:
                    r.difference_update((a, b))
                    if z is not None:
                        r.symmetric_difference_update((z,))
        return tuple(next(iter(r), None) for r in work)

    def parity(self, wires):
        return self.parities([wires])[0]

    def bilinear(self, a, b, terms, d):
        def forms(wires, masks):
            masks = sorted(masks)
            values = self.parities([[w for i, w in enumerate(wires) if (m >> i) & 1] for m in masks])
            return dict(zip(masks, values, strict=True))

        aa = forms(a, {u for u, _, _ in terms})
        bb = forms(b, {v for _, v, _ in terms})
        products = [(self.gate('and', aa[u], bb[v]) if aa[u] is not None and bb[v] is not None else None, w)
                    for u, v, w in terms]
        return self.parities([[z for z, w in products if (w >> k) & 1] for k in range(d)])

    def convert(self, wires, columns):
        return self.parities([[w for i, w in enumerate(wires) if (columns[i] >> k) & 1]
                              for k in range(len(columns))])


def isolated(modulus, arm, cls=Circuit):
    d = modulus.bit_length() - 1
    basis = tuple(1 << i for i in range(d))
    school = g.schoolbook(modulus, basis)
    candidates = ([terms for _, terms in g.index2()[g.tensor(school, d)].values()]
                  if d == 2 else [school, g.pairwise(modulus, d)])
    if arm == 'schoolbook':
        terms = school
    else:
        terms = min(candidates, key=lambda t: ((1 if arm == 'r1cs' else 16)*len(t)+g.xor_cost(t, d), len(t), t))
    c = cls(2*d)
    c.output(c.bilinear(tuple(range(1,d+1)), tuple(range(d+1,2*d+1)), terms,d))
    cases = [(bits(a,d)+bits(b,d), bits(g.mul(a,b,modulus,d),d))
             for a,b in itertools.product(range(1<<d), repeat=2)]
    return c, cases


def graph_circuit(graph, modulus, arm, cls=Circuit):
    n_inputs = -min(v for ps in graph for v in ps)
    c = cls(2*n_inputs)
    external = [tuple(range(2*i+1,2*i+3)) for i in range(n_inputs)]
    weight = 1 if arm == 'r1cs' else 16
    if arm == 'schoolbook':
        path = (s.CANON,)*len(graph)
    else:
        p = GaugeProblem(graph,(modulus,)*len(graph),weight)
        values,_ = p.oracle()
        path = p.recover(values)
        assert p.verify(int(values[0][0]),path)
    nodes=[]
    for i,(a,b) in enumerate(graph):
        aa,bb=(external[-j-1] if j<0 else nodes[j] for j in (a,b))
        terms=(g.schoolbook(modulus,(1,2)) if arm=='schoolbook' else
               s.choices(modulus,s.basis_at(path,a),s.basis_at(path,b),path[i],weight,True)[3])
        nodes.append(c.bilinear(aa,bb,terms,2))
    ends=s.sinks(graph)
    for i in ends:
        c.output(c.convert(nodes[i],s.BASES[path[i]]))
    cases=[]
    for inputs in itertools.product(range(4),repeat=n_inputs):
        out=[]
        for a,b in graph:
            aa,bb=(inputs[-j-1] if j<0 else out[j] for j in (a,b))
            out.append(g.mul(aa,bb,modulus,2))
        cases.append((tuple(z for x in inputs for z in bits(x,2)),tuple(z for i in ends for z in bits(out[i],2))))
    return c,cases


def best(builder):
    """Select by emitted rows over a small declared portfolio; tie-break deterministically."""
    candidates=[]
    for arm in ('schoolbook','rank','r1cs'):
        for cls in (Circuit,SharedCircuit):
            c,cases=builder(arm,cls)
            candidates.append((len(c.rows),c.n_wires,arm,cls.__name__,c,cases))
    _,_,arm,cls,c,cases=min(candidates,key=lambda x:x[:4])
    return c,cases,arm,cls
