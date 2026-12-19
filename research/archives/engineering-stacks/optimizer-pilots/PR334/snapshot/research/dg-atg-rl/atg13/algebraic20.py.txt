"""Exact one-coefficient / one-state odds fragment via projection and Sturm.

SymPy 1.14 real algebraic fields and isolating intervals are trusted. No
floating point decisions, numerical root approximation, or solver promotion.
"""

import json
from dataclasses import dataclass
from itertools import combinations

import sympy as sp

S, T = sp.symbols('s t')
Q = sp.Rational


def rat_interval(a):
    if a.is_Rational:
        return Q(a), Q(a), None
    i = a._get_interval()  # SymPy 1.14 CRootOf, exact rational isolation.
    return Q(i.a), Q(i.b), i


def sign_at(c, field, root):
    if not c:
        return 0
    if field == sp.QQ:
        return 1 if c > 0 else -1
    coeffs = [Q(v) for v in c.to_list()]
    lo, hi, interval = rat_interval(root)
    while True:
        a = b = Q(0)
        for k in coeffs:
            products = (a*lo, a*hi, b*lo, b*hi)
            a, b = min(products)+k, max(products)+k
        if a > 0:
            return 1
        if b < 0:
            return -1
        # Nonzero in the algebraic number field: eventually sign separates.
        interval = interval.refine()
        lo, hi = Q(interval.a), Q(interval.b)


def specialize(expr, root):
    if root.is_Rational:
        return sp.Poly(expr.subs(T, root), S, domain=sp.QQ)
    field = sp.QQ.algebraic_field(root)
    terms = {}
    for (i, j), c in sp.Poly(expr, S, T, domain=sp.QQ).terms():
        terms[(i,)] = terms.get((i,), field.zero)+field.convert(c)*field.unit**j
    return sp.Poly.from_dict(terms, S, domain=field)


def variations(seq):
    v = [x for x in seq if x]
    return sum(a != b for a, b in zip(v, v[1:]))


def roots_inside(f, root):
    """Count distinct roots in (0,1), stripping boundary roots first."""
    k = f.domain
    for a in (0, 1):
        linear = sp.Poly(S-a, S, domain=k)
        while f.degree() > 0 and not f.rep.eval(k.convert(a)):
            f = f.exquo(linear)
    if f.degree() <= 0:
        return 0
    seq = f.sturm()
    return (variations(sign_at(g.rep.eval(k.zero), k, root) for g in seq)
            - variations(sign_at(g.rep.eval(k.one), k, root) for g in seq))


def universal(expr, root, *, strict=False):
    """Exact sign on [0,1]. A negative interval needs an odd root or sample."""
    p = specialize(expr, root)
    if p.is_zero:
        return not strict
    k = p.domain
    ends = [sign_at(p.rep.eval(v), k, root) for v in (k.zero, k.one)]
    if min(ends) < int(strict):
        return False
    for f, multiplicity in p.sqf_list()[1]:
        if (strict or multiplicity % 2) and roots_inside(f, root):
            return False
    # At most degree(p) points can be roots. Find a nonzero rational sample.
    denom = max(2, p.degree()+2)
    for i in range(1, denom):
        sg = sign_at(p.rep.eval(k.convert(Q(i, denom))), k, root)
        if sg:
            return sg > 0
    raise AssertionError('nonzero polynomial vanished at too many points')


def projection(constraints, lo, hi):
    """Factor, project leading coefficients, discriminants, endpoints, resultants."""
    factors = set()
    projected = {T-lo, T-hi}
    for expr in constraints:
        _, fs = sp.factor_list(expr, S, T)
        for f, _ in fs:
            if not f.has(S):
                projected.add(f)
            else:
                factors.add(sp.Poly(f, S, T, domain=sp.QQ).monic().as_expr())
    fs = sorted(factors, key=str)
    for f in fs:
        projected.update((sp.Poly(f, S).LC(), sp.discriminant(f, S), f.subs(S, 0), f.subs(S, 1)))
    for a, b in combinations(fs, 2):
        projected.add(sp.resultant(a, b, S))
    out = set()
    for p in projected:
        if not p or not p.has(T):
            continue
        out.update(sp.Poly(f, T, domain=sp.QQ).monic().as_expr() for f, _ in sp.factor_list(p, T)[1])
    return sp.Poly(sp.prod(sorted(out, key=str)), T, domain=sp.QQ)


def between(a, b):
    al, ah, ai = rat_interval(a)
    bl, bh, bi = rat_interval(b)
    while ah >= bl:
        if ai is not None:
            ai = ai.refine()
            al, ah = Q(ai.a), Q(ai.b)
        if bi is not None:
            bi = bi.refine()
            bl, bh = Q(bi.a), Q(bi.b)
    return (ah+bl)/2


def cell_roots(constraints, domain):
    """Build exact projection roots in the closed positive odds interval."""
    lo, hi = map(Q, domain)
    if not 0 < lo <= hi:
        raise ValueError('positive closed odds domain required')
    constraints = tuple(sp.Poly(c, S, T, domain=sp.QQ).as_expr() for c in constraints)
    proj = projection(constraints, lo, hi)
    roots = proj.real_roots(radicals=False)
    roots = roots[roots.index(lo):roots.index(hi)+1]
    return proj, roots


def decide(constraints, domain):
    """Complete finite cell cover for rational polynomial non-strict inequalities."""
    constraints = tuple(sp.Poly(c, S, T, domain=sp.QQ).as_expr() for c in constraints)
    proj, roots = cell_roots(constraints, domain)
    cells = []
    for i, root in enumerate(roots):
        cells.append(('point', root, root, root))
        if i+1 < len(roots):
            b = roots[i+1]
            cells.append(('open', root, b, between(root, b)))
    # Every coefficient cell is tested, even after finding a SAT witness.
    answers = tuple(tuple(universal(c, sample) for c in constraints) for _, _, _, sample in cells)
    feasible = [i for i, row in enumerate(answers) if all(row)]
    return {'status': 'sat' if feasible else 'unsat', 'projection': proj.as_expr(),
            'cells': tuple(cells), 'answers': answers, 'feasible': tuple(feasible)}


@dataclass(frozen=True)
class Policy:
    weights: tuple
    exponents: tuple
    rewards: tuple
    lower: sp.Expr
    upper: sp.Expr
    ratio: sp.Expr
    mode: str  # 'kl' exact fixed old probabilities; 'renyi' sufficient for KL.
    domain: tuple = (Q(1), Q(3))

    def constraints(self):
        n = len(self.weights)
        if not n or len(self.exponents) != n or len(self.rewards) != n:
            raise ValueError('invalid policy dimensions')
        if not all(isinstance(e, int) for e in self.exponents):
            raise ValueError('integer logit tilt exponents required')
        w, r = (tuple(sp.Poly(v, S, domain=sp.QQ).as_expr() for v in seq)
                for seq in (self.weights, self.rewards))
        lo, hi, budget = (sp.Poly(v, S, domain=sp.QQ).as_expr() for v in (self.lower, self.upper, self.ratio))
        if not all(universal(x, Q(1), strict=True) for x in w+(budget,)):
            raise ValueError('positive old weights and ratio required')
        # Subtract a common exponent; softmax invariant to common shifts.
        e = tuple(i-min(self.exponents) for i in self.exponents)
        z0, z1 = sum(w), sum(v*T**i for v, i in zip(w, e, strict=True))
        r0, r1 = sum(v*y for v, y in zip(w, r, strict=True)), sum(v*y*T**i for v, y, i in zip(w, r, e, strict=True))
        num = r1*z0-r0*z1
        den = z0*z1
        if self.mode == 'kl':
            p = tuple(sp.cancel(v/z0) for v in w)
            if not all(v.is_Rational for v in p):
                raise ValueError('exact KL mode requires fixed rational old policy')
            mu = sum(v*i for v,i in zip(p,e,strict=True))
            d = int(mu.q)
            trust = budget**d * T**int(d*mu) - (sum(v*T**i for v,i in zip(p,e,strict=True)))**d
        elif self.mode == 'renyi':
            # KL(p||q) <= log sum(p^2/q); impose Renyi-2 budget log(ratio).
            k = max(e)
            trust = budget*z0**2*T**k-z1*sum(v*T**(k-i) for v,i in zip(w,e,strict=True))
        else:
            raise ValueError('unknown trust mode')
        return tuple(sp.expand(v) for v in (num-lo*den, hi*den-num, trust))


def compare_root_rational(root, x):
    if root.is_Rational:
        return (1 if root > x else -1 if root < x else 0)
    a, b, iv = rat_interval(root)
    while a <= x <= b:
        iv = iv.refine()
        a, b = Q(iv.a), Q(iv.b)
    return 1 if a > x else -1


def verify(p, receipt):
    """Rebuild the full projection cover; accept any valid open-cell sample."""
    constraints = p.constraints()
    proj, roots = cell_roots(constraints, p.domain)
    cells = receipt['cells']
    if receipt['projection'] != proj.as_expr() or len(cells) != 2*len(roots)-1:
        return False
    for i, (kind, a, b, sample) in enumerate(cells):
        if i % 2 == 0:
            if (kind, a, b, sample) != ('point', roots[i//2], roots[i//2], roots[i//2]):
                return False
        elif (kind != 'open' or (a,b) != (roots[i//2], roots[i//2+1])
              or not sample.is_Rational or compare_root_rational(a,sample) >= 0
              or compare_root_rational(b,sample) <= 0):
            return False
    answers = tuple(tuple(universal(c, sample) for c in constraints) for _,_,_,sample in cells)
    feasible = tuple(i for i,row in enumerate(answers) if all(row))
    return (answers == receipt['answers'] and feasible == receipt['feasible']
            and receipt['status'] == ('sat' if feasible else 'unsat'))


def fixtures():
    # Same equality mechanism as ATG-19, with exact log-rational KL budget.
    yield 'log2', Policy((1,1),(0,1),(0,1),Q(1,6)-S/4,Q(5,12)-S/4,Q(2),'kl')
    yield 'log2_gap', Policy((1,1),(0,1),(0,1),Q(1,6)+Q(1,512)-S/4,Q(5,12)-S/4,Q(2),'kl')
    # Irrational odds root: p=(1/2,1/2), shift exponents 0,2, force q1=2/3.
    yield 'sqrt2', Policy((1,1),(0,2),(0,1),Q(1,6)-S/4,Q(5,12)-S/4,Q(2),'kl')
    # Nontrivial continuous-state critical value: gain bound maximal at s=1/3.
    yield 'interior_contact', Policy((1,1),(0,1),(0,1),Q(1,6)-(S-Q(1,3))**2,Q(1,6),Q(2),'kl')
    yield 'interior_conflict', Policy((1,1),(0,1),(0,1),Q(1,6)-(S-Q(1,3))**2+Q(1,10**6),Q(1,6),Q(2),'kl')
    # Three-action weights and state-dependent rewards, true KL with log budget.
    yield 'multiclass', Policy((1,1,1),(0,1,2),(0,S,1),Q(1,30),Q(1,2),Q(5,4),'kl')
    # Varying rational old policy and state-specific reward; sufficient KL guard.
    yield 'varying_odds', Policy((1,1+S,2-S),(0,1,2),(0,S,1),Q(1,40),Q(2,5),Q(3,2),'renyi')


def panel():
    rows=[]
    for name,p in fixtures():
        c=decide(p.constraints(),p.domain)
        assert verify(p,c)
        rows.append({'name':name,'mode':p.mode,'status':c['status'],'projection_degree':int(sp.degree(c['projection'],T)),
                     'cells':len(c['cells']),'feasible_cells':len(c['feasible']),
                     'witness':str(c['cells'][c['feasible'][0]][3]) if c['feasible'] else None,
                     'feasible':[[kind,str(a),str(b)] for i,(kind,a,b,_) in enumerate(c['cells']) if i in c['feasible']]})
    return rows


if __name__ == '__main__':
    print(json.dumps(panel(),indent=2))
