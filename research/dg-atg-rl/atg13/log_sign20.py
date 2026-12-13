"""Prime-log polynomial normalization and a conditional Schanuel zero test.

Only symbolic identities or interval-separated signs are unconditional.
The exact zero test for all nonzero normalized polynomials assumes real Schanuel.
"""
from fractions import Fraction as F

import sympy as sp

from robust19 import add, logunit, mul


def normalize(expr, variables, rationals):
    if len(variables) != len(rationals) or not variables or len(set(variables)) != len(variables):
        raise ValueError('invalid logarithm variables')
    expr = sp.Poly(expr, *variables, domain=sp.QQ).as_expr()
    rows = []
    for a in rationals:
        a = sp.Rational(a)
        if a <= 0:
            raise ValueError('positive rationals required')
        powers = dict(sp.factorint(int(a.p)))
        for p, e in sp.factorint(int(a.q)).items():
            powers[p] = powers.get(p, 0)-e
        rows.append(powers)
    primes = tuple(sorted({p for row in rows for p,e in row.items() if e}))
    gs = tuple(sp.Symbol(f'L{p}') for p in primes)
    subs = {v: sum(row.get(p,0)*g for p,g in zip(primes,gs,strict=True))
            for v,row in zip(variables,rows,strict=True)}
    return sp.expand(expr.subs(subs, simultaneous=True)), primes, gs


def logprime(p, bits):
    n = int(p).bit_length()-1
    x = F(int(p),2**n)
    a,b = logunit(x,bits)
    c,d = logunit(F(2),bits)
    return a+n*c,b+n*d


def polynomial_interval(expr, primes, gs, bits):
    if not gs:
        x = F(expr)
        return x,x
    logs = [logprime(p,bits) for p in primes]
    out = F(0),F(0)
    for powers, c in sp.Poly(expr,*gs,domain=sp.QQ).terms():
        term = F(c),F(c)
        for e,(a,b) in zip(powers,logs,strict=True):
            term = mul(term,(a**e,b**e))
        out = add(out,term)
    return out


def decide_sign(expr, variables, rationals, precisions=(32,64,128,256)):
    if not precisions or min(precisions)<16:
        raise ValueError('invalid precision ladder')
    poly, primes, gs = normalize(expr, variables, rationals)
    if poly == 0:
        return {'status':'zero','normalized':poly,'conditional_nonzero':False,'bits':0,'interval':(F(0),F(0))}
    for bits in precisions:
        lo,hi = polynomial_interval(poly,primes,gs,bits)
        if lo>0 or hi<0:
            return {'status':'positive' if lo>0 else 'negative','normalized':poly,
                    'conditional_nonzero':True,'bits':bits,'interval':(lo,hi)}
    return {'status':'unknown','normalized':poly,'conditional_nonzero':True,'bits':bits,'interval':(lo,hi)}
