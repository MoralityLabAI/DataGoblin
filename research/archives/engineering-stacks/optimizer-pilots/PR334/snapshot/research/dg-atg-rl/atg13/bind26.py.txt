"""ATG-26: native payload binding and coalesced exact cell verification."""

import ctypes as ct
import hashlib
import json
import math
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from pathlib import Path

import sympy as sp

from cell25 import S, bernstein_positive, nonnegative, problem_polys, slacks, verify_table

NATIVE_BLOB = "09439bb514d2f9014983fccf924925172717400a"


@dataclass(frozen=True)
class Payload:
    weights: tuple
    exponents: tuple
    nums: tuple
    ob: tuple
    sb: int
    pb: int


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_payload(problem, exponents, nums, ob, sb, pb):
    w = problem[0]
    d = max(p.degree() for p in w)
    rows = tuple(tuple(F(p.nth(i)) for i in range(d + 1)) for p in w)
    scale = math.lcm(*(x.denominator for row in rows for x in row))
    return Payload(tuple(tuple(int(x * scale) for x in row) for row in rows), exponents, nums, ob, sb, pb)


def validate(problem, r):
    if problem[1] != sum(problem[0]):
        raise ValueError("inconsistent normalizer")
    n = len(r.weights)
    if not 1 <= n <= 16 or len(r.exponents) != n or len(r.nums) != 2 or len(r.ob) != 2:
        raise ValueError("payload shape")
    d = len(r.weights[0]) - 1
    if not 0 <= d <= 8 or any(len(row) != d + 1 for row in r.weights):
        raise ValueError("degree")
    if any(type(v) is not int or not -(1 << 63) <= v < 1 << 63 for row in r.weights for v in row):
        raise ValueError("coefficients")
    if any(len(row) != 2 or any(type(v) is not int or not 0 <= v <= 8 for v in row) for row in r.exponents):
        raise ValueError("exponents")
    if any(type(v) is not int or not 0 < v < 1 << 63 for v in r.nums):
        raise ValueError("odds numerator")
    if any(type(v) is not int or not 0 <= v <= 30 for v in r.ob):
        raise ValueError("odds bits")
    # Bounded reference audit; native accepts a wider state range.
    if type(r.sb) is not int or type(r.pb) is not int or not 1 <= r.sb <= 12 or not 1 <= r.pb <= 30:
        raise ValueError("grid bits")
    if r != make_payload(problem, r.exponents, r.nums, r.ob, r.sb, r.pb):
        raise ValueError("payload does not encode problem weights")


def problem_id(problem):
    w, _, rewards, budget = problem
    def coeffs(p):
        return tuple(str(x) for x in p.all_coeffs())
    return digest((tuple(map(coeffs, w)), tuple((tuple(map(coeffs, r)), coeffs(l), coeffs(h))
                  for r, l, h in rewards), coeffs(budget)))


def native_table(problem, r):
    validate(problem, r)
    src = Path(__file__).with_name("runtime22.c")
    data = src.read_bytes()
    if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != NATIVE_BLOB:
        raise ValueError("native source pin mismatch")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "kernel.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        str(src), "-o", str(path)], check=True)
        f = ct.CDLL(str(path)).atg_counts
        i, l = ct.c_int, ct.c_int64
        lp, ip = ct.POINTER(l), ct.POINTER(i)
        f.argtypes = [i, i, l, i, i, lp, ip, lp, ip, lp]
        f.restype = i
        n, d = len(r.weights), len(r.weights[0])-1
        w = (l*(n*(d+1)))(*(x for row in r.weights for x in row))
        e = (i*(2*n))(*(x for row in r.exponents for x in row))
        nums, ob, out = (l*2)(*r.nums), (i*2)(*r.ob), (l*n)()
        table = []
        for k in range((1 << r.sb)+1):
            if f(n, d, k, r.sb, r.pb, w, e, nums, ob, out):
                raise ValueError(f"native rejected state {k}")
            table.append(tuple(out))
        return tuple(table)


def oracle_row(r, k):
    """Rational oracle independent of the native homogeneous mass evaluation."""
    s = F(k, 1 << r.sb)
    t = tuple(F(a, 1 << b) for a, b in zip(r.nums, r.ob, strict=True))
    mass = [sum(c*s**j for j, c in enumerate(row))*math.prod(x**v for x, v in zip(t, e, strict=True))
            for row, e in zip(r.weights, r.exponents, strict=True)]
    if min(mass) <= 0:
        raise ValueError("nonpositive mass")
    q = [m*(1 << r.pb)/sum(mass) for m in mass]
    counts = [int(v) for v in q]
    for j in sorted(range(len(q)), key=lambda j: (counts[j]-q[j], j))[:(1 << r.pb)-sum(counts)]:
        counts[j] += 1
    return tuple(counts)


def runs(table):
    out = []
    for k, row in enumerate(table):
        if out and row == out[-1][2]:
            a, _, row = out[-1]
            out[-1] = (a, k, row)
        else:
            out.append((k, k, row))
    return tuple(out)


def region(a, b, sb):
    h = 1 << sb
    return max(0, sp.Rational(2*a-1, 2*h)), min(1, sp.Rational(2*b+1, 2*h))


def negative_point(p, lo, hi, limit=128):
    """Find a strict interior rational witness; return None on budget exhaustion."""
    for _ in range(limit):
        mid = (lo+hi)/2
        if p.eval(mid) < 0:
            return mid
        if not nonnegative(p, lo, mid):
            hi = mid
        else:
            lo = mid
    return None


def bound_table(r, table):
    if len(table) != (1 << r.sb)+1:
        return None
    rows = tuple(tuple(row) for row in table)
    if any(len(row) != len(r.weights) or any(type(v) is not int or v <= 0 for v in row)
           or row != oracle_row(r, k) for k, row in enumerate(rows)):
        return None
    return rows


def certify(problem, r, table):
    validate(problem, r)
    table = bound_table(r, table)
    if table is None:
        raise ValueError("native/oracle table mismatch or nonpositive counts")
    receipt = dict(problem=problem_id(problem), payload=digest(asdict(r)), table=digest(table),
                   runs=runs(table), fast=0, slow=0, status="verified")
    for a, b, row in receipt["runs"]:
        lo, hi = region(a, b, r.sb)
        for j, p in enumerate(slacks(problem, tuple(sp.Rational(v, 1 << r.pb) for v in row))):
            if bernstein_positive(p, lo, hi):
                receipt["fast"] += 1
            else:
                receipt["slow"] += 1
                if not nonnegative(p, lo, hi):
                    s = negative_point(p, lo, hi)
                    receipt["status"] = "refuted" if s is not None else "unknown"
                    if s is not None:
                        receipt.update(witness=str(s), constraint=j, slack=str(p.eval(s)))
                    return receipt
    return receipt


def verify(problem, r, table, c):
    """Replay oracle and exact signs or strict counterexample; no trust in search counts."""
    validate(problem, r)
    table = bound_table(r, table)
    if table is None:
        return False
    canonical = runs(table)
    if (c["problem"] != problem_id(problem) or c["payload"] != digest(asdict(r))
            or c["table"] != digest(table) or json.dumps(c["runs"]) != json.dumps(canonical)):
        return False
    if c["status"] == "refuted":
        s, j = sp.Rational(c["witness"]), c["constraint"]
        if not 0 <= s <= 1:
            return False
        k = round(F(s)*(1 << r.sb))
        ps = slacks(problem, tuple(sp.Rational(v, 1 << r.pb) for v in table[k]))
        return type(j) is int and 0 <= j < len(ps) and ps[j].eval(s) < 0 and str(ps[j].eval(s)) == c["slack"]
    return c["status"] == "verified" and all(
        nonnegative(p, *region(a, b, r.sb)) for a, b, row in canonical
        for p in slacks(problem, tuple(sp.Rational(v, 1 << r.pb) for v in row)))


def fixture(sb, pb, mode="valid"):
    w = (1, 1+S/4, 1+(1-S)/4)
    # Wide gain constraints; separate narrow failure case below.
    lo = sp.Rational(1, 50) if mode == "valid" else sp.Rational(1, 2)-(S-sp.Rational(13, 32))**2
    p = problem_polys(w, (((0, 1, 0), lo, 1), ((0, 0, 1), sp.Rational(1, 50), 1)), sp.Rational(3, 2))
    return p, make_payload(p, ((0, 0), (1, 0), (0, 1)), (2, 2), (0, 0), sb, pb)


def panel():
    rows = []
    for sb, pb in ((8, 4), (8, 8), (8, 12), (10, 4), (10, 8), (10, 12)):
        p, r = fixture(sb, pb)
        t = time.perf_counter(); table = native_table(p, r); native_ms = 1000*(time.perf_counter()-t)
        slacks.cache_clear()
        t = time.perf_counter(); baseline = verify_table(p, table, sb, pb); cell_ms = 1000*(time.perf_counter()-t)
        slacks.cache_clear()
        t = time.perf_counter(); c = certify(p, r, table); cert_ms = 1000*(time.perf_counter()-t)
        slacks.cache_clear()
        t = time.perf_counter(); ok = verify(p, r, table, c); check_ms = 1000*(time.perf_counter()-t)
        assert ok and baseline["status"] == c["status"]
        rows.append(dict(sb=sb, pb=pb, states=len(table), regions=len(c["runs"]), status=c["status"],
                         native_ms=native_ms, cell_ms=cell_ms, cert_ms=cert_ms, check_ms=check_ms,
                         fast=c["fast"], slow=c["slow"]))
    return rows


def test_binding():
    p, r = fixture(5, 8)
    table = native_table(p, r)
    c = certify(p, r, table)
    assert c["status"] == "verified" and verify(p, r, table, c)
    assert verify(p, r, json.loads(json.dumps(table)), json.loads(json.dumps(c)))
    assert not verify(p, r, (tuple(map(float, table[0])),)+table[1:], c)
    assert not verify(p, r, table, {**c, "runs": c["runs"][:-1]})
    assert not verify(p, r, table, {**c, "payload": "x"})
    assert not verify(p, r, table, {**c, "problem": "x"})
    assert not verify(p, r, table, {**c, "table": "x"})
    assert not verify(p, r, table[:-1]+(table[0],), c)
    bad, rb = fixture(5, 8, "invalid")
    c = certify(bad, rb, table)
    assert c["status"] == "refuted" and verify(bad, rb, table, c)
    assert not verify(bad, rb, table, {**c, "witness": "2"})
    assert not verify(bad, rb, table, {**c, "slack": "0"})
    assert not verify(bad, rb, table, {**c, "status": "verified"})


def test_narrow_counterexample():
    p = problem_polys((1, 1), (((0, 1), sp.Rational(1, 4)-(S-sp.Rational(1, 64))**2+sp.Rational(1, 10**8), 1),), 2)
    r = make_payload(p, ((0, 0), (1, 0)), (3, 1), (0, 0), 4, 2)
    table = native_table(p, r)
    assert len(runs(table)) == 1
    c = certify(p, r, table)
    assert c["status"] == "refuted" and verify(p, r, table, json.loads(json.dumps(c)))
    assert sp.Rational(c["witness"]) not in [sp.Rational(i, 32) for i in range(33)]


if __name__ == "__main__":
    print(json.dumps(panel(), indent=2))
