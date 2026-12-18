"""Exact parameter arithmetic conditional on MathCan ISP-09's written proof."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

SOURCE = (
    "https://github.com/patrickdugan/MathCan/blob/"
    "23da77d66ad044f4321b5f70d9815cb163973d7f/research/isp09/README.md"
)
SCOPE = "conditional_arithmetic_replay"
MAX_M = 1_000_000


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


@dataclass(frozen=True)
class Problem:
    kind: str
    p: int = 0
    q: int = 1
    m: int = 0

    def __post_init__(self) -> None:
        if any(type(v) is not int for v in (self.p, self.q, self.m)):
            raise ValueError("Expected exact integers")
        if self.kind == "split":
            if not 1 <= self.q <= 10_000 or not 0 < self.p < 2 * self.q or self.m != 0:
                raise ValueError("Invalid tolerance")
            f = Fraction(self.p, self.q)
            if (f.numerator, f.denominator) != (self.p, self.q):
                raise ValueError("Tolerance must be reduced")
        elif self.kind == "reach":
            if not 1 <= self.m <= MAX_M or (self.p, self.q) != (0, 1):
                raise ValueError("Invalid block index")
        else:
            raise ValueError("Unknown task")

    def prompt(self) -> dict[str, Any]:
        common = {"schema": "isp10.problem.v1", "kind": self.kind, "source": SOURCE,
                  "proof_scope": "Assume the published written analytic bounds."}
        if self.kind == "split":
            return {**common, "tolerance": {"p": self.p, "q": self.q}, "max_m": MAX_M,
                    "formula": "A=8*m^2+7*m+2; E=2*A/(4*m^3+A); Q=24*m^2+6",
                    "request": "Return the smallest positive integer m with E < p/q and its Q.",
                    "output_fields": ["m", "dimension"]}
        return {**common, "m": self.m,
                "formula": ("D=8*m^2+2; Q=3*D; d=2*m^3*(1+90*m^3); "
                            "B=max(bit_length(Q),bit_length(9*m^2)+2*D+(D-1)*bit_length(d)); "
                            "L=66*B+826"),
                "request": ("Return B, the nonnegative exponent L in the certified bound 2^(-L), "
                            "and inclusive witness degrees Q-17 through Q-1. "
                            "Do not materialize the dyadic rational."),
                "output_fields": ["B", "exponent", "degree_min", "degree_max"]}


def split_error(m: int) -> Fraction:
    a = 8 * m * m + 7 * m + 2
    return Fraction(2 * a, 4 * m**3 + a)


def propose(problem: Problem) -> dict[str, int]:
    if problem.kind == "split":
        target = Fraction(problem.p, problem.q)
        lo, hi = 0, MAX_M
        if split_error(hi) >= target:
            raise ValueError("No witness within configured bound")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if split_error(mid) < target:
                hi = mid
            else:
                lo = mid
        return {"m": hi, "dimension": 24 * hi**2 + 6}
    m = problem.m
    d, D = 2 * m**3 * (1 + 90 * m**3), 8 * m**2 + 2
    Q = 3 * D
    B = max(Q.bit_length(), (9 * m**2).bit_length() + 2 * D + (D - 1) * d.bit_length())
    return {"B": B, "exponent": 66 * B + 826, "degree_min": Q - 17, "degree_max": Q - 1}


def verify(problem: Problem, candidate: Any) -> dict[str, Any]:
    """Replay integer arithmetic; no analytic theorem is proved by this verifier."""
    fields = set(problem.prompt()["output_fields"])
    accepted = False
    reason = "malformed_certificate"
    if (isinstance(candidate, dict) and set(candidate) == fields
            and all(type(x) is int and 0 <= x <= 10**18 for x in candidate.values())):
        if problem.kind == "split":
            m = candidate["m"]

            def satisfies(k: int) -> bool:
                a = (8 * k + 7) * k + 2
                return 2 * problem.q * a < problem.p * (4 * k**3 + a)

            accepted = (1 <= m <= MAX_M and candidate["dimension"] == 3 * (8 * m*m + 2)
                        and satisfies(m) and (m == 1 or not satisfies(m - 1)))
        else:
            m = problem.m
            D = 8 * m*m + 2
            Q = 3 * D
            d = 2 * m*m*m * (1 + 90 * m*m*m)
            # These lengths are computed independently of the proposer via binary representations.
            B = max(len(bin(Q)) - 2, len(bin(9*m*m)) - 2 + 2*D + (D - 1)*(len(bin(d)) - 2))
            accepted = (candidate["B"] == B and candidate["exponent"] == 66*B + 826
                        and candidate["degree_min"] == Q - 17 and candidate["degree_max"] == Q - 1)
        reason = "integer_certificate_verified" if accepted else "arithmetic_or_minimality_failed"
    return {"schema": "isp10.receipt.v1", "problem_sha256": digest(problem.prompt()),
            "accepted": accepted, "reward": int(accepted), "reason": reason,
            "evidence_scope": SCOPE, "analytic_proof_verified": False, "source": SOURCE}


@dataclass(frozen=True)
class Case:
    root: str
    split: str
    problem: Problem


def public_cases() -> tuple[Case, ...]:
    rows = []
    for split, start, stop, p in (("train", 2, 22, 1), ("dev", 22, 42, 3), ("stress", 101, 121, 2)):
        for j in range(start, stop):
            q = j if p == 1 else p*j + 1
            root = digest(["isp10", p, q, j])[:20]
            rows.extend((Case(root, split, Problem("split", p=p, q=q)),
                         Case(root, split, Problem("reach", m=j))))
    return tuple(rows)


def export_training(cases: tuple[Case, ...]) -> bytes:
    allowed = {(c.root, digest(c.problem.prompt())) for c in public_cases() if c.split == "train"}
    seen = set()
    rows = []
    for c in cases:
        key = (c.root, digest(c.problem.prompt()))
        if c.split != "train" or key not in allowed or key in seen:
            raise ValueError("Non-train, unregistered, or duplicate case")
        seen.add(key)
        prompt, completion = c.problem.prompt(), propose(c.problem)
        receipt = verify(c.problem, completion)
        if not receipt["accepted"]:
            raise ValueError("Unverified arithmetic")
        rows.append(canonical({"id": key[1], "root": c.root, "split": "train",
                               "family_id": "isp10-conditional-parameter-arithmetic",
                               "training_ready": False, "prompt": prompt, "completion": completion,
                               "messages": [{"role": "user", "content": canonical(prompt).decode()},
                                            {"role": "assistant", "content": canonical(completion).decode()}],
                               "metadata": {"root": c.root, "split": "train", "receipt": receipt,
                                            "source_family": "isp10-conditional-parameter-arithmetic"}}))
    return b"\n".join(rows) + (b"\n" if rows else b"")
