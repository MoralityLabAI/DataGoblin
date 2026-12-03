"""Exact certificates for transferring linear reach instruments across four domains.

The proposer reduces a column system. The verifier replays the original dynamics
and derives dual columns by individual interventions. A certificate only attests
to the supplied finite rational problem.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from fractions import Fraction as F
from typing import Any

from datagoblin.domain.evidence import EvidenceClaim, EvidenceType

Vector = tuple[F, ...]
Matrix = tuple[Vector, ...]
INSTRUMENTS = {
    "polynomial": "krylov_polynomial",
    "control_lti": "finite_horizon_controllability",
    "control_ltv": "ordered_transition_products",
    "captured_readout": "captured_state_span",
}
VERIFIER_ID = "isp07-exact-dynamics-v1"
REQUEST = (
    "Supply a JSON certificate with instrument and claim. For reachable, include coefficients in temporal "
    "order (polynomial degree order for polynomial); each absolute coefficient must be at most the linf cap. "
    "For unreachable, include a separator w with w.K=0 and w.(target-baseline)!=0. For budget_obstruction, "
    "include w satisfying abs(w.(target-baseline)) > cap*sum(abs(w.K)). Here K maps coefficients to final "
    "displacement. Polynomial means sum c[k]*T^k*initial, k=0..steps. Control means x[j+1]=A[j]*x[j]+b[j]*c[j], "
    "j=0..steps-1, starting at initial; LTI repeats its single A and b. Captured readout means "
    "sum c[j]*inputs[j], with zero baseline. Baseline is the zero-coefficient output. "
    "Use canonical integer/fraction strings. Extra fields are rejected."
)
_RATIONAL = re.compile(r"-?(?:0|[1-9][0-9]{0,95})(?:/[1-9][0-9]{0,95})?\Z", re.ASCII)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def rational(value: Any) -> F:
    if not isinstance(value, str) or not _RATIONAL.fullmatch(value):
        raise ValueError("Use a bounded ASCII integer or rational string")
    result = F(value)
    if str(result) != value:
        raise ValueError("Use a reduced rational with a positive denominator")
    return result


def _bounded_fraction(value: Any) -> bool:
    return isinstance(value, F) and abs(value.numerator) < 10**96 and value.denominator < 10**96


def dot(a: Vector, b: Vector) -> F:
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def mv(a: Matrix, x: Vector) -> Vector:
    return tuple(dot(row, x) for row in a)


def add(a: Vector, b: Vector) -> Vector:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scale(c: F, x: Vector) -> Vector:
    return tuple(c * entry for entry in x)


def identity(n: int) -> Matrix:
    return tuple(tuple(F(i == j) for j in range(n)) for i in range(n))


def mm(a: Matrix, b: Matrix) -> Matrix:
    return tuple(tuple(dot(row, col) for col in zip(*b, strict=True)) for row in a)


@dataclass(frozen=True)
class Problem:
    domain: str
    operators: tuple[Matrix, ...]
    inputs: tuple[Vector, ...]
    initial: Vector
    target: Vector
    steps: int
    coefficient_cap: F

    def __post_init__(self) -> None:
        n = len(self.initial)
        if self.domain not in INSTRUMENTS or not 2 <= n <= 8 or len(self.target) != n:
            raise ValueError("Unsupported domain or dimension")
        if type(self.steps) is not int or not 1 <= self.steps <= 8:
            raise ValueError("Steps must be an integer between 1 and 8")
        vectors = (self.initial, self.target, *self.inputs, *(row for op in self.operators for row in op))
        if any(not isinstance(v, tuple) or len(v) != n for v in vectors):
            raise ValueError("Vectors must be immutable and dimension matched")
        if any(not _bounded_fraction(x) for v in vectors for x in v):
            raise ValueError("Entries must be bounded exact Fractions")
        if not _bounded_fraction(self.coefficient_cap) or not 0 <= self.coefficient_cap <= 2**256:
            raise ValueError("Invalid coefficient magnitude cap")
        if not isinstance(self.operators, tuple) or not isinstance(self.inputs, tuple):
            raise ValueError("Problem arrays must be immutable tuples")
        if any(not isinstance(op, tuple) or len(op) != n for op in self.operators):
            raise ValueError("Every transition must be square")
        expected = {
            "polynomial": (1, 0),
            "control_lti": (1, 1),
            "control_ltv": (self.steps, self.steps),
            "captured_readout": (0, self.steps),
        }[self.domain]
        if (len(self.operators), len(self.inputs)) != expected:
            raise ValueError("Domain arrays do not match the transition contract")

    @property
    def width(self) -> int:
        return self.steps + 1 if self.domain == "polynomial" else self.steps

    def prompt(self) -> dict[str, Any]:
        return {
            "schema": "isp07.problem.v1",
            "domain": self.domain,
            "operators": [[[str(x) for x in row] for row in a] for a in self.operators],
            "inputs": [[str(x) for x in v] for v in self.inputs],
            "initial": [str(x) for x in self.initial],
            "target": [str(x) for x in self.target],
            "steps": self.steps,
            "coefficient_budget": {"norm": "linf", "cap": str(self.coefficient_cap)},
            "instrument_catalog": dict(INSTRUMENTS),
            "request": REQUEST,
        }

    @classmethod
    def from_prompt(cls, value: dict[str, Any]) -> Problem:
        expected = {"schema", "domain", "operators", "inputs", "initial", "target", "steps",
                    "coefficient_budget", "instrument_catalog", "request"}
        if not isinstance(value, dict) or set(value) != expected or value["schema"] != "isp07.problem.v1":
            raise ValueError("Malformed problem")
        if value["instrument_catalog"] != INSTRUMENTS or value["request"] != REQUEST:
            raise ValueError("Instrument contract changed")
        budget = value["coefficient_budget"]
        if not isinstance(budget, dict) or set(budget) != {"norm", "cap"} or budget["norm"] != "linf":
            raise ValueError("This gym uses a coefficient linf cap")
        arrays = [value[key] for key in ("operators", "inputs", "initial", "target")]
        if any(not isinstance(a, list) or len(a) > 8 for a in arrays):
            raise ValueError("Problem dimensions exceed the cap")
        nested = [*value["inputs"], *value["operators"]]
        if any(not isinstance(a, list) or len(a) > 8 for a in nested):
            raise ValueError("Nested dimensions exceed the cap")
        if any(not isinstance(row, list) or len(row) > 8 for op in value["operators"] for row in op):
            raise ValueError("Matrix dimensions exceed the cap")
        try:
            operators = tuple(tuple(tuple(rational(x) for x in row) for row in a) for a in value["operators"])
            inputs = tuple(tuple(rational(x) for x in row) for row in value["inputs"])
            return cls(value["domain"], operators, inputs, tuple(map(rational, value["initial"])),
                       tuple(map(rational, value["target"])), value["steps"], rational(budget["cap"]))
        except (TypeError, KeyError) as exc:
            raise ValueError("Malformed problem arrays") from exc


def replay(problem: Problem, coefficients: Vector) -> Vector:
    """Evaluate the original recurrence in its original time order."""
    if len(coefficients) != problem.width:
        raise ValueError("Coefficient count mismatch")
    zero = (F(0),) * len(problem.initial)
    if problem.domain == "polynomial":
        current, result = problem.initial, zero
        for c in coefficients:
            result = add(result, scale(c, current))
            current = mv(problem.operators[0], current)
        return result
    if problem.domain == "captured_readout":
        result = zero
        for c, state in zip(coefficients, problem.inputs, strict=True):
            result = add(result, scale(c, state))
        return result
    state = problem.initial
    for j, c in enumerate(coefficients):
        a = problem.operators[0 if problem.domain == "control_lti" else j]
        b = problem.inputs[0 if problem.domain == "control_lti" else j]
        state = add(mv(a, state), scale(c, b))
    return state


def proposer_columns(problem: Problem) -> tuple[tuple[Vector, ...], Vector]:
    """Construct an instrument explicitly, independently of forward certificate replay."""
    zero = (F(0),) * len(problem.initial)
    if problem.domain == "captured_readout":
        return problem.inputs, zero
    if problem.domain == "polynomial":
        columns, current = [], problem.initial
        for _ in range(problem.width):
            columns.append(current)
            current = mv(problem.operators[0], current)
        return tuple(columns), zero
    columns = []
    for j in range(problem.steps):
        current = problem.inputs[0 if problem.domain == "control_lti" else j]
        for k in range(j + 1, problem.steps):
            current = mv(problem.operators[0 if problem.domain == "control_lti" else k], current)
        columns.append(current)
    baseline = problem.initial
    for k in range(problem.steps):
        baseline = mv(problem.operators[0 if problem.domain == "control_lti" else k], baseline)
    return tuple(columns), baseline


def _row_reduce(columns: tuple[Vector, ...]) -> tuple[Matrix, Matrix, tuple[int, ...]]:
    n = len(columns[0])
    rows = [list(row) for row in zip(*columns, strict=True)]
    transform = [list(row) for row in identity(n)]
    pivots: list[int] = []
    for j in range(len(columns)):
        r = len(pivots)
        found = next((i for i in range(r, n) if rows[i][j]), None)
        if found is None:
            continue
        rows[r], rows[found] = rows[found], rows[r]
        transform[r], transform[found] = transform[found], transform[r]
        divisor = rows[r][j]
        rows[r] = [x / divisor for x in rows[r]]
        transform[r] = [x / divisor for x in transform[r]]
        for i in range(n):
            if i == r:
                continue
            factor = rows[i][j]
            rows[i] = [x - factor * y for x, y in zip(rows[i], rows[r], strict=True)]
            transform[i] = [x - factor * y for x, y in zip(transform[i], transform[r], strict=True)]
        pivots.append(j)
        if len(pivots) == n:
            break
    return tuple(map(tuple, rows)), tuple(map(tuple, transform)), tuple(pivots)


def exact_proposal(problem: Problem) -> dict[str, Any]:
    columns, baseline = proposer_columns(problem)
    rhs = add(problem.target, scale(F(-1), baseline))
    rows, transform, pivots = _row_reduce(columns)
    reduced = mv(transform, rhs)
    prefix = {"instrument": INSTRUMENTS[problem.domain]}
    for i in range(len(pivots), len(rhs)):
        if reduced[i]:
            return {**prefix, "claim": "unreachable", "separator": list(map(str, transform[i]))}
    coefficients = [F(0)] * problem.width
    for i, j in enumerate(pivots):
        coefficients[j] = reduced[i]
    if max(map(abs, coefficients)) <= problem.coefficient_cap:
        return {**prefix, "claim": "reachable", "coefficients": list(map(str, coefficients))}
    for i, row in enumerate(rows):
        if abs(reduced[i]) > problem.coefficient_cap * sum(map(abs, row)):
            return {**prefix, "claim": "budget_obstruction", "separator": list(map(str, transform[i]))}
    raise ValueError("A general rank-deficient box-feasibility solver is required for this problem")


def verify(problem: Problem, proposal: Any) -> dict[str, Any]:
    """Verify a candidate without trusting its asserted evidence or the proposer solver."""
    reason, accepted = "malformed_proposal", False
    claim = proposal.get("claim") if isinstance(proposal, dict) else None
    try:
        field = "coefficients" if claim == "reachable" else "separator"
        if not isinstance(proposal, dict) or set(proposal) != {"instrument", "claim", field}:
            raise ValueError("Unexpected proposal fields")
        if proposal["instrument"] != INSTRUMENTS[problem.domain]:
            reason = "instrument_mismatch"
        elif claim not in {"reachable", "unreachable", "budget_obstruction"}:
            reason = "unknown_claim"
        elif not isinstance(proposal[field], list) or len(proposal[field]) != (
            problem.width if claim == "reachable" else len(problem.initial)
        ):
            reason = "certificate_dimension"
        else:
            vector = tuple(map(rational, proposal[field]))
            if claim == "reachable":
                accepted = (
                    max(map(abs, vector)) <= problem.coefficient_cap and replay(problem, vector) == problem.target
                )
            else:
                zeros = (F(0),) * problem.width
                baseline = replay(problem, zeros)
                dual = tuple(dot(vector, add(replay(problem, basis), scale(F(-1), baseline)))
                             for basis in identity(problem.width))
                value = dot(vector, add(problem.target, scale(F(-1), baseline)))
                accepted = bool(value) and (all(x == 0 for x in dual) if claim == "unreachable"
                                           else abs(value) > problem.coefficient_cap * sum(map(abs, dual)))
            reason = "exact_certificate_verified" if accepted else "certificate_failed"
    except (ValueError, TypeError, KeyError, OverflowError):
        pass
    try:
        proposal_hash = digest(proposal)
    except (TypeError, ValueError, OverflowError):
        proposal_hash = None
    evidence = EvidenceClaim(
        evidence_type=EvidenceType.ENVIRONMENT_VERIFIED if accepted else EvidenceType.UNKNOWN,
        source_component=VERIFIER_ID, asserted_by="candidate_proposer",
        verified_by=VERIFIER_ID if accepted else None,
        note="Exact certificate for a finite rational problem; synthetic development evidence.",
    )
    return {
        "schema": "isp07.receipt.v1", "problem_sha256": digest(problem.prompt()),
        "proposal_sha256": proposal_hash, "accepted": accepted, "reward": int(accepted),
        "claim": claim if isinstance(claim, str) else None, "reason": reason,
        "evidence_scope": "finite_rational_certificate", "evidence": evidence.to_jsonable(),
    }


@dataclass(frozen=True)
class Case:
    root: str
    split: str
    problem: Problem


def _basis(n: int, root: int, split: str) -> tuple[Matrix, Matrix]:
    a, inverse = identity(n), identity(n)
    count = {"train": 1, "dev": 3, "stress": 5}[split]
    for k in range(count):
        i, j = (root + k) % n, (root + k + 1) % n
        amount = F(1 + (root + k) % 3)
        left, right = [list(row) for row in identity(n)], [list(row) for row in identity(n)]
        left[i][j], right[i][j] = amount, -amount
        a, inverse = mm(tuple(map(tuple, left)), a), mm(inverse, tuple(map(tuple, right)))
    return a, inverse


def public_cases() -> tuple[Case, ...]:
    """288 public cases; every transformed/domain variant stays with its root."""
    cases: list[Case] = []
    for split, dimensions, weak in (("train", (3, 4), 4), ("dev", (4, 5), 12), ("stress", (6, 7), 40)):
        for n in dimensions:
            for r in range(4):
                root = digest(["isp07", split, n, r])[:20]
                a, inverse = _basis(n, r, split)
                source = mv(a, identity(n)[0])
                target = mv(a, identity(n)[-1])
                for variant in ("reachable", "budget", "broken"):
                    weights = [F(1, 2)] * (n - 1)
                    weights[n // 2 - 1] = F(0) if variant == "broken" else F(1, 2 ** (weak + r))
                    shift = tuple(tuple(weights[j] if i == j + 1 else F(0) for j in range(n)) for i in range(n))
                    transition = mm(mm(a, shift), inverse)
                    required = F(2 ** (weak + r + n - 2))
                    cap = required / 2 if variant == "budget" else required
                    p = Problem("polynomial", (transition,), (), source, target, n - 1, cap)
                    cases.append(Case(root, split, p))
                    initial = scale(F(1, 3), source)
                    c = Problem("control_lti", (transition,), (source,), initial, target, n, cap)
                    cases.append(Case(root, split, c))
                    # Changing coordinates telescope along the intended chronology. Adjacent
                    # transitions generally do not commute; endpoint coordinates stay fixed.
                    coordinates = [(identity(n), identity(n))]
                    coordinates.extend(_basis(n, r + j, "train") for j in range(1, n))
                    coordinates.append((identity(n), identity(n)))
                    varying = tuple(mm(mm(coordinates[j + 1][0], transition), coordinates[j][1])
                                    for j in range(n))
                    injections = tuple(mv(coordinates[j + 1][0], source) for j in range(n))
                    v = Problem("control_ltv", varying, injections, initial, target, n, cap)
                    cases.append(Case(root, split, v))
                    states, _ = proposer_columns(p)
                    d = Problem("captured_readout", (), tuple(reversed(states)), initial, target, n, cap)
                    cases.append(Case(root, split, d))
    return tuple(cases)


def export_training(cases: tuple[Case, ...], *, split: str = "train") -> bytes:
    if split != "train" or any(case.split != "train" for case in cases):
        raise ValueError("Only train roots may enter the training export")
    allowed = {(case.root, digest(case.problem.prompt())) for case in public_cases() if case.split == "train"}
    if any((case.root, digest(case.problem.prompt())) not in allowed for case in cases):
        raise ValueError("Case is outside the host-owned train registry")
    records = []
    for case in cases:
        proposal = exact_proposal(case.problem)
        receipt = verify(case.problem, proposal)
        if not receipt["accepted"]:
            raise ValueError("Unverified supervision")
        records.append(canonical({"id": digest(case.problem.prompt()), "root": case.root, "split": "train",
                                  "family_id": "isp07-finite-instrument-transfer", "training_ready": False,
                                  "prompt": case.problem.prompt(), "completion": proposal,
                                  "messages": [{"role": "user", "content": canonical(case.problem.prompt()).decode()},
                                               {"role": "assistant", "content": canonical(proposal).decode()}],
                                  "metadata": {"root": case.root, "split": "train", "receipt": receipt,
                                               "source_family": "isp07-finite-instrument-transfer"}}))
    return b"\n".join(records) + (b"\n" if records else b"")
