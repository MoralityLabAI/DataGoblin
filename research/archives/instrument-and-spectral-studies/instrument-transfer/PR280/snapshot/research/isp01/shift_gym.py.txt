"""Exact public development tasks and independent polynomial verification.

For T e_i = 2**(-a_i) e_(i+1), None denotes a missing edge.  The
polynomial coefficient budget is max |c_k| <= 2**coefficient_bits.
All definitions and development roots are public; this module creates no
sealed evaluation set.  Eigenvalue-only observations erase every a_i.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Task:
    task_id: str
    root_id: str
    split: str
    edge_exponents: tuple[int | None, ...]
    source: int
    target: int
    degree_limit: int
    coefficient_bits: int

    def __post_init__(self) -> None:
        if not 2 <= self.dimension <= 64:
            raise ValueError("dimension must be between 2 and 64")
        for exponent in self.edge_exponents:
            if exponent is not None and (type(exponent) is not int or not 0 <= exponent <= 1024):
                raise ValueError("edge exponents must be integers in [0,1024] or None")
        for index in (self.source, self.target):
            if type(index) is not int or not 0 <= index < self.dimension:
                raise ValueError("source and target must be in range")
        if type(self.degree_limit) is not int or not 0 <= self.degree_limit < 64:
            raise ValueError("degree_limit must be an integer in [0,63]")
        if type(self.coefficient_bits) is not int or not 0 <= self.coefficient_bits <= 4096:
            raise ValueError("coefficient_bits must be an integer in [0,4096]")
        if self.split not in ("train", "dev", "stress"):
            raise ValueError("only public train, dev, and stress splits are defined")

    @property
    def dimension(self) -> int:
        return len(self.edge_exponents) + 1

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def rational_edges(task: Task) -> tuple[Fraction, ...]:
    return tuple(Fraction(0) if a is None else Fraction(1, 2**a) for a in task.edge_exponents)


def exact_columns(task: Task) -> list[tuple[Fraction, ...]]:
    """Build K by exact matrix-vector recurrence, without the proposer formula."""
    edges = rational_edges(task)
    vector = [Fraction(int(i == task.source)) for i in range(task.dimension)]
    columns = []
    for _ in range(task.dimension):
        columns.append(tuple(vector))
        vector = [Fraction(0), *(weight * value for weight, value in zip(edges, vector[:-1], strict=True))]
    return columns


def exact_oracle(task: Task) -> dict[str, Any]:
    """Solve the one-coordinate Krylov system using independently built columns."""
    columns = exact_columns(task)
    rank = sum(any(column) for column in columns)
    for degree, column in enumerate(columns):
        if not column[task.target]:
            continue
        coefficient = Fraction(1) / column[task.target]
        assert all(value == 0 for index, value in enumerate(column) if index != task.target)
        if degree > task.degree_limit:
            status = "degree_limited"
        elif abs(coefficient) > 2**task.coefficient_bits:
            status = "coefficient_limited"
        else:
            status = "reachable"
        return {
            "status": status,
            "algebraically_reachable": True,
            "exact_krylov_rank": rank,
            "minimal_degree": degree,
            "coefficient_log2": coefficient.numerator.bit_length() - 1,
            "coefficients": {str(degree): str(coefficient)} if status == "reachable" else {},
        }
    return {
        "status": "unreachable",
        "algebraically_reachable": False,
        "exact_krylov_rank": rank,
        "minimal_degree": None,
        "coefficient_log2": None,
        "coefficients": {},
    }


def exact_proposal(task: Task) -> dict[str, Any]:
    """A transparent analytic baseline, independently checked by exact_oracle."""
    degree = task.target - task.source
    if degree < 0 or any(a is None for a in task.edge_exponents[task.source : task.target]):
        return {"status": "unreachable", "coefficients": {}}
    if degree > task.degree_limit:
        return {"status": "degree_limited", "coefficients": {}}
    exponent = sum(a for a in task.edge_exponents[task.source : task.target] if a is not None)
    if exponent > task.coefficient_bits:
        return {"status": "coefficient_limited", "coefficients": {}}
    return {"status": "reachable", "coefficients": {str(degree): str(2**exponent)}}


def verify_proposal(task: Task, proposal: Any) -> dict[str, Any]:
    """Evaluate submitted coefficients in Fraction arithmetic and enforce both caps."""
    if not isinstance(proposal, dict):
        return {"accepted": False, "reason": "invalid_submission"}
    gold = exact_oracle(task)
    if proposal.get("status") != gold["status"]:
        return {"accepted": False, "reason": "incorrect_status", "gold_status": gold["status"]}
    coefficients = proposal.get("coefficients")
    if not isinstance(coefficients, dict):
        return {"accepted": False, "reason": "invalid_coefficients"}
    if gold["status"] != "reachable":
        return {
            "accepted": not coefficients,
            "reason": "exact_obstruction" if not coefficients else "extra_coefficients",
        }
    columns = exact_columns(task)
    result = [Fraction(0) for _ in range(task.dimension)]
    try:
        seen = set()
        for raw_degree, raw_value in coefficients.items():
            if not isinstance(raw_degree, str) or re.fullmatch(r"[0-9]{1,2}", raw_degree) is None:
                raise ValueError("invalid polynomial degree")
            degree = int(raw_degree)
            if degree in seen or raw_degree != str(degree):
                raise ValueError("duplicate or noncanonical degree")
            seen.add(degree)
            if degree > task.degree_limit:
                raise ValueError("degree exceeds budget")
            if not isinstance(raw_value, str) or len(raw_value) > 2602:
                raise ValueError("invalid coefficient encoding")
            if re.fullmatch(r"[+-]?(?:0|[1-9][0-9]{0,1299})(?:/[1-9][0-9]{0,1299})?", raw_value) is None:
                raise ValueError("coefficient must be a bounded ASCII integer or fraction")
            value = Fraction(raw_value)
            if abs(value) > 2**task.coefficient_bits:
                raise ValueError("coefficient exceeds budget")
            if degree < len(columns):
                for index in range(task.dimension):
                    result[index] += value * columns[degree][index]
    except (ValueError, ZeroDivisionError, OverflowError):
        return {"accepted": False, "reason": "invalid_or_over_budget_polynomial"}
    accepted = all(value == int(index == task.target) for index, value in enumerate(result))
    return {"accepted": accepted, "reason": "exact_polynomial_replay" if accepted else "nonzero_exact_residual"}


def matrix(task: Task, dtype: Any = np.float64) -> np.ndarray:
    result = np.zeros((task.dimension, task.dimension), dtype=dtype)
    for index, exponent in enumerate(task.edge_exponents):
        if exponent is not None:
            result[index + 1, index] = math.ldexp(1.0, -exponent)
    return result


def krylov(task: Task, dtype: Any = np.float64, *, rescale: bool = False) -> tuple[np.ndarray, list[float]]:
    """Optional per-step scaling keeps separate logs of removed amplitudes."""
    operator = matrix(task, dtype)
    vector = np.zeros(task.dimension, dtype=dtype)
    vector[task.source] = 1
    columns = []
    log_scales = []
    log_scale = 0.0
    for _ in range(task.dimension):
        columns.append(vector.copy())
        log_scales.append(log_scale)
        vector = operator @ vector
        if rescale:
            amplitude = float(np.max(np.abs(vector)))
            if amplitude:
                vector /= amplitude
                log_scale += math.log2(amplitude)
    return np.column_stack(columns), log_scales


def numerical_diagnostics(task: Task, dtype: Any) -> dict[str, Any]:
    raw, _ = krylov(task, dtype)
    scaled, _ = krylov(task, dtype, rescale=True)
    sv = np.linalg.svd(raw, compute_uv=False)
    threshold = max(raw.shape) * float(np.finfo(dtype).eps) * float(sv[0])
    rank = int(np.sum(sv > threshold))
    scaled_sv = np.linalg.svd(scaled, compute_uv=False)
    scaled_threshold = max(scaled.shape) * float(np.finfo(dtype).eps) * float(scaled_sv[0])
    positive = sv[sv > 0]
    return {
        "dtype": np.dtype(dtype).name,
        "raw_rank": rank,
        "rank_threshold": threshold,
        "nonzero_singular_values": len(positive),
        "smallest_singular_value": float(sv[-1]),
        "condition_log10": None if not sv[-1] else math.log10(float(sv[0])) - math.log10(float(sv[-1])),
        "rescaled_rank": int(np.sum(scaled_sv > scaled_threshold)),
        "stored_nonzero_edges": int(np.count_nonzero(matrix(task, dtype))),
    }


def numerical_proposal(task: Task, dtype: Any, *, rescale: bool = False) -> dict[str, Any]:
    """SVD baseline; scaled mode returns dyadic coefficients with integer exponents.

    This baseline's coefficient representation can exceed the floating dtype's
    range. The exact verifier still enforces the task's coefficient budget.
    """
    columns, scales = krylov(task, dtype, rescale=rescale)
    target = np.zeros(task.dimension, dtype=dtype)
    target[task.target] = 1
    coefficients, *_ = np.linalg.lstsq(columns, target, rcond=max(columns.shape) * np.finfo(dtype).eps)
    if not np.all(np.isfinite(coefficients)) or np.linalg.norm(columns @ coefficients - target) > 1e-5:
        return {"status": "unreachable", "coefficients": {}}
    encoded = {}
    for degree, value in enumerate(coefficients):
        if not value:
            continue
        if degree > task.degree_limit:
            return {"status": "degree_limited", "coefficients": {}}
        exact = Fraction.from_float(float(value))
        if rescale:
            exponent = -scales[degree]
            if not math.isfinite(exponent) or exponent != round(exponent) or abs(exponent) > 65536:
                return {"status": "abstain", "coefficients": {}}
            shift = int(exponent)
            exact *= Fraction(2**shift) if shift >= 0 else Fraction(1, 2 ** (-shift))
        if abs(exact) > 2**task.coefficient_bits:
            return {"status": "coefficient_limited", "coefficients": {}}
        encoded[str(degree)] = str(exact)
    return {"status": "reachable", "coefficients": encoded}


def public_tasks() -> list[Task]:
    """Dimensions split by geometry. Every root and its variants stay together."""
    tasks = []
    groups = {"train": (8, 12), "dev": (16, 24), "stress": (32, 48)}
    for split, dimensions in groups.items():
        for dimension in dimensions:
            for block_size in (2, 4):
                for weak_exponent in (2, 8, 24, 80, 160):
                    edges = tuple(weak_exponent if (j + 1) % block_size == 0 else 1 for j in range(dimension - 1))
                    root = f"n{dimension}-b{block_size}-a{weak_exponent}"
                    cost = sum(edges)
                    cases = [
                        ("open", edges, 0, dimension - 1, dimension - 1, cost),
                        ("coefficient_cap", edges, 0, dimension - 1, dimension - 1, cost - 1),
                        ("degree_cap", edges, 0, dimension - 1, dimension - 2, cost),
                        ("terminal_source", edges, dimension - 1, 0, dimension - 1, cost),
                    ]
                    broken = list(edges)
                    broken[block_size - 1] = None
                    cases.append(("broken_bridge", tuple(broken), 0, dimension - 1, dimension - 1, cost))
                    for name, weights, source, target, degree, bits in cases:
                        tasks.append(Task(f"{root}-{name}", root, split, weights, source, target, degree, bits))
    return tasks


def dyadic_spectral_fixture(max_n: int = 12) -> dict[str, Any]:
    """Finite arithmetic supporting the weighted-shift norm-limit counterexample.

    W e_j=2**(-v2(j+1)) e_(j+1). Removing every 2**n-th edge
    makes W_n nilpotent of index 2**n with ||W-W_n||=2**(-n).
    The independent proof of r(W)=1/2 is in MATH_AUDIT.md.
    """
    if not 1 <= max_n <= 16:
        raise ValueError("max_n must be in [1,16]")
    rows = []
    for n in range(1, max_n + 1):
        k = 2**n
        # Legendre's formula independently computes v2(k!).
        valuation = sum(k // (2**j) for j in range(1, n + 1))
        rows.append(
            {
                "n": n,
                "nilpotency_index": k,
                "approximation_error": 2.0 ** (-n),
                "power": k,
                "power_norm_log2": -valuation,
                "root_of_power_norm": 2.0 ** (-valuation / k),
            }
        )
    return {
        "status": "analytic_counterexample_with_finite_arithmetic_checks",
        "spectral_radius": "1/2",
        "rows": rows,
        "paper_limit_spectrum_status": "separate_proof_obligation",
    }
