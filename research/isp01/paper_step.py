"""An exact 30-dimensional instance of the paper's inductive operator step.

The construction implements Lemma 3.2 of the pinned Anthropic manuscript using
Gaussian rationals.  It checks finite matrix identities with SymPy and reports
floating-point diagnostics separately.  It performs no network access.

Source:
https://github.com/anthropics/formal-math/blob/
6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

SOURCE_COMMIT = "6bb031d7ecd6f25331359cd20e5d4333f389da9b"


def _expanded(matrix: sp.Matrix) -> sp.Matrix:
    return matrix.applyfunc(sp.expand)


def _nonzero_count(matrix: sp.Matrix) -> int:
    return sum(sp.expand(value) != 0 for value in matrix)


def _complex_l1(value: sp.Expr) -> sp.Expr:
    """A rational upper bound on the modulus of a Gaussian rational."""
    return abs(sp.re(value)) + abs(sp.im(value))


def _frobenius_squared(matrix: sp.Matrix) -> sp.Expr:
    return sp.expand(sum(sp.re(value) ** 2 + sp.im(value) ** 2 for value in matrix))


def _as_numpy(matrix: sp.Matrix) -> np.ndarray:
    return np.asarray(matrix.tolist(), dtype=np.complex128)


@dataclass(frozen=True)
class PaperStep:
    """Matrices and parameters for one finite instance of Lemma 3.2."""

    d: int
    copies: int
    tau: sp.Rational
    epsilon: sp.Rational
    multipliers: tuple[sp.Expr, ...]
    x: sp.Matrix
    y: sp.Matrix
    basis: sp.Matrix
    carry: sp.Matrix
    perturbation: sp.Matrix
    operator: sp.Matrix
    chain: sp.Matrix
    norm_bound: sp.Rational

    @property
    def dimension(self) -> int:
        return self.d * self.copies


def construct_step(epsilon_scale: str = "1") -> PaperStep:
    """Construct the step exactly, with an optional rational smaller coupling.

    ``epsilon_scale`` must be a positive rational at most one.  Keeping the
    multipliers and tau fixed while reducing this scale preserves the exact
    identities and the contraction bound.
    """
    scale = sp.Rational(epsilon_scale)
    if not 0 < scale <= 1:
        raise ValueError("epsilon_scale must be a rational in (0, 1]")

    d, copies = 3, 10
    tau = sp.Rational(1, 2)
    dimension = d * copies
    block = sp.zeros(d)
    block[1, 0] = block[2, 1] = sp.Rational(1, 2)
    x = sp.diag(*([block] * copies))
    multipliers = (-sp.S.One, *([sp.I / 2, -sp.I / 2] * 4), sp.S.One)
    y = sp.zeros(dimension)
    for j, multiplier in enumerate(multipliers):
        y[d * j : d * (j + 1), d * j : d * (j + 1)] = multiplier * block
        if j:
            y[d * j : d * (j + 1), d * (j - 1) : d * j] = tau * sp.eye(d)

    seed = sp.eye(dimension)[:, 0]
    columns = []
    y_power_seed = seed
    for _ in range(copies):
        column = y_power_seed
        for _ in range(d):
            columns.append(column)
            column = _expanded(x * column)
        y_power_seed = _expanded(y * y_power_seed)
    basis = sp.Matrix.hstack(*columns)

    # Column i + d*j is g_{i,j}; a carry joins consecutive nilpotent chains.
    carry = sp.zeros(dimension)
    for j in range(copies - 1):
        carry[d * (j + 1), d * j + d - 1] = 1
    perturbation = _expanded(basis * carry * basis.inv())
    column_bound = max(sum(_complex_l1(perturbation[i, j]) for i in range(dimension)) for j in range(dimension))
    row_bound = max(sum(_complex_l1(perturbation[i, j]) for j in range(dimension)) for i in range(dimension))
    norm_bound = sp.Rational(max(column_bound, row_bound))
    epsilon = sp.Rational(scale * tau / (1 + norm_bound))
    operator = _expanded(x + epsilon * perturbation)
    chain = sp.zeros(dimension)
    for k in range(dimension - 1):
        chain[k + 1, k] = epsilon if (k + 1) % d == 0 else 1
    return PaperStep(
        d,
        copies,
        tau,
        epsilon,
        multipliers,
        x,
        y,
        basis,
        carry,
        perturbation,
        operator,
        chain,
        norm_bound,
    )


def run(epsilon_scale: str = "1") -> dict[str, Any]:
    """Return JSON-serializable exact certificates and numerical diagnostics."""
    step = construct_step(epsilon_scale)
    d, copies, dimension = step.d, step.copies, step.dimension
    z = sp.Symbol("z")
    multiplier_product = sp.Poly(sp.expand(sp.prod(1 - multiplier * z for multiplier in step.multipliers)), z)
    low_coefficients = [multiplier_product.nth(k) for k in range(d)]
    y_power = sp.eye(dimension)
    y_penultimate = sp.eye(dimension)
    for _ in range(copies):
        y_penultimate = y_power
        y_power = _expanded(step.y * y_power)
    s_squared = _expanded(step.operator * step.operator)
    s_cubed = _expanded(step.operator * s_squared)
    similarity_residual = _expanded(step.operator * step.basis - step.basis * step.chain)
    power_residual = _expanded(s_cubed - step.epsilon * step.y)

    seed = sp.eye(dimension)[:, 0]
    krylov_columns = []
    column = seed
    for _ in range(dimension):
        krylov_columns.append(column)
        column = _expanded(step.operator * column)
    krylov = sp.Matrix.hstack(*krylov_columns)
    krylov_scaling = sp.diag(*[step.epsilon ** (k // d) for k in range(dimension)])
    krylov_residual = _expanded(krylov - step.basis * krylov_scaling)
    det_basis = sp.factor(step.basis.det())
    exponent = d * copies * (copies - 1) // 2
    det_krylov = det_basis * step.epsilon**exponent
    expected_basis_det = sp.Rational(1, 2) ** 165
    chain_weights_nonzero = all(step.chain[k + 1, k] != 0 for k in range(dimension - 1))

    # S^29 = epsilon^9 y^9 S².  This particular boundary pair has an exact
    # unit-norm transfer whose polynomial coefficient records its cost.
    terminal_power = _expanded(step.epsilon**9 * y_penultimate * s_squared)
    transfer_coefficient = sp.Integer(2) ** 11 / step.epsilon**9
    terminal_transfer = sp.zeros(dimension)
    terminal_transfer[dimension - 1, 0] = 1
    transfer_residual = _expanded(transfer_coefficient * terminal_power - terminal_transfer)

    checks = {
        "multiplier_congruence_mod_z_cubed": low_coefficients == [1, 0, 0],
        "copy_count_at_least_2d_plus_1": copies >= 2 * d + 1,
        "interior_multiplier_moduli_at_most_tau": all(
            sp.re(value) ** 2 + sp.im(value) ** 2 <= step.tau**2 for value in step.multipliers[1:-1]
        ),
        "basis_determinant_equals_2_to_minus_165": det_basis == expected_basis_det,
        "y_to_D_is_zero": _nonzero_count(y_power) == 0,
        "S_cubed_equals_epsilon_y": _nonzero_count(power_residual) == 0,
        "S_B_equals_B_chain": _nonzero_count(similarity_residual) == 0,
        "weighted_chain_has_29_nonzero_links": chain_weights_nonzero,
        "S_to_30_kills_seed": _nonzero_count(column) == 0,
        "K_equals_B_times_epsilon_scaling": _nonzero_count(krylov_residual) == 0,
        "krylov_determinant_nonzero": det_krylov != 0,
        "terminal_polynomial_is_exact_unit_rank_one_transfer": _nonzero_count(transfer_residual) == 0,
        "perturbation_bound_at_most_tau": step.epsilon * step.norm_bound <= step.tau,
        "contraction_bound_at_most_1": sp.Rational(1, 2) + step.epsilon * step.norm_bound <= 1,
    }

    # Here I(t) is one-dimensional, t² has norm 1/4, and L(t)=4.
    coefficient_bound = sp.Integer(4)
    beta = 12 * coefficient_bound * step.tau
    source_split_bound = 24 * coefficient_bound * step.tau
    end_minus = sp.diag(sp.eye(d), sp.zeros(dimension - d))
    end_plus = sp.diag(sp.zeros(dimension - d), sp.eye(d))
    y_squared = _expanded(step.y * step.y)
    sy = _expanded(step.operator * step.y)
    w_plus, w_minus = (y_squared + sy) / 2, (y_squared - sy) / 2
    s_fourth = _expanded(step.operator * s_cubed)
    s_sixth = _expanded(s_cubed * s_cubed)
    split_cases = []
    for alpha_plus, alpha_minus in ((1, 1), (1, -1), (1, 0), (0, 1), (1, sp.I)):
        g_zero = _expanded(4 * (alpha_plus * w_plus + alpha_minus * w_minus))
        g = g_zero / (1 + beta)
        target = _expanded(4 * step.x * step.x * (alpha_plus * end_plus + alpha_minus * end_minus))
        coefficient_4 = 2 * (alpha_plus - alpha_minus) / (step.epsilon * (1 + beta))
        coefficient_6 = 2 * (alpha_plus + alpha_minus) / (step.epsilon**2 * (1 + beta))
        membership_residual = _expanded(g - coefficient_4 * s_fourth - coefficient_6 * s_sixth)
        frobenius_squared = _frobenius_squared(g)
        split_cases.append(
            {
                "alpha_plus": str(alpha_plus),
                "alpha_minus": str(alpha_minus),
                "polynomial_coefficients": {
                    "4": str(coefficient_4),
                    "6": str(coefficient_6),
                },
                "exact_membership_in_S_squared_C_S": _nonzero_count(membership_residual) == 0,
                "exact_frobenius_norm_squared": str(frobenius_squared),
                "exact_contraction_from_frobenius_bound": frobenius_squared <= 1,
                "operator_norm_float64": float(np.linalg.norm(_as_numpy(g), ord=2)),
                "split_error_float64": float(np.linalg.norm(_as_numpy(g - target), ord=2)),
                "target_norm_float64": float(np.linalg.norm(_as_numpy(target), ord=2)),
                "source_error_bound": str(source_split_bound),
                "source_bound_below_unit_target_norm": bool(source_split_bound < 1),
            }
        )

    numeric_krylov = _as_numpy(krylov)
    singular_values = np.linalg.svd(numeric_krylov, compute_uv=False)
    tolerance = dimension * np.finfo(np.float64).eps * singular_values[0]
    exact_passed = all(checks.values()) and all(
        case["exact_membership_in_S_squared_C_S"] and case["exact_contraction_from_frobenius_bound"]
        for case in split_cases
    )
    return {
        "source_commit": SOURCE_COMMIT,
        "scope": "one_exact_finite_instance_of_lemma_3_2",
        "d": d,
        "copies": copies,
        "dimension": dimension,
        "tau": str(step.tau),
        "epsilon": str(step.epsilon),
        "multipliers": [str(value) for value in step.multipliers],
        "multiplier_product": str(multiplier_product.as_expr()),
        "coefficient_bound_L": str(coefficient_bound),
        "R_norm_certified_upper_bound": str(step.norm_bound),
        "perturbation_norm_certified_upper_bound": str(step.epsilon * step.norm_bound),
        "S_norm_certified_upper_bound": str(sp.Rational(1, 2) + step.epsilon * step.norm_bound),
        "basis_determinant": str(det_basis),
        "krylov_determinant_factored": f"2^(-165) * ({step.epsilon})^135",
        "exact_cyclic_rank": dimension if all(checks.values()) else None,
        "exact_characteristic_polynomial": "z^30" if all(checks.values()) else None,
        "exact_reach_witness": {
            "source": "first standard basis vector in first slot",
            "target": "last standard basis vector in last slot",
            "polynomial_degree": 29,
            "polynomial_coefficient": str(transfer_coefficient),
            "coefficient_log10": float(sp.log(transfer_coefficient, 10)),
            "operator_norm": "1",
            "inner_product": "1",
            "scope": "one admissible boundary pair; no uniform mu estimate",
        },
        "exact_certificates": {name: bool(value) for name, value in checks.items()},
        "all_exact_checks_passed": bool(exact_passed),
        "numeric_diagnostics": {
            "arithmetic": "complex128; numerical diagnostics have no interval certificate",
            "S_operator_norm": float(np.linalg.norm(_as_numpy(step.operator), ord=2)),
            "krylov_singular_values": singular_values.tolist(),
            "krylov_rank_tolerance": float(tolerance),
            "krylov_rank_at_default_float64_tolerance": int(np.count_nonzero(singular_values > tolerance)),
            "krylov_condition_number": float(singular_values[0] / singular_values[-1]),
        },
        "split_cases": [
            {key: bool(value) if value is sp.true or value is sp.false else value for key, value in case.items()}
            for case in split_cases
        ],
        "interpretation": {
            "finite_cyclicity": "The distinguished seed has a 30-dimensional polynomial orbit.",
            "nilpotency": "Invertible B conjugates S to a weighted nilpotent chain.",
            "split_bound": "The paper's error bound is 48 for unit targets in this small instance.",
            "global_theorem": "Full infinite-dimensional theorem and Lean build are outside these checks.",
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
