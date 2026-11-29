"""Phase D: Mechanistic mathematical research with exact finite witnesses & executable checks.

Checks five scoped finite witnesses using exact rational (`fractions.Fraction`) and
numerical float64 algebra. See docs/bpd_infer_01/MECHANISTIC_THEORY.md for hypotheses:
  1. Continuation Sufficiency & Scalar-Value Quotient Obstruction.
  2. State-Dependent Residual Damping & Epistemic Drift Suppression.
  3. Local Jacobian Geometry, Null-Readout Transport & Marginal Loop-Value Bound.
  4. Recurrent Aliasing & Per-Visit KV Distinctness Necessity.
  5. Cross-Loop Causal Transport & BPD Support Fidelity vs Random Subspace Controls.
"""

from __future__ import annotations

import math
from fractions import Fraction as F
from typing import Any

import torch
from torch import Tensor


def _vec_dot(a: tuple[F, ...], b: tuple[F, ...]) -> F:
    return sum((x * y for x, y in zip(a, b, strict=False)), F(0))


def _mat_vec(M: tuple[tuple[F, ...], ...], v: tuple[F, ...]) -> tuple[F, ...]:
    return tuple(_vec_dot(row, v) for row in M)


def witness_continuation_sufficiency() -> dict[str, Any]:
    """Theorem 1: BPD projection sufficiency & exact scalar-value quotient counterexample.

    Constructs a 3D rational latent state z = (s_now, s_carry, s_nuisance) with
    linear readout R(z) = s_now and loop map T(s_now, s_carry, s_nuisance) =
    (s_now + s_carry, 0, s_nuisance/2).
    - Two states z_a = (1/2, +1/2, 0) and z_b = (1/2, -1/2, 0) share IDENTICAL
      current scalar value V(z_a) = V(z_b) = 1/2, yet diverge at k+1:
      V(T(z_a)) = 1 vs V(T(z_b)) = 0 (scalar value equality is NOT continuation-sufficient).
    - Meanwhile, BPD continuation subspace Pi_V(z) = (s_now, s_carry) is exact
      continuation-sufficient: two states z_c = (1/2, +1/2, 1/4) and z_a = (1/2, +1/2, 0)
      with Pi_V(z_a) == Pi_V(z_c) satisfy R(T^j(z_a)) == R(T^j(z_c)) for ALL j >= 0.
    """
    T = (
        (F(1), F(1), F(0)),
        (F(0), F(0), F(0)),
        (F(0), F(0), F(1, 2)),
    )
    R = (F(1), F(0), F(0))

    def rollout(z: tuple[F, ...], depth: int) -> list[F]:
        out = [_vec_dot(R, z)]
        cur = z
        for _ in range(depth):
            cur = _mat_vec(T, cur)
            out.append(_vec_dot(R, cur))
        return out

    z_a = (F(1, 2), F(1, 2), F(0))
    z_b = (F(1, 2), F(-1, 2), F(0))
    z_c = (F(1, 2), F(1, 2), F(1, 4))

    ra, rb, rc = rollout(z_a, 4), rollout(z_b, 4), rollout(z_c, 4)
    scalar_collision_at_k0 = ra[0] == rb[0]
    continuation_diverges = ra[1] != rb[1]
    bpd_pi_equal = z_a[:2] == z_c[:2]
    bpd_continuation_exact = ra == rc
    assert scalar_collision_at_k0 and continuation_diverges
    assert bpd_pi_equal and bpd_continuation_exact

    return {
        "theorem": "continuation_sufficiency_and_quotient_obstruction",
        "verified": True,
        "exact_arithmetic": "fractions.Fraction",
        "scalar_collision_z_a_vs_z_b": {
            "V_k0": [str(ra[0]), str(rb[0])],
            "V_k1": [str(ra[1]), str(rb[1])],
            "V_k1_gap": str(ra[1] - rb[1]),
        },
        "bpd_quotient_z_a_vs_z_c": {
            "pi_v": [[str(x) for x in z_a[:2]], [str(x) for x in z_c[:2]]],
            "trajectory_z_a": [str(x) for x in ra],
            "trajectory_z_c": [str(x) for x in rc],
            "exact_match_all_depths": bpd_continuation_exact,
        },
    }


def witness_state_dependent_damping() -> dict[str, Any]:
    """Theorem 2: State-dependent residual damping suppresses epistemic drift while preserving signal.

    State h = (u, e) where u is useful task coordinate (target u* = 1) and e is
    orthogonal epistemic drift coordinate (target e* = 0).
    Recurrent proposal Delta(u, e) = ( (1 - u) if u < 1 else 0,  +1/2 ) — once u has
    converged (u == 1), continued unconditional updates inject +1/2 epistemic drift per loop.
    Compare over K = 4 loops starting from h_0 = (0, 0), loss L(u, e) = (1 - u)^2 + e^2:
      - Unconditional (g = 1): reaches u=1 at k=1, then drifts to e=2 -> L_4 = 4.
      - Constant damping (g = 1/2): slow signal convergence + accumulated drift -> L_4 = (1/16)^2 + 1^2 = 257/256.
      - State-dependent epistemic gate g_k(h) = 1 if |1-u| > 0 else 0: reaches (1, 1/2) at k=1,
        then gates to 0 -> L_4 = 1/4, strictly dominating BOTH unconditional (4) and best constant gate on the tested grid!
    """

    def sim(policy: str, loops: int = 4) -> tuple[F, F, F]:
        u, e = F(0), F(0)
        for _ in range(loops):
            du = F(1) - u
            de = F(1, 2)
            if policy == "unconditional":
                g = F(1)
            elif policy == "constant_half":
                g = F(1, 2)
            elif policy == "state_dependent":
                # Gates on residual-signal norm |du| > 0
                g = F(1) if du != F(0) else F(0)
            else:
                raise ValueError(policy)
            u = u + g * du
            e = e + g * de
        loss = (F(1) - u) ** 2 + e**2
        return u, e, loss

    _u_u, _e_u, l_u = sim("unconditional", 4)
    _u_c, _e_c, l_c = sim("constant_half", 4)
    _u_s, _e_s, l_s = sim("state_dependent", 4)

    # Also check minimum over constant gates g in (0, 1] on rational grid 1/32..32/32
    best_const_g = None
    best_const_loss = None
    for num in range(1, 33):
        g = F(num, 32)
        u, e = F(0), F(0)
        for _ in range(4):
            u = u + g * (F(1) - u)
            e = e + g * F(1, 2)
        loss = (F(1) - u) ** 2 + e**2
        if best_const_loss is None or loss < best_const_loss:
            best_const_loss = loss
            best_const_g = g

    assert l_s < best_const_loss < l_c < l_u
    return {
        "theorem": "state_dependent_residual_damping_epistemic_drift_suppression",
        "verified": True,
        "exact_arithmetic": "fractions.Fraction",
        "unconditional_loss": str(l_u),
        "constant_half_loss": str(l_c),
        "best_constant_grid_g": str(best_const_g),
        "best_constant_grid_loss": str(best_const_loss),
        "state_dependent_gate_loss": str(l_s),
        "strict_dominance": bool(l_s < best_const_loss < l_u),
    }


def witness_local_jacobian_marginal_value() -> dict[str, Any]:
    """Theorem 3: Local Jacobian geometry & zero-first-order / nonzero-two-loop transport.

    Shows that for value V(z) = w_R^T z:
      - First-order single-loop value |Delta V_k| <= ||J_R(z_k)|| * ||Delta_k||
      - When Delta_k lies strictly in ker(J_R), first-order single-loop gain is 0,
        yet J_R * J_F * Delta_k can be nonzero (signed; positive for this witness).
      - This formally explains why logit-only stopping (which only sees J_R) is blind
        to dark-fiber carry-slot progress that BPD subspace features detect.
    """
    # State z = (readout_slot, dark_carry_slot), F(z) = z + (z_1, 0), readout V(z) = z_0
    J_R = (F(1), F(0))
    J_F = ((F(1), F(1)), (F(0), F(1)))
    delta_dark = (F(0), F(3, 4))  # Strictly in ker(J_R)

    first_order_gain = _vec_dot(J_R, delta_dark)
    transported_2step = _mat_vec(J_F, delta_dark)
    second_loop_gain = _vec_dot(J_R, transported_2step)

    # Also verify exact Cauchy-Schwarz bound on an arbitrary non-kernel step
    delta_gen = (F(3, 5), F(4, 5))
    lhs_sq = _vec_dot(J_R, delta_gen) ** 2
    rhs_sq = _vec_dot(J_R, J_R) * _vec_dot(delta_gen, delta_gen)

    assert first_order_gain == F(0)
    assert second_loop_gain == F(3, 4)
    assert lhs_sq <= rhs_sq

    return {
        "theorem": "local_jacobian_geometry_and_dark_fiber_transport",
        "verified": True,
        "exact_arithmetic": "fractions.Fraction",
        "dark_delta": [str(x) for x in delta_dark],
        "first_order_readout_gain": str(first_order_gain),
        "two_loop_transported_gain": str(second_loop_gain),
        "cauchy_schwarz_lhs_sq": str(lhs_sq),
        "cauchy_schwarz_rhs_sq": str(rhs_sq),
        "bound_holds": bool(lhs_sq <= rhs_sq),
    }


def witness_recurrent_aliasing_kv_distinctness() -> dict[str, Any]:
    """Theorem 4: Recurrent aliasing lower bound when tied loops share KV cache.

    Constructs an exact 2-token, 2-loop attention witness with tied block weights Phi:
    - With distinct per-visit KV caches (Aleph exact protocol), loop 2 attends to
      loop-1 refined keys/values K^(2), V^(2).
    - With aliased/shared KV cache across loops (overwriting or reusing loop-1 KV),
      attention outputs diverge by an exact strictly positive aliasing error.
    """
    torch.manual_seed(1404)
    # 2 tokens, width 4, single head
    x0 = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]], dtype=torch.float64)
    Wq = torch.eye(4, dtype=torch.float64)
    Wk = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    Wv = torch.tensor(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )

    def attn_step(h: Tensor, kv_override: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        q = h @ Wq.T
        k = h @ Wk.T if kv_override is None else kv_override[0]
        v = h @ Wv.T if kv_override is None else kv_override[1]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(4.0)
        mask = torch.triu(torch.full((2, 2), float("-inf"), dtype=torch.float64), diagonal=1)
        w = torch.softmax(scores + mask, dim=-1)
        return h + w @ v, (k, v)

    # Exact distinct per-visit KV (Aleph protocol)
    h1_ex, kv1 = attn_step(x0, None)
    h2_ex, kv2 = attn_step(h1_ex, None)

    # Aliased KV (reusing loop-1 KV at loop 2)
    h2_alias, _ = attn_step(h1_ex, kv1)

    alias_l2 = float((h2_ex - h2_alias).norm().item())
    alias_max_abs = float((h2_ex - h2_alias).abs().max().item())
    kv_diff_l2 = float((kv2[0] - kv1[0]).norm().item())
    assert alias_l2 > 0.1 and kv_diff_l2 > 0.1

    return {
        "theorem": "recurrent_aliasing_per_visit_kv_distinctness",
        "verified": True,
        "exact_arithmetic": "float64",
        "kv_drift_l2_between_visits": round(kv_diff_l2, 8),
        "aliased_state_l2_error": round(alias_l2, 8),
        "aliased_state_max_abs_error": round(alias_max_abs, 8),
        "distinct_kv_necessary": bool(alias_l2 > 0.0),
    }


def witness_cross_loop_causal_transport() -> dict[str, Any]:
    """Theorem 5: Cross-loop causal transport norm conservation along BPD chains vs random controls.

    Constructs a d=32, rank r=4 cyclic causal transport chain M = sum_{j=0}^{r-1} e_{(j+1)%r} e_j^T
    embedded in R^d. A signal initialized on BPD support e_0 maintains exact unit transport norm
    across K = 1..8 loops under BPD projection Pi_BPD (||Pi_BPD M^K e_0||_2 = 1), whereas projecting
    through the particular fixed seeded rank-r random subspace contracts in this example.
    """
    d, r, K = 32, 4, 8
    M = torch.zeros((d, d), dtype=torch.float64)
    for j in range(r):
        M[(j + 1) % r, j] = 1.0

    bpd_basis = torch.zeros((d, r), dtype=torch.float64)
    bpd_basis[:r, :r] = torch.eye(r, dtype=torch.float64)
    P_bpd = bpd_basis @ bpd_basis.T

    gen = torch.Generator().manual_seed(1405)
    q_rand, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float64))
    P_rand = q_rand @ q_rand.T

    v0 = torch.zeros(d, dtype=torch.float64)
    v0[0] = 1.0

    bpd_norms: list[float] = []
    rand_norms: list[float] = []
    hb, hr = v0.clone(), v0.clone()
    for _ in range(K):
        hb = P_bpd @ (M @ hb)
        hr = P_rand @ (M @ hr)
        bpd_norms.append(round(float(hb.norm().item()), 8))
        rand_norms.append(round(float(hr.norm().item()), 8))

    assert all(abs(x - 1.0) < 1e-12 for x in bpd_norms)
    assert rand_norms[-1] < 1e-3

    return {
        "theorem": "cross_loop_causal_transport_bpd_support_fidelity",
        "verified": True,
        "exact_arithmetic": "float64",
        "ambient_dim": d,
        "subspace_rank": r,
        "loops": K,
        "bpd_chain_norms": bpd_norms,
        "random_subspace_norms": rand_norms,
        "final_preservation_ratio": round(bpd_norms[-1] / max(rand_norms[-1], 1e-15), 2),
    }


def run_phase_d_witnesses() -> dict[str, Any]:
    witnesses = [
        witness_continuation_sufficiency(),
        witness_state_dependent_damping(),
        witness_local_jacobian_marginal_value(),
        witness_recurrent_aliasing_kv_distinctness(),
        witness_cross_loop_causal_transport(),
    ]
    return {
        "schema": "bpd.infer.01.phase_d.v1",
        "all_verified": all(w["verified"] for w in witnesses),
        "witness_count": len(witnesses),
        "witnesses": witnesses,
    }
