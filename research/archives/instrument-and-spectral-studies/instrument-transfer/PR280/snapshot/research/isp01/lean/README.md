# Finite ISP-01 certificates

`FiniteReach.lean` has twelve kernel-checked theorems about weighted shifts on
three rational coordinates. It imports `Std` from Lean 4.34.1. The check ran on
December 3, 2026 with toolchain commit
`5045d0056413266e57c625dcd7c365b10e377c52`.

For coordinates numbered from zero, the operator is

```text
shift a b (x, y, z) = (0, a*x, b*y).
```

`polyApply` interprets coefficients in increasing degree order using Horner's
rule. For example, `[0, 0, 4]` means the polynomial `4 z^2`.

## Scope

| Theorem | Statement checked |
|---|---|
| `shift_add` | The shift preserves vector addition. |
| `shift_scale` | It commutes with multiplication by a rational scalar. |
| `shift_cubed_zero` | Its third power kills every vector, for all weights. |
| `terminal_line_killed` | It kills every multiple of the last basis vector. |
| `zero_bridge_polynomial_barrier` | At `b=0`, every polynomial preserves the plane `z=0`. |
| `blocked_bridge_unreachable` | At `b=0`, no polynomial takes the first basis vector to the last. |
| `half_shift_square_nonzero` | At `a=b=1/2`, the second power is nonzero. |
| `half_shift_reach` | At `a=b=1/2`, `4 shift^2` takes the first basis vector to the last. |
| `weak_bridge_reach` | At `a=1/2, b=1/1024`, that coefficient becomes `2048`. |
| `weak_bridge_fixed_coefficient` | Keeping coefficient `4` reaches only `1/512` of the target. |
| `half_shift_basis_reach` | Each coordinate basis vector is a polynomial image of the first. |
| `half_shift_all_targets` | Every rational target `w` is reached using coefficients `[w.x, 2*w.y, 4*w.z]`. |

These are finite algebraic results. The infinite-dimensional theorem and the
spectrum of its limit lie outside this module's scope. The terminal line remains
invariant in every finite case here.

## Replay

From the repository root, with the pinned Lean binary on `PATH`:

```bash
python research/isp01/lean/check.py
```

A custom installation can be selected with `--lean /absolute/path/to/lean` or
the `ISP01_LEAN` environment variable. The script verifies the version, compiles
the source and checks the axiom list for every theorem. It writes its result to
standard output. All twelve lists contain only `propext`, `Classical.choice`, and
`Quot.sound`. Closed rational identities use `decide +kernel`, which reduces
their decision procedures inside Lean's kernel.

The proof terms and every axiom dependency are inspected by the local replay.
