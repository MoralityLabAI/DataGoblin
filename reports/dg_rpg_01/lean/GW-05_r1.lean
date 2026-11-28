/-- Candidate, not kernel-checked here; expects a Lean 4 toolchain where `omega` is available in core.
    Convex (increasing-differences) success weights a ≤-chain b, c, d for 0, 1, 2, 3 checks:
    concentrating eight checks as (3,3,2,0) weakly beats the uniform spread (2,2,2,2). -/
theorem concentrate_beats_uniform (a b c d : Nat)
    (h1 : 2 * b ≤ a + c) (h2 : 2 * c ≤ b + d) :
    4 * c ≤ d + d + c + a := by
  omega

/-- Instance with weights scaled by 1000 from the iid pivotal model (0.172, 0.309, 0.556, 1.000). -/
example : 4 * 556 ≤ 1000 + 1000 + 556 + 172 :=
  concentrate_beats_uniform 172 309 556 1000 (by omega) (by omega)