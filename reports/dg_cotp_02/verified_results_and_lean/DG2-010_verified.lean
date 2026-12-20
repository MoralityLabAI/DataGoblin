-- STATUS: UNVERIFIED CANDIDATE. No Lean receipt exists for anything in this block.
-- The only kernel-verified statement in this investigation is:
--   theorem cotp_bound_nonneg (a b : Nat) : a <= a + b := Nat.le_add_right a b
-- (receipt: verified_lean_kernel, Lean 4 v4.35.0, no axioms).

namespace COTP

/-- tri n = 0 + 1 + ... + n. -/
def tri : Nat -> Nat
  | 0 => 0
  | n + 1 => tri n + (n + 1)

/-- pairSum m = sum over j = 1..m of (j-1)*j: total cost, over all 2-hit placements,
    of a committed probing order in a category of size m. -/
def pairSum : Nat -> Nat
  | 0 => 0
  | n + 1 => pairSum n + n * (n + 1)

theorem two_mul_tri (n : Nat) : 2 * tri n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    calc 2 * tri (n + 1)
        = 2 * tri n + 2 * (n + 1) := Nat.mul_add 2 (tri n) (n + 1)
      _ = n * (n + 1) + 2 * (n + 1) := by rw [ih]
      _ = (n + 2) * (n + 1) := (Nat.add_mul n 2 (n + 1)).symm
      _ = (n + 1) * (n + 1 + 1) := Nat.mul_comm (n + 2) (n + 1)

/-- 2-hit base lemma: with m = n + 1, 3 * pairSum m = (m-1) * m * (m+1). -/
theorem two_hit_base (n : Nat) : 3 * pairSum (n + 1) = n * (n + 1) * (n + 2) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    calc 3 * pairSum (n + 1 + 1)
        = 3 * pairSum (n + 1) + 3 * ((n + 1) * (n + 2)) :=
          Nat.mul_add 3 (pairSum (n + 1)) ((n + 1) * (n + 2))
      _ = n * (n + 1) * (n + 2) + 3 * ((n + 1) * (n + 2)) := by rw [ih]
      _ = n * ((n + 1) * (n + 2)) + 3 * ((n + 1) * (n + 2)) := by
          rw [Nat.mul_assoc n (n + 1) (n + 2)]
      _ = (n + 3) * ((n + 1) * (n + 2)) := (Nat.add_mul n 3 ((n + 1) * (n + 2))).symm
      _ = (n + 1) * (n + 1 + 1) * (n + 1 + 2) := Nat.mul_comm (n + 3) ((n + 1) * (n + 2))

end COTP
