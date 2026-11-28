/-
DG-RPG-01 / GW-01, Round 3: sign model of the T = 2 root alias.
Self-contained Lean 4: no imports, no Mathlib, no sorry.
STATUS: NOT compiled or kernel-checked by the author; no Lean receipt
exists for GW-01 in the supplied observations.
-/

namespace GW01

/-- `altSign K` models the factor (-1)^K by which the alias branch W = -R
    differs from the true operator R after K visits. -/
def altSign : Nat → Int
  | 0 => 1
  | n + 1 => - altSign n

theorem altSign_add_two (n : Nat) : altSign (n + 2) = altSign n := by
  show - - altSign n = altSign n
  exact Int.neg_neg (altSign n)

/-- Even depth: the alias agrees with the truth, so it is invisible. -/
theorem alias_invisible_even (n : Nat) : altSign (2 * n) = 1 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    have h : 2 * (k + 1) = 2 * k + 2 := by omega
    rw [h, altSign_add_two, ih]

/-- Odd depth: the alias is the negated truth. -/
theorem alias_sign_odd (n : Nat) : altSign (2 * n + 1) = -1 := by
  show - altSign (2 * n) = -1
  rw [alias_invisible_even]

/-- Odd depth: the alias is detected. -/
theorem alias_visible_odd (n : Nat) : altSign (2 * n + 1) ≠ 1 := by
  rw [alias_sign_odd]
  decide

/-- The two OOD depths used in Round 2 (train depth 2). -/
theorem depth4_blind : altSign 4 = 1 := rfl

theorem depth3_detects : altSign 3 ≠ 1 := by decide

/-- Residue form for a general train depth T: alias branch j is invisible
    at depth K exactly when T divides j * K. -/
def invisible (T j K : Nat) : Bool := (j * K) % T == 0

theorem T2_K4_blind : invisible 2 1 4 = true := rfl

theorem T2_K3_detects : invisible 2 1 3 = false := rfl

theorem T3_K4_detects : invisible 3 1 4 = false ∧ invisible 3 2 4 = false :=
  ⟨rfl, rfl⟩

theorem T3_K6_blind : invisible 3 1 6 = true := rfl

theorem T4_K6_blind_on_branch2 : invisible 4 2 6 = true := rfl

end GW01