/-!
DG-RPG-01 / GW-09 Round-3 repair of `missing_hyp_sub_add`.
Self-contained Lean 4: no imports, no Mathlib, no sorry, ASCII only.
-/

/-- The unguarded Round-2 statement is false: witness a = 0, b = 1. -/
theorem missing_hyp_sub_add_refuted :
    Not (forall a b : Nat, a - b + b = a) := by
  intro h
  have h01 : (0 : Nat) - 1 + 1 = 0 := h 0 1
  exact absurd h01 (by decide)

/-- Repaired candidate: the missing hypothesis is `b <= a`. -/
theorem missing_hyp_sub_add (a b : Nat) (h : b <= a) : a - b + b = a := by
  omega

/-- Exact defect identity, valid with no hypothesis at all. -/
theorem sub_add_defect_exact (a b : Nat) : a - b + b = a + (b - a) := by
  omega

/-- The hypothesis `b <= a` is necessary and sufficient. -/
theorem sub_add_cancel_iff_le (a b : Nat) : a - b + b = a <-> b <= a :=
  Iff.intro (fun h => by omega) (fun h => by omega)

/-- Every pair in the region reported by omega (a < b) is a genuine counterexample. -/
theorem sub_add_ne_of_lt (a b : Nat) (h : a < b) : Not (a - b + b = a) := by
  intro hEq
  omega

/-- Ordering of the reported FRC rationals, cross-multiplied:
    3/4 < 8/9, 3/4 < 31/40, 31/40 < 8/9.
    This checks the ordering only, not the oracle's derivation. -/
theorem frc_reported_rationals_ordered :
    And (3 * 9 < 8 * 4) (And (3 * 40 < 31 * 4) (31 * 9 < 8 * 40)) := by
  decide

#print axioms missing_hyp_sub_add_refuted
#print axioms missing_hyp_sub_add
#print axioms sub_add_defect_exact
#print axioms sub_add_cancel_iff_le
#print axioms sub_add_ne_of_lt
#print axioms frc_reported_rationals_ordered