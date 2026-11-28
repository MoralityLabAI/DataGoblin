/-! Candidate only: NOT kernel-checked in this round; no receipt is claimed.
    Core Lean 4, no Mathlib. Rational inequalities cleared of denominators. -/

/-- (19/20)^59 < 1/20 : 59 independent sham worlds suffice for a max-based 95%/95% threshold. -/
theorem sham_floor_59_suffices : 20 * 19 ^ 59 < 20 ^ 59 := by decide

/-- (19/20)^58 > 1/20 : 58 do not suffice, so 59 is minimal. -/
theorem sham_floor_58_fails : 20 ^ 58 < 20 * 19 ^ 58 := by decide

/-- Second-largest order statistic: (19/20)^92 * (56/10) < 1/20 at n = 93. -/
theorem second_order_93_suffices : 112 * 19 ^ 92 < 20 ^ 92 := by decide

/-- Second-largest order statistic fails at n = 92: (19/20)^91 * (555/100) > 1/20. -/
theorem second_order_92_fails : 20 ^ 91 < 111 * 19 ^ 91 := by decide

/-- Bonferroni m = 103, alpha = 1/20: all-positive one-sided sign test needs n = 12 (two-sided 13). -/
theorem sign_floor_bonferroni_103 : 2 ^ 11 < 20 * 103 ∧ 20 * 103 ≤ 2 ^ 12 := by decide