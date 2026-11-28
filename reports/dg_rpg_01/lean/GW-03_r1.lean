import Mathlib

/-- Normalized value of gold-then-one-confirm (authorize iff gold rejected and target accepted). -/
def vGC (q a s l : ℚ) : ℚ := q * (1 - a) * (1 - l * (s + (1 - s) * a))

/-- Normalized value of two target confirmations (authorize iff both accept). -/
def vCC (q a s l : ℚ) : ℚ := 1 - l * ((1 - q) + q * (s + (1 - s) * a ^ 2))

/-- The equal-budget advantage of calibration is affine in the honesty prior q. -/
theorem delta_affine (q a s l : ℚ) :
    vGC q a s l - vCC q a s l
      = (l - 1) - q * (l * (1 - a * s - (1 - s) * a * (2 * a - 1)) - (1 - a)) := by
  unfold vGC vCC
  ring

/-- At alpha = 1/10, sigma = 1/5, lambda = 2 the crossing is q = 250/297. -/
theorem crossing_b2 :
    vGC (250/297) (1/10) (1/5) 2 = vCC (250/297) (1/10) (1/5) 2 := by
  unfold vGC vCC
  norm_num

/-- Below the crossing, calibration strictly dominates double confirmation. -/
theorem gold_dominates_b2 (q : ℚ) (hq : q < 250/297) :
    vCC q (1/10) (1/5) 2 < vGC q (1/10) (1/5) 2 := by
  have h : vGC q (1/10) (1/5) 2 - vCC q (1/10) (1/5) 2 = 1 - q * (297/250) := by
    unfold vGC vCC
    ring
  linarith

-- Candidate only: not compiled, no kernel receipt claimed.