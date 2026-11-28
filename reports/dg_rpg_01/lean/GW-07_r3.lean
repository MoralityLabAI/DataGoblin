/-
DG-RPG-01 / GW-07 (CHECKPOINT TIME TRAVEL) -- Round-3 formal companion.
Self-contained Lean 4: no imports, no placeholders, core tactics only (decide, omega).
Status: NOT yet kernel-checked. No verification receipt exists for this file.
All NLL values are scaled by 10^4 and taken from the Round-2 telemetry observation.
-/

namespace DGRPG01.GW07

/-! ## 1. Telemetry bookkeeping -/

/-- Positions at step 341 plus the remainder equal the 100M stage budget. -/
theorem positions_close : 89167488 + 10832512 = 100000000 := by decide

theorem steps_close : 341 + 42 = 383 := by decide

/-- Lane deltas (step 40 -> 341 -> 383) telescope exactly:
    code_tests, educational_reference, informal_math, scientific_papers. -/
theorem lane_telescoping_from_step40 :
    78962 = 68193 + 10769 ∧ 28588 = 21251 + 7337 ∧
    41877 = 41182 + 695 ∧ 26861 + 3092 = 29953 := by decide

/-- Lane deltas (step 300 -> 341 -> 383) telescope exactly. -/
theorem lane_telescoping_from_step300 :
    10769 = 7623 + 3146 ∧ 13256 + 7337 = 20593 ∧
    9621 = 8926 + 695 ∧ 1279 + 3092 = 4371 := by decide

/-- code_tests levels: step 300 = 1.5194, swing 341 -> 375 = 2.5189, fall 375 -> 383 = 1.4420. -/
theorem code_tests_levels :
    12048 + 3146 = 15194 ∧ 12048 + 25189 = 37237 ∧ 22817 + 14420 = 37237 := by decide

/-- The 8-step fall (375 -> 383) is more than 23 times faster per step
    than the 41-step fall (300 -> 341). -/
theorem code_tests_rate_anomaly : 23 * (3146 * 8) < 14420 * 41 := by decide

/-- Step-383 partial loss minus step-382 full loss (scaled by 10^6). -/
theorem partial_vs_full_gap : 4486495 + 480822 = 4967317 := by decide

/-! ## 2. Snapshot non-identifiability (counterexample) -/

abbrev yCode341 : Nat := 12048
abbrev yCode383 : Nat := 22817

/-- Two decompositions y = m + s fit the observed code_tests snapshots exactly;
    in the first the model improves from 341 to 383, in the second it regresses. -/
theorem snapshot_nonidentifiable :
    ∃ m341 s341 m383 s383 m341' s341' m383' s383' : Nat,
      m341 + s341 = yCode341 ∧ m383 + s383 = yCode383 ∧
      m341' + s341' = yCode341 ∧ m383' + s383' = yCode383 ∧
      m383 < m341 ∧ m341' < m383' :=
  ⟨10000, 2048, 9000, 13817, 12048, 0, 22817, 0,
    by decide, by decide, by decide, by decide, by decide, by decide⟩

/-! ## 3. Paired-probe identification -/

/-- On a shared frozen probe the shard offset cancels exactly. -/
theorem paired_probe_cancels (m341 m383 s : Int) :
    (m383 + s) - (m341 + s) = m383 - m341 := by omega

/-! ## 4. Time-travel asymmetry -/

/-- If k replayed steps from the earlier checkpoint reach the later one
    (replay-closure), rewinding at equal additional budget n loses at most
    the marginal value of k steps. -/
theorem rewind_downside_bound (V341 V383 : Nat → Int) (n k : Nat)
    (hreach : V341 (n + k) ≤ V383 n) :
    V341 n - V383 n ≤ V341 n - V341 (n + k) := by omega

/-- Specialisation to the 42-step segment 341 -> 383 with a marginal-value bound delta. -/
theorem rewind_downside_bound_42 (V341 V383 : Nat → Int) (n : Nat) (delta : Int)
    (hreach : V341 (n + 42) ≤ V383 n)
    (hmarg : V341 n - V341 (n + 42) ≤ delta) :
    V341 n ≤ V383 n + delta := by omega

/-! ## 5. Dev-channel leakage arithmetic (cross-multiplied rationals) -/

/-- 3/4 = 7/10 + 1/20. -/
theorem shared_error_excess_identity : 3 * 10 * 20 = 7 * 4 * 20 + 1 * 4 * 10 := by decide

/-- (1/20) / (3/4) = 1/15. -/
theorem eps0_identity : 1 * 4 * 15 = 1 * 3 * 20 := by decide

/-- (3/4) * (14/15) = 7/10. -/
theorem deflation_identity : 3 * 14 * 10 = 7 * 4 * 15 := by decide

/-- 9/10 - 3/4 = 3/20. -/
theorem gap_to_ceiling_observed : 9 * 4 * 20 = 3 * 10 * 20 + 3 * 10 * 4 := by decide

/-- A cap of 5 score-only queries is strictly below the lower bound 6 <= 21. -/
theorem query_cap_below_lower_bound : 5 < 6 ∧ 6 ≤ 21 := by decide

/-- First Betti number e - v + c vanishes exactly when e + c = v (forest condition). -/
theorem beta1_zero_iff (e v c : Int) : e - v + c = 0 ↔ e + c = v := by
  constructor
  · intro h
    omega
  · intro h
    omega

end DGRPG01.GW07