/-
DG-RPG-01 / GW-03 (UNRELIABLE SENSES): Round-3 arithmetic certificate.
Pure Lean 4 core: no imports, no Mathlib, no sorry.
Every statement is a cross-multiplied natural-number fact (no subtraction, no division).
STATUS: written for Round 3 and NOT yet run through any kernel. No verification receipt is claimed.
-/

namespace GW03

/-- Second-grader-only value: (2*19 - 3*1)/100 = 35/100 = 7/20. -/
theorem audit_only_value : 2 * 19 = 35 + 3 * 1 ∧ 35 * 20 = 7 * 100 := by decide

/-- Positive first verdict, then audit: (2*37*19 - 3*23*1)/4000 = 1337/4000. -/
theorem pos_branch_audit : 2 * 37 * 19 = 1337 + 3 * 23 * 1 := by decide

/-- Negative first verdict, then audit: (2*3*19 - 3*17*1)/4000 = 63/4000. -/
theorem neg_branch_audit : 2 * 3 * 19 = 63 + 3 * 17 * 1 := by decide

/-- Negative first verdict, then two certified tests: (2*3*17^2 - 3*17*3^2)/80000 = 1275/80000. -/
theorem neg_branch_two_tests : 2 * 3 * (17 * 17) = 1275 + 3 * 17 * (3 * 3) := by decide

/-- Two certified tests beat the audit on the negative branch by 15/80000 = 3/16000. -/
theorem two_tests_beat_audit : 1275 = 63 * 20 + 15 ∧ 15 * 16000 = 3 * 80000 := by decide

/-- Optimal budget-3 value: 1337/4000 + 1275/80000 = 28015/80000 = 5603/16000. -/
theorem optimal_value_b3 : 1337 * 20 + 1275 = 28015 ∧ 28015 * 16000 = 5603 * 80000 := by decide

/-- Regret of second-grader-only at budget 3: 5603/16000 - 7/20 = 3/16000. -/
theorem audit_only_regret_b3 : 7 * 16000 = 5600 * 20 ∧ 5603 = 5600 + 3 := by decide

/-- Odds window: 91/11 < 17/2 < 289/9. -/
theorem odds_in_switch_window : 2 * 91 < 17 * 11 ∧ 17 * 9 < 289 * 2 := by decide

/-- Break-even second-grader accuracy b = 289/304 solves 51*(391/400 - b) = 6*(b - 289/400). -/
theorem break_even_second_grader_acc :
    51 * (391 * 304) + 6 * (289 * 304) = 57 * (289 * 400) := by decide

/-- Theorem-1 crossing at q = 200/263: (17/80) q = -1/5 + (951/2000) q. -/
theorem theorem1_crossing : 17 * 25 * 200 + 400 * 263 = 951 * 200 := by decide

end GW03