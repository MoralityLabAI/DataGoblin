-- Candidate only: not kernel-checked, no receipt claimed.
-- a_v = number of episodes first verified at visit v.
-- Hypotheses encode the SRS-037 accounting model (v checks if verified at v, cap otherwise).

theorem direct_d4_first_hit_profile (a1 a2 a3 a4 : Nat)
    (hsolved : a1 + a2 + a3 + a4 = 28)
    (hsave : 3 * a1 + 2 * a2 + a3 = 83) :
    a1 = 27 ∧ a2 = 1 ∧ a3 = 0 ∧ a4 = 0 := by
  have h1 : a1 = 27 := by omega
  have h2 : a2 = 1 := by omega
  have h3 : a3 = 0 := by omega
  have h4 : a4 = 0 := by omega
  exact ⟨h1, h2, h3, h4⟩

theorem rltfit_direct_cap4_loses_at_most_one
    (a1 a2 a3 a4 a5 a6 a7 a8 : Nat)
    (hsolved : a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 = 31)
    (hsave : 7 * a1 + 6 * a2 + 5 * a3 + 4 * a4 + 3 * a5 + 2 * a6 + a7 = 211) :
    30 ≤ a1 + a2 + a3 + a4 := by
  omega

theorem rltfit_direct_cap4_check_window
    (a1 a2 a3 a4 a5 a6 a7 a8 : Nat)
    (hsolved : a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 = 31)
    (hsave : 7 * a1 + 6 * a2 + 5 * a3 + 4 * a4 + 3 * a5 + 2 * a6 + a7 = 211) :
    87 ≤ 3 * a1 + 2 * a2 + a3 ∧ 3 * a1 + 2 * a2 + a3 ≤ 90 := by
  constructor <;> omega