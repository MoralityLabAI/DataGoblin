-- Candidate only: not compiled here, no kernel receipt claimed.
theorem passwise_budget_range (a b c d : Nat)
    (ha : 2 ≤ a) (ha' : a ≤ 6) (hb : 2 ≤ b) (hb' : b ≤ 6)
    (hc : 2 ≤ c) (hc' : c ≤ 6) (hd : 2 ≤ d) (hd' : d ≤ 6) :
    8 ≤ a + b + c + d ∧ a + b + c + d ≤ 24 := by
  constructor <;> omega

theorem budget8_forces_flat_rank2 (a b c d : Nat)
    (ha : 2 ≤ a) (hb : 2 ≤ b) (hc : 2 ≤ c) (hd : 2 ≤ d)
    (h : a + b + c + d = 8) :
    a = 2 ∧ b = 2 ∧ c = 2 ∧ d = 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

theorem sign_test_root_floor : 2 ^ 5 < 60 ∧ 60 ≤ 2 ^ 6 := by
  decide