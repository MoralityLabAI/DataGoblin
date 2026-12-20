-- CANDIDATE ONLY: not executed, not kernel-verified. Lean 4 core, no Mathlib.
theorem cotp_noisy_iff (a b c : Nat) : a ≤ a + b - c ↔ (c ≤ b ∨ a = 0) := by omega
