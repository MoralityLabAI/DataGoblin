-- UNVERIFIED CANDIDATE (Round 2). Not kernel-checked. Lean 4 core only, no imports.
-- Only cotp_bound_nonneg has a verified_lean_kernel receipt.
theorem cotp_mpp_mono (Phi : Nat -> Nat)
    (hstep : forall t, Phi t <= Phi (t + 1)) (s k : Nat) :
    Phi s <= Phi (s + k) := by
  induction k with
  | zero => exact Nat.le_refl _
  | succ k ih => exact Nat.le_trans ih (hstep (s + k))

def cotpCum (delta : Nat -> Nat) : Nat -> Nat
  | 0 => 0
  | t + 1 => cotpCum delta t + delta t

theorem cotp_cum_mono (delta : Nat -> Nat) (s k : Nat) :
    cotpCum delta s <= cotpCum delta (s + k) := by
  induction k with
  | zero => exact Nat.le_refl _
  | succ k ih =>
    show cotpCum delta s <= cotpCum delta (s + k) + delta (s + k)
    exact Nat.le_trans ih (Nat.le_add_right _ _)

theorem cotp_cum_budget (delta : Nat -> Nat) (c : Nat)
    (h : forall i, delta i <= c) (t : Nat) :
    cotpCum delta t <= c * t := by
  induction t with
  | zero => exact Nat.zero_le _
  | succ t ih =>
    show cotpCum delta t + delta t <= c * t + c
    exact Nat.add_le_add ih (h t)
