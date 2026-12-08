/-
CIM-13 abstract byte and reservation invariant, DRAFT (compiler not run).
No claim about a hardware runtime, transfer implementation, or deadline enforcement.
The scheduler supplies exact cost/debt and a valid prior recovery lease.
-/
import Std

namespace CIM13

structure Lease where
  available : Nat
  stable : Bool

def Schedulable (debt ticks : Nat) (lease : Lease) : Prop :=
  ticks ≤ lease.available ∧ (debt = 0 ∨ lease.stable = true)

theorem zeroDebtSchedulable (lease : Lease) : Schedulable 0 0 lease :=
  ⟨Nat.zero_le _, Or.inl rfl⟩

structure Boundary where
  actual : Nat
  reference : Nat
  debt : Nat
  ticks : Nat
  lease : Lease

def Valid (H : Nat → Nat) (s : Boundary) : Prop :=
  s.actual + s.debt ≤ H s.reference ∧ Schedulable s.debt s.ticks s.lease

def candidate (s : Boundary) (referenceCost actualCost nextDebt nextTicks : Nat)
    (nextLease : Lease) : Boundary :=
  ⟨s.actual + actualCost, s.reference + referenceCost, nextDebt, nextTicks, nextLease⟩

-- The actual runtime must execute the prior reserved recovery first,
-- paying exactly old debt, and then execute the same transition as LRU.
def fallback (s : Boundary) (referenceCost : Nat) (nextLease : Lease) : Boundary :=
  ⟨s.actual + s.debt + referenceCost, s.reference + referenceCost, 0, 0, nextLease⟩

theorem fallback_valid (H : Nat → Nat)
    (grow : ∀ l c : Nat, H l + c ≤ H (l + c))
    (s : Boundary) (c : Nat) (nextLease : Lease) (h : Valid H s) :
    Valid H (fallback s c nextLease) := by
  constructor
  · change (s.actual + s.debt + c) + 0 ≤ H (s.reference + c)
    simpa only [Nat.add_zero] using
      Nat.le_trans (Nat.add_le_add_right h.1 c) (grow s.reference c)
  · exact zeroDebtSchedulable nextLease

inductive Transition (H : Nat → Nat) : Boundary → Boundary → Prop where
  | accept (s : Boundary) (c m d ticks : Nat) (lease : Lease)
      (checked : Valid H (candidate s c m d ticks lease)) :
      Transition H s (candidate s c m d ticks lease)
  | recover (s : Boundary) (c : Nat) (lease : Lease) :
      Transition H s (fallback s c lease)

theorem step_valid {H : Nat → Nat}
    (grow : ∀ l c : Nat, H l + c ≤ H (l + c))
    {s t : Boundary} (move : Transition H s t) (hs : Valid H s) :
    Valid H t := by
  cases move with
  | accept _ _ _ _ _ _ checked => exact checked
  | recover s c lease => exact fallback_valid H grow s c lease hs

inductive Reach (H : Nat → Nat) (start : Boundary) : Boundary → Prop where
  | base : Reach H start start
  | next {s t : Boundary} : Reach H start s → Transition H s t → Reach H start t

theorem reach_valid {H : Nat → Nat}
    (grow : ∀ l c : Nat, H l + c ≤ H (l + c))
    {start finish : Boundary} (hs : Valid H start)
    (path : Reach H start finish) : Valid H finish := by
  induction path with
  | base => exact hs
  | next _ move ih => exact step_valid grow move ih

def coldStart (lease : Lease) : Boundary := ⟨0, 0, 0, 0, lease⟩

theorem coldStart_valid (lease : Lease) : Valid id (coldStart lease) :=
  ⟨Nat.le_refl 0, zeroDebtSchedulable lease⟩

theorem zero_regret {lease : Lease} {finish : Boundary}
    (path : Reach id (coldStart lease) finish) :
    finish.actual + finish.debt ≤ finish.reference := by
  have h := reach_valid (H := id) (fun l c => Nat.le_refl (l + c))
    (coldStart_valid lease) path
  exact h.1

end CIM13
