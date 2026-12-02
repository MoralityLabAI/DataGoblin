/-- Discrete abstract accountant; each admitted cost must conservatively bound
    the real conditional leakage. The proof does not establish that premise. -/
structure Ledger where
  spent : Nat
  budget : Nat
  version : Nat

def commit (l : Ledger) (quotedVersion cost : Nat) : Option Ledger :=
  if quotedVersion = l.version ∧ l.spent + cost ≤ l.budget then
    some { l with spent := l.spent + cost, version := l.version + 1 }
  else none

theorem admitted_within_budget (l out : Ledger) (v cost : Nat)
    (h : commit l v cost = some out) : out.spent ≤ out.budget := by
  unfold commit at h
  split at h
  next ok =>
    cases h
    exact ok.2
  next _ => contradiction

theorem stale_denied (l : Ledger) (v cost : Nat) (h : v ≠ l.version) :
    commit l v cost = none := by
  unfold commit
  simp [h]

/-- Abstract posterior guard: every possible admitted successor satisfies Safe. -/
theorem released_safe {State : Type} (Safe : State → Prop)
    (possible : State → Prop) (s : State)
    (checked : ∀ x, possible x → Safe x) (actual : possible s) : Safe s :=
  checked s actual
