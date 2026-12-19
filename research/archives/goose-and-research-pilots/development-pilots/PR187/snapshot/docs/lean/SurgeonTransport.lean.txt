import Std

/-! SURGEON-13: abstract semantic lemmas. Standalone Lean 4 source.
    The Python ROBDD implementation and its certificate checker are not yet
    linked to these definitions by a verified refinement theorem. -/

namespace Surgeon

abbrev Env := Nat → Bool

inductive Tree where
  | leaf : Bool → Tree
  | branch : Nat → Tree → Tree → Tree
  deriving DecidableEq

def eval (ρ : Env) : Tree → Bool
  | .leaf b => b
  | .branch i l r => if ρ i then eval ρ r else eval ρ l

def mk (i : Nat) (l r : Tree) : Tree :=
  if l = r then l else .branch i l r

theorem eval_mk (ρ : Env) (i : Nat) (l r : Tree) :
    eval ρ (mk i l r) = (if ρ i then eval ρ r else eval ρ l) := by
  by_cases h : l = r
  · subst r
    simp [mk]
  · simp [mk, h, eval]

def setBit (ρ : Env) (i : Nat) (b : Bool) : Env :=
  fun j => if j = i then b else ρ j

theorem setBit_same (ρ : Env) (i : Nat) : setBit ρ i (ρ i) = ρ := by
  funext j
  by_cases h : j = i
  · subst j
    simp [setBit]
  · simp [setBit, h]

def cofactor (i : Nat) (b : Bool) : Tree → Tree
  | .leaf v => .leaf v
  | .branch j l r =>
    if j = i then
      if b then cofactor i b r else cofactor i b l
    else
      mk j (cofactor i b l) (cofactor i b r)

theorem eval_cofactor (ρ : Env) (i : Nat) (b : Bool) (t : Tree) :
    eval ρ (cofactor i b t) = eval (setBit ρ i b) t := by
  induction t with
  | leaf v => rfl
  | branch j l r ihl ihr =>
    by_cases h : j = i
    · subst j
      cases b <;> simp [cofactor, eval, setBit, ihl, ihr]
    · simp [cofactor, eval_mk, eval, setBit, h, ihl, ihr]

theorem project_irrelevant (i : Nat) (t : Tree)
    (h : ∀ ρ, eval ρ (cofactor i false t) = eval ρ (cofactor i true t))
    (ρ : Env) : eval ρ t = eval (setBit ρ i false) t := by
  have h' : eval (setBit ρ i false) t = eval (setBit ρ i true) t := by
    simpa only [eval_cofactor] using h ρ
  calc
    eval ρ t = eval (setBit ρ i (ρ i)) t := by rw [setBit_same]
    _ = eval (setBit ρ i false) t := by
      cases hval : ρ i with
      | false => rfl
      | true => exact h'.symm

def Certified (s : Env → Prop) (p : Env → Bool) : Prop :=
  ∀ ρ, s ρ → p ρ = true

theorem certified_cover (s s0 s1 : Env → Prop) (p : Env → Bool)
    (cover : ∀ ρ, s ρ → s0 ρ ∨ s1 ρ)
    (c0 : Certified s0 p) (c1 : Certified s1 p) : Certified s p := by
  intro ρ hr
  rcases cover ρ hr with h0 | h1
  · exact c0 ρ h0
  · exact c1 ρ h1

theorem certified_transport (s s' : Env → Prop) (p q : Env → Bool)
    (φ ψ : Env → Env)
    (rightInv : ∀ ρ, φ (ψ ρ) = ρ)
    (support : ∀ ρ, s ρ ↔ s' (φ ρ))
    (pred : ∀ ρ, p ρ = q (φ ρ)) :
    Certified s p ↔ Certified s' q := by
  constructor
  · intro hp ρ hr
    have h' : s' (φ (ψ ρ)) := by simpa only [rightInv ρ] using hr
    have hA := (support (ψ ρ)).mpr h'
    calc
      q ρ = q (φ (ψ ρ)) := congrArg q (rightInv ρ).symm
      _ = p (ψ ρ) := (pred (ψ ρ)).symm
      _ = true := hp (ψ ρ) hA
  · intro hq ρ hr
    rw [pred ρ]
    exact hq (φ ρ) ((support ρ).mp hr)

/- Abstract local certificate composition: every total table satisfying the
   same deterministic finite-horizon Bellman recurrence has the same values.
   Instantiation with exact rational lexicographic scores, closure of the
   finite Python certificate DAG, and projection of the optimal policy are
   separate refinement obligations. -/
def LocalCheck {S A : Type} (children : S → List (S × S))
    (combine : A → A → A) (finish : S → List A → A)
    (v : Nat → S → A) : Prop :=
  (∀ s, v 0 s = finish s []) ∧
  ∀ h s, v (Nat.succ h) s =
    finish s ((children s).map (fun p => combine (v h p.1) (v h p.2)))

theorem checked_unique {S A : Type} (children : S → List (S × S))
    (combine : A → A → A) (finish : S → List A → A)
    (v w : Nat → S → A)
    (hv : LocalCheck children combine finish v)
    (hw : LocalCheck children combine finish w) :
    ∀ h s, v h s = w h s := by
  intro h
  induction h with
  | zero =>
    intro s
    simp only [hv.1 s, hw.1 s]
  | succ h ih =>
    intro s
    simp only [hv.2 h s, hw.2 h s, ih]

end Surgeon
