import Std

namespace P2RL

/-- A finite transition verifier can be lifted to traces of any length. -/
def trace {S A : Type} (step : S → A → S) (s : S) : List A → List S
  | [] => []
  | a :: rest => step s a :: trace step (step s a) rest

theorem trace_agreement {S A : Type} (f g : S → A → S) (P : S → Prop)
    (agree : ∀ s a, P s → f s a = g s a)
    (closed : ∀ s a, P s → P (f s a)) (xs : List A) :
    ∀ s, P s → trace f s xs = trace g s xs := by
  induction xs with
  | nil => intro s _; rfl
  | cons a rest ih =>
    intro s hs
    simp only [trace]
    rw [← agree s a hs, ih (f s a) (closed s a hs)]

/-- A verified lower-envelope witness suffices at this proposed step. -/
theorem witness_guard {n : Nat} (gap : Fin n → Int) (j : Fin n)
    (lower : ∀ i, gap j ≤ gap i) (safe : 0 < gap j) : ∀ i, 0 < gap i := by
  intro i
  exact Int.lt_of_lt_of_le safe (lower i)

/-- Transactional protection accumulates across a list of accepted snapshots. -/
theorem preserve_chain {S : Type} (P : S → Prop) (steps : List (S → S))
    (safe : ∀ step ∈ steps, ∀ s, P s → P (step s)) :
    ∀ s, P s → P (steps.foldl (fun x f => f x) s) := by
  induction steps with
  | nil => intro s hs; exact hs
  | cons step tail ih =>
    intro s hs
    apply ih
    · intro f hf
      exact safe f (List.mem_cons_of_mem _ hf)
    · exact safe step (by simp) s hs

end P2RL
