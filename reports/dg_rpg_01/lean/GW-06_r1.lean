theorem repeated_terminal_forces_idempotent {α : Type} (f P : α → α)
    (h1 : ∀ x, f x = P x) (h2 : ∀ x, f (f x) = P x) :
    ∀ x, P (P x) = P x :=
  fun x => ((h1 (P x)).symm.trans (congrArg f (h1 x)).symm).trans (h2 x)

theorem no_zero_repeated_terminal_loss {α : Type} (f P : α → α) (x : α)
    (hne : P (P x) ≠ P x)
    (h1 : ∀ y, f y = P y) (h2 : ∀ y, f (f y) = P y) : False :=
  hne (repeated_terminal_forces_idempotent f P h1 h2 x)