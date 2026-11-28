namespace GoblinWorld

/-- Number of items of a list passing a Boolean test. -/
def cnt {α : Type} (p : α → Bool) : List α → Nat
  | [] => 0
  | a :: l => cond (p a) 1 0 + cnt p l

theorem cond_mono (b c : Bool) (h : b = true → c = true) :
    (cond b 1 0 : Nat) ≤ cond c 1 0 := by
  cases b <;> cases c <;> (first | decide | exact absurd (h rfl) (by decide))

theorem cnt_mono {α : Type} (p q : α → Bool)
    (h : ∀ a, p a = true → q a = true) (l : List α) :
    cnt p l ≤ cnt q l := by
  induction l with
  | nil =>
    show (0 : Nat) ≤ 0
    exact Nat.le_refl 0
  | cons a t ih =>
    show cond (p a) 1 0 + cnt p t ≤ cond (q a) 1 0 + cnt q t
    exact Nat.add_le_add (cond_mono (p a) (q a) (h a)) ih

/-- Coverage ceiling: if every solved goal has a verified proof in its pool,
    the number of solved goals is at most the number of covered goals. -/
theorem solved_le_coverage_ceiling {G : Type} (solved covered : G → Bool)
    (sound : ∀ g, solved g = true → covered g = true)
    (goals : List G) (c : Nat) (hc : cnt covered goals = c) :
    cnt solved goals ≤ c :=
  Nat.le_trans (cnt_mono solved covered sound goals) (Nat.le_of_eq hc)

/-- No recovery outside the pool: if no pool candidate verifies, then no visit
    sequence drawn from the pool, of any length, contains a verified candidate. -/
theorem no_recovery_outside_pool {C : Type} (verify : C → Bool)
    (pool visits : List C)
    (hsub : ∀ v, v ∈ visits → v ∈ pool)
    (hnone : ∀ c, c ∈ pool → verify c = false) :
    ∀ v, v ∈ visits → verify v = false :=
  fun v hv => hnone v (hsub v hv)

end GoblinWorld

#print axioms GoblinWorld.solved_le_coverage_ceiling
#print axioms GoblinWorld.no_recovery_outside_pool