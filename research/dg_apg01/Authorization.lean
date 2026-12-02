/-- Abstract policy only; enforcement requires revalidation at the trusted boundary. -/
def permits (scope revoked : Nat → Prop) (z : Nat) : Prop := scope z ∧ ¬ revoked z

theorem delegation_contained (scope revoked requested : Nat → Prop) (z : Nat)
    (h : permits (fun x => scope x ∧ requested x) revoked z) :
    permits scope revoked z := ⟨h.1.1, h.2⟩

theorem revalidation_contained (cachedScope cachedRevoked liveScope liveRevoked : Nat → Prop)
    (z : Nat)
    (h : permits (fun x => cachedScope x ∧ liveScope x)
      (fun x => cachedRevoked x ∨ liveRevoked x) z) :
    permits liveScope liveRevoked z := ⟨h.1.2, fun hr => h.2 (Or.inr hr)⟩

theorem revoked_denied (cachedScope cachedRevoked liveScope liveRevoked : Nat → Prop)
    (z : Nat) (hr : liveRevoked z) :
    ¬ permits (fun x => cachedScope x ∧ liveScope x)
      (fun x => cachedRevoked x ∨ liveRevoked x) z :=
  fun h => h.2 (Or.inr hr)
