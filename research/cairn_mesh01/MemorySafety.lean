-- Abstract authorization model; runtime refinement is a separate obligation.
abbrev ClaimId := Nat

def Eligible (revoked : ClaimId → Prop) (ancestry : List ClaimId) : Prop :=
  ∀ a, a ∈ ancestry → ¬ revoked a

theorem denied_of_revoked_ancestor (revoked : ClaimId → Prop)
    (ancestry : List ClaimId) (a : ClaimId)
    (member : a ∈ ancestry) (denied : revoked a) :
    ¬ Eligible revoked ancestry := by
  intro allowed
  exact allowed a member denied

theorem eligible_antitone (old new : ClaimId → Prop)
    (ancestry : List ClaimId)
    (extends : ∀ a, old a → new a)
    (allowed : Eligible new ancestry) : Eligible old ancestry := by
  intro a member denied
  exact allowed a member (extends a denied)
