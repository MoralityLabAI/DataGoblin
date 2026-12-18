import Std

set_option autoImplicit false

namespace DomRlt

/-- A family of predictive signatures indexed by an allowed query. -/
def SamePredictions {History Query Signature : Type}
    (predict : History → Query → Signature) (h₁ h₂ : History) : Prop :=
  ∀ q, predict h₁ q = predict h₂ q

theorem factorsThrough_iff_preservesFibers {History Query Signature State : Type}
    (encode : History → State) (predict : History → Query → Signature)
    (reachable : ∀ s, ∃ h, encode h = s) :
    (∃ decode : State → Query → Signature, ∀ h q, decode (encode h) q = predict h q) ↔
      ∀ h₁ h₂, encode h₁ = encode h₂ → SamePredictions predict h₁ h₂ := by
  constructor
  · rintro ⟨decode, correct⟩ h₁ h₂ eq q
    rw [← correct h₁ q, eq, correct h₂ q]
  · intro preserves
    let representative : State → History := fun s => Classical.choose (reachable s)
    refine ⟨fun s q => predict (representative s) q, ?_⟩
    intro h q
    exact preserves (representative (encode h)) h (Classical.choose_spec (reachable (encode h))) q

/-- Positive costs preserve rankings via cross multiplication. -/
theorem gainPerCost_le {gain₁ gain₂ cost₁ cost₂ : Rat}
    (positive₁ : 0 < cost₁) (positive₂ : 0 < cost₂) :
    gain₁ / cost₁ ≤ gain₂ / cost₂ ↔ gain₁ * cost₂ ≤ gain₂ * cost₁ := by
  have left : gain₁ / cost₁ * (cost₁ * cost₂) = gain₁ * cost₂ := by
    rw [← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt positive₁)]
  have right : gain₂ / cost₂ * (cost₁ * cost₂) = gain₂ * cost₁ := by
    rw [Rat.mul_comm cost₁ cost₂, ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt positive₂)]
  rw [← left, ← right]
  have positive := Rat.mul_pos positive₁ positive₂
  exact ⟨fun h => Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt positive),
         fun h => Rat.le_of_mul_le_mul_right h positive⟩

/-- Exact binary Brier gain when the restricted prediction is the posterior mean.
    The two branch weights and Brier score use the ordinary scalar convention. -/
theorem binaryBrierGap (w p₀ p₁ : Rat) :
    let p := (1 - w) * p₀ + w * p₁
    (1 - w) * (p * p - 2 * p * p₀ + p₀) + w * (p * p - 2 * p * p₁ + p₁)
        - ((1 - w) * (p₀ - p₀ * p₀) + w * (p₁ - p₁ * p₁))
      = w * (1 - w) * (p₁ - p₀) * (p₁ - p₀) := by
  dsimp
  grind

/-- Ordinary prediction can merge states that a single controlled query separates. -/
def controlledPrediction (mode intervene : Bool) : Bool :=
  mode && intervene

theorem passiveCollision : controlledPrediction false false = controlledPrediction true false :=
  rfl

theorem controlledSeparation : ¬ SamePredictions controlledPrediction false true := by
  intro same
  have impossible : false = true := same true
  cases impossible

end DomRlt
