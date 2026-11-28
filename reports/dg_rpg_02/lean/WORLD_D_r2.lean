-- GW2-D (THE SUCCESSOR): S-1 "Bezout-Ledger" -- exact ledger, schedule and invariants.
-- Stock Lean 4 core only: no Mathlib, no sorry, no custom axioms.
-- NOTE: this file was not compiled before delivery; run `lean Candidate.lean` to confirm exit 0.
-- Not kernel-proved here: the universal positivity of p_2 (only the coefficient
-- certificate of the sum-of-squares identity is checked, in theorem 10).

namespace GW2D

/-! ## 1. Exact parameter ledger -/

def embed : Nat := 49152 * 2048
def attn : Nat := 2 * 2048 * 2048 + 2 * 2048 * 512
def shellFF : Nat := 3 * 2048 * 8192
def coreFF : Nat := 3 * 2048 * 8960
def blockNorms : Nat := 2 * 2048
def shellBlock : Nat := attn + shellFF + blockNorms
def coreBlock : Nat := attn + coreFF + blockNorms
def finalNorm : Nat := 2048

/-- Aleph direct-A trunk (4 shell/answer blocks, 10 tied core blocks). -/
def trunk : Nat := embed + 4 * shellBlock + 10 * coreBlock + finalNorm

def reread : Nat := 64 * 2048 + 2048 * 64 + 2048
def codec : Nat := 256 * 2048 + 2048 * 256
def haltProbe : Nat := 2048 * 2 + 2
def controller : Nat := 880 + 208 + 20672 + 780
def added : Nat := reread + codec + haltProbe + controller
def successor : Nat := trunk + added
def inferencePath : Nat := trunk + reread + haltProbe + controller

/-- Theorem 1: per-block ledger rows are exact. -/
theorem block_ledger :
    embed = 100663296 ∧ attn = 10485760 ∧ shellFF = 50331648 ∧ coreFF = 55050240
      ∧ shellBlock = 60821504 ∧ coreBlock = 65540096 := by decide

/-- Theorem 2: the reconstructed trunk equals the pinned Aleph direct-A integer. -/
theorem trunk_eq_aleph : trunk = 999352320 := by decide

/-- Theorem 3: added-module ledger and Successor total. -/
theorem successor_ledger :
    reread = 264192 ∧ codec = 1048576 ∧ haltProbe = 4098 ∧ controller = 22540
      ∧ added = 1339406 ∧ successor = 1000691726 := by decide

/-- Theorem 4: comparison against Aleph direct-A, envelope, and inference path
    (the retention codec is train-only). -/
theorem successor_vs_aleph :
    successor = 999352320 + 1339406 ∧ successor < 1050000000
      ∧ inferencePath = 999643150 ∧ inferencePath + codec = successor := by decide

/-! ## 2. Executed blocks under the depth schedule -/

/-- Executed blocks at recurrence depth K: 4 shell/answer + 10 core per pass. -/
def executed (K : Nat) : Nat := 4 + 10 * K

/-- Theorem 5: at shares (1/4,1/2,1/4) on K = 1,2,3 the expectation is exactly 24
    (numerators over 4), matching Aleph direct-A's 24 executed blocks. -/
theorem expected_blocks_quarter :
    1 * executed 1 + 2 * executed 2 + 1 * executed 3 = 4 * 24 ∧ executed 2 = 24 := by
  decide

/-- Theorem 6: for ANY symmetric share (q, 1-2q, q) with q = a/d, the expected
    executed blocks equal the K=2 count; holds along the whole phase-1 homotopy. -/
theorem expected_blocks_symmetric (a d : Nat) (h : 2 * a ≤ d) :
    a * executed 1 + (d - 2 * a) * executed 2 + a * executed 3 = d * executed 2 := by
  unfold executed
  omega

/-- Theorem 7: pass-boundary recomputation memory: peak 14 stored blocks,
    below plain K=2 (24) and plain K=3 (34). -/
theorem peak_memory : 4 + 10 = 14 ∧ 14 < executed 2 ∧ executed 2 < executed 3
    ∧ executed 3 = 34 := by decide

/-! ## 3. Anti-aliasing, echo exclusion, noncommuting word -/

/-- Theorem 8 (Bezout 3 - 2 = 1): a state fixed by C^2 and C^3 is fixed by C. -/
theorem coprime_depth_fix {α : Type} (f : α → α) (x : α)
    (h2 : f (f x) = x) (h3 : f (f (f x)) = x) : f x = x :=
  (congrArg f h2).symm.trans h3

/-- Theorem 9: depth 2 alone admits an anti-phase alias (an involution that is not
    the identity); over the integers W = -A matches at depth 2 and fails at depth 3. -/
theorem depth2_alias_exists :
    ((∀ b : Bool, (!(!b)) = b) ∧ ∃ b : Bool, (!b) ≠ b)
      ∧ ((-1 : Int) * (-1) = 1 * 1 ∧ (-1 : Int) * (-1) * (-1) ≠ 1 * 1 * 1) :=
  ⟨⟨fun b => by cases b <;> rfl, true, by decide⟩, by decide⟩

/-- Theorem 10: q-floor certificates. At q = 1/10 (beta = 8) the axis quartic
    3x^4+3x^3+19x^2+16x+1 is negative at x = -1/10 (scaled by 10^4: -4127).
    At q = 1/4 (beta = 2) the coefficients of
    100*p_2(x) = 75x^2(2x+1)^2 + (25x+8)^2 + 36 match term by term. -/
theorem q_floor_certificates :
    ((3 : Int) - 30 + 1900 - 16000 + 10000 = -4127)
      ∧ (75 * 4 = 300 ∧ 75 * 4 = 300 ∧ 75 + 25 * 25 = 700 ∧ 2 * 25 * 8 = 400
          ∧ 8 * 8 + 36 = 100) := by decide

/-- Pass iteration. -/
def iter {α : Type} (f : α → α) : Nat → α → α
  | 0, h => h
  | k + 1, h => f (iter f k h)

/-- Theorem 11 (Proposition E, echo exclusion): a pure-echo core gives the same
    state at every depth K >= 1, so it fits every same-label depth family and
    no depth-indexed family with distinct labels under a shared readout. -/
theorem echo_exclusion {α : Type} (C : α → α) (c : α) (hC : ∀ h, C h = c)
    (h0 : α) (K K' : Nat) :
    iter C (K + 1) h0 = c ∧ iter C (K + 1) h0 = iter C (K' + 1) h0 :=
  ⟨hC (iter C K h0), (hC (iter C K h0)).trans (hC (iter C K' h0)).symm⟩

/-- Two shear strokes standing in for the half-words A and B. -/
def strokeA (p : Nat × Nat) : Nat × Nat := (p.1 + p.2, p.2)
def strokeB (p : Nat × Nat) : Nat × Nat := (p.1, p.1 + p.2)

/-- Theorem 12: the two-stroke word is noncommuting (B o A differs from A o B),
    and the audit word A C^K (4 + 5 + 10K blocks) never has the block count of
    any full-depth word C^K'. -/
theorem noncommuting_word_and_half_step :
    strokeB (strokeA (1, 0)) ≠ strokeA (strokeB (1, 0))
      ∧ ∀ K K' : Nat, 4 + 5 + 10 * K ≠ executed K' := by
  refine ⟨by decide, ?_⟩
  intro K K'
  unfold executed
  omega

/-! ## 4. Stopping policy: provenance-key kink (exact rationals, cross-multiplied) -/

/-- Theorem 13: the posterior-only values at rho = 2/17, 1/4, 1/2 lie exactly on
    V0(rho) = (3311 - 2601 rho)/12800, with slope check 306 * 17 = 2601 * 2. -/
theorem v0_affine_line :
    (((3311 : Int) * 17 - 2601 * 2) * 2560 = 601 * (12800 * 17))
      ∧ ((3311 : Int) * 4 - 2601 = 10643 ∧ (12800 : Int) * 4 = 51200)
      ∧ ((3311 : Int) * 2 - 2601 = 4021 ∧ (12800 : Int) * 2 = 25600)
      ∧ ((3311 : Int) - 601 * 5 = 306 ∧ (306 : Int) * 17 = 2601 * 2) := by decide

/-- Theorem 14: at rho = 1/2 the keyed value is 4021/25600 + 97/20480
    = 16569/102400, strictly above the V0 line: the key premium is a kink. -/
theorem key_premium_kink :
    ((4021 : Int) * 4 + 97 * 5 = 16569)
      ∧ ((25600 : Int) * 4 = 102400 ∧ (20480 : Int) * 5 = 102400)
      ∧ ((4021 : Int) * 4 < 16569) := by decide

end GW2D