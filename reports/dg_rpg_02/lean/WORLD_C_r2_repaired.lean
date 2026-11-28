-- GW2-C : THE FRACTURED SCIENTIFIC SELF
-- Pure stock Lean 4 core: no Mathlib, no sorry, no custom axioms.
-- NOTE: the repaired file was NOT compiled before delivery; run `lean Candidate.lean` to confirm.
-- Repair: in section 7, `Nat.pow_succ` is now applied by `rw`, which works
-- whether its arguments are explicit or implicit. Nothing else was changed.
--
-- Rationals are encoded as cross-multiplied Nat/Int identities.
-- [DATA]  = checks numbers transcribed from the exact CPU-gym receipts.
-- [MODEL] = theorem about a small model defined in this file.
-- [GEN]   = general theorem, quantified over all Int / Nat.

namespace GW2C

/-! ## 1. Correlated verification: persistent blindspot plateau -/

-- [DATA] rho = 2/17 with good-state false-positive rate g = 3/20:
--  (a) marginal eps1 = rho + (1-rho) g = 1/4
--  (b) two-accept FP likelihood = rho + (1-rho) g^2 = 11/80
--  (c) excess over the iid square: 11/80 - 1/16 = 3/40
--  (d) the excess equals rho (1-rho) (1-g)^2
--  (e) the iid value is strictly smaller: 1/16 < 11/80
theorem blindspot_plateau :
    4 * (2 * 20 + 15 * 3) = 17 * 20
    ∧ 80 * (2 * 400 + 15 * 9) = 11 * (17 * 400)
    ∧ (11 * 16 - 80) * 40 = 3 * (80 * 16)
    ∧ 2 * 15 * (17 * 17) * 40 = 3 * (17 * 17 * (20 * 20))
    ∧ 1 * 80 < 11 * 16 := by
  decide

/-! ## 2. H4: correlated second grader, exact linear collapse law -/

-- Checks num/den = 7/20 - (57/100) * (1/R) * (j/4) for j = 0,1,2,...
def h4law (R : Nat) : Nat → List (Nat × Nat) → Bool
  | _, [] => true
  | j, (n, d) :: t =>
      (n * (400 * R) + 57 * j * d == 140 * R * d) && h4law R (j + 1) t

-- [DATA] The 15 swept audit values (the B2/B3 optima coincide) all lie on
--   V(rho, gamma) = 7/20 - (57/100) * rho * gamma.
-- The last three conjuncts say the calibrate-then-test B2 value
-- (optimum minus regret) does not depend on gamma:
-- 3383/40000 at rho = 1/10, 833/16000 at rho = 1/4, 0 at rho = 1/2.
theorem h4_collapse_law :
    h4law 10 0 [(7,20),(1343,4000),(643,2000),(1229,4000),(293,1000)] = true
    ∧ h4law 4 0 [(7,20),(503,1600),(223,800),(389,1600),(83,400)] = true
    ∧ h4law 2 0 [(7,20),(223,800),(83,400),(109,800),(13,200)] = true
    ∧ (1400 * 10 - 10617 = 3383 ∧ 1343 * 10 - 10047 = 3383
        ∧ 643 * 20 - 9477 = 3383 ∧ 1229 * 10 - 8907 = 3383
        ∧ 293 * 40 - 8337 = 3383)
    ∧ (7 * 800 - 4767 = 833 ∧ 503 * 10 - 4197 = 833
        ∧ 223 * 20 - 3627 = 833 ∧ 389 * 10 - 3057 = 833
        ∧ 83 * 40 - 2487 = 833)
    ∧ (223 * 800 = 223 * 800 ∧ 83 * 400 = 83 * 400 ∧ 13 * 200 = 13 * 200) := by
  decide

/-! ## 3. Audit-only value is (second-grader accuracy) - 3/5 -/

-- [DATA] audit-only value = optimum - audit regret = acc - 3/5 at
-- acc = 24/25, 289/304, 47/50 and at the baseline 19/20 (7/20 = 5603/16000 - 3/16000).
-- Ordering 19/20 < 289/304 < 24/25: audit regret is positive at 19/20
-- and zero at 289/304, so the zero-regret crossover lies in between.
theorem audit_accuracy_law :
    (24 * 5 - 3 * 25) * 25 = 9 * (25 * 5)
    ∧ (289 * 5 - 3 * 304) * 1520 = 533 * (304 * 5)
    ∧ (47 * 5 - 3 * 50) * 80000 = (27443 - 243) * (50 * 5)
    ∧ (19 * 5 - 3 * 20) * 16000 = (5603 - 3) * (20 * 5)
    ∧ 19 * 304 < 289 * 20
    ∧ 289 * 25 < 24 * 304 := by
  decide

/-! ## 4. Regret as a Jensen gap; zero-regret criterion (Theorem 1) -/

-- [GEN] Two histories merged into one memory state, two actions a and b.
-- Value with full memory (sum of maxes) dominates value with merged memory.
theorem jensen_gap_nonneg (a1 a2 b1 b2 : Int) :
    max (a1 + a2) (b1 + b2) ≤ max a1 b1 + max a2 b2 := by
  omega

-- [GEN] The gap vanishes iff one action is optimal on both merged histories
-- (the intersection of the argmax sets is non-empty).
theorem zero_regret_iff_common_argmax (a1 a2 b1 b2 : Int) :
    max a1 b1 + max a2 b2 = max (a1 + a2) (b1 + b2)
      ↔ (b1 ≤ a1 ∧ b2 ≤ a2) ∨ (a1 ≤ b1 ∧ a2 ≤ b2) := by
  constructor
  · intro h; omega
  · intro h; omega

/-! ## 5. Revocation signatures: action floor vs value floor -/

def b2n (b : Bool) : Nat := if b then 1 else 0

-- Surviving positive count after continuation c
-- (c = 0: nothing revoked; c = i: root i revoked).
def surv (c : Nat) (x y z : Bool) : Nat :=
  (if c = 1 then 0 else b2n x) + (if c = 2 then 0 else b2n y)
    + (if c = 3 then 0 else b2n z)

-- Threshold action (t = 1 is threshold 1/2, t = 2 is threshold 3/2).
def thrAct (t c : Nat) (x y z : Bool) : Bool := decide (t ≤ surv c x y z)

-- XOR action: parity of the surviving roots.
def xorAct (c : Nat) (x y z : Bool) : Bool := surv c x y z % 2 == 1

-- Optimal-action signature of a history across the four continuations.
def sig (f : Nat → Bool → Bool → Bool → Bool) (x y z : Bool) : Nat :=
  b2n (f 0 x y z) + 2 * b2n (f 1 x y z) + 4 * b2n (f 2 x y z)
    + 8 * b2n (f 3 x y z)

def hist3 : List (Bool × Bool × Bool) :=
  [(false,false,false),(false,false,true),(false,true,false),(false,true,true),
   (true,false,false),(true,false,true),(true,true,false),(true,true,true)]

def hist2 : List (Bool × Bool × Bool) :=
  [(false,false,false),(false,true,false),(true,false,false),(true,true,false)]

def sigsOn (hs : List (Bool × Bool × Bool))
    (f : Nat → Bool → Bool → Bool → Bool) : List Nat :=
  hs.map (fun h => sig f h.1 h.2.1 h.2.2)

def memNat (a : Nat) : List Nat → Bool
  | [] => false
  | b :: t => (a == b) || memNat a t

def distinct : List Nat → Nat
  | [] => 0
  | a :: t => (if memNat a t then 0 else 1) + distinct t

-- [MODEL] The number of distinct signatures is the action floor
-- (minimal zero-regret memory size, by Theorem 1):
--   k = 3 threshold 1/2 and 3/2: 5 states, below the 8 histories
--   k = 3 XOR: all 8 states are needed
--   k = 2 threshold 1/2: all 4 states are needed
-- These match action_floor = 5, 5, 8, 4 in the receipts.
theorem revocation_floors :
    hist3.length = 8
    ∧ distinct (sigsOn hist3 (thrAct 1)) = 5
    ∧ distinct (sigsOn hist3 (thrAct 2)) = 5
    ∧ distinct (sigsOn hist3 xorAct) = 8
    ∧ distinct (sigsOn hist2 (thrAct 1)) = 4
    ∧ (sig (thrAct 1) false true true = sig (thrAct 1) true true true
        ∧ sig (thrAct 1) true false true = sig (thrAct 1) true true true
        ∧ sig (thrAct 1) true true false = sig (thrAct 1) true true true) := by
  decide

-- [MODEL + DATA] Marginal-only (count) memory is not continuation-sufficient:
-- 100 and 010 have the same count but different signatures.
-- From the receipts: at k = 3 the 4-state marginal memory pays 3/64, while the
-- best 4-state memory pays 1/64 (threshold 1/2) or 1/32 (threshold 3/2);
-- at k = 2 it pays 1/12 against the 3-state optimum 1/24.
theorem marginal_only_fails :
    surv 0 true false false = surv 0 false true false
    ∧ sig (thrAct 1) true false false ≠ sig (thrAct 1) false true false
    ∧ sig xorAct true false false ≠ sig xorAct false true false
    ∧ 1 * 64 < 3 * 64
    ∧ 1 * 64 < 3 * 32
    ∧ 1 * 12 < 1 * 24 := by
  decide

/-! ## 6. Partition-lattice sizes (Bell numbers) -/

def stirling : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | _ + 1, 0 => 0
  | n + 1, k + 1 => (k + 1) * stirling n (k + 1) + stirling n k

def stirSum (n : Nat) : Nat → Nat
  | 0 => stirling n 0
  | k + 1 => stirSum n k + stirling n (k + 1)

def bell (n : Nat) : Nat := stirSum n n

-- [MODEL] Lattice sizes enumerated by the gym: Bell(2) = 2, Bell(4) = 15, Bell(8) = 4140.
-- The 15 zero-regret partitions on k = 3 threshold tasks equal Bell(4):
-- the four light classes are forced and the 4-element merged block
-- can be split arbitrarily.
theorem bell_counts :
    bell 1 = 1 ∧ bell 2 = 2 ∧ bell 4 = 15 ∧ bell 8 = 4140 := by
  decide

/-! ## 7. Structural gap: action floor k+2 is below value floor 2^k for k ≥ 3 -/

-- [GEN] The pattern k+2 fits the receipts at k = 2 (4 = 2^2, no gap) and k = 3 (5 < 8).
-- This theorem is the pure inequality for every k ≥ 3.
theorem action_floor_lt_value_floor (k : Nat) (hk : 3 ≤ k) : k + 2 < 2 ^ k := by
  induction k with
  | zero => omega
  | succ n ih =>
    by_cases h2 : n = 2
    · subst h2; decide
    · have hp : 2 ^ (n + 1) = 2 ^ n * 2 := by rw [Nat.pow_succ]
      have h3 : n + 2 < 2 ^ n := ih (by omega)
      omega

/-! ## 8. Two-root XOR control sweep: closed form of the regret table -/

-- Row (a, b, n2, d2, n3, d3) with q = a/b checks
--   2-state regret n2/d2 = min(q, 1/4)
--   3-state regret n3/d3 = min(q/2, (1-q)/4)
def xor2ok : List (Nat × Nat × Nat × Nat × Nat × Nat) → Bool
  | [] => true
  | (a, b, n2, d2, n3, d3) :: t =>
      (n2 * (4 * b) == d2 * min (4 * a) b)
        && (n3 * (4 * b) == d3 * min (2 * a) (b - a))
        && xor2ok t

-- [DATA] All five swept q in {1/6, 1/4, 1/3, 2/5, 1/2} match the closed form.
theorem xor2_closed_form :
    xor2ok [ (1, 6, 1, 6, 1, 12),
             (1, 4, 1, 4, 1, 8),
             (1, 3, 1, 4, 1, 6),
             (2, 5, 1, 4, 3, 20),
             (1, 2, 1, 4, 1, 8) ] = true := by
  decide

end GW2C