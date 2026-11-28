-- GW2-B : THE LOSS FUNCTION CRISIS
-- Pure stock Lean 4 core. No Mathlib, no sorry, no custom axioms.
-- NOTE: this file was written without running `lean` on it; compilation is unverified.
--
-- Contents:
--   §1 Repeated-terminal (RT) supervision: readout collapse, forced idempotence,
--      an unsatisfiability counterexample, and a readout-invisible echo.
--   §2 Wide-angle alias: integer model of the 2*pi/3 rotation, showing the pair
--      (W = -A, R_1 = -I) has zero loss at trained depth and fails at K = 3.
--   §3 Small-defect floor T(T-1)/(2(2T+1)): exact integer instances.
--   §4 Nuisance hijack of full-state predictive losses vs value-aware loss.
--   §5 Exact identities on the CPU gym receipt (accuracies scaled by 10^4).
--
-- Modelling choices:
--   * The rotation by 2*pi/3 is written in a hexagonal-lattice basis, where it
--     is the integer matrix [[0,-1],[1,-1]]. Similarity preserves every
--     polynomial identity used here.
--   * The gym's gate threshold is not given in the receipt. §5 proves which
--     thresholds are consistent with the 32 recorded decisions.
--   * The floor results in §3 are concrete instances (T = 2, 3, 4), not the
--     general-T statement.

namespace GW2B

/-! ## §1  Repeated-terminal supervision -/

/-- `iter F t x = F^t x` for a clock-free tied cell. -/
def iter {S : Type} (F : S → S) : Nat → S → S
  | 0, x => x
  | n + 1, x => iter F n (F x)

/-- Theorem 1 (Proposition 1(2), nonlinear form). If the shared readout cannot
distinguish one pass from two, it cannot distinguish one pass from any number
of passes, including untrained depths. -/
theorem rt_readout_collapse {S O : Type} (F : S → S) (R : S → O)
    (h : ∀ x, R (F (F x)) = R (F x)) :
    ∀ (t : Nat) (x : S), R (iter F (t + 1) x) = R (F x) := by
  intro t
  induction t with
  | zero =>
    intro x
    rfl
  | succ n ih =>
    intro x
    show R (iter F (n + 1) (F x)) = R (F x)
    exact (ih (F x)).trans (h x)

/-- Theorem 2 (injective-readout case, R = id). If depth 1 and depth 2 both
fit the same target `G` exactly, then `G` is idempotent. -/
theorem rt_forces_idempotent {S : Type} (F G : S → S)
    (h1 : ∀ x, F x = G x) (h2 : ∀ x, F (F x) = G x) :
    ∀ x, G (G x) = G x :=
  fun x => (h1 (G x)).symm.trans ((congrArg F (h1 x)).symm.trans (h2 x))

/-- Theorem 3 (counterexample). Boolean negation is not idempotent, so no
tied cell with identity readout fits it at depths 1 and 2 simultaneously. -/
theorem rt_unsat_for_negation :
    ¬ ∃ F : Bool → Bool, (∀ x, F x = !x) ∧ (∀ x, F (F x) = !x) := by
  intro ⟨F, h1, h2⟩
  have h : (!(!true)) = (!true) :=
    rt_forces_idempotent F (fun x => !x) h1 h2 true
  exact absurd h (by decide)

/-- Echo cell: the second coordinate keeps moving, the readout only sees the first. -/
def echoF (p : Nat × Nat) : Nat × Nat := (p.1, p.2 + 1)
def echoR (p : Nat × Nat) : Nat := p.1

/-- Theorem 4 (readout-invisible echo). With a non-injective readout, RT
compatibility holds at every depth while the state never becomes a fixed
point. The motion lives entirely in the kernel of the readout. -/
theorem readout_invisible_echo :
    ∀ (t : Nat) (p : Nat × Nat),
      echoR (iter echoF (t + 1) p) = echoR (echoF p) ∧
      echoF (echoF p) ≠ echoF p := by
  intro t p
  constructor
  · exact rt_readout_collapse echoF echoR (fun _ => rfl) t p
  · intro h
    have h2 : p.2 + 1 + 1 = p.2 + 1 := congrArg Prod.snd h
    omega

/-! ## §2  The wide-angle alias (theta = 2*pi/3) -/

structure M2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq

def mmul (x y : M2) : M2 :=
  ⟨x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d,
   x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d⟩

def mneg (x : M2) : M2 := ⟨-x.a, -x.b, -x.c, -x.d⟩

def mone : M2 := ⟨1, 0, 0, 1⟩

/-- Rotation by 2*pi/3 in a hexagonal-lattice basis (companion of x^2+x+1). -/
def rot : M2 := ⟨0, -1, 1, -1⟩

/-- Aliased cell `W = -A`. -/
def aliasW : M2 := mneg rot

/-- Aliased state-specific visit-1 readout `R_1 = -I`. -/
def aliasR1 : M2 := mneg mone

/-- Theorem 5. The true dynamics has order exactly 3 and is not idempotent,
and neither is the depth-2 terminal map `G = A^2`. Shared-readout RT is
therefore incompatible, yet the alias pair has zero loss on both the terminal
term (`W^2 = A^2`) and the state-specific auxiliary term (`R_1 W = A`). -/
theorem alias_zero_loss_at_trained_depth :
    mmul (mmul rot rot) rot = mone ∧
    rot ≠ mone ∧
    mmul rot rot ≠ rot ∧
    mmul (mmul rot rot) (mmul rot rot) ≠ mmul rot rot ∧
    mmul aliasW aliasW = mmul rot rot ∧
    mmul aliasR1 aliasW = rot := by
  decide

/-- Theorem 6 (identifiability failure and its repair). At the untrained depth
K = 3 the alias outputs `-I` instead of `A^3 = I`. A shared identity readout
at visit 1 would have exposed it (`W ≠ A`), and so would any odd-depth
terminal constraint (`W^3 ≠ A^3`). -/
theorem alias_fails_at_K3 :
    mmul (mmul aliasW aliasW) aliasW = mneg mone ∧
    mmul (mmul aliasW aliasW) aliasW ≠ mmul (mmul rot rot) rot ∧
    aliasW ≠ rot := by
  decide

/-! ## §3  Small-defect floor  f* = eta^2 * T(T-1) / (2(2T+1)) -/

def floorNum (T : Nat) : Nat := T * (T - 1)
def floorDen (T : Nat) : Nat := 2 * (2 * T + 1)

/-- Linearised RT loss  sum_{t=1..T} (t*e - n)^2. -/
def rtLoss : Nat → Int → Int → Int
  | 0, _, _ => 0
  | T + 1, e, n =>
    rtLoss T e n + (((T + 1 : Nat) : Int) * e - n) * (((T + 1 : Nat) : Int) * e - n)

/-- Half-gradient in `e`:  sum_{t=1..T} t*(t*e - n). -/
def rtGrad : Nat → Int → Int → Int
  | 0, _, _ => 0
  | T + 1, e, n =>
    rtGrad T e n + ((T + 1 : Nat) : Int) * (((T + 1 : Nat) : Int) * e - n)

/-- Theorem 7. The floor coefficients are 1/5, 3/7, 2/3 at T = 2, 3, 4. On
integer instances with eps* = 3*eta/(2T+1), namely (eta, eps) = (5,3), (7,3),
(3,1), the gradient vanishes exactly, the loss equals eta^2 times the floor
coefficient, and both integer neighbours are strictly worse. -/
theorem rt_floor_exact_instances :
    (floorNum 2 * 5 = floorDen 2 * 1 ∧
     floorNum 3 * 7 = floorDen 3 * 3 ∧
     floorNum 4 * 3 = floorDen 4 * 2) ∧
    (rtGrad 2 3 5 = 0 ∧ rtGrad 3 3 7 = 0 ∧ rtGrad 4 1 3 = 0) ∧
    (rtLoss 2 3 5 * 5 = 5 * 5 * 1 ∧
     rtLoss 3 3 7 * 7 = 7 * 7 * 3 ∧
     rtLoss 4 1 3 * 3 = 3 * 3 * 2) ∧
    (rtLoss 2 3 5 < rtLoss 2 2 5 ∧ rtLoss 2 3 5 < rtLoss 2 4 5 ∧
     rtLoss 3 3 7 < rtLoss 3 2 7 ∧ rtLoss 3 3 7 < rtLoss 3 4 7 ∧
     rtLoss 4 1 3 < rtLoss 4 0 3 ∧ rtLoss 4 1 3 < rtLoss 4 2 3) := by
  decide

/-! ## §4  Nuisance hijack vs value-aware retention -/

/-- Rank-1 memory budget: keep the value mode (`true`) or the nuisance mode
(`false`). Full-state predictive loss is the variance of the dropped mode. -/
def fullStateLoss : Bool → Nat → Nat → Nat
  | true, _, n => n
  | false, v, _ => v

/-- Value-aware loss charges only for the value-relevant mode. -/
def valueLoss : Bool → Nat → Nat
  | true, _ => 0
  | false, v => v

/-- Theorem 8. Whenever nuisance variance `n` exceeds value variance `v > 0`,
the full-state objective strictly prefers keeping the nuisance mode, while the
value-aware objective strictly prefers the value mode and reaches zero. -/
theorem nuisance_hijack (v n : Nat) (hv : 0 < v) (hvn : v < n) :
    fullStateLoss false v n < fullStateLoss true v n ∧
    valueLoss true v < valueLoss false v ∧
    valueLoss true v = 0 :=
  ⟨hvn, hv, rfl⟩

/-! ## §5  Exact identities on the gym receipt (units of 10^-4) -/

/-- (OOD deficit versus terminal-only, gate decision) for all 8 arms at
aux weights 0.25, 0.5, 1.0, 1.5. -/
def gateData : List (Nat × Bool) :=
  [ (0, true), (0, true), (6784, false), (4219, false),
    (0, true), (0, true), (0, true), (0, true),
    (0, true), (0, true), (9258, false), (7604, false),
    (0, true), (0, true), (26, true), (39, true),
    (0, true), (0, true), (9753, false), (9388, false),
    (0, true), (0, true), (1914, false), (1901, false),
    (0, true), (0, true), (9857, false), (9623, false),
    (0, true), (0, true), (4766, false), (4896, false) ]

def gateConsistent (tau : Nat) : Bool :=
  gateData.all (fun r => decide (r.1 ≤ tau) == r.2)

/-- Theorem 9. A rule "accept iff OOD deficit versus terminal-only ≤ tau"
reproduces all 32 recorded gate decisions at tau = 39 and tau = 1900, and
fails at tau = 38 and tau = 1901. Beating the shuffled control is not
sufficient: the shared-readout RT arm has positive shuffle gaps
(2565, 1654, 365, 234) at every weight but deficits far above the window. -/
theorem gate_threshold_window :
    gateConsistent 39 = true ∧
    gateConsistent 1900 = true ∧
    gateConsistent 38 = false ∧
    gateConsistent 1901 = false ∧
    (0 < 2565 ∧ 0 < 1654 ∧ 0 < 365 ∧ 0 < 234) ∧
    (1900 < 4219 ∧ 1900 < 7604 ∧ 1900 < 9388 ∧ 1900 < 9623) := by
  decide

/-- (lam_s, lam_r, shared-readout mean OOD accuracy) on the joint grid. -/
def gridData : List (Nat × Nat × Nat) :=
  [ (100, 0, 10000), (75, 25, 6966), (67, 33, 5273), (50, 50, 2852),
    (33, 67, 1641), (25, 75, 1185), (0, 100, 612) ]

def strictDecFrom : Nat → List Nat → Bool
  | _, [] => true
  | a, b :: rest => decide (b < a) && strictDecFrom b rest

/-- Theorem 10 (receipt arithmetic).
(a) Grid weights lie on the simplex and shared-readout OOD accuracy is
    strictly decreasing in lam_r.
(b) Reported shuffle gaps and terminal deficits are exact differences of the
    reported accuracies, and shared RT OOD decays strictly with aux weight.
(c) Reported ratios 0.3333, 0.4925, 2.0303 are correct 4-decimal roundings of
    25/75, 33/67, 67/33.
(d) Wide-angle control: 0.0039 is 1/256 truncated to 4 decimals; 0.8333 is
    the rounding of 5/6; 0.4082 is sqrt(1/6) to 4 decimals, the sample
    standard deviation of five ones and one zero. -/
theorem gym_exact_identities :
    (gridData.all (fun r => r.1 + r.2.1 == 100) = true ∧
     strictDecFrom 10001 (gridData.map (fun r => r.2.2)) = true) ∧
    (10000 - 3216 = 6784 ∧ 5781 - 3216 = 2565 ∧
     10000 - 742 = 9258 ∧ 2396 - 742 = 1654 ∧
     10000 - 247 = 9753 ∧ 612 - 247 = 365 ∧
     10000 - 143 = 9857 ∧ 377 - 143 = 234 ∧
     10000 - 5781 = 4219 ∧ 10000 - 2396 = 7604 ∧
     10000 - 612 = 9388 ∧ 10000 - 377 = 9623 ∧
     377 < 612 ∧ 612 < 2396 ∧ 2396 < 5781) ∧
    (2 * (25 * 10000 - 75 * 3333) ≤ 75 ∧
     2 * (33 * 10000 - 67 * 4925) ≤ 67 ∧
     2 * (67 * 10000 - 33 * 20303) ≤ 33) ∧
    (39 * 256 ≤ 10000 ∧ 10000 < 40 * 256 ∧
     2 * (5 * 10000 - 6 * 8333) ≤ 6 ∧
     4082 * 4082 * 6 ≤ 100000000 ∧ 100000000 < 4083 * 4083 * 6) := by
  decide

end GW2B