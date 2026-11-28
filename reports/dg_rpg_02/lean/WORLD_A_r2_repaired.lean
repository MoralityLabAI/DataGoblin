-- DG-RPG-02 / GW2-A (DEVELOPMENTAL ALIASING)
-- Pure stock Lean 4 core: no Mathlib, no sorry, no custom axioms.
-- NOTE: this repair was NOT compiled; it is a best-effort fix, not a confirmed one.
-- The log gave only a timeout with no location, so the cause was not identified.
-- Changes (statements and definitions are unchanged, only proof terms differ):
--   * every closed computational `decide` is now `decide +kernel`
--     (skips elaborator-side evaluation, the kernel evaluates the instance once);
--   * the two large-literal Nat facts in `gym_ood_pattern` are proved by `rfl`.
--
-- Contents:
--   * integer alias model (root j of depth T agrees at depth K iff T | j*K),
--   * exact Gaussian-integer rotation aliases (theta = pi/2),
--   * Bezout identifiability over Int,
--   * the degenerate stationary point w = 0 of the coprime {2,3} loss and its
--     removal by the T = 1 anchor,
--   * the noncommuting gauge obstruction (A G, G^{-1} B), abstract and concrete,
--   * rational band (Nyquist) inequalities for theta = 0.65 and theta = 1.9.

namespace GW2A

/-! ### Fuelled Euclid, so that everything reduces structurally -/

def gcdF : Nat → Nat → Nat → Nat
  | 0, a, _ => a
  | _ + 1, a, 0 => a
  | f + 1, a, b + 1 => gcdF f (b + 1) (a % (b + 1))

def gcdN (a b : Nat) : Nat := gcdF (a + b + 1) a b

/-! ### Integer alias model -/

/-- Root index `j` of the depth-`T` problem agrees with the teacher at depth `K`
    iff `T ∣ j*K` (alias error `8 sin^2(pi j K / T)` vanishes). -/
def agrees (T j K : Nat) : Bool := (j * K) % T == 0

def aliasCount (T K : Nat) : Nat :=
  ((List.range T).filter (fun j => agrees T j K)).length

/-- Theorem 1 (corollary, exact count): exactly `gcd(K,T)` of the `T` roots
    survive at depth `K`, checked for all `1 ≤ T ≤ 6`, `0 ≤ K ≤ 7`. -/
theorem alias_count_eq_gcd :
    ((List.range 6).all fun t =>
      (List.range 8).all fun K => aliasCount (t + 1) K == gcdN K (t + 1)) = true := by
  decide +kernel

/-- The CPU-gym OOD pattern for the wide angle (theta = 1.9): observed alias
    indices (T2 -> j=1, T3 -> j=2, T4 -> j=3) reproduce the accuracy pattern at
    K = 3..7. Also a non-coprime depth set {2,4} keeps alias j=1 of T=2 alive,
    and the gym MSE values (micro-units) sit in ratio 4 : 3 : 2
    (= 8 sin^2 at pi/2, pi/3, pi/4) up to 1e-6 rounding. -/
theorem gym_ood_pattern :
    List.map (agrees 2 1) [3, 4, 5, 6, 7] = [false, true, false, true, false]
    ∧ List.map (agrees 3 2) [3, 4, 5, 6, 7] = [true, false, false, true, false]
    ∧ List.map (agrees 4 3) [3, 4, 5, 6, 7] = [false, true, false, false, false]
    ∧ (agrees 2 1 2 = true ∧ agrees 2 1 4 = true ∧ agrees 2 1 1 = false)
    ∧ 2 * 1930481 = 3860962
    ∧ 4 * 2895722 - 3 * 3860962 = 2 := by
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl⟩
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel

/-! ### Exact rotations: Gaussian integers (the slice e = 0) -/

abbrev ZI := Int × Int

def cmul (x y : ZI) : ZI := (x.1 * y.1 - x.2 * y.2, x.1 * y.2 + x.2 * y.1)

def cpow (x : ZI) : Nat → ZI
  | 0 => (1, 0)
  | n + 1 => cmul x (cpow x n)

def iU : ZI := (0, 1)       -- teacher: rotation by pi/2
def negI : ZI := (0, -1)    -- its T = 2 alias
def roots4 : List ZI := [(1, 0), (0, 1), (-1, 0), (0, -1)]

/-- Teacher a = i. The alias w = -i matches at depth 2 but is a different
    operator, and agrees at K in 3..7 exactly when K is even. All four units
    solve the depth-4 problem, and exactly gcd(K,4) of them agree at depth K. -/
theorem gaussian_aliases :
    cpow negI 2 = cpow iU 2
    ∧ negI ≠ iU
    ∧ List.map (fun K => cpow negI K == cpow iU K) [3, 4, 5, 6, 7]
        = [false, true, false, true, false]
    ∧ roots4.all (fun w => cpow w 4 == cpow iU 4) = true
    ∧ (List.range 8).all (fun K =>
        (roots4.filter (fun w => cpow w K == cpow iU K)).length == gcdN K 4) = true := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel

/-! ### Bezout identifiability -/

/-- Theorem 2 (index form): if depths p, q have a Bezout certificate
    u*p + v*q = 1, an alias index j surviving both depths is trivial mod T. -/
theorem bezout_alias_killer (T j p q u v : Int)
    (h : u * p + v * q = 1) (hp : T ∣ p * j) (hq : T ∣ q * j) : T ∣ j := by
  have e : j = u * (p * j) + v * (q * j) := by
    rw [← Int.mul_assoc, ← Int.mul_assoc, ← Int.add_mul, h, Int.one_mul]
  have h1 : p * j ∣ u * (p * j) := ⟨u, Int.mul_comm u (p * j)⟩
  have h2 : q * j ∣ v * (q * j) := ⟨v, Int.mul_comm v (q * j)⟩
  have hd : T ∣ u * (p * j) + v * (q * j) :=
    Int.dvd_add (Int.dvd_trans hp h1) (Int.dvd_trans hq h2)
  rw [← e] at hd
  exact hd

/-- Coprime depths {2,3}: no nontrivial alias index survives, for every T. -/
theorem coprime_2_3_no_alias (T j : Int) (h2 : T ∣ 2 * j) (h3 : T ∣ 3 * j) : T ∣ j :=
  bezout_alias_killer T j 2 3 (-1) 1 (by decide) h2 h3

/-- Operator form on the real axis: depths {2,3} have the unique global zero w = 1. -/
theorem coprime_unique_root (w : Int) (h2 : w * w = 1) (h3 : w * w * w = 1) : w = 1 := by
  rw [h2, Int.one_mul] at h3
  exact h3

/-! ### The basin trap: a degenerate stationary point survives coprimality -/

def loss23 (w : Int) : Int :=
  (w * w - 1) * (w * w - 1) + (w * w * w - 1) * (w * w * w - 1)

/-- d/dw of loss23. -/
def grad23 (w : Int) : Int :=
  4 * w * (w * w - 1) + 6 * w * w * (w * w * w - 1)

/-- Gradient after adding the T = 1 anchor term (w - 1)^2. -/
def grad123 (w : Int) : Int := 2 * (w - 1) + grad23 w

/-- Depth 2 alone has the alias w = -1. The coprime {2,3} loss has a unique
    zero (w = 1) but keeps the collapsed point w = 0 stationary at positive
    loss 2. The T = 1 anchor makes the gradient at w = 0 nonzero (-2) while
    keeping w = 1 stationary. -/
theorem trap_and_anchor :
    ((-1 : Int) * (-1) = 1 ∧ (-1 : Int) ≠ 1)
    ∧ grad23 0 = 0 ∧ loss23 0 = 2
    ∧ grad23 1 = 0 ∧ loss23 1 = 0
    ∧ grad123 0 = -2 ∧ grad123 1 = 0 := by
  decide +kernel

/-! ### Noncommuting gauge obstruction -/

def wpow {α : Type} (mul : α → α → α) (e : α) (x : α) : Nat → α
  | 0 => e
  | n + 1 => mul x (wpow mul e x n)

/-- In any monoid, the gauge (A, B) -> (A G, G^{-1} B) leaves A B fixed. -/
theorem gauge_invisible {α : Type} (mul : α → α → α) (e : α)
    (assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z))
    (one_mul : ∀ x, mul e x = x)
    (A B G Gi : α) (hG : mul G Gi = e) :
    mul (mul A G) (mul Gi B) = mul A B := by
  rw [assoc, ← assoc G Gi B, hG, one_mul]

/-- Hence every power (A B)^k, coprime depths or not, is blind to the gauge. -/
theorem gauge_powers_invisible {α : Type} (mul : α → α → α) (e : α)
    (assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z))
    (one_mul : ∀ x, mul e x = x)
    (A B G Gi : α) (hG : mul G Gi = e) (k : Nat) :
    wpow mul e (mul (mul A G) (mul Gi B)) k = wpow mul e (mul A B) k := by
  rw [gauge_invisible mul e assoc one_mul A B G Gi hG]

/-! Concrete integer 2x2 witness that word-order breaking exposes the gauge. -/

abbrev M2 := Int × Int × Int × Int

def mmul : M2 → M2 → M2
  | (a, b, c, d), (e, f, g, h) =>
    (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)

def mI : M2 := (1, 0, 0, 1)
def mA : M2 := (1, 1, 0, 1)
def mB : M2 := (1, 0, 1, 1)
def mG : M2 := (0, 1, -1, 0)
def mGi : M2 := (0, -1, 1, 0)
def mAg : M2 := mmul mA mG      -- A' = A G
def mBg : M2 := mmul mGi mB     -- B' = G^{-1} B

/-- [A,B] ≠ 0, the gauge is nontrivial (A' ≠ A), A'B' = AB, yet the swapped
    word BA and the asymmetric word ABA both detect the gauge. -/
theorem word_order_breaking :
    mmul mG mGi = mI
    ∧ mmul mA mB ≠ mmul mB mA
    ∧ mAg ≠ mA
    ∧ mmul mAg mBg = mmul mA mB
    ∧ mmul mBg mAg ≠ mmul mB mA
    ∧ mmul (mmul mAg mBg) mAg ≠ mmul (mmul mA mB) mA := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel

/-- All powers of the periodic word agree for the concrete witness. -/
theorem concrete_gauge_all_depths (k : Nat) :
    wpow mmul mI (mmul mAg mBg) k = wpow mmul mI (mmul mA mB) k := by
  have h : mmul mAg mBg = mmul mA mB := by decide +kernel
  rw [h]

/-! ### Nyquist band (Theorem 1'): rational enclosure 3.141 < pi = p/d < 3.142 -/

/-- theta = 13/20 (0.65) is in-band up to T = 4 (4*theta < pi), so identity
    init recovers the teacher. theta = 19/10 (1.9) is out of band already at
    T = 2 (pi < 2*theta), and for T = 2,3,4 lies in pi/T < theta < 3*pi/T
    (4*theta < 3*pi), i.e. the neighbouring sector j = -1 = T-1, matching the
    gym alias indices 1, 2, 3. -/
theorem nyquist_band (p d : Int) (hd : 0 < d)
    (h1 : 3141 * d < 1000 * p) (h2 : 1000 * p < 3142 * d) :
    4 * 13 * d < 20 * p
    ∧ 10 * p < 2 * 19 * d
    ∧ 4 * 19 * d < 3 * (10 * p) := by
  refine ⟨?_, ?_, ?_⟩ <;> omega

end GW2A