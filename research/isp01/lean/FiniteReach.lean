import Std

/-!
# ISP-01: exact certificates for a finite weighted shift

These statements concern three rational coordinates with the usual coordinatewise
addition and scalar multiplication. `shift a b` is the matrix with entries `a` at
row 1 / column 0 and `b` at row 2 / column 1. All other entries vanish.

The certificates establish the algebra used by the finite gym. They make no
claim about an infinite-dimensional limit or its closed invariant subspaces.
The proofs use Lean's kernel and the standard library, with no Mathlib import.
-/

namespace ISP01

structure Vec3 where
  x : Rat
  y : Rat
  z : Rat
  deriving DecidableEq, Repr

def zero : Vec3 := ⟨0, 0, 0⟩
def add (v w : Vec3) : Vec3 := ⟨v.x + w.x, v.y + w.y, v.z + w.z⟩
def scale (c : Rat) (v : Vec3) : Vec3 := ⟨c * v.x, c * v.y, c * v.z⟩
def e0 : Vec3 := ⟨1, 0, 0⟩
def e1 : Vec3 := ⟨0, 1, 0⟩
def e2 : Vec3 := ⟨0, 0, 1⟩

def shift (a b : Rat) (v : Vec3) : Vec3 := ⟨0, a * v.x, b * v.y⟩

/-- Coefficients are in increasing degree order, evaluated by Horner's rule. -/
def polyApply (a b : Rat) (coefficients : List Rat) (v : Vec3) : Vec3 :=
  match coefficients with
  | [] => zero
  | c :: cs => add (scale c v) (shift a b (polyApply a b cs v))

theorem shift_add (a b : Rat) (v w : Vec3) :
    shift a b (add v w) = add (shift a b v) (shift a b w) := by
  simp [shift, add, Rat.mul_add, Rat.zero_add]

theorem shift_scale (a b c : Rat) (v : Vec3) :
    shift a b (scale c v) = scale c (shift a b v) := by
  have h (r s t : Rat) : r * (s * t) = s * (r * t) := by
    rw [← Rat.mul_assoc, Rat.mul_comm r s, Rat.mul_assoc]
  simp only [shift, scale, Rat.mul_zero, Vec3.mk.injEq, true_and]
  exact ⟨h a c v.x, h b c v.y⟩

/-- The third iterate vanishes for every vector and every pair of weights. -/
theorem shift_cubed_zero (a b : Rat) (v : Vec3) :
    shift a b (shift a b (shift a b v)) = zero := by
  simp [shift, zero]

/-- The terminal basis vector spans an invariant line at every finite weight. -/
theorem terminal_line_killed (a b c : Rat) :
    shift a b (scale c e2) = zero := by
  simp [shift, scale, e2, zero]

/-- With a zero second bridge, every polynomial preserves the plane z = 0. -/
theorem zero_bridge_polynomial_barrier (a : Rat) (cs : List Rat) (v : Vec3)
    (hv : v.z = 0) : (polyApply a 0 cs v).z = 0 := by
  cases cs with
  | nil => rfl
  | cons c tail => simp [polyApply, add, scale, shift, hv, Rat.zero_add]

/-- A blocked bridge prevents exact polynomial reach from e0 to e2. -/
theorem blocked_bridge_unreachable (a : Rat) (cs : List Rat) :
    polyApply a 0 cs e0 ≠ e2 := by
  intro h
  have hz := zero_bridge_polynomial_barrier a cs e0 rfl
  rw [h] at hz
  have h10 : (1 : Rat) = 0 := hz
  exact (by decide : (1 : Rat) ≠ 0) h10

/-- These weights retain a nonzero second iterate. -/
theorem half_shift_square_nonzero :
    shift (1 / 2) (1 / 2) (shift (1 / 2) (1 / 2) e0) ≠ zero := by
  decide +kernel

/-- A degree-two polynomial reaches the final coordinate exactly. -/
theorem half_shift_reach : polyApply (1 / 2) (1 / 2) [0, 0, 4] e0 = e2 := by
  decide +kernel

/-- A smaller bridge requires a larger coefficient for the same target. -/
theorem weak_bridge_reach : polyApply (1 / 2) (1 / 1024) [0, 0, 2048] e0 = e2 := by
  decide +kernel

/-- Keeping the old coefficient after weakening the bridge misses the target. -/
theorem weak_bridge_fixed_coefficient :
    polyApply (1 / 2) (1 / 1024) [0, 0, 4] e0 = scale (1 / 512) e2 := by
  decide +kernel

/-- Each coordinate basis vector is an exact polynomial image of e0. -/
theorem half_shift_basis_reach :
    polyApply (1 / 2) (1 / 2) [1] e0 = e0 ∧
    polyApply (1 / 2) (1 / 2) [0, 2] e0 = e1 ∧
    polyApply (1 / 2) (1 / 2) [0, 0, 4] e0 = e2 := by
  decide +kernel

/-- Every rational target is reached from e0 by a polynomial of degree at most two. -/
theorem half_shift_all_targets (w : Vec3) :
    polyApply (1 / 2) (1 / 2) [w.x, 2 * w.y, 4 * w.z] e0 = w := by
  have htwo : (1 / 2 : Rat) * 2 = 1 := by decide +kernel
  have hfour : (1 / 2 : Rat) * (1 / 2) * 4 = 1 := by decide +kernel
  cases w
  simp [polyApply, add, scale, shift, e0, zero, Rat.zero_add, Rat.add_zero,
    ← Rat.mul_assoc, htwo, hfour]

end ISP01

#print axioms ISP01.shift_add
#print axioms ISP01.shift_scale
#print axioms ISP01.shift_cubed_zero
#print axioms ISP01.terminal_line_killed
#print axioms ISP01.zero_bridge_polynomial_barrier
#print axioms ISP01.blocked_bridge_unreachable
#print axioms ISP01.half_shift_square_nonzero
#print axioms ISP01.half_shift_reach
#print axioms ISP01.weak_bridge_reach
#print axioms ISP01.weak_bridge_fixed_coefficient
#print axioms ISP01.half_shift_basis_reach
#print axioms ISP01.half_shift_all_targets
