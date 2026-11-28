-- Candidate only: not compiled or kernel-checked in this round; no receipt is claimed.
-- Constructed two-root XOR-with-revocation control.

inductive Cont where
  | keep
  | rev1
  | rev2

def target : Cont → Bool → Bool → Bool
  | Cont.keep, b1, b2 => (b1 != b2)
  | Cont.rev1, _, b2 => b2
  | Cont.rev2, b1, _ => b1

-- Distinct histories have distinct continuation rows: the quotient has 4 classes.
theorem continuation_rows_separate (b1 b2 c1 c2 : Bool)
    (h : ∀ k : Cont, target k b1 b2 = target k c1 c2) : b1 = c1 ∧ b2 = c2 :=
  ⟨h Cont.rev2, h Cont.rev1⟩

-- Pigeonhole: any 1-bit code of the 4 histories merges two of them.
theorem one_bit_memory_collides (z00 z01 z10 z11 : Bool) :
    z00 = z01 ∨ z00 = z10 ∨ z00 = z11 ∨ z01 = z10 ∨ z01 = z11 ∨ z10 = z11 := by
  cases z00 <;> cases z01 <;> cases z10 <;> cases z11 <;> decide