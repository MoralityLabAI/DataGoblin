-- Candidate only: not compiled here; no kernel receipt is claimed.
-- Core Lean 4, no Mathlib. Pure Nat ledger arithmetic from the pinned sources.
theorem aleph_ledger_arithmetic :
    38 * 262144 + 38528 = 10000000 ∧
    343 * 262144 + 84608 = 90000000 ∧
    39 + 344 = 383 ∧
    1525 * 262144 + 230400 = 400000000 ∧
    383 + 1526 = 1909 ∧
    49152 * 2048 = 100663296 ∧
    100663296 + 121643008 + 608215040 + 121643008 + 47185920 + 2048 = 999352320 ∧
    999352320 + 647680 = 1000000000 ∧
    10 * (3 * 2048 * (8960 - 8192)) = 47185920 ∧
    3494982 + 481255 + 496906 + 317244 + 35165 = 4825552 := by
  decide