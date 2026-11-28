-- Candidate only: NOT compiled or kernel-checked in this round; no receipt is claimed.
-- Core Lean 4 (no Mathlib). Integer ledger facts used in the derivation.

-- Planning layout total from the 1B recipe.
theorem planning_ledger :
    100663296 + 121643008 + 608215040 + 121643008 + 47185920 + 2048 = 999352320 := by
  decide

-- Bias-free block with GQA 16/4 at width 2048, SwiGLU 8192, two RMS gain vectors.
theorem block_ffn8192 :
    2 * 2048 * 2048 + 2 * 2048 * 512 + 3 * 2048 * 8192 + 2 * 2048 = 60821504 := by
  decide

-- Same block with SwiGLU 8960.
theorem block_ffn8960 :
    2 * 2048 * 2048 + 2 * 2048 * 512 + 3 * 2048 * 8960 + 2 * 2048 = 65540096 := by
  decide

-- Direct-A: tied embedding + 4 shell/answer blocks + 10 shared core blocks + final norm.
theorem directA_ledger :
    49152 * 2048 + 4 * 60821504 + 10 * 65540096 + 2048 = 999352320 := by
  decide

-- The bridge allocation equals the FFN widening of the ten core blocks.
theorem bridge_reallocation :
    10 * (3 * 2048 * (8960 - 8192)) = 47185920 := by
  decide

-- Executed-block counts: direct-A (2 reasoning, 1 answer path) and planning layout at six visits.
theorem executed_blocks :
    1 + 2 * 10 + 3 = 24 ∧ 1 + 6 * 10 + 6 * 2 + 1 = 74 := by
  decide

-- FLOP-matched untied control adds one more copy of the ten core blocks.
theorem untied_flop_matched_params :
    999352320 + 10 * 65540096 = 1654753280 := by
  decide

-- The gated-reread module fits inside the strict one-billion limit.
theorem reread_fits_budget :
    999352320 + (2 * 2048 * 128 + 4096 * 16 + 16 * 2048 + 2048) ≤ 1000000000 := by
  decide