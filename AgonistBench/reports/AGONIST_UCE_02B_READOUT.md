# AGONIST-UCE-02b Readout — Token-Matched Annotation Control (West Bench)

**Branch:** `feat/agonist-arch-03` (design-time `arch03_uce02b_tokmatch_design.json` and historical `UCE-02` receipts untouched).  
**Panel disclosure:** Executed on the **already-opened `UCE-02` `dev=36` + `confirmation=60` panel** strictly as a confound-removal diagnostic (NOT a fresh unseen confirmation cohort). Frozen `DataOrc v3` (`temp=0.0`, `ceiling=3,072`, `reserve=420`, `0` repair-starved roots). No SFT launched.  
**Execution note:** Ran via VRAMorama lease `a9c69fda` (`8,000 MiB`, `wall_s=7,229.23 s`) concurrently with other sessions and host sleep/resume events; deterministic token counts, completions, repairs, and false accepts are unaffected (verified by exact bit-for-bit match of `dense_gemma768_b3072` to original `UCE-02`: `44/60`, `60,394` tok, `13/29` repairs, `7` false accepts). Latency (`e2e_p50/p95`) and `sup_tok/hr` reflect contention and are not treated as isolated timing.

![AGONIST-UCE-02b MAM-02 Frontier](./arch03_uce02b_frontier.svg)

## Verdict (Preregistered Stopping Rule: `retain_simpler_dense_baseline`)

**HOLD inline UCE concept annotations for general curation prompts.** Once both `UCE-02` confounds (digit-BPE inflation and `1,200`-token repair starvation) were eliminated (`mean_tok_uce=1,171.06` vs `mean_tok_ctrl=1,170.97`, `mean |Δ|=1.99` tok, `max |Δ|=4` tok, `repair_attempts > 0` on all 3 arms):

1. **The `+15.0 pp` Attempt-1 shift is a prompt-length/formatting effect, not concept semantics:** Neutral lowercase English filler (`65.0%` confirm, `52.8%` dev) matched or slightly exceeded UCE continuous concept labels (`66.7%` confirm, `50.0%` dev) on Attempt-1.
2. **Dead tie on final completion; UCE concepts add cost and zero robustness gain:** Both padded arms scored identically **`43/60` (`71.7%`)** on confirmation (`1W/1L/58T`, **`0.0 pp`**, 95% cluster CI `[-5.0, +5.0] pp`, `p_holm=1.0`, exact 6-project sign-flip `1.0` [`64/64`]) and identically **`20/36` (`55.6%`)** on dev, with slightly *more* false accepts for UCE (`9` vs `8` filler, `9` vs `7` base).
3. **Plain `dense_gemma768_b3072` is the sole `MAM-02` point-global frontier winner:** Both `dense_plus_uce_annot_b3072` and `dense_plus_tok_match_english_b3072` return **`CANNOT_DOMINATE`** vs `dense_gemma768_b3072` (`-606.45` and `-625.48` tok/root, `p_boot <0.0001`, exact 6-project sign-flip `0.03125`). Keep `uce_continuous` strictly offline for **shard-index annotation and diversity** (`11/14` vs `4/14` in `UCE-01`), not inline prompt injection.

## Results

### Confirmation (`n=60`, `6` projects, `ceiling=3,072`)

| Arm | Prompt Tok | Attempt-1 | Final Complete | False Accept | Abstain | Useful Repairs | Total Tok (`tok/root`) | Verified/10K Tok | Point Frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_gemma768_b3072`** *(no concepts)* | **642.9** | 51.7% | **73.3% (44/60)** | **7 (11.7%)** | 12/12 | **13/29 (44.8%)** | **60,394 (1,006.6)** | **7.285** | **Yes (sole)** |
| `dense_plus_uce_annot_b3072` *(UCE)* | 1,170.6 | **66.7%** | 71.7% (43/60) | 9 (15.0%) | 12/12 | 3/20 (15.0%) | 96,781 (1,613.0) | 4.443 | No (`CANNOT_DOMINATE`) |
| `dense_plus_tok_match_english_b3072` *(filler)* | 1,170.4 | 65.0% | 71.7% (43/60) | 8 (13.3%) | 12/12 | 4/21 (19.0%) | 97,923 (1,632.0) | 4.391 | No (`CANNOT_DOMINATE`) |

### Dev (`n=36`, `3` projects, `ceiling=3,072`)

| Arm | Prompt Tok | Attempt-1 | Final Complete | False Accept | Abstain | Useful Repairs | Total Tok | Verified/10K Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_gemma768_b3072`** | **646.9** | 36.1% | **58.3% (21/36)** | **6** | 6/6 | **8/23** | **40,309** | **5.210** |
| `dense_plus_uce_annot_b3072` | 1,171.9 | 50.0% | 55.6% (20/36) | 9 | 5/6 | 2/18 | 65,291 | 3.063 |
| `dense_plus_tok_match_english_b3072` | 1,171.9 | **52.8%** | 55.6% (20/36) | 10 | 6/6 | 1/17 | 64,124 | 3.119 |

### `MAM-02` 3D Simultaneous Paired Contrasts (`confirmation`, `n=60`, `6` projects, `10K` cluster bootstrap)

| Contrast | 3D Status | $\Delta U$ (CI) | $\Delta R$ (CI) | $\Delta(-C)$ tok (CI) | Exact 6-proj Sign-Flip (`U / R / -C`) |
|---|---|---|---|---|---|
| `uce_annot` vs `tok_match_english` | `UNRESOLVED` *(tie)* | `0.000` (`[-0.050, +0.050]`) | `-0.017` (`[-0.117, +0.083]`) | `+19.0` (`[-141.0, +212.8]`) | `1.000 / 1.000 / 0.875` |
| `uce_annot` vs `dense_base` | **`CANNOT_DOMINATE`** | `-0.017` (`[-0.067, 0.000]`) | `-0.033` (`[-0.133, +0.067]`) | **`-606.5`** (`[-804.1, -368.0]`, `<0.0001`) | `1.000 / 0.750 / 0.03125` |
| `tok_match_english` vs `dense_base` | **`CANNOT_DOMINATE`** | `-0.017` (`[-0.083, +0.050]`) | `-0.017` (`[-0.050, 0.000]`) | **`-625.5`** (`[-720.0, -540.1]`, `<0.0001`) | `1.000 / 1.000 / 0.03125` |
| `dense_base` vs `uce_annot` | `UNRESOLVED` *(R overlaps 0)* | `+0.017` (`[0.000, +0.050]`) | `+0.033` (`[-0.067, +0.133]`) | **`+606.5`** (`[+377.6, +804.1]`, `<0.0001`) | `1.000 / 0.750 / 0.03125` |

Full receipt & per-root data: [`agonist_uce_02b_tokmatch_annot_ctrl.json`](./agonist_uce_02b_tokmatch_annot_ctrl.json).
