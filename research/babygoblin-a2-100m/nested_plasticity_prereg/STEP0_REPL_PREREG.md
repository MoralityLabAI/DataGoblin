# Step-0 Pretraining Replication Preregistration (`BG-STEP0-REPL-01`)

**Status:** `PREREGISTERED_NO_GPU_LAUNCH` (deferred until local compute queue clears; **no GPU job queued or authorized by this document**)  
**Provisional incumbent:** Existing 100M **`A2`** checkpoint (`step 383`) + **`traj_all`** ([`BET_PROVISIONAL_RECIPE.md`](BET_PROVISIONAL_RECIPE.md))  
**Preserved comparator:** **`Direct`** (`P1(A5B5)^2Y2D1`)  
**Retired:** `A2-VSI`, static/BPD LR/rank allocations, 4-block `traj_bpd` subset  
**Seals intact:** `bg_confirm_local` (`[54001..54064]`), `[56001..56064]`, GRPO confirmation, and all prior `BPD #438` / external sealed cohorts remain **sealed**.

## 1. Scientific Question
Do the provisional `n = 5` post-training-seed findings replicate across **independent fresh step-0 pretraining initializations** (`Direct` vs. `A2`, both paired with `traj_all` vs. `uniform_base`)?
Specifically, does:
1. **`traj_all`** preserve pretraining bytes (`dev_panel`, `old_cleared_cooldown`) with zero `em` cost across **independent pretrained models** (not just LoRA seeds)?
2. The **`A2` vs. `Direct` specialization tradeoff** hold across fresh step-0 initializations (`A2` on `strict_json_selection` / `stale` / `dec_nll` / retention vs. `Direct` on `dependency_graph_reasoning`)?

## 2. Frozen Design (Pre-Launch)
- **Experimental unit:** Independent **step-0 pretraining initialization seed** (`n = 3` paired seeds minimum, `n = 5` recommended: `[20270101, 20270102, 20270103]` + optional `[20270104, 20270105]`).
- **Pretraining protocol (identical per seed pair):**
  - Exact same parameter count, optimizer, precision, LR schedule, batch order, token exposure, masks, and `14`-physical-block shared-core weights (`P1(A5B5)^2Y2D1` vs `P1A5^2B5^2Y2D1`).
  - Balance run order across pairs (`Direct` first on odd seeds, `A2` first on even seeds).
  - Pre-assert schedule execution trace (`visit_distances == {10}` vs `{5}`) and identical initial `embed`/block weights within each pair.
  - Abort and exclude any contended pair if wall-clock comparison is claimed.
- **Post-training matrix (2 arms only — no retired arms):**
  - Each pretrained `(arch, seed)` checkpoint runs identical **`uniform_base`** and **`traj_all`** (`λ = 0.05` cosine anchor on all `20` core visits) using `run_paired_seed_confirm.py`'s frozen settings (per-item `.backward()`, `grad_ckpt=True`, honest `--vram` reservation).
- **Decisive EvalMath contrasts (`evalmath_decision_spec.json`, Holm-Bonferroni `α = 0.05`):**
  1. `traj_all − uniform_base` on `dev_panel` (`nats/B`) and `old_cleared_cooldown` (`nats/B`), margin `≥ 0.02 nats/B` (or practical retention delta reported honestly with seed-level CI).
  2. `A2 − Direct` (under `traj_all`) on `strict_json_selection`, `dependency_graph_reasoning`, `evidence_staleness_custody`, `em`, `dec_nll`, `dev_panel` (`nats/B`), `BLiMP` (`≥ 2.0 pp`), and `dev-gb` (`strict_triple ≥ 5.0 pp`).
  3. **Equal-exposure AND uncontended wall-clock reporting**; no composite score.

## 3. Launch Gate
- Do **not** launch until local GPU queue clears (or separate idle allocation is approved).
- Require zero spill (`vramorama run` with measured `PeakRes` headroom, `--max-commit 92 --guard-power 60`).
- Separate confirmation (`bg_confirm_local`, GRPO) opens **only** after this step-0 decision closes.
