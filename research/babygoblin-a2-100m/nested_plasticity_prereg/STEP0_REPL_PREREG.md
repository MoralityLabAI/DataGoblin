# Step-0 Pretraining Replication Preregistration (`BG-STEP0-REPL-01`)

**Status:** `PAUSED_PARTIAL_N1_PUBLISHED` (stopped on user request after `2/6` full runs + `1` extra pretrain; partial report in [`STEP0_REPL_PARTIAL_RESULTS.md`](STEP0_REPL_PARTIAL_RESULTS.md); resume-ready from saved `a2 s=20270102` checkpoint)  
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

## 3. Launch & Scale Disclosure (`BG-STEP0-REPL-01`)
- **Queued execution (`run_step0_repl.py`):** Exact `14`-physical-block `SharedCoreBabyGoblin` topology (`P1(A5B5)^2Y2D1` vs `P1A5^2B5^2Y2D1`, `24` executed visits, `visit_distances == {10}` vs `{5}`, `init_max_abs_diff == 0.0` within every seed pair) scaled proportionally in width to fit local RTX 5080 queue comfortably:
  - `hidden_size = 512`, `intermediate_size = 2240` (`4.375 × d`, matching 1B ratio), `8` heads / `2` KV (`head_dim = 64`), `vocab = 49,152` tied, **`82,524,672` unique params**.
  - Corpus: `aleph-direct-A-10m-replacement-v2` (all 5 lanes, `recipe_sha256: 58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87`): `4,787` packed train seqs (`9,803,776` pos, `4,731,914` active labels, `train_ids_sha256: ec8dcf1c2e91ed0982cab836cfd4f00d543a56e0d7771423401735c61314c4f2`) + disjoint `2%` per-lane held-out `val_10m_mix` (`95` seqs, `94,056` active labels, `val_ids_sha256: b90f2c863fb034463e9dfc06d8782834430f10e43b68793e29aceec1bc6d845b`).
  - `n = 3` balanced paired seeds `[20270101, 20270102, 20270103]` (`Direct` first on odd seeds, `A2` first on even seeds); chunked CE (`chunk_tokens=512`, exact `0.00e+00` diff vs full CE), `micro_bs=2`, `grad_accum=16` (`65,536` tok/step, `149` steps), `bnb.optim.AdamW8bit`, `grad_ckpt=True`, `lr=6e-4` cosine to `6e-5`.
  - This is explicitly a **scaled-width (`82.5M` / `10M`-token) step-0 replication**, not a full `1.018B` / `100M`-token pretraining rerun.
- **VRAMorama launch:** `--vram 5500 --owner bg-step0-repl-01 --max-commit 92 --guard-power 60 --restart 3`, zero spill, queued behind existing leases.
- **Seals:** Separate confirmation (`bg_confirm_local`, GRPO) opens **only** after this step-0 decision closes.
