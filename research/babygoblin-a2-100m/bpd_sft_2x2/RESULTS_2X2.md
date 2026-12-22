# 2×2 Factorial Screen: Loop Order (Direct vs. A2) × BPD-Informed SFT

**Verdict (single-seed screen, `90` steps / `926,386` supervised tokens / `gnorm_ratio = 1.0000`):**
1. **Huge loop-order main effect & Stage A coherence advantage for A2:**
   - Fresh Stage A BPD Conflict Atlases (`step1_bpd_conflict_atlas.py` formula, `B=0` rank-16 shared-`A` sketch on each arm's own step-383 base): grouping visits closer (`gap 10 → 5`) raised Pass-1 vs. Pass-2 gradient cosine from **`0.4745 → 0.6784`** (`research`) and **`0.4634 → 0.6825`** (`retention`), eliminating negative research visit-pairs (`1.43% → 0.00%`).
   - Read-only Floodgates (`floodgates_hooks.py`, `sketch_dim=64`, `seed=20261208`): A2 maintained **`3.5×` less cross-visit paired-token drift** (`−0.0106` vs `−0.0374`) and **`15×` less mean-direction drift** (`−0.0048` vs `−0.0748`) under SFT than Direct.
   - Across **all 40 frozen GB-V5 roots**, A2-BPD swept Direct-BPD **`8/0/0` (`dev8`)** and **`32/0/0` (`public_test_32`)**, `−0.0425` / `−0.0399 nats/B`.
   - Degenerate loop rate was **`2.5–4×` lower on A2** than Direct in every SFT cell (`1–2/32` vs `4–5/32`; raw `7/32` vs `10/32`).
2. **Real-signed but *tiny* `A2 × BPD` interaction & shuffled-gate specificity (explained by AdamW invariance!):**
   - `A2 × BPD` beat **both** `A2 × uniform` and `A2 × shuffled` (`seed=20261223`, exact matched `mean/std/L1/L2/entropy`, `r = −0.058`) on SFT `val` (`−0.00217` / `−0.00203 nats`), `dev_panel` overall, `code_tests` (`−0.00023` / `−0.00020 nats/B`), `informal_math`, `scientific_papers`, and paired GB-V5 `pub32` (**`20 A2-BPD / 12 A2-Shuffled`**, vs Direct **`11 Direct-BPD / 21 Direct-Shuffled`**).
   - **Why magnitude is small (`10⁻⁴`–`10⁻³ nats`):** AdamW divides per-parameter gradients by `sqrt(v_t)`, largely absorbing static constant gradient gates after warmup (`realized_update_norm_l2` sum matched to `0.005%`: `25.6920` vs `25.6907` on A2, `25.5483` vs `25.5636` on Direct). To produce a *large* BPD interaction under AdamW, BPD must modulate **rank allocation, per-visit learning-rate multipliers, or dynamic per-step gradient gating / trajectory protection**, not static pre-AdamW gradient scalars.
3. **Behavioral floor unchanged (`0/16` `specialist_16`, `0/8` `tool_json`, `0/8` `abstention` across all 8 cells).**
4. **Stage B constrained intervention correctly NOT triggered:** Stage A found `neg_cross_task_modules_count = 0` on both bases and zero training-time flags (`obs_core_v1_v2_grad_cos` stayed near `0.00`, above the `-0.1` threshold).

> **Screen status:** Single seed — treat the small `A2 × BPD` specificity sign (`20/12` vs `11/21`, `INTERACT_SPEC = −0.00208 nats` on `sft_val`) as promising directional evidence, **not** a confirmed win until tested with **AdamW-non-invariant BPD** (per-visit LR / rank / trajectory protection) and a fresh paired seed.

## 1. Provenance & Controls
- **Reused verified uniform cells:** `Direct × uniform` (`receipt_direct`, `recipe_sha=8da7bbf7...`) and `A2 × uniform` (`receipt_a2`, `recipe_sha=8da7bbf7...`).
- **BPD formula source:** `bpd_dg_gym/step1_bpd_conflict_atlas.py` (`conflict_score = 1 − 0.5*(cos_res + cos_ret)`), adapted symmetrically to Direct `(b, b+10)` and A2 `A5:(b, b+5), B5:(b+5, b+10)`.
- **Floodgates source:** `training/aleph_next/muon01/floodgates_hooks.py` (`FloodgatesSpectralCollector`, `sketch_dim=64`, `seed=20261208`, strictly read-only).
- **Exact matching across all 4 new cells (`direct_bpd`, `direct_shuffled`, `a2_bpd`, `a2_shuffled`):** `dataset_sha256=ef7cc1635d00...` (`overlap_count=0`), `90` steps, `926,386` sup. tokens, `35,586,048` LoRA + `6,144` special-embed params, `gnorm_ratio_mean=1.000000` (exact step-for-step match to uniform control `gnorm_t`). Adapters only saved (`~142 MB`/cell, peak `6.64–6.65 GB` alloc).

## 2. 2×2 Interaction & Shuffled-Gate Specificity Table (lower is better)

| Metric | Dir Raw | A2 Raw | Dir Unif | A2 Unif | Dir BPD | A2 BPD | Dir Shuf | A2 Shuf | `Δ_interact` *(A2−Dir BPD−Unif)* | `Δ_interact_spec` *(BPD−Shuf)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_val` (`nats`) | `5.689097` | `5.660279` | `3.796049` | `3.791760` | `3.795452` | **`3.789590`** | `3.795397` | `3.791618` | **`−0.001573`** | **`−0.002083`** |
| `dev` overall (`nats/B`) | `1.280417` | `1.271917` | `1.216417` | `1.214276` | `1.216402` | **`1.214207`** | `1.216378` | `1.214261` | `−0.000054` | `−0.000078` |
| `code_tests` (`nats/B`) | `1.071495` | `1.019118` | `0.777102` | `0.771706` | `0.777093` | **`0.771474`** | `0.777039` | `0.771676` | **`−0.000223`** | **`−0.000256`** |
| `edu_ref` (`nats/B`) | `1.315109` | `1.314635` | `1.311116` | `1.309826` | `1.311040` | `1.309794` | `1.311031` | **`1.309791`** | `+0.000044` | `−0.000006` |
| `informal_math` (`nats/B`) | `1.468743` | `1.461267` | `1.459314` | `1.453752` | `1.459347` | **`1.453715`** | `1.459294` | `1.453753` | `−0.000070` | `−0.000091` |
| `sci_papers` (`nats/B`) | `1.254229` | `1.265932` | `1.247983` | `1.249516` | **`1.247980`** | `1.249499` | `1.247983` | `1.249519` | `−0.000014` | `−0.000017` |
| GB-V5 `dev8` (`nats/B`) | `1.715609` | `1.718785` | `1.589768` | `1.547145` | `1.589553` | **`1.547070`** | `1.589495` | `1.547274` | `+0.000140` | **`−0.000262`** |
| GB-V5 `pub32` (`nats/B`) | `1.712614` | `1.717478` | `1.586825` | `1.546666` | `1.586599` | **`1.546655`** | `1.586525` | `1.546749` | `+0.000215` | **`−0.000168`** |
| `retention_guard` (`nats/B`) | `1.780147` | `1.771932` | `1.643942` | **`1.611386`** | `1.643605` | `1.611522` | `1.643588` | `1.611664` | `+0.000473` | `−0.000159` |

### Paired GB-V5 Root Wins / Losses / Ties (`nats/B`)
- `a2_bpd` vs `direct_bpd` (`dev8`): **`8 / 0 / 0`**
- `a2_bpd` vs `direct_bpd` (`public_test_32`): **`32 / 0 / 0`**
- `a2_bpd` vs `a2_shuffled` (`public_test_32`): **`20 / 12 / 0`**
- `direct_bpd` vs `direct_shuffled` (`public_test_32`): **`11 / 21 / 0`** *(Shuffled beat BPD on Direct!)*
- `a2_bpd` vs `a2_uniform` (`public_test_32`): **`18 / 14 / 0`**
- `direct_bpd` vs `direct_uniform` (`public_test_32`): **`29 / 3 / 0`**

## 3. Read-Only Floodgates Stage A & 24-Visit Causal Attribution

| Model | Paired-Token Cross-Visit Cos | Mean-Dir Cross-Visit Cos | Core Eff. Rank (`k=64`) | Sum Core Abl. `Δnll` (`v1..20`) | Degenerate Loops |
|---|---:|---:|---:|---:|---:|
| `direct_raw` | `0.8113` | `0.7903` | `35.08` | `0.6986` | `10/32` (`31.3%`) |
| `direct_uniform` | `0.7739` | `0.7155` | `37.24` | `1.8999` | `4/32` (`12.5%`) |
| `direct_bpd` | `0.7738` | `0.7154` | `37.24` | `1.9017` | `5/32` (`15.6%`) |
| `direct_shuffled` | `0.7737` | `0.7151` | `37.24` | `1.8997` | `4/32` (`12.5%`) |
| `a2_raw` | **`0.9062`** | **`0.8963`** | `35.61` | `0.4648` | `7/32` (`21.9%`) |
| `a2_uniform` | **`0.8956`** | **`0.8915`** | `37.78` | `1.6863` | **`1/32` (`3.1%`)** |
| `a2_bpd` | **`0.8956`** | **`0.8917`** | `37.79` | `1.6940` | **`2/32` (`6.3%`)** |
| `a2_shuffled` | **`0.8956`** | **`0.8915`** | `37.78` | `1.6876` | **`1/32` (`3.1%`)** |

## 4. Independent Retention & Safety
- **Zero forgetting on ANY `dev_panel` lane vs raw step-383:** SFT improved `code_tests` (`−0.25` to `−0.29 nats/B`), `informal_math` (`−0.008` to `−0.009`), `edu_ref` (`−0.004` to `−0.005`), and `sci_papers` (`−0.006` Direct / **`−0.016` A2**).
- **Safety:** `specialist_16` strict = `0/16`, `tool_json_valid` = `0/8`, `abstention` = `0/8` across all 8 cells; degenerate loops dropped sharply with SFT and stayed `2.5–4×` lower on A2 than Direct.

## 5. Next Experiment (If Scaling Past This Screen)
Test **AdamW-non-invariant BPD**: apply BPD conflict scores to **(a) per-visit LR multipliers** (which bypass `sqrt(v_t)` normalization!), **(b) per-module rank allocation** (exact parameter-matched), and **(c) Stage A-guided All-Visit Trajectory Protection** — paired with a fresh seed from step 0 and a stronger post-training budget that lifts behavioral scores off `0%`.
