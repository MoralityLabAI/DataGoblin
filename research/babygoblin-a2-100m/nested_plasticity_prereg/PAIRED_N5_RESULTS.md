# 5-Seed Paired Confirmation: `Direct` vs. `A2` vs. `A2-VSI` × `{uniform_base, traj_all}`

**Status:** Complete (`30/30` cells, exit 0, `bg_confirm_local` and GRPO kept **strictly sealed**).
**Important scope disclosure:** The `5` paired seeds (`[20261223, 20261225, 20261226, 20261227, 20261228]`) vary **post-training / LoRA init and batch order** on top of **one** 100M step-383 pretrained backbone per architecture (`Direct`, `A2`, with `A2-VSI` initialized from `A2` at `d=0`). They establish post-training repeatability — **not** variance across fresh step-0 pretraining initializations.

## Bottom Line

1. **Generic all-visit trajectory protection (`traj_all`) is a unanimous `15/15` retention win with zero `em` cost:**
   - Cuts held-out pretraining `dev_panel` forgetting on **all 3 architectures across all 5 seeds** (`Direct −0.0110`, `A2 −0.0108`, `A2-VSI −0.0116 nats/B`, all `5/0`, `p ≤ 0.0016`) and `old_cleared_cooldown` (`−0.0141`, `−0.0175`, `−0.0181 nats/B`, all `5/0`, `p ≤ 4.2e−4`).
   - Exact-match cost: **`+0.0004` (literally zero)** on all 3 architectures.
   - Mechanistic bonus on `A2` / `A2-VSI`: `traj_all` **raises** cross-visit cosine (`+0.0130` / `+0.0136`, both `5/0`, `p ≤ 0.0057`) and lifts `A2` `strict_json_selection` by **`+1.87 pp` (`5/0`, `p = 0.0039`)** — whereas on `Direct` it *lowers* cross-visit cosine (`−0.0254`, `5/0`, `p = 1.8e−4`).
2. **`A2` vs. `Direct` is a real, crisp architectural trade-off — NOT uniform dominance:**
   - Under `traj_all`, **`A2` sweeps `Direct` `5/0` on:** `strict_json_selection` (**`+13.13 pp`**, `p = 0.0015`), `evidence_staleness_custody` (`+2.81 pp`, `p = 0.0086`), `dec_nll` (`−0.1040`, `p = 3.9e−4`), `pref_margin` (`+0.0574`, `p = 0.0088`), `dev_panel` (`−0.0151`, `p = 0.0025`), `ret_cd` (`−0.0085`, `p = 0.011`), `proc_fc` (`+1.41 pp`, `p = 0.021`), and `fg_cos` (`+0.1443`, `p = 1.4e−7`).
   - Under `traj_all`, **`Direct` sweeps `A2` `5/0` on `dependency_graph_reasoning` (`+6.25 pp ± 3.31 pp`, `p = 0.014`)!**
   - Net overall `em`: **`A2 +1.43 pp` (`4/0/1`, `p = 0.017`)** under both `traj_all` and `uniform` (`p = 0.024`). `BLiMP` is a practical tie (`+0.10 pp` / `−0.27 pp`).
3. **`A2-VSI` (`+40,960` RMSNorm `±d` params) is a practical tie vs. plain `A2`:**
   - `Δem = +0.22 pp` (`p = 0.14` uniform / `p = 0.35` `traj_all`), `Δdp = +0.0012` / `+0.0004`, `ΔBLiMP = +0.17 pp` (`4/0/1`, `p = 0.034` `traj_all`). Too small to justify extra interface complexity over plain `A2`.

## 1. Architecture × Arm Means ± Std (`n = 5` seeds, `schema = 1.000` on all `30/30` cells)

| Arch / Arm | `em` | `fc_acc` | `dec_nll` | `strict_json` | `dep_graph` | `dp` (n/B) | `ret_cd` (n/B) | `BLiMP` | `fg_cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct/uniform` | `0.3665±0.0103` | `0.5246±0.0107` | `1.2053±0.0128` | `0.0719±0.0324` | `0.4281±0.0631` | `1.3503±0.0052` | `1.4738±0.0047` | `0.5970±0.0052` | `0.7936±0.0072` |
| `direct/traj_all` | `0.3670±0.0072` | `0.5201±0.0146` | `1.2106±0.0103` | `0.0500±0.0204` | **`0.4656±0.0676`** | `1.3393±0.0040` | `1.4597±0.0037` | `0.5947±0.0070` | `0.7682±0.0036` |
| `a2/uniform` | `0.3808±0.0152` | `0.5259±0.0117` | **`1.1027±0.0171`** | `0.1625±0.0376` | `0.4219±0.0672` | `1.3350±0.0034` | `1.4687±0.0035` | `0.5943±0.0058` | `0.8995±0.0064` |
| `a2/traj_all` | `0.3812±0.0120` | `0.5286±0.0153` | `1.1065±0.0177` | **`0.1812±0.0360`** | `0.4031±0.0404` | **`1.3242±0.0039`** | **`1.4512±0.0026`** | `0.5957±0.0038` | **`0.9125±0.0016`** |
| `a2_vsi/uniform` | `0.3830±0.0167` | `0.5272±0.0058` | `1.1035±0.0174` | `0.1781±0.0450` | `0.4094±0.0578` | `1.3362±0.0045` | `1.4695±0.0043` | `0.5953±0.0022` | `0.8985±0.0064` |
| `a2_vsi/traj_all` | **`0.3835±0.0128`** | **`0.5357±0.0124`** | `1.1075±0.0212` | `0.1688±0.0511` | `0.4219±0.0530` | `1.3246±0.0041` | `1.4514±0.0024` | **`0.5973±0.0035`** | `0.9121±0.0016` |

*(Plain-text `dev-gb` counterfactual reversal stayed `0.000` across all `30/30` cells; `dedup = 100%` and `state_tracking = 52.3%` saturated identically.)*

## 2. Paired Contrasts (`n = 5`, Mean ± Std, W/L/T, Two-Sided Paired t-Test `p`)

| Contrast | `Δem` | `Δstrict_json` | `Δdep_graph` | `Δdec_nll` | `Δdp` (n/B) | `Δret_cd` (n/B) | `Δfg_cos` |
|---|---|---|---|---|---|---|---|
| `a2 − direct` (`uniform`) | `+0.0143±0.0090` (`4/0/1`, `p=.024`) | `+0.0906±0.0523` (`4/0/1`, `p=.018`) | `−0.0063±0.0237` (`2/2/1`, `p=.59`) | **`−0.1026`** (`0/5/0`, `p=5.7e−4`) | **`−0.0153`** (`0/5/0`, `p=.0088`) | `−0.0051` (`1/4/0`, `p=.16`) | `+0.1059` (`5/0/0`, `p=3.6e−6`) |
| `a2 − direct` (`traj_all`) | `+0.0143±0.0081` (`4/0/1`, `p=.017`) | **`+0.1313±0.0376`** (`5/0/0`, `p=.0015`) | **`−0.0625±0.0331`** (`0/5/0`, `p=.014`) | **`−0.1040`** (`0/5/0`, `p=3.9e−4`) | **`−0.0151`** (`0/5/0`, `p=.0025`) | **`−0.0085`** (`0/5/0`, `p=.011`) | `+0.1443` (`5/0/0`, `p=1.4e−7`) |
| `a2_vsi − a2` (`uniform`) | `+0.0022±0.0027` (`3/0/2`, `p=.14`) | `+0.0156±0.0191` (`3/0/2`, `p=.14`) | `−0.0125±0.0171` (`1/4/0`, `p=.18`) | `+0.0008` (`1/4/0`, `p=.74`) | `+0.0012` (`3/2/0`, `p=.37`) | `+0.0008` (`3/2/0`, `p=.34`) | `−0.0010` (`2/3/0`, `p=.24`) |
| `a2_vsi − a2` (`traj_all`) | `+0.0022±0.0047` (`3/1/1`, `p=.35`) | `−0.0125±0.0301` (`1/2/2`, `p=.41`) | `+0.0188±0.0171` (`4/0/1`, `p=.070`) | `+0.0009` (`3/2/0`, `p=.61`) | `+0.0004` (`3/2/0`, `p=.31`) | `+0.0002` (`3/2/0`, `p=.59`) | `−0.0004` (`1/4/0`, `p=.17`) |
| `traj_all − unif` (`direct`) | `+0.0004±0.0048` (`3/2/0`, `p=.85`) | `−0.0219±0.0342` (`1/4/0`, `p=.23`) | `+0.0375±0.0450` (`3/0/2`, `p=.14`) | `+0.0053` (`4/1/0`, `p=.023`) | **`−0.0110`** (`0/5/0`, `p=1.2e−4`) | **`−0.0141`** (`0/5/0`, `p=2.4e−5`) | `−0.0254` (`0/5/0`, `p=1.8e−4`) |
| `traj_all − unif` (`a2`) | `+0.0004±0.0062` (`3/2/0`, `p=.88`) | **`+0.0187±0.0070`** (`5/0/0`, `p=.0039`) | `−0.0187±0.0373` (`1/2/2`, `p=.32`) | `+0.0039` (`4/1/0`, `p=.20`) | **`−0.0108`** (`0/5/0`, `p=8.9e−5`) | **`−0.0175`** (`0/5/0`, `p=1.5e−4`) | **`+0.0130`** (`5/0/0`, `p=.0057`) |
| `traj_all − unif` (`a2_vsi`) | `+0.0004±0.0040` (`2/2/1`, `p=.81`) | `−0.0094±0.0360` (`2/3/0`, `p=.59`) | `+0.0125±0.0257` (`2/1/2`, `p=.34`) | `+0.0040` (`4/1/0`, `p=.39`) | **`−0.0116`** (`0/5/0`, `p=.0016`) | **`−0.0181`** (`0/5/0`, `p=4.2e−4`) | **`+0.0136`** (`5/0/0`, `p=.0050`) |

## 3. Recommended Next Step for Bet
- **Adopt generic all-visit trajectory protection (`traj_all`) as the default post-training regularizer** (15/15 unanimous retention win, zero `em` cost).
- **Retire `A2-VSI` as a standalone upgrade claim** (adds `40,960` params for `+0.22 pp` `em` noise).
- **Keep `Direct` vs. `A2` open until tested across fresh step-0 pretraining seeds** — specifically tracking the clean **`strict_json` (`A2 +13.1 pp`) vs. `dependency_graph` (`Direct +6.3 pp`)** architectural trade-off — and open `bg_confirm_local` / verifiable RL only after freezing one post-training recipe.
