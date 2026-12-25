# EBR-TOY-02 — Native Energy Training Qualification Report

**Date:** 2026-12-25  
**Compute Envelope:** Strictly CPU-only (`0 MiB` discrete GPU VRAM, `torch.cuda.is_initialized() == False`, `0` paid compute, `0` mature-model weight modification).  
**Boundary & Hygiene:** Prior failed qualification `Gimme/qwen_gimme_ebr_01/` remains completely closed and unmodified (`0` edits). Pinned `evalmath_preflight.py` (`MoralityLabAI/EvalMath @ bc45006d675378ab963aae42dd3270939e25e150`, `sha256 = 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`) is byte-exact unmodified.

**Primary Receipts:**
- [receipts/gradient_and_loss_verification.json](./receipts/gradient_and_loss_verification.json) — Double-precision (`float64`) inner/outer central finite-difference verification & exact parameter-count parity
- [receipts/ebr_toy02_qualification.json](./receipts/ebr_toy02_qualification.json) — Full 3-seed CPU training, unseen heldout `N = 64` evaluation, latency isolation, `2 × 2` stationarity audit, observer reliability audit, and `MAM-02` frontiers
- [receipts/evalmath/](./receipts/evalmath/) — Unmodified `evalmath_preflight.py --strict --report` dev-only pilot receipts
- [THEORY_NOTE.md](./THEORY_NOTE.md) | [VERDICT.md](./VERDICT.md) | [README.md](./README.md)

---

## 1. Executive Summary

`EBR-TOY-02` tests whether the negative findings from frozen-parent post-hoc energy refinement (`QWEN-GIMME-EBR-01`) reverse when an Energy-Based Reasoner (`arXiv:2611.08977v1`) is trained **natively from scratch** with exact second-order (`create_graph=True`) projected Riemannian Langevin descent, multi-trajectory State-Based Explorative Modeling (SXM), explicit decoy contrastive shaping, and stationarity regularization on a tiny, 100%-verifiable Stagecraft CSP (`G = 6`, `K = 3`, `729` assignments).

**Result: Native end-to-end EBR training passes 100% of mathematical gradient & manifold checks, yet FAILS every empirical superiority, calibration, and cost-frontier criterion against parameter- and step-matched non-energy controls and exact symbolic verification (`NO-GO / HOLD`, `confirmation_authorized = false`).**

1. **Exact Math Verified (`100% PASS`):** Inner energy gradients $\nabla_z E_\theta$ (`max_rel_err = 9.68e-08`), tangent orthogonality (`4.16e-17`), unit-RMS manifold invariance (`6.66e-16`), and outer unrolled `create_graph=True` SXM parameter gradients $\nabla_\theta \mathcal{L}_{\text{SXM}}$ (`max_rel_err = 3.51e-07` exhaustively across all `1,189` scalars on `d=8, T=3`; `2.38e-07` across all `28/28` production `d=16, T=4` tensors) match `float64` central finite differences to machine precision.
2. **Matched Non-Energy Recurrent CE Crushes Native EBR (`-38.5 pp` to `-34.4 pp`):** At exact parameter parity (`3,941` vs `3,957` params, `0.406%` diff) and exact step parity (`T = 4` on $\mathcal{M}$), `CTRL_matched_recurrent_ce` reaches **`65.10% ± 5.02%`** (`maj3: 43/64`; `bo8_maj: 67.71%`, `48/64`) vs **`26.56% ± 17.19%`** for `EBR_native_sxm_k1` (`-38.54 pp`, `95% CI [-46.35, -30.73]`, `p = 1.04e-11`) and **`33.33% ± 21.21%`** for `EBR_native_sxm_bo8` (`-34.38 pp` vs `rec_bo8_maj`, `p = 2.10e-07`). Iterative recurrence works dramatically (`+30.2 pp` over `CTRL_matched_feedforward_ce` at `34.90%`), proving the failure is specific to scalar-energy gradient dynamics + SXM optimization, not the task or graph encoder.
3. **Severe Autograd Wall-Clock Overhead (`3.80×` to `33.1×` Slower):** Eager `torch.autograd.grad` accounts for **`69.91%`** (`28.93` of `41.38 ms/root`) of `EBR_native_sxm_k1` CPU latency—making EBR **`3.80×` slower** than step-matched `CTRL_matched_recurrent_ce` (`10.90 ms/root`), **`4.13×` slower** in `Bo8` (`50.12` vs `12.12 ms/root`), and **`33.13×` slower** than `100%`-exact symbolic enumeration (`1.25 ms/root`).
4. **Stationarity ≠ Correctness (`76.7%` False-Consistency Attractor Rate):** Across `192` heldout trajectories (`64` roots × `3` seeds), **`89 / 116` (`76.72%`)** of `EBR_native_sxm_k1` trajectories satisfying dev-calibrated `(Stationary & Low-E)` thresholds are **WRONG** (and `94 / 127 = 74.02%` under `Bo8`, where `73.4%` of all errors hide inside low-energy stationary basins).
5. **Learned Energy Fails Observer Reliability (Corroborates `BLC-16` & `QWEN-GIMME-EBR-01`):** Raw `-E_T` AUROC is **`0.4849`** (`k1`) and **`0.3525`** (`bo8`); raw `-||∇_M E_T||` AUROC is **`0.4563`** (`k1`) and **`0.3498`** (`bo8`). Out-of-sample dev-fitted `(+energy) - base` `1 - Brier` is **negative on all 3 tested EBR variants** (`-0.00701`, `-0.00857`, `-0.00884`), and `(+energy) - (+shuffled_energy)` is negative on `k1` (`-0.00354`). Meanwhile, adding exact partial local verification `(+local_deficit)` boosts AUROC to **`0.9179`** and `1 - Brier` by **`+0.07810`** over `+energy` (`W/L = 54/10`, `p = 2.00e-08`).
6. **Non-Compensatory `MAM-02` & `EvalMath` Preflight:** `ORACLE_exact_symbolic_csp` **certified-dominates** all 9 iterative/EBR neural arms on all 3 axes simultaneously. On the neural-only frontier, **zero EBR arms** are point-nondominated (every EBR arm is point-dominated on all 3 axes by `CTRL_matched_recurrent_ce` and `CTRL_matched_recurrent_ce_bo8_maj`). All 3 dev-only `evalmath_preflight.py --strict --report` runs return `exit = 2`, `NO_POSITIVE_PILOT_SIGNAL`, `BLOCKED`, `confirmation_authorized = false`.

---

## 2. Stagecraft CSP Fixture & Mathematical Gradient Verification

### 2.1 Strictly Disjoint Stagecraft CSP Splits (`tiny_stagecraft_csp.py`)

| Split | Independent Roots | Unique (`|Y*|=1`) | Multi (`2<=|Y*|<=6`) | Mean Solutions | Min / Mean Decoys (`V_C=0, Phi=0`) | Exact Solve Latency (`ms/root`) | Disjoint Seed Band |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `256` | `128` | `128` | `2.25` | `2 / 10.21` | `0.50–1.85` | `[100000, 100754]` |
| `dev` | `64` | `32` | `32` | `2.25` | `2 / 9.63` | `0.45–0.75` | `[200001, 200219]` |
| `heldout` | `64` | `32` | `32` | `2.20` | `2 / 10.13` | `1.25` mean (`0.65` med) | `[300000, 300154]` |

- `384 / 384` canonical constraint SHA-256 fingerprints are strictly unique (`all_splits_fingerprint_disjoint = true`).

### 2.2 Double-Precision (`float64`) Finite-Difference & Parameter-Parity Verification

| Check (`verify_ebr_gradients.py`, `h = 1e-5`, CPU `float64`) | Scope | Measured Metric | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| Inner energy gradient $\nabla_z E_\theta(z; x)$ | All `192` coordinates (`B=2, G=6, d=16`) | `max_abs = 5.33e-11`, `L2_rel = 7.78e-10`, **`max_rel = 9.68e-08`** | `< 1e-6` | **PASS** |
| Tangent orthogonality $\|\langle \nabla_{\mathcal{M}} E, z \rangle\|$ | Production `d=16` model | **`4.16e-17`** | `< 1e-12` | **PASS** |
| Unit-RMS manifold invariance $\|\mathrm{RMS}(\Pi_{\mathcal{M}}(z)) - 1\|$ | Pre- and post-`T=4` noisy Langevin descent | **`6.66e-16`** | `< 1e-12` | **PASS** |
| Small-step directional Lyapunov descent | `alpha = 1e-5`, zero noise | `100%` decreased, first-order match verified | `True` | **PASS** |
| Outer $\nabla_\theta \mathcal{L}_{\text{SXM}}$ (exhaustive `d=8, T=3`) | **All `1,189` scalar params** (`28/28` tensors) | `max_abs = 6.58e-11`, `L2_rel = 1.45e-07`, **`max_rel = 3.51e-07`** | `< 1e-5` | **PASS** |
| Outer $\nabla_\theta \mathcal{L}_{\text{SXM}}$ (production `d=16, T=4`) | **All `28/28` tensors** (8 coords/tensor) | `max_abs = 5.83e-11`, `L2_rel = 3.04e-08`, **`max_rel = 2.38e-07`** | `< 1e-5` | **PASS** |
| Parameter-count parity (`EBR` vs controls) | `EBR=3,941`, `NoSXM=3,941`, `Rec=3,957`, `FF=3,940` | **`max_rel_diff = 0.406%`** (`+16` / `-1` params) | `<= 3.0%` | **PASS** |

---

## 3. Audit A — Heldout Accuracy, Multi-Solution Coverage & Isolated Autograd Cost

All 4 neural architectures were trained from scratch on `N_train = 256` for `32` epochs (`AdamW`, `lr = 8e-3`, cosine decay, `bs = 32`) across 3 seeds (`42, 137, 2026`), checkpoint-selected strictly on `N_dev = 64`, and evaluated **once** on unseen `N_heldout = 64` (total run `221.71s` CPU, `0 MiB` GPU VRAM).

### 3.1 Heldout Performance, Decoy Traps & Wall-Clock Cost (`N = 64`, 3 Seeds)

| Arm | Exact Solve (3s Mean ± Std) | Per-Seed `k/64` (`42, 137, 2026`) | `maj3` Binary `k/64` | Unique / Multi (`32/32`) | Local Sat (`V_C=0`) | Decoy Overall / `Decoy \| Wrong` | CPU Latency (`ms/root`) | Cold Train (`s/seed`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ORACLE_exact_symbolic_csp`** | **`100.00% ± 0.00%`** | `64, 64, 64` | **`64/64`** | `100.0% / 100.0%` | `100.00%` | `0.00% / 0.0%` | **`1.249`** (`0.654` med) | `0.0s` |
| **`CTRL_matched_recurrent_ce_bo8_maj`** | **`67.71% ± 3.25%`** | `44, 45, 41` | **`48/64`** | `69.8% / 65.6%` | `77.08%` | `9.38% / 28.6%` | `12.125` | `9.3s` |
| **`CTRL_matched_recurrent_ce`** | **`65.10% ± 5.02%`** | `44, 38, 43` | **`43/64`** | `68.8% / 61.5%` | `75.52%` | `10.42% / 29.5%` | `10.900` | `9.3s` |
| `EBR_no_sxm_single_traj_bo8` | `42.19% ± 7.81%` | `32, 27, 22` | `24/64` | `44.8% / 39.6%` | `57.29%` | `15.10% / 26.8%` | `50.116` | `19.5s` |
| `EBR_no_sxm_single_traj_k1` | `39.58% ± 3.93%` | `28, 25, 23` | `22/64` | `47.9% / 31.2%` | `55.73%` | `16.15% / 26.9%` | `41.377` | `19.5s` |
| `CTRL_matched_feedforward_ce` | `34.90% ± 3.25%` | `24, 20, 23` | `19/64` | `39.6% / 30.2%` | `53.65%` | `18.75% / 28.8%` | **`2.576`** | `3.3s` |
| **`EBR_native_sxm_bo8`** | `33.33% ± 21.21%` | `13, 14, 37` | `16/64` | `38.5% / 28.1%` | `50.52%` | `17.19% / 25.8%` | `50.116` | `28.1s` |
| `CTRL_shuffled_energy_stop` | `28.12% ± 14.06%` | `18, 9, 27` | `15/64` | `28.1% / 28.1%` | `44.27%` | `16.15% / 23.5%` | `50.116` | `28.1s` |
| `CTRL_random_best_of_k` | `28.12% ± 14.32%` | `16, 10, 28` | `18/64` | `29.2% / 27.1%` | `44.27%` | `16.15% / 22.3%` | `50.116` | `28.1s` |
| **`EBR_native_sxm_k1`** | `26.56% ± 17.19%` | `17, 6, 28` | `17/64` | `30.2% / 22.9%` | `41.67%` | `15.10% / 20.7%` | `41.377` | `28.1s` |
| `EBR_native_sxm_adaptive` | `25.52% ± 16.41%` | `16, 6, 27` | `16/64` | `29.2% / 21.9%` | `39.58%` | `14.06% / 18.7%` | `41.482` | `28.1s` |

### 3.2 Head-to-Head Paired Contrasts (`N = 64` Independent Heldout Roots)

| Contrast | 3-Seed Mean Diff (`95% CI`) | W / L / T | Sign `p` (Holm `p`) | `maj3` Binary Diff (`95% CI`) | `maj3` Sign `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `EBR_native_sxm_k1 − CTRL_matched_recurrent_ce` | **`-38.54 pp`** (`[-46.35, -30.73]`) | `3 / 49 / 12` | `1.04e-11` (`9.38e-11`) | **`-40.62 pp`** (`[-54.69, -26.56]`) | `8.68e-07` |
| `EBR_native_sxm_bo8 − CTRL_matched_recurrent_ce_bo8_maj` | **`-34.38 pp`** (`[-44.27, -23.96]`) | `7 / 43 / 14` | `2.10e-07` (`1.47e-06`) | **`-50.00 pp`** (`[-64.06, -35.94]`) | `1.94e-08` |
| `EBR_native_sxm_k1 − CTRL_matched_feedforward_ce` | `-8.33 pp` (`[-17.19, +0.00]`) | `14 / 22 / 28` | `0.243` (`0.486`) | `-3.12 pp` (`[-17.19, +10.94]`) | `0.824` |
| `EBR_native_sxm_k1 − EBR_no_sxm_single_traj_k1` | **`-13.02 pp`** (`[-20.31, -5.73]`) | `8 / 28 / 28` | `0.0012` (`0.0072`) | `-7.81 pp` (`[-18.75, +3.12]`) | `0.267` |
| `EBR_native_sxm_bo8 − CTRL_shuffled_energy_stop` | `+5.21 pp` (`[-0.00, +10.42]`) | `18 / 9 / 37` | `0.122` (`0.366`) | `+1.56 pp` (`[-9.38, +12.50]`) | `1.000` |
| `EBR_native_sxm_bo8 − CTRL_random_best_of_k` | `+5.21 pp` (`[-1.56, +11.46]`) | `22 / 11 / 31` | `0.080` (`0.321`) | `-3.12 pp` (`[-14.06, +7.81]`) | `0.791` |
| `EBR_native_sxm_bo8 − EBR_native_sxm_k1` | `+6.77 pp` (`[+0.00, +13.54]`) | `24 / 11 / 29` | `0.041` (`0.205`) | `-1.56 pp` (`[-10.94, +7.81]`) | `1.000` |
| `EBR_native_sxm_adaptive − EBR_native_sxm_k1` | `-1.04 pp` (`[-3.12, +1.04]`) | `1 / 3 / 60` | `0.625` (`0.625`) | `-1.56 pp` (`[-4.69, +0.00]`) | `1.000` |
| `ORACLE_exact_symbolic_csp − EBR_native_sxm_bo8` | **`+66.67 pp`** (`[+59.38, +73.96]`) | `60 / 0 / 4` | `1.74e-18` (`1.74e-17`) | **`+75.00 pp`** (`[+64.06, +85.94]`) | `7.11e-15` |

### 3.3 Multi-Solution Mode Coverage (`N = 32` Multi-Solution Heldout Roots, `K = 8` Trajectories)

| Model | `Pass@8` (All `64`) | Multi-Solution Mode Coverage | Mean Distinct Valid Modes / Root | Rate Discovering `>= 2` Modes |
| :--- | :---: | :---: | :---: | :---: |
| **`ORACLE_exact_symbolic_csp`** | `100.00%` | **`100.00%`** | `3.406` | `100.00%` |
| **`CTRL_matched_recurrent_ce`** | **`82.29%`** | **`35.62%`** | **`1.010`** | `18.75%` |
| `EBR_native_sxm` | `59.38%` | `25.42%` | `0.792` | **`19.79%`** |
| `EBR_no_sxm_single_traj` | `61.98%` | `25.14%` | `0.760` | `15.62%` |

*(Nuance banked honestly: `EBR_native_sxm` has a marginal `+1.04 pp` edge over `CTRL_matched_recurrent_ce` on discovering `>= 2` distinct modes [`19.8%` vs `18.8%`] and `+4.17 pp` over `EBR_no_sxm`, yet trails `CTRL_matched_recurrent_ce` substantially on overall mode coverage [`25.4%` vs `35.6%`] and `Pass@8` [`59.4%` vs `82.3%`].)*

### 3.4 Isolated CPU Inference Latency Breakdown (`B = 1`, Heldout `N = 64`)

- `EBR_native_sxm_k1` full descent: **`41.377 ms/root`** (`37.179 ms` median).
- `EBR_native_sxm_fwd_only_no_autograd` (same `T + 1 = 5` energy forward passes with `torch.no_grad()`): **`12.451 ms/root`** (`8.857 ms` median).
- **Isolated eager `torch.autograd.grad` ($\nabla_z E$) overhead:** **`28.926 ms/root` = `69.91%`** of total `EBR_native_sxm_k1` latency!
- Exact wall-clock multipliers: `EBR_k1 / CTRL_matched_recurrent_ce = 3.80×`, `EBR_bo8 / CTRL_matched_recurrent_ce_bo8_maj = 4.13×`, `EBR_k1 / CTRL_matched_feedforward_ce = 16.06×`, `EBR_k1 / ORACLE_exact_symbolic_csp = 33.13×`.

---

## 4. Audit B — Correctness vs. Stationarity `2 × 2` Audit (False-Consistency Attractors)

Thresholds $\tau$ (on $\|\nabla_{\mathcal{M}} E_\theta(z_T; x)\|$) and $\eta$ (on $E_\theta(z_T; x)$) were calibrated **strictly on `N_dev = 64` solved trajectories** per seed (zero heldout refit) and evaluated across all `192` unseen heldout trajectories (`64` roots × `3` seeds).

| Arm & Dev Threshold | `Stationary & Solved` | **`Stationary & Wrong` [False-Consistency Attractor]** | `Non-Stat & Solved` | `Non-Stat & Wrong` | **`P(Wrong \| Stationary)`** | **`P(Wrong \| Stat & Low-E)`** | **`P(Stat & Low-E \| Wrong)`** | Decoy Share of `Stat & Low-E & Wrong` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EBR_native_sxm_k1` (`q75`)** | `31` | **`97`** (`20` decoys) | `20` | `44` | **`75.78%`** | **`76.72%`** (`89/116`) | **`63.12%`** (`89/141`) | `22.47%` (`20/89`) |
| **`EBR_native_sxm_k1` (`q50` strict)** | `29` | **`83`** (`18` decoys) | `22` | `58` | **`74.11%`** | **`76.53%`** (`75/98`) | `53.19%` (`75/141`) | `24.00%` (`18/75`) |
| **`EBR_native_sxm_bo8` (`q75`)** | `42` | **`104`** (`26` decoys) | `22` | `24` | **`71.23%`** | **`74.02%`** (`94/127`) | **`73.44%`** (`94/128`) | `23.40%` (`22/94`) |
| `EBR_no_sxm_single_traj_k1` (`q75`) | `58` | **`91`** (`23` decoys) | `18` | `25` | `61.07%` | `58.88%` (`63/107`) | `54.31%` (`63/116`) | `23.81%` (`15/63`) |

**Key Audit Finding:** Even with native contrastive decoy shaping and stationarity regularization, **three out of every four** trajectories reaching the dev-calibrated `(Stationary & Low-E)` basin on unseen Stagecraft worlds are **wrong** (`76.7%` on `k1`, `76.5%` under strict `q50`, `74.0%` on `bo8`), and `argmin_k E` (`bo8`) pushes **`73.4%`** of all errors into low-energy stationary attractors!

---

## 5. Audit C — Observer Reliability Audit (Dev-Fitted Probes, Zero Refit on Heldout `N = 64`)

L2-regularized logistic probes (`base`, `base + energy`, `base + shuffled_energy`, `base + local_deficit`) were standardized and fitted **strictly on `N_dev = 64`** and evaluated out-of-sample on unseen `N_heldout = 64`.

### 5.1 Out-of-Sample Calibration, Discrimination & Selective Risk (3-Seed Mean)

| Arm | Observer / Raw Signal | AUROC | Brier | `1 − Brier` | 10-Bin ECE | Risk @ `50%` | Risk @ `60%` | Risk @ `70%` | Risk @ `80%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EBR_native_sxm_k1`** | Raw `-E_T` / Raw `-‖∇_M E_T‖` | `0.4849` / `0.4563` | — | — | — | — | — | — | — |
| | Raw `top1_prob` / Raw `1 − V_C` | `0.6891` / **`0.8966`** | — | — | — | — | — | — | — |
| | `base` | `0.6289` | `0.17327` | `0.82673` | `0.1308` | `0.646` | `0.667` | `0.667` | `0.699` |
| | **`base + energy`** | `0.6410` | `0.18028` | **`0.81972`** | `0.1263` | `0.635` | `0.658` | `0.659` | `0.692` |
| | `base + shuffled_energy` | `0.6470` | `0.17674` | `0.82326` | `0.1136` | `0.625` | `0.658` | `0.681` | `0.705` |
| | **`base + local_deficit` ($V_C$)** | **`0.9179`** | **`0.10218`** | **`0.89782`** | **`0.0959`** | **`0.510`** | **`0.564`** | **`0.622`** | **`0.673`** |
| **`EBR_native_sxm_bo8`** | Raw `-E_T` / Raw `-‖∇_M E_T‖` | **`0.3525`** / **`0.3498`** | — | — | — | — | — | — | — |
| | `base` | `0.6018` | `0.19488` | `0.80512` | `0.1249` | `0.615` | `0.607` | `0.622` | `0.641` |
| | **`base + energy`** | `0.5344` | `0.20345` | **`0.79655`** | `0.1327` | `0.635` | `0.624` | `0.652` | `0.654` |
| | `base + shuffled_energy` | `0.5488` | `0.20860` | `0.79140` | `0.1687` | `0.656` | `0.624` | `0.637` | `0.673` |
| | **`base + local_deficit` ($V_C$)** | **`0.8855`** | **`0.12746`** | **`0.87254`** | `0.1399` | **`0.438`** | **`0.479`** | **`0.526`** | **`0.590`** |
| `EBR_no_sxm_k1` | Raw `-E_T` / Raw `-‖∇_M E_T‖` | `0.5028` / `0.4617` | — | — | — | — | — | — | — |
| | `base` / `+energy` / `+local_deficit` | `0.752` / `0.739` / **`0.919`** | — | `0.799` / `0.790` / **`0.876`** | — | `0.396` / `0.458` / **`0.281`** | — | — | — |

### 5.2 Paired Out-of-Sample Observer Contrasts (`1 − Brier` on `N = 64` Heldout Roots)

| Arm | Contrast | Mean Diff | Paired 95% Bootstrap CI | W / L / T | Exact Sign `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `EBR_native_sxm_k1` | `(+energy) − base` | **`-0.00701`** | `[-0.01711, +0.00318]` | `27 / 37 / 0` | `0.2604` |
| `EBR_native_sxm_k1` | `(+energy) − (+shuffled_energy)` | **`-0.00354`** | `[-0.02069, +0.01386]` | `28 / 36 / 0` | `0.3817` |
| `EBR_native_sxm_k1` | `(+local_deficit) − base` | **`+0.07109`** | `[+0.04933, +0.09244]` | `53 / 11 / 0` | **`1.01e-07`** |
| `EBR_native_sxm_k1` | `(+local_deficit) − (+energy)` | **`+0.07810`** | `[+0.05575, +0.10125]` | `54 / 10 / 0` | **`2.00e-08`** |
| `EBR_native_sxm_bo8` | `(+energy) − base` | **`-0.00857`** | `[-0.01819, +0.00084]` | `32 / 32 / 0` | `1.0000` |
| `EBR_native_sxm_bo8` | `(+energy) − (+shuffled_energy)` | `+0.00515` | `[-0.00771, +0.01774]` | `38 / 26 / 0` | `0.1686` |
| `EBR_native_sxm_bo8` | `(+local_deficit) − (+energy)` | **`+0.07598`** | `[+0.05419, +0.09765]` | `53 / 11 / 0` | **`1.01e-07`** |
| `EBR_no_sxm_k1` | `(+energy) − base` | **`-0.00884`** | `[-0.01902, +0.00107]` | `27 / 37 / 0` | `0.2604` |
| `EBR_no_sxm_k1` | `(+local_deficit) − (+energy)` | **`+0.08587`** | `[+0.06296, +0.10840]` | `57 / 7 / 0` | **`7.64e-11`** |

---

## 6. Audit D — Non-Compensatory `MAM-02` Frontier & Unmodified `EvalMath` Preflight

### 6.1 `MAM-02` 3D Upward-Oriented Frontier (`F = [Verified Solve Rate, 1 − FC Error, −Cost ms]`)

- Exact algebraic witness (`mam02_frontier.verify_mam02_rational_witness()`): **`exact_rational_witness_verified = true`**.
- **Full Frontier (Including `ORACLE_exact_symbolic_csp`):**
  - Point global frontier: **`['ORACLE_exact_symbolic_csp']`** ONLY (`100.0%`, `100.0%`, `-1.249 ms`).
  - Finite-sample certified dominance (`alpha = 0.05` Bonferroni across all 3 axes): `ORACLE_exact_symbolic_csp` **`CERTIFIED_DOMINATES`** all 9 iterative/EBR neural arms simultaneously (`ORACLE vs EBR_native_sxm_bo8`: simultaneous 95% CIs `[+57.81, +75.00] pp`, `[+10.42, +25.00] pp`, `[+41.34, +57.16] ms`). Only `CTRL_matched_feedforward_ce` remains `UNRESOLVED` on the latency axis (`CI [-0.10, +3.47] ms`) despite being strictly dominated in point estimates on all 3 axes.
- **Neural-Only Frontier (Excluding `ORACLE_exact_symbolic_csp`):**
  - Point global frontier (**ZERO EBR arms**): **`['CTRL_matched_feedforward_ce', 'CTRL_matched_recurrent_ce', 'CTRL_matched_recurrent_ce_bo8_maj']`**.
  - Every EBR arm (`EBR_native_sxm_*`, `EBR_no_sxm_*`) is **strictly point-dominated on all 3 axes simultaneously** by both `CTRL_matched_recurrent_ce` and `CTRL_matched_recurrent_ce_bo8_maj` (e.g., `CTRL_matched_recurrent_ce_bo8_maj − EBR_native_sxm_bo8`: mean `(+34.38 pp, +7.81 pp, +37.99 ms)`, simultaneous 95% CIs `[+21.88, +46.35] pp`, `[-0.52, +16.15] pp`, `[+30.63, +46.39] ms` — honestly left `UNRESOLVED` under MAM-02's strict finite-sample rule only because the 99.17% per-coordinate lower bound on `1 − FC` touches `-0.52 pp`).

### 6.2 Unmodified `evalmath_preflight.py --strict --report` (`bc45006d...`) Dev-Only Receipts

| Dev Pilot Contrast (`N_dev = 64`, `heldout_sealed = false`) | Mean Pilot Effect | Sham Floor (`95%/95%`) | Strict Exit | Verdict | Statistical Gate | `confirmation_authorized` |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| `ebr_sxm_k1_vs_recurrent_ce_dev` | `-0.4115` | `0.6667` | **`2`** | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** | **`false`** |
| `ebr_sxm_bo8_vs_recurrent_bo8_dev` | `-0.4375` | `0.6667` | **`2`** | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** | **`false`** |
| `observer_energy_vs_base_dev` (`1−Brier` OOF) | `-0.0072` | `0.1580` | **`2`** | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** | **`false`** |

---

## 7. Banked Negative Findings (Preserved Verbatim)

1. **Native end-to-end SXM energy training does NOT rescue EBR against matched non-energy recurrence:** Under exact parameter parity (`0.41%`) and step parity (`T = 4`), `CTRL_matched_recurrent_ce` outperforms `EBR_native_sxm_k1` by **`+38.54 pp`** (`p = 1.04e-11`) and `EBR_native_sxm_bo8` by **`+31.77 pp`** (`+34.38 pp` with `bo8_maj`, `p = 2.10e-07`), while running **`3.80×–4.13×` faster** at inference and **`3.01×` faster** during training.
2. **SXM multi-objective second-order training introduced high cross-seed variance (`±17.2%` to `±21.2%`) and underperformed bare single-trajectory CE EBR (`-13.02 pp`, `p = 0.0012`):** Under the matched 32-epoch budget, simultaneous contrastive margin, stationarity, and frame losses interfered with unrolled `create_graph=True` convergence on seeds `42` and `137` (`17/64`, `6/64`), whereas seed `2026` reached `28/64` (`k1`) and `37/64` (`bo8`).
3. **Eager autograd `∇_z E` dominates runtime (`69.91%` of `EBR_native_sxm_k1` latency):** Even on a `3,941`-parameter CPU model, inner differentiation costs `28.93 ms/root` vs `12.45 ms/root` for pure forward passes, putting EBR `33.1×` behind exact symbolic CSP enumeration (`1.25 ms/root`).
4. **Adaptive gradient-norm stopping failed to save compute or improve accuracy:** Dev-calibrated `EBR_native_sxm_adaptive` dropped accuracy by `-1.04 pp` while keeping latency unchanged (`41.48` vs `41.38 ms/root`) because most trajectories did not trigger early stopping before step `T = 4`.
5. **Stationarity and low energy remain severely vulnerable to false-consistency wrong attractors (`74.0%–76.7%` error conditional on `Stationary & Low-E`), and `+energy` fails as a reliability observer (`-0.0070` to `-0.0088` `1−Brier` vs `base`):** Direct corroboration of `BLC-16` and `QWEN-GIMME-EBR-01` under native end-to-end energy training, while exact partial symbolic checking (`+local_deficit`) delivers massive verified observer gains (`+0.071` to `+0.086` `1−Brier`, `p <= 1e-7`).
