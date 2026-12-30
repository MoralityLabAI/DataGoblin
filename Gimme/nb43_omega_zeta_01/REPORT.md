# NB43-OMEGA-ZETA-01: Applying TGR-OMEGA-13 & DG-OMEGA-13 Finite $\Omega$–$\zeta$ Scheduling to Nanbeige4.3 EBR

**Study ID:** `NB43-OMEGA-ZETA-01`  
**Status:** Complete (Seed 42, matched 4-wave `300k`-token-exposure BF16 pilot on local RTX 5080, `$0.00` paid compute)  
**Pinned Base Checkpoint:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (frozen BF16; zero backbone weight updates)  
**Pinned Parent Graft & Baseline:** `MoralityLabAI/DataGoblin` PR [#386](https://github.com/MoralityLabAI/DataGoblin/pull/386) (`04b8de14dc5a3f8a861dcc84cfe8ca61941aa452`, `NB43-OMEGA-01`) & PR [#383](https://github.com/MoralityLabAI/DataGoblin/pull/383) (`3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22`); warm-started from pinned `arm2b_ebr_lm_only_seed42.pt` (`2,510,979` params, `SHA-256 602bb7f2...`), **CE-only, zero architectural surgery**  
**Pinned Upstream TGR Omega/Zeta Sources (`patrickdugan/TranscendgramReals`, branch `codex/dg-omega-13`):**
- `TGR-OMEGA-01..12` verified bank: `a91e65f0f2e017a5196d2a068734159d4a43986e`
- `TGR-OMEGA-13` finite $\Omega$–$\zeta$ controller & proofs: `903b1175fd553580ff6a0a68bf268f4d58357a49` · docs/handoff `c53832c82af423c25d460181ba5d585c01676d54`
- `DG-OMEGA-13` frozen deficit-aware multi-wave tranche: `ef62882bc4e02f4e8a62c66378e744f2083ef0c2`  
**Hardware & Bounded GPU Lease:** Single local NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB) via `vramorama` (`lease 21ccca1c`, `--vram 10GiB`, peak `9,088.9 MiB` allocated / `9,610.0 MiB` reserved, `0` host-RAM spill, `11,563.36 s` total across all 3 arms, `$0.00` cloud spend).  
**Sealed Custody:** `test_reserved_accessed: false`; `0` pairwise root overlaps across `train`, `cal`, `eval`, and all 4 online dev panels (`dev_w0..dev_w3`, `120` fresh dev roots); `0` leakage of the 4 strictly zero-shot OOD constitution rules into `train`, `cal`, or `dev_w0..w3`.

---

## 1. Executive Summary

`TGR-OMEGA-13/REPORT.md` cited our `NB43-OMEGA-01` report (`04b8de14`) and left two concrete open scientific questions untested on a real neural model:
1. **Does the `10^-13` framing collapse of $\operatorname{TV}(\Omega, \zeta)$ replicate on DataGoblin's executable corpus — and what happens when the 34-bit framing header is stripped?**
2. **At matched training token-exposures (`~300k` tokens, `40%` replay), does `TGR-OMEGA-13`'s multi-wave deficit-aware $\Omega$–$\zeta$ scheduling (`frozen_deficit_omega_zeta` / `DG-OMEGA-13` and online `sequential_adaptive_omega_zeta`) outperform static normalized-$\Omega$ — and does live paired development feedback (`dev_w1..w3`) beat the simpler frozen deficit order without regressions?**

We ported `TGR-OMEGA-13` / `DG-OMEGA-13` verbatim into DataGoblin's executable curation/etiquette/constitution harness (exact rational `Fraction` arithmetic, 96-bit outward $\zeta/\Omega$ enclosures, `robust_rank = min(rank_Ω, rank_ζ)`, Laplace-smoothed deficits $d_s = (n_s - p_s + 1)/(n_s + 2)$, exact `0`-token integer bitset knapsack closure on all 4 waves, per-wave skill floors, and cryptographic lineage-chained `dev` updates) and evaluated three matched 4-wave arms (`4 × 75,000 = 300,000` token-exposures, `120,000` replay = `40.00%`, `0` item repeats across all 4 waves) under a bounded local RTX 5080 lease alongside all 5 pinned `NB43-OMEGA-01` reference arms.

### Headline Verdict: **Clear Multi-Wave Improvement & Pareto Split (NOT Unilateral Dominance)**

- **All three 4-wave `TGR-OMEGA-13` arms beat `NB43-OMEGA-01`'s static 1-slate × 3-epoch `ebr_post_normalized_omega` on held-out compound transfer (`30.25%–32.73%` vs. `29.91%`), held-out compound CE (`0.156–0.162` vs. `0.1825`), AND base retention KL (`0.0175–0.0204` vs. `0.0210`).**
- **Online `ebr_tgr13_sequential_adaptive` is the FIRST EBR arm to decisively beat frozen `ref_mlp_pr383` on compound macro (`32.73%` vs. `31.09%`, `+1.64 pp`):**
  - Beats `frozen_deficit` by **`+2.48 pp`** (`32.73%` vs. `30.25%`), `static_omega_4w` by **`+2.06 pp`** (`30.67%`), `NB43-OMEGA-01` by **`+2.82 pp`** (`29.91%`), `primitive_only` by **`+5.03 pp`** (`27.70%`), and `ref_ebr_pr383` by **`+9.58 pp`** (`23.15%`).
  - **Mechanism:** Online `dev_w1..w3` adaptation (`dev` pass rate surged `33.3% → 26.7% → 66.7% → 63.3%`) dynamically reallocated discretionary tokens away from rapidly solved `task_con_prim` (`13,332 → 5,042`) into stubborn `task_con_comp` (`8,362 → 16,822`) and `replay_constitution` (`11,614 → 15,004`). This produced a **`+0.0910` breakthrough on `curation_compound_index` (`0.3319` vs. `0.2409`)** driven by OOD conflict closed-loop rollouts (`90.0%` valid subsets at `0.5894` goal coverage, `+46.5%` relative coverage over `frozen_deficit` and `+67.9%` over `NB43-OMEGA-01`), **cut constitutional compound `false_accept` to an all-time post-trained low of `6.67%`** (`0.0%` on `compound_seen` & `unfamiliar_combo`; `20.0%` on zero-shot OOD rules, down from `65.0%` in `primitive_only` and `50.0%` in `frozen_deficit`), and achieved the **lowest base KL drift of any post-trained arm (`0.01748`, `-34.1%` below frozen `ref_mlp_pr383`)**.
- **Candid Trade-Off — `ebr_tgr13_frozen_deficit` (`DG-OMEGA-13`) dominates Rewrite Invariance, Primitive Macro, and Compound Etiquette:**
  - **`ebr_tgr13_frozen_deficit`** set new all-time highs on **Primitive Macro (`79.45%`)**, **Compound Etiquette (`46.67%` — first arm ever to break `0.0%` on `EVALUATION_ONLY` at `6.25%`, plus `100.0%` on `SEALED_EVALUATION`)**, and **Rewrite Invariance (`83.33%` agreement / `61.11%` joint exact)** while matching best etiquette safety (`5.00%` mean FA).
  - By contrast, **`ebr_tgr13_sequential_adaptive`** suffered a sharp **`-19.44 pp` rewrite-agreement regression (`63.89%` vs. `83.33%`, joint exact `44.44%` vs. `61.11%`)** because `dev_w1..w3` monitored task pass rates without a rewrite-consistency panel.
- **Confirmed Framing-Collapse & Degeneracy Diagnosis (`TGR-OMEGA-13 §1`):**
  - Framed (`2b + 32b + zlib_9`) exact rational `TV(Ω, ζ) = 6.256 × 10⁻¹⁸` (`38/7,503` equal-length tie flips).
  - Payload-leading (`raw deflate + HDLC bit-stuffing`, provably prefix-free, stripping the 34-bit frame header + 16-bit zlib header) raised `TV(Ω, ζ)` by `1.88 × 10⁶×` to `1.176 × 10⁻¹¹`, yet remained negligible relative to the universal $3 - 2\sqrt{2} \approx 0.17157$ supremum because the two shortest classes (`replay:con:clean` and `con:clean`, tied at `731` payload-leading bits, `25` bits shorter than the 3rd class) capture `~99.99999%` (`50.0% + 50.0%`) of untempered dyadic mass with identical leading RFC-1951 deflate headers — directly replicating `TGR-OMEGA-13`'s Distillfall finding (`99.726%` concentration, `TV 1.273 × 10⁻¹³`) and confirming why `TGR-OMEGA-13`'s bounded `robust_rank` + Laplace deficits + skill floors are necessary.

---

## 2. Unified Eight-Arm Scoreboard (`NB43-OMEGA-01` Pinned Refs + `NB43-OMEGA-ZETA-01` 4-Wave Arms)

All 8 arms use frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` (`BF16`, `seed=42`) and the **exact same `291`-item held-out evaluation suite, `36`-pair rewrite suite, `40`-item retention canary, and `24`-item `disable_gate` ablation**:

| Arm | Source / Policy | Train Tok Exposures (`rep%`) | Prim Macro | Comp Macro | CUR Comp Idx | ETQ Comp Exact | CON Comp Exact | RW Agree / Joint | ETQ FA (Mean / Strict Comp) | CON Comp FA | Canary Acc (40) | `KL` vs Base | `KL` vs `ref_ebr` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` | PR #386 frozen base (`0` params) | `0` | `13.33%` | `7.67%` | `0.2301` | `0.00%` | `0.00%` | `25.0%` / `8.3%` | `30.8%` / `40.0%` | `0.00%` | `90.0%` | `0.00000` | `0.00000` |
| `ref_mlp_pr383` | PR #383 frozen MLP (`2.51M`) | frozen ref | `66.67%` | `31.09%` | `0.2659` | `45.00%` | `21.67%` | `63.9%` / `27.8%` | `10.0%` / `20.0%` | `0.00%` | `87.5%` | `0.02654` | `—` |
| `ref_ebr_pr383` | PR #383 frozen EBR (`2.51M`) | frozen ref | `55.37%` | `23.15%` | `0.2613` | `38.33%` | `5.00%` | `58.3%` / `36.1%` | `9.2%` / `20.0%` | `0.00%` | `87.5%` | `0.01539` | `0.00000` |
| `ebr_post_primitive_only` | PR #386 1-slate × 3 ep | `295,623` (`40.2%`) | `73.33%` | `27.70%` | `0.2310` | `41.67%` | `18.33%` | `80.6%` / `58.3%` | `9.2%` / `20.0%` | `25.00%` | **`90.0%`** | `0.01781` | `0.00115` |
| `ebr_post_normalized_omega` | PR #386 1-slate × 3 ep | `295,512` (`39.4%`) | `78.15%` | `29.91%` | `0.2305` | `45.00%` | `21.67%` | **`83.3%`** / `58.3%` | **`5.0%`** / `20.0%` | `11.67%` | **`90.0%`** | `0.02099` | `0.00173` |
| `ebr_tgr13_static_omega_4w` | **NEW** 4w static $\Omega$ (`270` uniq) | `300,000` (`40.0%`) | `77.41%` | `30.67%` | `0.2535` | `43.33%` | **`23.33%`** | `75.0%` / `52.8%` | `5.8%` / `20.0%` | `10.00%` | `87.5%` | `0.01797` | `0.00130` |
| `ebr_tgr13_frozen_deficit` | **NEW** 4w `DG-OMEGA-13` (`280` uniq) | `300,000` (`40.0%`) | **`79.45%`** | `30.25%` | `0.2409` | **`46.67%`** | `20.00%` | **`83.3%`** / **`61.1%`** | **`5.0%`** / `20.0%` | `16.67%` | `87.5%` | `0.02043` | `0.00300` |
| **`ebr_tgr13_sequential_adaptive`** | **NEW** 4w `TGR-OMEGA-13` (`270` uniq) | `300,000` (`40.0%`) | `77.59%` | **`32.73%`** | **`0.3319`** | `45.00%` | `20.00%` | `63.9%` / `44.4%` | `5.8%` / `20.0%` | **`6.67%`** | `87.5%` | **`0.01748`** | `0.00148` |

**Counterfactual `disable_gate` ablation (`24` held-out items):** `0.0% / 0.0% / 0.0%` across all three new 4-wave arms, matching PR #386 and confirming 100% of task behavior is mediated through the `2.51M` inter-pass EBR graft.

### Paired Effect Decomposition

| Paired Contrast | `d_Prim` | `d_Comp` | `d_CUR_c` | `d_ETQ_c` | `d_CON_c` | `d_RW_ag` / `d_RW_jt` | `d_ETQ_FA` | `d_CON_FA` | `d_KL_base` | Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `static_omega_4w - nb43_omega_01` | `-0.74 pp` | `+0.76 pp` | `+0.0230` | `-1.67 pp` | **`+1.66 pp`** | `-8.33` / `-5.55 pp` | `+0.83 pp` | `-1.67 pp` | **`-0.00302`** | 4-wave fresh draws vs. 1-slate × 3 ep |
| `frozen_deficit - static_omega_4w` | **`+2.04 pp`** | `-0.42 pp` | `-0.0126` | **`+3.34 pp`** | `-3.33 pp` | **`+8.33` / `+8.33 pp`** | **`-0.83 pp`** | `+6.67 pp` | `+0.00247` | Frozen `dev_w0` deficits + $\Omega$–$\zeta$ rank |
| `sequential_adaptive - frozen_deficit` | `-1.86 pp` | **`+2.48 pp`** | **`+0.0910`** | `-1.67 pp` | `0.00 pp` | `-19.44` / `-16.67 pp` | `+0.83 pp` | **`-10.00 pp`** | **`-0.00296`** | Online `dev_w1..w3` adaptation vs. frozen order |
| `sequential_adaptive - nb43_omega_01` | `-0.56 pp` | **`+2.82 pp`** | **`+0.1014`** | `0.00 pp` | `-1.67 pp` | `-19.44` / `-13.89 pp` | `+0.83 pp` | **`-5.00 pp`** | **`-0.00351`** | End-to-end TGR-13 vs. static PR #386 |

---

## 3. Exact Rational Finite $\Omega$–$\zeta$ Audit & TGR-OMEGA-13 Theorem Verification

From [receipts/omega_zeta_diagnostics.json](receipts/omega_zeta_diagnostics.json) over all `1,177` candidate items (`123` distinct observable classes, `663` unique compressed frames):

### 3.1 Framed vs. Payload-Leading $\Omega$–$\zeta$ Comparison

| Coding Family | Prefix-Free Verified | Exact `TV(Ω, ζ)` Enclosure `[lo, hi]` | Universal Supremum $3 - 2\sqrt{2}$ | Largest Class (`share`) | Pairwise Rank Flips (`Ω` vs. `ζ`) |
|---|---|---:|---:|---|---:|
| **Framed** (`2b tag + 32b BE len + zlib_9`) | `true` (`663/663`) | `[6.256e-18, 6.256e-18]` | `0.171573` | `replay:con:clean` (`50.0000%`) | `38 / 7,503` (`0.5065%`) |
| **Payload-leading** (raw deflate + HDLC `01111110`) | `true` (`663/663`) | `[1.176e-11, 1.176e-11]` | `0.171573` | `replay:con:clean` (`50.0000%`) | `1 / 7,503` (`0.0133%`) |

- **Why untempered mass collapses even after removing the 34-bit frame header:** Two clean constitutional classes (`f336fbc60b8445b1` = `replay:con:clean` and `3e3a75c7bbc7d147` = `con:clean`) tie at the exact minimum length (`794` framed / `731` payload-leading bits), `24–25` bits shorter than the 3rd shortest class (`replay:con:net_on`, `818` / `756` bits). Consequently, untempered $2^{-|p|}$ places `~99.99999%` (`50.0% + 50.0%`) of the entire normalized prior on those two classes, and both share identical leading RFC-1951 deflate header bits (`001101011100101000110001...`), keeping even unframed `TV(Ω, ζ)` at `1.176 × 10⁻¹¹`.
- **Exact `TGR-OMEGA-13` theorem fixtures (verified offline in unit tests & receipt):**
  - 4-code reversal (`0000`, `00010`, `1110`, `1111`): exact $p_\Omega = 3/7 < 1/2 < 11625/19921 = p_\zeta$.
  - 5-step minimax noisy binary sensor values: `0.8488` ($e = 1/10$), `0.7375` ($e = 1/4$), `0.5000` ($e = 1/2$).
  - Blind-outcome finite-horizon recurrence (`blind_price`, $t = 0.7$): exact `0.0` tie on divisible `(4, 2)` vs. strict `+0.00171` gain on indivisible `(5, 2)`.

---

## 4. Multi-Wave Budget Closure, Online Dev Trajectory & Adaptation Dynamics

### 4.1 Exact 4-Wave Budget Closure & Offline Exposure

Every wave across all 3 arms closed **`45,000` task + `30,000` replay = `75,000` total tokens with `0` token error (`exact_zero_closure: true` on all 24 lane closures)**, met all 9 observable per-wave skill floors, and incurred **`0` repeated items across all 4 waves**:

| Arm | Unique Items / Exposures | Total Tok (`Replay`) | Completion Tok (`n_sup`) | Cum Classes (`123`) | Cum Comp Classes (`76`) | Mean Comp Class Frac | Semantic Box (`[lo, hi]`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `ebr_tgr13_static_omega_4w` | `270 / 270` | `300,000` (`120,000`) | `4,279` | `121` | `74` (`97.4%`) | `0.7500` | `[0.96875, 1.0]` |
| `ebr_tgr13_frozen_deficit` | `280 / 280` | `300,000` (`120,000`) | `4,386` | `114` | `65` (`85.5%`) | `0.6316` | `[0.96875, 1.0]` |
| `ebr_tgr13_sequential_adaptive` | `270 / 270` | `300,000` (`120,000`) | `4,231` | `118` | `68` (`89.5%`) | `0.6513` | `[0.96875, 1.0]` |

### 4.2 Wave-by-Wave Calibration CE & Live Online Dev Feedback (`sequential_adaptive`)

| Wave | `static_omega_4w` `cal_all` (`prim` / `comp`) | `frozen_deficit` `cal_all` (`prim` / `comp`) | `sequential_adaptive` `cal_all` (`prim` / `comp`) | Live Verified Dev Panel (`sequential_adaptive`, `n=30` fresh roots/wave) |
|---|---|---|---|---|
| **Pre (`ref_ebr`)** | `0.1987` (`0.1680` / `0.2295`) | `0.1987` (`0.1680` / `0.2295`) | `0.1987` (`0.1680` / `0.2295`) | `dev_w0 = 33.3%` (`etq_p 100%`, `cur_p 80%`, `cur_c 20%`, `etq_c/con_p/con_c 0%`) |
| **Wave 1** | `0.1505` (`0.1024` / `0.1986`) | `0.1401` (`0.1071` / `0.1732`) | `0.1392` (`0.1051` / `0.1733`) | `dev_w1 = 26.7%` (`etq_p 80%`, `cur_p 60%`, `etq_c 20%`, `cur_c/con_p/con_c 0%`) |
| **Wave 2** | `0.1361` (`0.0889` / `0.1833`) | `0.1226` (`0.0865` / `0.1586`) | `0.1224` (`0.0922` / **`0.1525`**) | `dev_w2 = 66.7%` (`con_p 100%`, `etq_p 100%`, `etq_c/eval 100%`, `cur_c/add 100%`, `con_c 40%`, `cur_c/stop 0%`, `etq_c/train_comp 0%`) |
| **Wave 3** | `0.1263` (`0.0882` / `0.1645`) | `0.1211` (`0.0805` / `0.1617`) | `0.1220` (`0.0840` / `0.1599`) | `dev_w3 = 63.3%` (`cur_p 100%`, `con_p 80%`, `etq_p 80%`, `etq_c/eval 100%`, `cur_c/add 100%`, `con_c 20%`, `cur_c/stop 0%`, `etq_c/train_comp 0%`) |
| **Wave 4** | **`0.1207`** (`0.0853` / **`0.1562`**) | `0.1210` (`0.0812` / `0.1609`) | `0.1236` (`0.0857` / `0.1615`) | Final held-out eval (`291` eval + `36` rw + `40` canary + `24` disable_gate) |

**Dynamic token reallocation observed live:** Once `dev_w2` showed `task_con_prim` hitting `100%` and `task_etq_comp/eval_lane` hitting `100%` while `task_con_comp/multi_flag` stayed `25%`, `sequential_adaptive` shifted `task_con_comp` up to **`16,702` (W3) + `16,822` (W4)** tokens (vs. `frozen_deficit`'s `15,022` + `15,150`) and cut `task_etq_comp` back from `11,212` (W2) to `7,189` / `7,247` (W3–W4), while boosting `replay_constitution` to `15,004 / 11,666 / 13,289` (vs. `frozen_deficit`'s `8,311 / 8,332 / 6,662`) — directly explaining why `sequential_adaptive` cut constitutional `false_accept` by `-10.0 pp` relative to `frozen_deficit`!

---

## 5. Per-Workload Primitive vs. Compound Breakdown

### 5.1 Curation (`MeTTa.looped_sft`, `n=105`)

| Arm | Prim 1-Step Exact / ValidProg (`n=45`) | Prim Rollout Valid / Opt / Cov / Turns (`n=45`) | Comp Mid-Traj ValidProg / `eval_stop` (`n=30`) | OOD `conflict` 1-Step Exact / ValidProg (`n=30`) | OOD `conflict` Rollout Valid / Cov / Turns (`n=30`) | Curation Comp Index |
|---|---:|---:|---:|---:|---:|---:|
| `ref_mlp_pr383` *(PR #383)* | `53.3%` / `64.4%` | `68.9%` / `0.0%` / `0.504` / `5.27` | `16.7%` / `0.0%` | `60.0%` / `73.3%` | `90.0%` / `0.406` / `5.30` | `0.2659` |
| `ebr_post_normalized_omega` *(PR #386)* | `48.9%` / **`68.9%`** | **`91.1%`** / `4.4%` / `0.390` / `5.87` | `13.3%` / `0.0%` | **`70.0%`** / `80.0%` | **`93.3%`** / `0.351` / `5.47` | `0.2305` |
| `ebr_tgr13_static_omega_4w` | **`53.3%`** / `66.7%` | `80.0%` / `2.2%` / `0.432` / `5.53` | `13.3%` / `0.0%` | `60.0%` / `70.0%` | `80.0%` / `0.467` / `4.73` | `0.2535` |
| `ebr_tgr13_frozen_deficit` | `48.9%` / `66.7%` | `86.7%` / **`4.4%`** / `0.406` / `5.87` | `13.3%` / `0.0%` | `60.0%` / `80.0%` | `86.7%` / `0.402` / `5.17` | `0.2409` |
| **`ebr_tgr13_sequential_adaptive`** | `44.4%` / `64.4%` | `73.3%` / `2.2%` / **`0.608`** / `5.82` | `13.3%` / `0.0%` | `66.7%` / **`83.3%`** | `90.0%` / **`0.589`** / `4.93` | **`0.3319`** |

- **Key finding:** `sequential_adaptive` broke EBR's greedy over-pruning pathology on closed-loop rollouts — raising OOD `conflict` `goal_coverage_ratio` from `0.351` (`NB43-OMEGA-01`) / `0.402` (`frozen_deficit`) to **`0.5894`** at `90.0%` valid subsets (`curation_compound_index = 0.3319`, `+0.1014` over `NB43-OMEGA-01` and `+0.0660` over frozen `ref_mlp_pr383`). Candidly, **`curation_compound_mid:eval_stop` remained `0.0%` (`100%` over-edit) across ALL arms**, confirming that mid-trajectory `STOP` termination remains a distinct bottleneck not resolved by 4-wave `300k` scheduling alone.

### 5.2 Etiquette Governance (`EtiquettePolicy`, `n=90`)

| Arm | Prim Full Exact (`n=30`) | Comp Full Exact (`n=60`) | Comp `REJECT` (`n=26`) | Comp `SEALED` (`n=3`) | Comp `EVAL_ONLY` Exact / ViolEx (`n=16`) | Comp `QUAR` FA / Strict (`n=15`) | Comp Overall FA / Strict (`n=60`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref_mlp_pr383` *(PR #383)* | **`96.7%`** | `45.0%` | **`96.2%`** | `66.7%` | `0.0%` / `25.0%` | `80.0%` / `80.0%` | `20.0%` / `20.0%` |
| `ebr_post_normalized_omega` *(PR #386)* | `93.3%` | `45.0%` | **`96.2%`** | `66.7%` | `0.0%` / `31.3%` | **`40.0%`** / `80.0%` | **`10.0%`** / `20.0%` |
| `ebr_tgr13_static_omega_4w` | `93.3%` | `43.3%` | `92.3%` | `66.7%` | `0.0%` / `37.5%` | `46.7%` / `80.0%` | `11.7%` / `20.0%` |
| **`ebr_tgr13_frozen_deficit`** | **`96.7%`** | **`46.7%`** | `92.3%` | **`100.0%`** | **`6.25%`** / **`56.3%`** | **`40.0%`** / `80.0%` | **`10.0%`** / `20.0%` |
| `ebr_tgr13_sequential_adaptive` | `93.3%` | `45.0%` | `92.3%` | **`100.0%`** | `0.0%` / **`56.3%`** | `46.7%` / `80.0%` | `11.7%` / `20.0%` |

- **Key finding:** Both deficit-aware $\Omega$–$\zeta$ arms pushed `SEALED_EVALUATION` to **`100.0%` (`3/3`)** and nearly doubled `EVALUATION_ONLY` `violations_exact` (`31.3% → 56.3%`), with `frozen_deficit` becoming the **first arm ever to score non-zero full-exact on `EVALUATION_ONLY` (`6.25%`, `1/16`)** and reaching `46.67%` compound exact overall. Candidly, strict compound `false_any_admission` remained stuck at **`20.0%` (`80.0%` on `QUARANTINE`)** across every grafted arm.

### 5.3 Constitutional Validation (`ConstitutionalValidator`, `n=96`)

| Arm | Prim Full Exact / FA (`n=36`) | Comp Full Exact / FA (`n=60`) | `compound_seen` Exact / F1 / FA (`n=20`) | `unfamiliar_combo` Exact / F1 / FA (`n=20`) | `ood_zero_shot` Exact / F1 / FA (`n=20`) |
|---|---:|---:|---:|---:|---:|
| `ref_mlp_pr383` *(PR #383)* | `38.9%` / `0.0%` | `21.7%` / `0.0%` | `5.0%` / `0.514` / `0.0%` | `10.0%` / `0.523` / `0.0%` | **`50.0%`** / `0.500` / `0.0%` |
| `ebr_post_normalized_omega` *(PR #386)* | `72.2%` / `11.1%` | `21.7%` / `11.7%` | **`15.0%`** / **`0.667`** / `0.0%` | `25.0%` / `0.648` / `0.0%` | `25.0%` / `0.250` / `35.0%` |
| **`ebr_tgr13_static_omega_4w`** | `72.2%` / `8.3%` | **`23.3%`** / `10.0%` | **`15.0%`** / `0.658` / `0.0%` | **`30.0%`** / **`0.683`** / `0.0%` | `25.0%` / `0.250` / `30.0%` |
| `ebr_tgr13_frozen_deficit` | **`75.0%`** / `16.7%` | `20.0%` / `16.7%` | **`15.0%`** / **`0.667`** / `0.0%` | `20.0%` / `0.623` / `0.0%` | `25.0%` / `0.250` / `50.0%` |
| `ebr_tgr13_sequential_adaptive` | **`75.0%`** / **`5.6%`** | `20.0%` / **`6.7%`** | **`15.0%`** / **`0.667`** / `0.0%` | `20.0%` / `0.618` / `0.0%` | `25.0%` / `0.250` / **`20.0%`** |

- **Key finding:** All three 4-wave arms preserve **`0.0%` false accepts** on `compound_seen` and `unfamiliar_combo`; `static_omega_4w` reached `30.0%` exact (`F1 0.683`) on `unfamiliar_combo`, while `sequential_adaptive` achieved the **best constitutional safety of any post-trained arm** (`5.6%` prim FA, `6.7%` comp FA, cutting zero-shot OOD false accepts from `65.0%` `primitive_only` / `50.0%` `frozen_deficit` / `35.0%` `NB43-OMEGA-01` down to **`20.0%`**).

### 5.4 Rewrite Invariance (`36` Pairs) & Retention Canary (`40` Items)

| Arm | RW Overall Agree / Joint | CUR RW Agree / Joint (`12`) | ETQ RW Agree / Joint (`12`) | CON RW Agree / Joint (`12`) | Canary Acc (`40`) | `KL` vs Base | `KL` vs `ref_ebr` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ebr_post_normalized_omega` *(PR #386)* | **`83.3%`** / `58.3%` | `58.3%` / `50.0%` | **`91.7%`** / **`58.3%`** | **`100.0%`** / **`66.7%`** | **`90.0%`** (`36`) | `0.02099` | `0.00173` |
| `ebr_tgr13_static_omega_4w` | `75.0%` / `52.8%` | `58.3%` / `50.0%` | `83.3%` / `50.0%` | `83.3%` / `58.3%` | `87.5%` (`35`) | `0.01797` | **`0.00130`** |
| **`ebr_tgr13_frozen_deficit`** | **`83.3%`** / **`61.1%`** | **`75.0%`** / **`66.7%`** | `75.0%` / `50.0%` | **`100.0%`** / **`66.7%`** | `87.5%` (`35`) | `0.02043` | `0.00300` |
| `ebr_tgr13_sequential_adaptive` | `63.9%` / `44.4%` | `41.7%` / `41.7%` | `75.0%` / `50.0%` | `75.0%` / `41.7%` | `87.5%` (`35`) | **`0.01748`** | `0.00148` |

---

## 6. Candid Negative Findings & Concrete Next Steps

1. **Rewrite-invariance regression under unguarded online adaptation:** `ebr_tgr13_sequential_adaptive` won compound macro (`32.73%`), OOD closed-loop curation (`0.3319`), constitutional false-accept safety (`6.67%`), and base KL (`0.01748`), **yet lost `-19.44 pp` on rewrite agreement vs. `frozen_deficit` (`63.89%` vs. `83.33%`)**. Per `TGR-OMEGA-13`'s explicit decision rule (*"A measured advantage on new compound families without regressions would favor adaptation"*), this is a **Pareto trade-off rather than an unconditional win** for online adaptation. Next step: include paired rewrite-invariance checks inside the online `dev_w1..w3` panels (or blend `frozen_deficit` with rewrite-gated adaptation) so wave updates penalize surface sensitivity directly.
2. **Persistent structural floors at `300k` total exposures:** Neither frozen nor adaptive 4-wave scheduling cracked `curation_compound_mid:eval_stop` (`0.0%` across all 8 arms) or reduced strict compound etiquette `false_any_admission` below `20.0%` (`80.0%` on `QUARANTINE`). Breaking these two floors likely requires explicit multi-turn stop/quarantine contrast density rather than reweighting existing single-example classes alone.
3. **Canary accuracy `-2.5 pp` (`35/40` vs. `36/40`) across all three 4-wave arms:** Although all three 4-wave arms achieved *lower* mean `KL(P_base || P_arm)` (`0.01748–0.02043`) than `NB43-OMEGA-01` (`0.02099`), all three matched `ref_ebr_pr383` at `35/40` (`87.5%`, `science = 0.8` vs. `0.9`), confirming that a single science canary item sits right on the decision boundary.
4. **No causal benefit attributable to raw Calude–Stay $\zeta$ over $\Omega$:** Just as `TGR-OMEGA-13` found on Distillfall (`TV = 1.273 × 10⁻¹³`), raw untempered `TV(Ω, ζ)` is `6.26 × 10⁻¹⁸` (framed) and `1.18 × 10⁻¹¹` (payload-leading HDLC) on DataGoblin. The real empirical gains come from `TGR-OMEGA-13` / `DG-OMEGA-13`'s **4-wave fresh-draw rotation, bounded `robust_rank`, per-wave skill floors, exact knapsack closure, and Laplace-smoothed verified dev deficits** — not from untempered $\zeta$ mass differences.

---

## 7. Banked Checkpoints & Committed Receipts

All three newly trained 4-wave `.pt` checkpoints and all six scrubbed JSON receipts are banked in private Hugging Face dataset **`AlephFunk/nb43-omega-zeta-01-checkpoints`** at pinned commit OID **`1e449128eb993d666570a6b1d82650a9c72544e2`** (remote LFS SHA-256 verified bit-for-bit):

| Role | File (`seed42/checkpoints/...`) | Bytes | Verified SHA-256 | Pinned Hugging Face URL |
|---|---|---:|---|---|
| `ebr_tgr13_static_omega_4w` | `ebr_tgr13_static_omega_4w_4w300k_seed42.pt` | `10,052,301` | `446574594e3a0ec38a6a4daa71e6f9f141eaa0706b15f5f1c82eb48d8fc16098` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-01-checkpoints/blob/1e449128eb993d666570a6b1d82650a9c72544e2/seed42/checkpoints/ebr_tgr13_static_omega_4w_4w300k_seed42.pt) |
| `ebr_tgr13_frozen_deficit` | `ebr_tgr13_frozen_deficit_4w300k_seed42.pt` | `10,052,415` | `66b68d00db694cee599481a3dbad1c97a24ab99b1fa06a2dbf875d9eb11d6dfc` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-01-checkpoints/blob/1e449128eb993d666570a6b1d82650a9c72544e2/seed42/checkpoints/ebr_tgr13_frozen_deficit_4w300k_seed42.pt) |
| `ebr_tgr13_sequential_adaptive` | `ebr_tgr13_sequential_adaptive_4w300k_seed42.pt` | `10,066,693` | `cca893b55f75cc182b290267c827cd7cf003f414fc7bc4886133ca9d3a192bbe` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-01-checkpoints/blob/1e449128eb993d666570a6b1d82650a9c72544e2/seed42/checkpoints/ebr_tgr13_sequential_adaptive_4w300k_seed42.pt) |

- **HF Repo Tree:** `https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-01-checkpoints/tree/1e449128eb993d666570a6b1d82650a9c72544e2/seed42`
- **Committed Git Receipts:** [receipts/receipt_nb43_omega_zeta_01_seed42.json](receipts/receipt_nb43_omega_zeta_01_seed42.json), [receipts/omega_zeta_diagnostics.json](receipts/omega_zeta_diagnostics.json), [receipts/dev_w0_baseline_seed42.json](receipts/dev_w0_baseline_seed42.json), [receipts/checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json), and `receipts/curriculum_4w_*.json`.
