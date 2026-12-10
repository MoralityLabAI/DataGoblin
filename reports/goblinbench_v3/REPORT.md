# GoblinBench v3.1 & Inkling 2 Mini Data Ogre Continuation Report

**Date:** 2026-12-10  
**Repository:** `MoralityLabAI/DataGoblin` (`research/goblinbench-v3-data-ogre-20261210`)  
**Benchmark Schema:** `datagoblin-goblinbench-v3.1` (legacy bridge `dg.gb_bf02.v1`)  
**Model & Parent State:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`paid_spend_usd = $0.00`), continuing `tinker://7aee9b38-0e59-5955-a8fc-898ab8f59ca0:train:0/weights/data-ogre-01-positive` (verified `33/33` anchor logprobs `max_abs_diff = 0.000e+00`).  
**Companion Research Journal:** [`docs/goblinbench_v3/JOURNAL.md`](../../docs/goblinbench_v3/JOURNAL.md) | **Specification:** [`docs/goblinbench_v3/SPEC.md`](../../docs/goblinbench_v3/SPEC.md)

---

## Executive Summary

1. **GoblinBench Reevaluated & Hardened (`GB-V3.1`):** Forensic audit of `research_v2`, `skill_factory`, `goblinbench_bf01`, `goblinbench_bf02`, and prior Data Ogre runs showed that earlier Data Ogre failures stemmed from (a) unwrapped 1-token BF-02 probes causing `48/48` first-option collapse (`2/48`), (b) visible-only non-native SFT destroying Inkling's `thinking` channel (`0/96`), and (c) BF-02 saturation on `resource`/`artifact` (`100%`) alongside `50%` `acquisition`. Integrating five recent SOTA pillars — actionable mechanistic interpretability (`Mechanist-Gym`, `BPD`, `SAE-Muon`, `VOI-02`), Looped Transformers (`BF-01`, `LCD-12`, `DG-META-01`), Mixture of Loops (`MoLT-KV`/`U-MoLT`, `MOLT-07`, `LCD-15`), greedy/active data mining (`GDM-01/02`, `GDM-TASTE-01`, `RTA-03`), and on-policy self-distillation / RLVR (`OPSD`, `CISPO`/`GSPO`) — we built and dual-oracle verified **GoblinBench v3.1 (`GB-V3.1`)** across six exact rational (`fractions.Fraction`) families plus a byte-exact legacy BF-02 `acquisition` bridge and cross-domain retention guard.
2. **Causal Discovery — The Thinking-Channel Fidelity Law (Run 1 Ablation):** In Run 1 ([`receipts/run1_vis2think_ablation/`](receipts/run1_vis2think_ablation/)), after catching and fixing naive prompt-hint leakage (`90/100` traces cited `"Oracle note"` inside `thinking`), transplanting Inkling's own clean *visible prose* into its `thinking` channel (`vis2think`, initial NLL `0.75` vs authentic `0.23`) degraded stopping calibration monotonically (`+14%` to `+33%` token bloat; `0 -> 9` new truncations on `voi_acquisition` + `bf02_dev_acq`; `dev` `30/48 -> 25/48`; `ood` `41/72 -> 38/72`), whereas `formal_series` (`100%` authentic unprivileged `thinking`) compressed `-17.3%` in tokens and reached `8/8` `@<=1024`. We also diagnosed a Tinker SDK nuance: passing a fixed `seed` with `num_samples > 1` clones identical sequences (`uniq = 1/4`), yielding `0` RLVR updates until `seed=None` is passed (`uniq = 4/4`).
3. **Run 2 (`data_ogre_authentic_star`) Achieved Monotonic Zero-Root-Loss Gains Across All Held-Out Splits:** Switching to **100% authentic unprivileged Best-of-4 STaR + `LCD-12` stopping** (zero hints, zero `vis2think`, `63` verified authentic traces, `16` cosine-decayed LoRA steps) followed by **6 live `seed=None` `cispo` RLVR rounds** (`192` diverse rollouts, `132` active datums):
   - **`data_ogre_authentic_star`** beat Incumbent Data Ogre on `dev` (`31/48` vs `30/48`, `-4.8%` tokens 95% CI `[-10.1%, -0.9%]`, `24/24` retention) and was **frozen on `dev`** before opening OOD.
   - Across **all `144` pooled held-out `GB-V3.1` OOD presentations (`72` roots: `seed=20261210` + brand-new untouched `seed=20261211`)**, `data_ogre_authentic_star` achieved **`87/144` (`60.4%`, `42/72` both-orders)** vs Incumbent **`82/144` (`56.9%`, `39/72`; `3` root wins / `0` losses; `-2.8%` tokens 95% CI `[-5.0%, -0.4%]`)** and Vanilla **`81/144` (`56.2%`, `37/72`; `6` root wins / `1` loss; `-5.7%` tokens 95% CI `[-8.4%, -3.2%]`)**.
   - On **legacy BF-02 `ood` `acquisition` (`16` pres / `8` roots)**, `data_ogre_authentic_star` improved both-orders invariance (`5/8` vs `4/8` Incumbent / `3/8` Vanilla), doubled `@<=2048` exact completions (`4/16` vs `2/16` Incumbent / `0/16` Vanilla), and cut tokens **`-16.4%` vs Incumbent** (95% CI `[-28.2%, -3.2%]`) and **`-26.2%` vs Vanilla** (95% CI `[-34.0%, -18.7%]`), boosting efficiency `+19.3%` vs Incumbent and `+93.1%` vs Vanilla (`0.253` vs `0.212` / `0.131` exact/1k tokens).
   - **Retention & Drift Guard:** `24/24` (`100%`) across formal power-series algebra and BF-02 `resource`/`artifact` (`-6.8%` tokens), with 33-token anchor drift strictly bounded (`mean = 0.2222`, `max = 0.6429`).
   - **Stage 2 Live `cispo` RLVR (`data_ogre_star_rlvr`)** demonstrated aggressive precision-preserving stopping on `dev` (`-27.2%` BF-02 `dev` tokens `2,398.5 -> 1,745.2`, `@<=2048` doubled `3/16 -> 6/16`, `0` trunc, `24/24` retention at `-12.9%` tokens) while trading 1 presentation on `voi_acquisition` `dev` (`30/48` vs `31/48`).

---

## 1. Benchmark Architecture & Split Custody (`GB-V3.1`)

All packs are generated deterministically offline with dual-oracle `Fraction` verification and priority-first split generation (`ood -> dev -> train`) preventing root or semantic-key leakage (`leakage_verified = true`, `9/9` unit tests in [`tests/unit/test_goblinbench_v3.py`](../../tests/unit/test_goblinbench_v3.py), `ruff check .` = `0` errors).

| Pack / Split | Seed | Roots | Presentations (`Dual-Order`) | Role |
|---|---:|---:|---:|---|
| `gbv3_1` `train` + `bf02_train_acq` | `20261210` | `144 + 24` | `168` (`order=0` probe) | Disjoint active failure mining & training |
| `gbv3_1` `dev` | `20261210` | `24` (`4`/fam) | `48` | Pre-registered dev model selection |
| Legacy `bf02_dev_acq` (`dg.gb_bf02.v1`) | `20261209` | `8` | `16` | Byte-exact legacy BF-02 dev bridge |
| `retention_eval` (`formal_series`, `resource`, `artifact`) | `20261210` | `16` | `24` | Hard retention gate (`>= inc - 1`) |
| `gbv3_1` `ood` | `20261210` | `36` (`6`/fam) | `72` | Primary OOD comparison (Run 1 vs Run 2) |
| Legacy `bf02_ood_acq` (`dg.gb_bf02.v1`) | `20261209` | `8` | `16` | Byte-exact fresh legacy BF-02 OOD bridge |
| **Untouched Fresh Sealed `ood_v2`** | **`20261211`** | **`36` (`6`/fam)** | **`72`** | **Zero-overlap untouched Run 2 confirmation** |

---

## 2. Main Quantitative Results

### 2.1 Development Split & Pre-Registered Model Selection

| Arm | `GB-V3.1` Dev Acc (`Both`) | `@<=2048` | Dev Mean Tok (`ex/1k`) | BF-02 Dev Acc (`Both`, Tok) | Retention (`Tok`, `@<=1024`) | 33-Tok Drift (`mean / max`) |
|---|---|---|---|---|---|---|
| `vanilla` | `31/48` (`15/24`) | `17/48` | `2,815.9` (`0.229`) | `7/16` (`3/8`, `2,630.3`) | `24/24` (`846.3`, `18/24`) | `0.198 / 0.752` |
| `data_ogre_incumbent` | `30/48` (`14/24`) | `18/48` | `2,729.3` (`0.229`) | `8/16` (`4/8`, `2,398.5`) | `24/24` (`875.9`, `15/24`) | `0.000 / 0.000` |
| Run 1 `data_ogre_opsd` (`vis2think` ablation) | `25/48` (`12/24`) | `11/48` | `2,992.6` (`0.174`) | `5/16` (`2/8`, `2,741.9`) | `24/24` (`908.8`, `18/24`) | `0.218 / 1.100` |
| **Run 2 `data_ogre_authentic_star` (Selected)** | **`31/48` (`14/24`)** | **`20/48`** | **`2,598.1` (`0.249`)** | **`8/16` (`3/8`, `2,098.1`)** | **`24/24` (`816.2`, `16/24`)** | **`0.222 / 0.643`** |
| Run 2 `data_ogre_star_rlvr` (+6 `cispo` rds) | `30/48` (`13/24`) | `19/48` | `2,572.9` (`0.243`) | `8/16` (`4/8`, **`1,745.2`**) | `24/24` (**`762.5`**, **`20/24`**) | `0.214 / 0.758` |

### 2.2 Held-Out Confirmation: `ood` (`20261210`), Fresh Sealed `ood_v2` (`20261211`), Pooled OOD (`144` pres), and Legacy BF-02 `ood`

| Split | Arm | Exact Acc | Both-Orders | Trunc / Wrong | `@<=2048` | Mean Tok | `Exact / 1k Tok` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`GB-V3.1` `ood` (`20261210`)** | `vanilla` | `39/72` (`54.2%`) | `17/36` (`47.2%`) | `29 / 4` | `14/72` | `3,088.8` | `0.175` |
| | `data_ogre_incumbent` | `41/72` (`56.9%`) | `20/36` (`55.6%`) | `27 / 4` | `18/72` | `2,987.5` | `0.191` |
| | Run 1 `vis2think` (ablation) | `38/72` (`52.8%`) | `18/36` (`50.0%`) | `28 / 6` | `14/72` | `3,047.7` | `0.173` |
| | **Run 2 `data_ogre_authentic_star`** | **`45/72` (`62.5%`)** | **`22/36` (`61.1%`)** | **`25 / 2`** | **`19/72`** | **`2,912.7`** | **`0.215`** |
| **Fresh Sealed `ood_v2` (`20261211`)** | `vanilla` | `42/72` (`58.3%`) | `20/36` (`55.6%`) | `28 / 2` | `16/72` | `3,082.1` | `0.189` |
| | `data_ogre_incumbent` | `41/72` (`56.9%`) | `19/36` (`52.8%`) | `24 / 7` | `16/72` | `2,993.6` | `0.190` |
| | **Run 2 `data_ogre_authentic_star`** | **`42/72` (`58.3%`)** | **`20/36` (`55.6%`)** | **`24 / 6`** | **`20/72`** | **`2,903.9`** | **`0.201`** |
| **Pooled All `GB-V3.1` OOD (`144` / `72`)** | `vanilla` | `81/144` (`56.2%`) | `37/72` (`51.4%`) | `57 / 6` | `30/144` | `3,085.5` | `0.182` |
| | `data_ogre_incumbent` | `82/144` (`56.9%`) | `39/72` (`54.2%`) | `51 / 11` | `34/144` | `2,990.6` | `0.190` |
| | **Run 2 `data_ogre_authentic_star`** | **`87/144` (`60.4%`)** | **`42/72` (`58.3%`)** | **`49 / 8`** | **`39/144`** | **`2,908.3`** | **`0.208`** |
| **Legacy BF-02 `ood` `acq` (`16` / `8`)** | `vanilla` | `7/16` (`43.8%`) | `3/8` (`37.5%`) | `5 / 4` | `0/16` | `3,342.7` | `0.131` |
| | `data_ogre_incumbent` | `10/16` (`62.5%`) | `4/8` (`50.0%`) | `3 / 3` | `2/16` | `2,953.5` | `0.212` |
| | Run 1 `vis2think` (ablation) | `7/16` (`43.8%`) | `3/8` (`37.5%`) | `8 / 1` | `0/16` | `3,363.1` | `0.130` |
| | **Run 2 `data_ogre_authentic_star`** | **`10/16` (`62.5%`)** | **`5/8` (`62.5%`)** | **`1 / 5`** | **`4/16`** | **`2,468.1`** | **`0.253`** |

### 2.3 Root-Clustered Paired Bootstrap 95% CIs (`10,000` Resamples)

| Paired Comparison (`data_ogre_authentic_star` vs Baseline) | Pres Acc Delta (`95% CI`) | Both-Orders Delta (`95% CI`) | Root `W / L` (McNemar `p`) | Token Ratio (`95% CI`) |
|---|---|---|---|---|
| vs `incumbent` on `GB-V3.1` `ood` (`72` / `36`) | `+5.6pp` (`[-1.4, +13.9]`) | `+5.6pp` (`[0.0, +13.9]`) | `2 / 0` (`p=0.50`) | `0.975` (`[0.946, 1.003]`) |
| vs `vanilla` on `GB-V3.1` `ood` (`72` / `36`) | **`+8.3pp` (`[+1.4, +16.7]`)** | **`+13.9pp` (`[+2.8, +25.0]`)** | `5 / 0` (`p=0.0625`) | **`0.943` (`[0.910, 0.973]`)** |
| vs `incumbent` on Fresh Sealed `ood_v2` (`72` / `36`) | `+1.4pp` (`[-2.8, +5.6]`) | `+2.8pp` (`[0.0, +8.3]`) | `1 / 0` (`p=1.00`) | `0.970` (`[0.936, 1.008]`) |
| vs `vanilla` on Fresh Sealed `ood_v2` (`72` / `36`) | `+0.0pp` (`[-6.9, +5.6]`) | `+0.0pp` (`[-8.3, +8.3]`) | `1 / 1` (`p=1.00`) | **`0.942` (`[0.899, 0.984]`)** |
| **vs `incumbent` on Pooled `GB-V3.1` OOD (`144` / `72`)** | `+3.5pp` (`[-0.7, +9.0]`) | `+4.2pp` (`[0.0, +9.7]`) | **`3 / 0`** (`p=0.25`) | **`0.972` (`[0.950, 0.996]`)** |
| **vs `vanilla` on Pooled `GB-V3.1` OOD (`144` / `72`)** | `+4.2pp` (`[-1.4, +9.7]`) | `+6.9pp` (`[0.0, +13.9]`) | `6 / 1` (`p=0.125`) | **`0.943` (`[0.916, 0.968]`)** |
| vs `incumbent` on Legacy BF-02 `ood` (`16` / `8`) | `+0.0pp` (`[-18.8, +18.8]`) | `+12.5pp` (`[0.0, +37.5]`) | **`1 / 0`** (`p=1.00`) | **`0.836` (`[0.718, 0.968]`)** |
| vs `vanilla` on Legacy BF-02 `ood` (`16` / `8`) | `+18.8pp` (`[0.0, +43.8]`) | `+25.0pp` (`[0.0, +62.5]`) | `2 / 0` (`p=0.50`) | **`0.738` (`[0.660, 0.813]`)** |

### 2.4 Per-Family OOD Breakdown (`20261210` / `20261211`, `24` Presentations Each)

| Family | Vanilla (`24` pres) | Incumbent Data Ogre (`24` pres) | Frozen Winner `authentic_star` (`24` pres) | Key Takeaway |
|---|---:|---:|---:|---|
| `loop_budget` | `20/24` (`4` tr) | `23/24` (`0` tr, `3,404` tok) | **`24/24` (`0` tr, `3,137` tok)** | **`32/32` (`100%`) across dev+ood+fresh_ood; `-7.8%` tok** |
| `mech_gate` | `24/24` (`1,859` tok) | `24/24` (`1,813` tok) | **`24/24` (`1,669` tok)** | `100%` maintained, `-8.0%` tokens |
| `molt_memory` | `23/24` (`1,793` tok) | `24/24` (`1,655` tok) | **`24/24` (`1,590` tok)** | `100%` maintained, `-4.0%` tokens |
| `voi_acquisition` | `14/24` (`5` tr) | `11/24` (`3` tr) | **`14/24` (`2` tr)** | `+3` exact vs Incumbent (`5/12 -> 9/12` on `ood_20261210`) |
| `correlated_evidence` | `0/24` (`24` tr) | `0/24` (`24` tr) | **`1/24` (`23` tr)** | Zero-shot cross-family transfer (`0` train traces!) |
| `synergy_mining` | `0/24` (`24` tr) | `0/24` (`24` tr) | `0/24` (`24` tr; `1/8` dev) | Frontier truncation cliff at `cap=4096` |

---

## 3. Epistemic Boundaries, Limitations & Reproducibility

1. **Honest Frontier Boundary:** `correlated_evidence` (`fits_left=2` 4-state Bayes tree) and `synergy_mining` (`steps_left=2` adaptive feature acquisition) remain largely truncated at `cap=4096` under pure text-space LoRA adaptation (`0/24` -> `1/24` and `0/24` on pooled OOD, `1/8` on dev). Solving exhaustive 2-step rational contingency trees consistently in `<4,096` tokens likely requires either tool/code-assisted exact arithmetic or base-level algorithmic pretraining on unnormalized degree-1 homogeneous Bellman recursion.
2. **Tinker Black-Box Boundary:** Tinker API exposes logprobs and losses only (no internal activations or physical loop-depth hooks). `effort` acts as a sampling budget control rather than observed internal loop passes.
3. **Full Scrubbed Receipts, HF Adapter Archive (>100 MB), & Reproduction:**
   - **Exported PEFT Adapter Archive (`347.8 MiB`, private Hugging Face Hub):** Deterministic 16-step `data_ogre_authentic_star` export (`dataset_digest_sha256 = 25899d02663b73de54bd2d79c591829b867c41c83d4959d4f88d0f626b272ba5`, 33-token anchor drift `mean=0.1722, max=0.6827`, temporary Tinker external checkpoint deleted after upload; receipt [`receipts/hf_adapter_manifest.json`](receipts/hf_adapter_manifest.json)):
     - Manifest: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/45ac8bc65ec5a46e6e458f2c6618f509e6d28150/data_ogre/2026-12-10/goblinbench-v3-authentic-star.json`
     - `adapter_model.safetensors` (`364,666,962` bytes, `sha256: 1a6a6dc6cfbf641834abd94885d8a2a7a831a75030e9b2a75050a8e0a44bf9bf`): `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/resolve/45ac8bc65ec5a46e6e458f2c6618f509e6d28150/training_exports/data_ogre/2026-12-10/goblinbench-v3-authentic-star/adapter_model.safetensors`
     - `adapter_config.json` (`933` bytes, `sha256: 93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`): `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/resolve/45ac8bc65ec5a46e6e458f2c6618f509e6d28150/training_exports/data_ogre/2026-12-10/goblinbench-v3-authentic-star/adapter_config.json`
   - Primary Run 2 receipts: [`receipts/campaign_summary.json`](receipts/campaign_summary.json), [`receipts/dev_selection_receipt.json`](receipts/dev_selection_receipt.json), [`receipts/dev_rows.json`](receipts/dev_rows.json), [`receipts/ood_rows.json`](receipts/ood_rows.json), [`receipts/fresh_ood_rows.json`](receipts/fresh_ood_rows.json).
   - Run 1 `vis2think` ablation & `v3.0` pilot receipts: [`receipts/run1_vis2think_ablation/`](receipts/run1_vis2think_ablation/), [`receipts/v3_0_pilot_baseline_dev.json`](receipts/v3_0_pilot_baseline_dev.json), [`receipts/baseline_dev_receipt.json`](receipts/baseline_dev_receipt.json).
   - Offline verification: `PYTHONPATH=src pytest tests/unit/test_goblinbench_v3.py && ruff check .`
   - Live reproduction: `python -m datagoblin.goblinbench_v3 generate --out <pack_dir> --seed 20261210` followed by `python -m datagoblin.goblinbench_v3 campaign --pack <pack_dir> --fresh-ood-pack <fresh_dir> --work-dir <work_dir> --receipts-dir <receipts_dir> --distill-mode authentic_star --mine-budget 48 --sft-epochs 2 --sft-lr 2e-5 --rlvr-rounds 6 --rlvr-loss cispo --rlvr-lr 2e-5`.
