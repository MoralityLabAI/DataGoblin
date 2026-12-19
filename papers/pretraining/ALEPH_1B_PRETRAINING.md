# Pretraining Aleph-A-1B Across Heterogeneous Accelerators: Bit-Exact Single-Chip TPU v5e-1 Muon Optimization and Zero-Tax Cross-Architecture DiLoCo

**Technical Report (v1.0 — `2026-12-18`, Pretraining Complete)**  
**Final Scale:** `11,309,384,704` non-padding positions banked (`shard_104` / `step 43,144`, `lr = 2.50e-5`, `dev_panel_gold` NLL **`2.003061`**)  
**Repository:** [MoralityLabAI/DataGoblin](https://github.com/MoralityLabAI/DataGoblin) · **Data Ledgers:** [`data/`](data/) · **Figures:** [`figures/`](figures/)

> **Scope & Epistemic Status:** This v1.0 completion report covers the entire end-to-end pretraining of **Aleph-A-1B** through `10.001B` un-decayed plateau (`shard_91`) and a `1.309B`-token C0-continuous WSD cosine cooldown (`shard_92..104` → `11.309B`), including full single-chip `TPU v5e-1` Muon qualification (`DG-TPU-MUON-03/04/05`), dual-replicate plus multi-round production Heterogeneous DiLoCo (`1× GPU + 1× TPU v5e-1`), and prospective A/B/A source attribution (`SHARD_GAIN_INDEX.md`). Downstream generative & post-training benchmarks begin from the permanent `shard_104` (`11.309B`) and `shard_91` (`10.001B`) checkpoints.

---

## Abstract

We report the architecture, corpus engineering, cross-hardware optimizer systems work, and complete `0 → 11.309B`-token pretraining results for **Aleph-A-1B**, a `999,352,320`-parameter weight-tied looped transformer (`14` unique physical blocks executed across `24` logical depth steps via schedule `R=2, S=1`) trained across four heterogeneous accelerator tiers (`NVIDIA H100-80GB`, `RTX PRO 6000 G4-96GB`, `A100-SXM4-40GB`, and single-chip `16 GiB Google TPU v5e-1`). Starting from an inherited `2.663B`-token AdamW v1 parent (`dev_panel_gold` NLL `2.5860`), transitioning to a hybrid **Prime-RL v0.12.0 Muon** optimizer (`98` hidden physical matrices on Muon; tied embedding and `29` RMSNorms on FP32 AdamW), executing multi-round `2:1` / `3:1` cross-architecture Heterogeneous DiLoCo through `10.001B` (`shard_91`, constant `2.5e-4` LR), and completing a `1.309B`-token C0-continuous WSD cosine cooldown (`2.5e-4 → 2.5e-5`, `shard_92..104`) on curated formal-math, frontier-science, and research-synthesis corpora reduces held-out `dev_panel_gold` NLL by **`-0.5829` nats** to **`2.003061`** (`open_swe_resolved 1.3736`, `openthoughts3_gold 1.5625`, `research_taste_gold 2.9180`, `teichai_frontier_gold 2.1584`).

To eliminate single-chip `16 GiB` TPU HBM and PCIe bottlenecks without relaxing optimizer mathematics or precision, we diagnose PJRT allocator hazards (reshape-view `+1.696 GiB` copy-on-write spikes, mega-graph executable bloat, and per-segment DMA stalls) and introduce **`TransientSlabBucketTPUOptimizer`** paired with single-shape looped-block selective rematerialization (**`core4_ch1`**). Together they raise single-chip TPU v5e-1 Muon throughput from `4,380.7 pos/s` (`21.89 CU/100M shard`) to **`5,805.2 pos/s` isolated** and **`5,486–6,036 pos/s` in full-shard production (`16.4–17.5 CU/shard`, `-35%` to `-39%` cheaper per shard than `A100-40GB`)** while maintaining **`0.000000` bit-exact 128-tensor FP32 checkpoint parity** and staying below an enforced `85%` (`13.600 GiB`) HBM cap (`13.342 GiB`). Finally, we validate **cross-architecture Heterogeneous DiLoCo** (`NVIDIA CUDA` + `Google TPU XLA`, `H = 384` inner Muon steps = `100.66M` tokens/worker) both in two controlled `200M`-token replicates (`-0.0040` nats vs weight-matched Serial-SWA at `alpha = 1.0`, `+0.846` 128-tensor FP32 cosine alignment with serial descent) and across **more than 12 consecutive production rounds (`shard_53 → shard_103`)**, where `2:1` outer averaging remained monotonically beneficial even at the bottom of cosine decay (`lr = 2.88e-5`, `gpu_vs_tpu_weight_l2 = 55.2`, `-9.7 mnats` below TPU solo).

---

## 1. Introduction

Pretraining capable research-oriented language models outside hyperscale clusters presents three coupled systems bottlenecks:

1. **Fragmented, preemptible accelerator supply:** Independent research runs rarely hold homogeneous multi-node InfiniBand clusters for weeks; instead, compute arrives as transient single-chip allocations across heterogeneous GPU and TPU families (`H100`, `G4`, `A100`, `TPU v5e-1`) with 24-hour session ceilings and intermittent capacity shortages.
2. **Optimizer memory wall on 16 GiB accelerators:** Modern second-order / orthogonalized optimizers such as Muon [Jordan et al., 2024; Prime Intellect, 2025] reduce optimizer state by `30%` relative to FP32 AdamW, yet naive host-offloaded implementations on single-chip `16 GiB` TPU v5e-1 lose nearly half of wall time to PCIe transfers, scalar Newton-Schulz dispatch overhead (`98` separate kernel launches), and full activation rematerialization.
3. **Sample-efficiency risk in heterogeneous distributed training:** Combining a CUDA GPU and an XLA TPU asynchronously via infrequent outer synchronization (DiLoCo [Douillard et al., 2023]) raises a concrete scientific question under Muon: does `H = 384` inner steps (`100.66M` tokens per branch) on a constant high-learning-rate plateau incur a loss-per-token tax relative to serial training?

This technical report documents how **Aleph-A-1B** solves all three problems under a strict immutable-custody discipline: every corpus shard, replay sequence, recipe digest, optimizer placement map, and 128-shard FP32 checkpoint is hash-pinned and fail-closed verified before training or promotion.

---

## 2. Architecture, Optimizer Placement & Frozen 10B Recipe

### 2.1 Looped Weight-Tied Direct-A Architecture

Aleph-A-1B follows a frozen direct-pretraining specification (`RECIPE.json`, SHA-256 `58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87`):

| Property | Specification |
| :--- | :--- |
| **Unique parameters** | `999,352,320` (`14` unique physical transformer blocks + tied `49,152 × 2,048` embed/head + final RMSNorm) |
| **Logical execution schedule (`R=2, S=1`)** | `24` executed blocks: `[0, 1..10, 1..10, 11, 12, 13]` (`core_passes = 2`, `answer_passes = 1`, full gradient through all visits) |
| **Block geometry** | Width `2048`, `16` query heads, `4` KV heads (GQA `4:1`), RoPE base `10,000`, pre-RMSNorm, no bias, dropout `0` |
| **Feed-forward widths** | Shell & answer blocks `{0, 11, 12, 13}`: `ff = 8,192`; shared core blocks `{1..10}`: `core_ff = 8,960` |
| **Tokenizer & context** | Frozen SmolLM2 tokenizer (`vocab = 49,152`, SHA-256 `9ca9acddb652...`), document-isolated causal mask, `context = 2,048` |
| **Batch & schedule** | `262,144` non-padding positions/group (`128` packs × `2,048`), global valid-label CE denominator, grad clip `1.0`, peak LR `2.5e-4` (`200M` warmup, constant plateau through `16B`, cosine decay to `2.5e-5` at `20B`) |
| **Mixed precision** | BF16 dense compute, FP32 loss reduction, FP32 master weights, FP32 optimizer moments (`m`, `v`) |

Exporting the `14` physical blocks into an unrolled `24`-layer standard Llama inference graph expands storage to `1.67B` stored parameters (`3.35 GB` BF16 / `1.03 GB` Q4\_K\_M GGUF) while training optimizes only `999.35M` unique parameters — giving the effective depth of a 24-layer model within a `1B` parameter footprint that fits comfortably on single `16–24 GB` consumer accelerators.

### 2.2 Hybrid Prime-RL v0.12.0 Muon Placement & v2 Custody Contract

Every physical parameter has exactly one optimizer owner and receives one update per `262,144`-position group after accumulating gradients across all recurrent core visits and microbatches (`optimizer_placement.py`):

| Placement Arm | Muon Physical Matrices | Muon Parameters | AdamW Parameters | FP32 Optimizer State | Masters + Optimizer State |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pure `adamw` (v1 lineage, `0 → 2.663B`) | `0` | `0` | `999,352,320` | `7,994,818,560 B` (`7.45 GiB`) | `11,992,227,840 B` (`11.17 GiB`) |
| **Production hybrid `muon` (`2.663B → 10B`)** | **`98`** | **`898,629,632`** | **`100,722,688`** | **`4,400,300,032 B` (`4.10 GiB`)** | **`8,397,709,312 B` (`7.82 GiB`)** |
| Diagnostic `muon_core` | `70` | `655,360,000` | `343,992,320` | `5,373,378,560 B` (`5.00 GiB`) | `9,370,787,840 B` (`8.73 GiB`) |
| Diagnostic `muon_shell` | `28` | `243,269,632` | `756,082,688` | `7,021,740,032 B` (`6.54 GiB`) | `11,019,149,312 B` (`10.26 GiB`) |

**Why Prime-RL v0.12.0 Muon (`--muon-variant prime_v012`, `--migration-policy zero`):**
- On the matched 4-group Phase D pilot (`a6b1611b7894`), zero-initialized all-hidden-matrix hybrid Muon reduced gold dev NLL (`2.586917 → 2.573065`), outperforming mapped-momentum Muon (`2.583836`) and inherited AdamW (`2.632772`).
- We adopt the exact upstream **Prime-RL v0.12.0** unnormalized momentum (`0.95`), Nesterov input, `0.2 · sqrt(max(m, n))` update scale, and 5-step variable-coefficient BF16 Newton-Schulz orthogonalization (`prime-rl` commit `0c846e03b025`). Earlier CPU/synthetic screening (`DG-MUON-02A–G`, PR `#317`, `f05efc0e7bf0`) showed that FP32 norm + FP16 iterations lowered synthetic low-rank numerical error by `92.8%` vs BF16, yet *lost* reserved-orbit final loss to the incumbent (`0.074811` vs `0.072671`, `3/6` wins); we therefore retained the released BF16 polynomial schedule.
- **Versioned v2 Checkpoint Custody (`aleph.direct-a.hybrid-muon.v2`):** Each checkpoint atomically writes `128` individual FP32 tensor shards (`p0000.pt..p0127.pt`, `~7.82 GiB` total), `state.pt` (explicit separate `global_step`, `adamw_step`, `muon_step`, `absolute_positions`, `muon_lr_multiplier`, stream cursor, RNG states, and records), and `manifest.json` containing SHA-256 digests of every file plus recipe, tokenizer, placement, and parent lineage hashes. Cross-backend restores (`H100 ↔ A100 ↔ G4 ↔ TPU v5e-1`) validate every digest with TOCTOU re-verification and fail closed on any mismatch or non-finite value.

---

## 3. Corpus Engineering & Staged 10B Curriculum

All training data is pre-tokenized into immutable document-isolated `2,048`-token packs with frozen per-shard `index.json` and `REPLAY.json` SHA-256 digests (zero wraparound on exhaustion, strict train/eval root separation, and sparse `500M`-token checkpoint retention on HF).

### 3.1 Token Progression Through `11.309B`

| Tranche | Shards | Cumulative Positions | Optimizer & LR Schedule | Composition & Custody Notes |
| :--- | :--- | ---: | :--- | :--- |
| Pilot v2 (`aleph-direct-a-10m-v2`) | `group 0..39` | `10,000,000` | AdamW (v1) | Engineering & restart-parity pilot (`A100-40GB`) |
| `stage_400m_gold` | `group 1..1528` | `400,000,000` | AdamW (v1) | Early high-quality educational / STEM gold tranche |
| `stage_next450m` | `shard_01..09` | `850,625,536` | AdamW (v1) | Verified expansion intake (`group_3247`) |
| `stage_neon3110m` (Part A) | `shard_10..18` | `2,662,564,864` | AdamW (v1) | Terminal v1 parent (`group_10159_47197f52e40d`, baseline `dev_nll = 2.585987`) |
| `stage_neon3110m` (Part B) | `shard_19..31` | `3,960,964,096` | **Prime-RL v0.12 Muon (`2.5e-4`)** | First `1.30B` Muon continuation (`H100` + `A100`) |
| **`aleph-next-6b-v1` Phase I** | **`shard_32..76` (`45` shards)** | **`8,490,812,416`** | **Prime-RL v0.12 Muon (`2.5e-4`)** | `33%` `research_prose` · `20%` `general_anchor` · `20%` `math_reasoning` · `15%` `code_swe` · `12%` `lean_formal` |
| **`aleph-next-6b-v1` Phase II** | **`shard_77..91` (`15` shards)** | **`10,000,761,856`** | **Prime-RL v0.12 Muon (`2.5e-4`)** | `50%` `research_prose` (peak `personal_sieve` on `s78..81`; zero personal control `s83..91`) · `20%` `reasoning_swe` · `15%` `lean_formal` · `15%` `general_anchor` (rev `8039c3c1c9ee`) |
| **`dec2026_1b_anneal` Cooldown A** | **`shard_92..97` (`6` shards)** | **`10,604,741,632`** | **WSD Cosine (`2.5e-4 → 1.027e-4`)** | `10%` `dec2026_personal` · `37%` `research_prose_science` · `25%` `math_code_swe` (restoring `open_math_reasoning`) · `13%` `lean_formal` · `15%` `general_anchor` (rev `5c07d544c881`) |
| **`oaimath_twingold_lucid` Cooldown B** | **`shard_98..100` (`3` shards)** | **`10,906,731,520`** | **Stretched C0 Cosine (`1.027e-4 → 7.25e-5`)** | `24%` `frontier_lean_formal` (`openai/math` Lean + `TwinGoldFqt`) · `10.4%` `openai/math` preprints/traces + `Lucid-Computing` prose · `14%` `dec2026_personal` · `25%` `math_code_swe` (incl. `Lucid-Computing` code) · `11.6%` `science` · `15%` `general_anchor` (rev `873a3c4aa4cc`) |
| **`fullmonty_s101_104` Cooldown C** | **`shard_101..104` (`4` shards)** | **`11,309,384,704`** | **Stretched C0 Cosine (`7.25e-5 → 2.50e-5`)** | `46%` 1:1 interleaved **NeurIPS 2026 ArXiv (`99.8M`) + Tsinghua 2026 ArXiv (`85.5M`)** · `16%` `frontier_lean_formal` (`100%` remaining `TwinGoldFqt` + fresh `openai/math` Lean) · `6.14%` curated priority pack (privacy-filtered research PDFs + MoralityLab/RTG sites + Yudkowsky/Yampolskiy/Leahy/`theta` + full Thinking Machines Lab GitHub/docs/blogs + remaining `openai/math` preprints) · `12.9%` `math_code_swe` · `10%` `dec2026_personal` · `9%` `general_anchor` (all `dev_panel_gold` guarded; rev `873a3c4aa4cc`) |

### 3.2 Held-Out Validation Panel (`dev_panel_gold`)

Every shard boundary is evaluated on the pinned, train-excluded `dev_panel_gold` panel (`AlephFunk/aleph-10b-stage-400m-gold-v1` @ `615c72f4dc72`, `dev_index.json` SHA-256 `727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`) using **`65,536` positions per lane** (`262,144` total validation positions) across four distinct capability domains:
- `research_taste_gold` — frontier ML/scientific research judgment and experimental prose;
- `open_swe_resolved` — real-world software engineering patches and repository-level code;
- `openthoughts3_gold` — multi-step mathematical and algorithmic reasoning traces;
- `teichai_frontier_gold` — dense cross-domain reasoning and scientific synthesis.

---

## 4. Multi-Hardware Pretraining Trajectory (`2.66B → 6.18B` Tokens)

![Aleph-A-1B Pretraining NLL Trajectory](figures/fig1_pretraining_nll_trajectory.png)
*Figure 1: Held-out `dev_panel_gold` validation NLL (`65,536` pos/lane) across `3.51B` Prime-RL v0.12.0 hybrid Muon tokens (`shard_18 → shard_53`, `2.66B → 6.18B`), shaded by active accelerator tier. Note the `-0.1172`-nat step at `shard_32` (`-0.3822` nats on `open_swe_resolved`) upon entering `aleph-next-6b-v1`, and the `-0.060`-nat constant-LR exploration gap revealed by 3-point weight averaging (stars/diamonds).*

### 4.1 Verified Milestone Ledger (`data/shard_trajectory_s18_s53.json`)

| Milestone | Step (`Muon`) | Positions | Hardware (`remat`) | Wall / Shard | Overall NLL | `research_taste` | `open_swe` | `openthoughts3` | `teichai` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `shard_18` *(v1 parent)* | `10,159` (`0`) | `2.663B` | TPU v5e-1 (AdamW v1) | — | `2.585987` | — | — | — | — |
| `shard_20` | `10,927` (`768`) | `2.864B` | H100-80GB (`no_remat`) | `4,151s` | `2.519012` | `3.4635` | `2.1675` | `1.7939` | `2.6514` |
| `shard_23` *(500M)* | `12,079` (`1,920`) | `3.166B` | H100-80GB (`no_remat`) | `4,135s` | `2.489172` | `3.4200` | `2.1546` | `1.7747` | `2.6076` |
| `shard_26` | `13,231` (`3,072`) | `3.468B` | H100-80GB (`no_remat`) | `4,139s` | `2.478681` | `3.4257` | `2.1504` | `1.7513` | `2.5876` |
| `shard_28` *(500M)* | `13,999` (`3,840`) | `3.669B` | A100-40GB (`remat`) | `10,065s` | `2.478048` | `3.4211` | `2.1565` | `1.7448` | `2.5900` |
| `shard_31` *(tranche end)* | `15,112` (`4,953`) | `3.961B` | A100-40GB (`remat`, `345g`) | `9,070s` | `2.449852` | `3.3766` | `2.1104` | `1.7244` | `2.5883` |
| **`shard_32` *(6B shift)*** | `15,496` (`5,337`) | `4.062B` | A100-40GB (`remat`) | `10,040s` | **`2.332678`** | `3.3537` | **`1.7282`** | `1.7189` | `2.5301` |
| `shard_36` *(500M)* | `17,032` (`6,873`) | `4.464B` | G4 96GB (`no_remat`) | `7,948s` | `2.284911` | `3.3436` | `1.6467` | `1.6805` | `2.4691` |
| `shard_40` | `18,568` (`8,409`) | `4.867B` | G4 96GB (`no_remat`) | `7,942s` | `2.266467` | `3.3455` | `1.5950` | `1.6688` | `2.4567` |
| `shard_42` *(500M)* | `19,336` (`9,177`) | `5.068B` | H100-80GB (`no_remat`) | `4,134s` | `2.246901` | `3.3173` | `1.5764` | `1.6605` | `2.4337` |
| `shard_47` *(500M)* | `21,256` (`11,097`) | `5.572B` | A100-40GB (`remat`) | `10,008s` | `2.228578` | `3.2995` | `1.5606` | `1.6460` | **`2.4085`** |
| `shard_49` *(raw best)* | `22,024` (`11,865`) | `5.773B` | A100-40GB (`remat`) | `10,009s` | **`2.223335`** | `3.2918` | **`1.5484`** | `1.6335` | `2.4199` |
| `shard_52` *(500M)* | `23,176` (`13,017`) | `6.075B` | A100-40GB (`remat`) | `10,012s` | `2.225764` | `3.2900` | `1.5629` | `1.6263` | `2.4242` |
| `shard_53` *(TPU canon eval)* | `23,560` (`13,401`) | `6.176B` | A100-40GB (`remat`) | `~10,010s` | `2.225660` | **`3.2889`** | `1.5687` | **`1.6186`** | `2.4267` |
| **`shard_51..53` 3-pt SWA** | — | **`6.176B`** | Equal average `(s51+s52+s53)/3` | — | **`2.165588`** | **`3.2157`** | **`1.5044`** | **`1.5788`** | **`2.3637`** |

### 4.2 Three Key Empirical Observations

1. **Zero-seam multi-hardware portability:** The canonical run transitioned `H100-80GB → A100-40GB → G4-96GB → H100-80GB → A100-40GB → TPU v5e-1` without a single instability, gradient explosion, or checkpoint corruption. A single uninterrupted `22.63h` Colab A100 session (`colabutils` rotating 40m WS keepalive) completed `8` consecutive shards (`shard_46..53`, `805M` tokens) and auto-stopped cleanly at its wall guard.
2. **Corpus composition dominates marginal NLL (`shard_31 → shard_32`):** Transitioning from `stage_neon3110m` to `aleph-next-6b-v1` (introducing dedicated `15%` `code_swe`, `12%` `lean_formal`, `20%` `math_reasoning`, and `33%` `research_prose` lanes) dropped overall `dev_panel_gold` NLL by **`-0.1172` nats in a single `100M`-token shard** (`2.4499 → 2.3327`) — led by `-0.3822` nats on `open_swe_resolved` (`2.1104 → 1.7282`) — and sustained steady improvement across all four lanes through `6.18B`.
3. **High-LR constant-plateau exploration radius (`-0.060` nats SWA floor):** On the constant `lr = 2.5e-4` plateau, consecutive single-shard iterates oscillate by `±0.004–0.006` nats around `2.224–2.229`. Averaging just three consecutive checkpoints `(shard_51 + shard_52 + shard_53) / 3` collapses the stochastic exploration noise orthogonal to the loss valley and drops validation NLL by **`-0.0601` nats instantaneously** (`2.2257 → 2.1656`, pushing `research_taste_gold` from `3.2889 → 3.2157` and `open_swe_resolved` to `1.5044`). This confirms strong underlying basin progress well ahead of the terminal WSD cooldown.

### 4.3 Multi-Round Het DiLoCo Continuation & Full WSD Cosine Cooldown (`6.18B → 11.309B`, `data/anneal_trajectory_s82_s104.json`)

From `shard_54` through `shard_104`, production pretraining ran continuously via multi-round **`2:1` / `3:1` Heterogeneous DiLoCo** (`A100-40GB` or `G4-96GB` paired with `TPU v5e-1` running `TransientSlab + core4_ch1`), cleanly banking the permanent un-decayed **`10.001B` checkpoint (`shard_91`)** before executing a **C0-continuous two-segment WSD cosine cooldown** (`10.001B → 10.605B` pivot @ `1.027356e-4 → 11.309B` end @ `2.50e-5`, bit-for-bit verified across CUDA and XLA):

| Canonical Milestone | Step (`Muon`) | Positions | Round / Mode | End LR | Overall NLL | `research_taste` | `open_swe` | `openthoughts3` | `teichai` | `‖Δ_GPU−Δ_TPU‖₂` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `shard_82` *(Phase II peak)* | `34,696` (`24,537`) | `9.095B` | `round_A79` (`2:1`) | `2.50e-4` | `2.092393` | `3.0730` | `1.4544` | `1.5876` | `2.2548` | `243.99` |
| `shard_84` | `35,464` (`25,305`) | `9.296B` | `round_A82` (`1:1`) | `2.50e-4` | `2.096105` | `3.0852` | `1.4561` | `1.5792` | `2.2642` | `198.93` |
| `shard_87` *(500M)* | `36,616` (`26,457`) | `9.598B` | `round_A84` (`2:1`) | `2.50e-4` | `2.109843` | `3.1000` | `1.4722` | `1.5883` | `2.2791` | `239.16` |
| `shard_90` | `37,768` (`27,609`) | `9.900B` | `round_A87` (`2:1`) | `2.50e-4` | `2.116534` | `3.1074` | `1.4670` | `1.5966` | `2.2953` | `239.32` |
| **`shard_91` *(10B permanent)*** | `38,152` (`27,993`) | **`10.001B`** | `serial_s91` (`A100`) | `2.50e-4` | `2.163116` | `3.1703` | `1.4968` | `1.6493` | `2.3363` | — |
| `shard_94` *(Cooldown A1)* | `39,304` (`29,145`) | `10.303B` | `round_A91` (`2:1`) | `2.04e-4` | `2.088121` | `3.0581` | `1.4385` | `1.6092` | `2.2468` | `224.22` |
| **`shard_97` *(Cooldown A2)*** | `40,456` (`30,297`) | **`10.605B`** | `round_A94` (`2:1`) | `1.03e-4` | `2.049093` | `3.0012` | `1.4095` | `1.5772` | `2.2086` | `154.16` |
| **`shard_100` *(Cooldown B)*** | `41,608` (`31,449`) | **`10.907B`** | `round_A97` (`2:1`) | `7.25e-5` | `2.032953` | `2.9819` | `1.3908` | `1.5672` | `2.1922` | `95.30` |
| **`shard_103` *(Cooldown C1)*** | `42,760` (`32,601`) | **`11.209B`** | `round_A100` (`2:1`) | `2.88e-5` | `2.005021` | `2.9223` | **`1.3729`** | `1.5655` | `2.1596` | `55.19` |
| **`shard_104` *(11.309B FINAL)*** | `43,144` (`32,985`) | **`11.309B`** | `serial_s104` (`A100`) | **`2.50e-5`** | **`2.003061`** | **`2.9180`** | `1.3736` | **`1.5625`** | **`2.1584`** | — |

**Key findings from the `9.0B → 11.309B` completion phase:**
1. **Prospective A/B/A validation of corpus attribution (`SHARD_GAIN_INDEX.md`):** Zeroing `personal_sieve` across `shard_83..91` at constant `2.5e-4` LR completely flatlined `research_taste_gold` for `900M` tokens (`3.164–3.180` unmerged; `shard_90` merged regressed `+34.4 mnats` vs `shard_82`). Re-introducing curated synthesis on `shard_92` (with only `2.2%` LR decay, `2.50→2.44e-4`) immediately dropped unmerged `rt` by **`-43.3 mnats` in one shard**, followed by **`-59.6 mnats` in one round** on `round_A100` (`shard_101..103`, NeurIPS 2026 + Tsinghua 2026 + curated PDFs/sites/Thinking Machines + `TwinGoldFqt`/`openai/math` Lean), driving `rt` **`-252.3 mnats` below `shard_91`** (`3.1703 → 2.9180`).
2. **Heterogeneous DiLoCo remains effective throughout cosine decay:** As LR decayed `10×` (`2.50e-4 → 2.88e-5`), cross-architecture branch divergence shrank monotonically (`‖Δ_GPU−Δ_TPU‖₂`: `243.99 → 224.22 → 154.16 → 95.30 → 55.19`), yet `2:1` convex outer averaging continued beating every unmerged branch by `-9.7` to `-51.3 mnats` (`round_A100` merged `2.0050` vs `tpu_s103` `2.0147` and `a100_s102` `2.0115`).
3. **Resilient marathon reliability:** A single uninterrupted `A100-40GB` session (`colabutils` 35m rotating WS keepalive) completed **`7` full shards (`shard_95, 96, 98, 99, 101, 102, 104`, `705M` GPU tokens across `14.66h` post-hotswap)** with zero drops and cleanly handed off final `shard_104` (`130/130` files) with `>3h` margin before its 24h session ceiling.

---

## 5. Single-Chip 16 GiB TPU v5e-1 Systems Engineering (`DG-TPU-MUON-03..05`)

![Single-Chip TPU v5e-1 Muon Throughput and HBM Progression](figures/fig2_tpu_muon_throughput_hbm.png)
*Figure 2: Single-chip `16 GiB` TPU v5e-1 Prime-RL v0.12.0 Muon throughput (`pos/s`), compute cost (`CU / 100M shard`), and true PJRT allocator peak HBM (`GiB`) across all qualified and rejected arms (`DG-TPU-MUON-03/04/05`) plus full `384`-group production shards. All accepted arms preserve exact `0.000000` 128-tensor FP32 parity against scalar Muon and stay below the fail-closed `85%` (`13.600 GiB`) HBM ceiling.*

### 5.1 The Single-Chip `16 GiB` HBM Bottleneck

On a single Google Cloud `TPU v5e-1` (`16.000 GiB` HBM, `3.43 CU/hr`, native TorchTPU `PJRT API 0.116`), FP32 masters + hybrid Muon moments (`7.82 GiB`) plus activations cannot reside simultaneously in HBM. Consequently, `tpu_hybrid.py` keeps BF16 working weights and FP32 gradient accumulators on TPU and streams `3.72 GiB` of FP32 gradients D2H to host RAM every `262,144`-token group, dispatches BF16 5-step Newton-Schulz on TPU, updates FP32 masters/moments on host CPU, and streams `1.86 GiB` of updated BF16 weights back H2D.

In the unmodified incumbent `TPUHybridOptimizer`, this `update()` step consumed **`~28–30s` per group** alongside `31.86s` of fully checkpointed `fwd+bwd`, capping throughput at **`4,380.7 pos/s` (`21.89 CU/shard`)**.

### 5.2 Systematic Optimization & Negative-Result Post-Mortem

Every candidate arm was qualified under `FailClosedHBMGuard` (`<= 13.600 GiB` true PJRT allocator peak, fail-closed on missing telemetry), brand-new OS process `restart-worker` verification, standalone TPU injected-NaN tests, and offline 128-tensor FP32 `compare_tpu_v2` against `CanonicalWideBucket` (`tpu_gram03/` commits `38beff67` & `eee24984`):

| Milestone / Arm | Steady `fb` (`s`) | Steady `opt` (`s`) | Sustained `pos/s` | Compute `CU/sh` | True Peak HBM | 128-Tensor FP32 Parity | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| Incumbent scalar `TPUHybridOptimizer` (`98` dispatches) | `31.89` | `27.95` | `4,380.7` | `21.89` | `12.571 GiB` | Baseline | Incumbent |
| `DG-03` `CanonicalWideBucket` (`32` dispatches, isolated) | `31.83` | `26.62` | `4,485.2` | `21.38` | `12.620 GiB` | `0.000000` | Qualified |
| `DG-04` `coalesced_16mib` (persistent buffer) | `32.17` | `28.07` | `4,351.5` | `22.04` | `12.976 GiB` | `0.000000` | **Rejected** (`+1.9% < 5%`) |
| `DG-04` `coalesced_64mib` (persistent buffer) | `33.23` | `29.41` | `4,184.7` | `22.92` | `13.574 GiB` | `0.000000` | **Rejected** (regression + HBM cliff) |
| `DG-04` `kv_resident_16mib` (`+112 MiB` FP32 K/V) | `32.15` | `27.71` | `4,379.4` | `21.90` | `13.574 GiB` | `0.000000` | **Rejected** (HBM cliff) |
| `DG-05` `StreamedSlab` (concurrent CPU/TPU stream) | `31.89` | `15.03` | `5,587.2` | `17.17` | `12.623 GiB` | `0.000000` | **Rejected** (GIL/OpenMP slower) |
| `DG-05` `core4_ch2` (2-chunk vocab head) | `30.55` | `14.88` | `5,771.5` | `16.62` | `13.345 GiB` | `4.23e-2` (`adamw_m`) | **Rejected** (BF16 reduction drift) |
| **`DG-04B/05` `TransientSlab` (`24/24` remat, isolated)** | **`31.83`** | **`13.32`** | **`5,805.2`** | **`16.52`** | **`12.621 GiB`** | **`0.000000`** | **Promoted (`+29.4%` vs `DG-03`)** |
| **`DG-05B` `core4_ch1` (single-shape selective remat)** | **`30.58`** | `15.14`* | **`5,733.2`** | **`16.73`** | **`13.343 GiB`** | **`0.000000`** | **Promoted (`-1.28s` `fb`)** |
| **Prod 384g `shard_50` (`TransientSlab + core4_ch1`)** | `30.6` | `15.8` | **`5,486.4`** *(mean)* | **`17.48`** | **`13.342 GiB`** | Exact | **Production verified (`9049c411`)** |
| **Prod 384g `shard_53` (`TransientSlab + core4_ch1`)** | `30.6` | `15.3` | **`5,570.8`** *(mean)* | **`17.22`** | **`13.342 GiB`** | Exact | **Production verified (`e5330d29`)** |
| **Live `shard_54` (`TransientSlab + core4_ch1`, steady)** | `30.69` | `12.23–14.25` | **`5,832.7–6,116.4`** | **`16.44`** | **`13.341 GiB`** | Exact | **In flight** |

*\*`DG-05B` measured `core4_ch1` paired with `StreamedSlab` (`opt=15.14s`); pairing `core4_ch1` with `TransientSlab` (`opt=12.2–14.8s`) realized `5,571–6,116 pos/s` in full-shard production.*

### 5.3 Five Architectural Principles Uncovered on TorchTPU PJRT

1. **Exploit the idle `update()` HBM valley instead of persistent staging buffers:** Persistent `16–64 MiB` device buffers sat in HBM during peak `fwd+bwd` (pushing peak to `13.574 GiB`) and required per-segment `sync()` calls that broke DMA pipelining. In contrast, `TransientSlabBucketTPUOptimizer` allocates **zero persistent device buffers** across `fwd+bwd` (`12.621 GiB` peak), then constructs a single `3.72 GiB` transient `torch.cat` D2H slab during the idle `~6.2 GiB` post-backward window (`~9.9 GiB` transient peak `<< 12.62 GiB`), slashing D2H from `6.15–10.65s → 2.26–2.54s`.
2. **Avoid PJRT reshape-view H2D unpacking (`+1.696 GiB` CoW hazard) and unrolled mega-graphs (`+483 MiB`):** Unpacking a device H2D slab via `p.detach().reshape(-1).copy_(...)` or `_foreach_copy_` triggered a `+1.696 GiB` copy-on-write spike on the next forward pass (`12.57 → 14.27 GiB`, caught immediately by `FailClosedHBMGuard`). Pre-allocating **host-only** BF16 staging buffers populated while FP32 weights are L3-cache-hot and issuing direct `p.copy_(host_buf, non_blocking=True)` eliminates CoW bloat completely (`+0.002 GiB`, `2.39s` isolated).
3. **Overlap asynchronous `prime_bucket` NS with Host FP32 AdamW without Python GIL contention:** Pipelining the `32` canonical-wide `prime_bucket` calls asynchronously (reusing the `5` tiny compiled shapes with `+0.000 GiB` executable bloat) while running chunked Host FP32 AdamW (`embed.weight` + 29 norms) on the cloud CPU cut NS+AdamW from `14–16s → 3.4–4.4s`. Attempting finer-grained concurrent streaming (`StreamedSlab`) regressed due to Python GIL/OpenMP contention.
4. **Contiguous transpose for bitwise AVX parity:** On tall `(96, 32)` matrices, `w.add_(u_slab[slot].T)` took a scalar path differing by `1 ULP` (`9.3e-10`) from AVX2 FMA on contiguous buffers; materializing `u_batch[slot].T.contiguous()` restored exact `0.000000` (`rtol=0, atol=0`) parity across all 128 FP32 tensors.
5. **Single-shape selective rematerialization for looped transformers (`core4_ch1`):** Because `Aleph` loops two distinct FFN shapes (`ff=8192` shell/answer vs `core_ff=8960` shared core), un-rematting blocks of *both* shapes compiles two separate non-remat backward executables and breaches `13.600 GiB`. Un-rematting strictly the last `4` pass-2 core visits `{17, 18, 19, 20}` compiles **one** non-remat graph (`-1.28s/group`, `13.342 GiB`), and keeping the canonical unchunked vocab head (`head_chunks=1`) avoids the `4.23e-2` `adamw_m` BF16 reduction-order drift observed under `head_chunks=2`.

---

## 6. Cross-Architecture Heterogeneous DiLoCo (`NVIDIA A100` + `Google TPU v5e-1`)

![Heterogeneous DiLoCo Round-1 and Round-2 Replicates](figures/fig3_het_diloco_replicates.png)
*Figure 3: Two independent `200M`-token cross-architecture Heterogeneous DiLoCo replicates (`1× NVIDIA A100 CUDA` + `1× Google TPU v5e-1 XLA`, `H = 384` inner Muon steps). (A) Outer step-size `alpha` sweep showing the valley-floor minimum at `alpha = 0.7` and high-LR basin-wall overshoot at `alpha ≥ 1.5`. (B) Weight-matched Serial-SWA vs Het DiLoCo proving `0.000%` sample-efficiency tax and `-0.0040` nats improvement at `alpha = 1.0` in both replicates.*

### 6.1 Experimental Protocol & Cross-Hardware Parity

In both independent replicates (**Round 1:** anchor `shard_48`, workers `A100 shard_49` + `TPU shard_50` vs serial `48→49→50`; **Round 2:** anchor `shard_51`, workers `A100 shard_52` + `TPU shard_53` vs serial `51→52→53`), both arms start from the exact same `v2` checkpoint and consume the **exact same `201,326,592` disjoint training tokens** under identical `Prime-RL v0.12.0` Muon (`H = 384` inner steps, `lr = 2.5e-4`). Given worker pseudo-gradients $\Delta_{\text{A100}} = \theta_0 - \theta_{\text{A100}}$ and $\Delta_{\text{TPU}} = \theta_0 - \theta_{\text{TPU}}$, we evaluate:

$$\theta(\alpha) = \theta_0 - \alpha \cdot \frac{\Delta_{\text{A100}} + \Delta_{\text{TPU}}}{2}$$

All baselines, merges, and weight-matched Serial-SWA controls were evaluated on the identical canonical `dev_panel_gold` (`65,536` pos/lane) TPU forward pass (independently verified against A100 CUDA `dev_panel_gold` within `+0.00010` to `+0.00016` nats on every checkpoint).

### 6.2 Exact Replication Across Two Independent 200M-Token Rounds (`data/het_diloco_replicates.json`)

| Metric (`65,536` pos/lane `dev_panel_gold`) | Round 1 (`s48 → {49, 50}`) | Round 2 (`s51 → {52, 53}`) | Interpretation |
| :--- | :---: | :---: | :--- |
| Raw anchor NLL (`s48` / `s51`) | `2.224159` | `2.224310` | Shared starting point |
| Raw serial terminal NLL (`s50` / `s53`) | `2.229348` | `2.225660` | Constant-LR iterate |
| Het DiLoCo `alpha = 1.0` (`0.5·A100 + 0.5·TPU`) | **`2.179076`** | **`2.176602`** | Pure convex worker average |
| Weight-matched Serial Tail `(0.5·s_{k+1} + 0.5·s_{k+2})` | `2.183031` | `2.180693` | Matched 2-pt serial SWA |
| **Net Delta (`DiLoCo alpha=1.0 − Serial Tail`)** | **`-0.003955`** *(4/4 lanes)* | **`-0.004091`** *(4/4 lanes)* | **DiLoCo beats matched serial (~0.8–1.0 shard gain)** |
| Het DiLoCo `alpha = 0.8` (`0.2·anc + 0.4·w1 + 0.4·w2`) | **`2.169867`** | **`2.167940`** | 3-pt convex combination |
| Weight-matched Serial 3-pt `(0.2·anc + 0.4·s1 + 0.4·s2)` | `2.169904` | `2.168292` | Exact matched weight vector |
| **Net Delta (`DiLoCo alpha=0.8 − Serial 3-pt`)** | **`-0.000037`** | **`-0.000352`** | **`0.000%` sample-efficiency tax** |
| Best instantaneous merge (`alpha = 0.7`) | **`2.168458`** (`rt 3.2199`) | **`2.166947`** (`rt 3.2176`, `ot3 1.5789`) | Valley-floor optimum |
| `100M` solo midpoints (`0.5·anc + 0.5·worker`, R1) | `A100 2.1819` / `TPU 2.1856` | — | 200M merge beats both 100M midpoints by `-0.013` to `-0.017` |
| `‖Δ_A100‖₂` / `‖Δ_TPU‖₂` / `‖Δ_serial‖₂` (All 1B) | `147.44` / `149.98` / `203.41` | `147.27` / `149.77` / `203.26` | Identical cross-hardware step scale |
| `cos(Δ_A100, Δ_TPU)` (All / Muon 2D / AdamW) | `+0.1165` / `+0.1126` / `+0.1778` | `+0.1145` / `+0.1107` / `+0.1754` | Weakly correlated branch noise |
| **`cos(Δ_serial, avg(Δ_A100, Δ_TPU))` (All)** | **`+0.8475`** | **`+0.8457`** | **High-dimensional descent alignment** |
| **`cos(Δ_serial, avg)` (Muon 2D / AdamW)** | **`+0.8445` / `+0.8955`** | **`+0.8426` / `+0.8952`** | **Reproduced to 3 sig figs** |

**Why `alpha = 1.0` Het DiLoCo outperformed weight-matched Serial-SWA by `-0.0040` nats in both replicates:** Consecutive serial checkpoints `s_{k+1}` and `s_{k+2}` share `384` steps of common trajectory noise from `s_{k+1}`. Two parallel workers branching from `s_k` onto disjoint shards under distinct CUDA/XLA numerics exhibit lower cross-branch noise correlation (`cos = +0.115`) while preserving `+0.846` directional alignment with the true `200M`-token serial descent vector — yielding stronger variance reduction per token at `alpha = 1.0`. Conversely, pushing `alpha ≥ 1.5` without outer Nesterov momentum or LR decay overshoots the valley wall (`alpha = 1.5 → 2.2388`, `alpha = 2.0 → 2.3545`).

### 6.3 Zero-Duplication `2:1` Heterogeneous Pairing Architecture

Because `A100-40GB` (`2.82 hr/shard`) is `1.8×` faster than optimized `TPU v5e-1` (`5.05 hr/shard`), pairing them in a **`2:1` proportional round** eliminates straggler stalls and repeated shards:
- From shared canonical anchor `shard_A`, **A100** trains `shard_{A+1} → shard_{A+2}` (`5.64h`) while **TPU v5e-1** trains disjoint `shard_{A+3}` (`5.05h`).
- Upon completion, the TPU VM streams `a100_s{A+2}` once in exact FP32, merges weights and optimizer moments in-place with exact convex `2:1` weighting ($\frac{2}{3}\theta_{\text{A100}} + \frac{1}{3}\theta_{\text{TPU}}$ on `weight`, `m`, and strictly nonnegative AdamW `v`), verifies `dev_panel_gold` fail-closed, and publishes canonical `shard_{A+3}` (`~10 min` sync handoff every `300M` tokens = `> 94%` fleet duty cycle, **`1.55×` wall-clock speedup**, and **`~23.7` blended CU/shard** vs `26.8` solo A100).

---

## 7. Compute Economics & Scaling Implications

Combining our measured wall-clock throughput across all four accelerator tiers with published Google Cloud TPU v5e pricing illuminates where single-chip, pod-level FSDP, and decentralized community compute each win for `1B`-class looped models (`100M`-token shard basis):

| Compute Tier | Measured / Projected Rate | Wall / Shard | Compute Cost / Shard | Key Trade-off |
| :--- | :---: | :---: | :---: | :--- |
| **Colab `A100-SXM4-40GB` (`remat`)** | `10,058 pos/s` | `2.82 hr` | `26.80 CU` (`~$2.68` @ `$0.10/CU`) | High single-stream speed; intermittent slot 503s |
| **Colab `G4 / RTX PRO 6000 96GB` (`no_remat`)** | `12,670 pos/s` | `2.21 hr` | `19.80 CU` (`~$1.98`) | Strong VRAM headroom; scarce slot availability |
| **Colab `TPU v5e-1` (`TransientSlab + core4_ch1`)** | `5,571–5,833 pos/s` | `4.8–5.1 hr` | **`16.44–17.48 CU`** (`~$1.65–$1.75`) | **Best Colab CU efficiency (`-35%` vs A100)**; high availability |
| **Het DiLoCo `2:1` (`1× A100 + 1× TPU v5e-1`)** | `~15,600` combined | **`~1.93 hr`** | **`~23.7–24.7 CU`** | **`1.55×` faster than A100 solo**, `-11%` CU/shard, `0%` loss tax |
| **Hyperstack `H100-80GB` (`no_remat`)** | `24,310 pos/s` | `1.15 hr` | On-demand cash (`~$2.30–$2.75`) | Fastest single-chip burst throughput (`2.4×` A100) |
| **GCP Spot `TPU v5e-4/8` FSDP** *(projected)* | `~9.5–10k pos/s/chip` | `~0.38 hr` (`v5e-8`) | **`~$1.75–$2.00`** (`$0.60/chip-hr`) | Multi-chip `64–128 GiB` HBM eliminates host offload & remat, neutralizing Colab's `2×` hourly discount |
| **Decentralized `3090/4090` SparseLoCo** *(projected)* | `~3–6.5k pos/s/GPU` | — | **`~$1.35–$1.90`** *(incl. `15%` overhead)* | Fits `1B` model on 1 consumer GPU; `~15–20 MB` SparseLoCo syncs; largest real tax is anti-gaming verification (`5–15%`) |

Two architectural takeaways follow directly from this table:
1. **Single-chip HBM offload erases retail hourly discounts:** At retail CU pricing (`$0.10/CU`), our heavily optimized single-chip Colab TPU v5e-1 (`$1.75/shard`) matches GCP Spot `v5e-4/8` FSDP (`~$1.85/shard`) because sharding `7.82 GiB` of FP32 optimizer state across `64–128 GiB` of ICI-linked HBM removes the `~35%` PCIe/CPU offload step and `~20%` remat overhead.
2. **A `1B` looped architecture is uniquely suited to permissionless consumer-GPU training & post-training:** Unlike 72B decentralized runs such as Covenant-72B [Templar / Covenant AI, 2026] — which still required multi-GPU peers (`8× H100`-class) to hold sharded weights — Aleph-A-1B fits inside a single `24 GB` RTX 3090, shrinking SparseLoCo (`146×` compressed) outer syncs to `~15–20 MB` and enabling open post-training / verifiable Lean & dyadic rollout swarms with minimal algorithmic tax.

---

## 8. Negative Results, Limitations & Roadmap to 10B

### 8.1 Preserved Negative Findings

In keeping with DataGoblin's research discipline, all negative and rejected arms remain documented with full receipts:
- **FP16 Newton-Schulz iterations (`PR #317`, `f05efc0e`):** `-92.8%` lower synthetic low-rank numerical error than BF16, but lost reserved-orbit final loss (`0.074811` vs `0.072671`). Not promoted.
- **Persistent bounded transfer coalescing (`16/32/64 MiB`) & partial K/V FP32 residency (`DG-TPU-MUON-04`):** Failed the `+5%` gate (`+1.91%`, `+0.25%`, `-2.00%`, `+2.56%`) due to per-segment `sync()` stalls and `13.574 GiB` HBM saturation.
- **Device-side H2D slab unpacking & unrolled 30-matrix NS mega-graphs (`DG-TPU-MUON-04A`):** Triggered `+1.696 GiB` PJRT reshape-view CoW spikes (`14.515 GiB > 13.600 GiB` guard) and `+483 MiB` executable bloat.
- **Concurrent CPU/TPU batch streaming (`StreamedSlabBucketTPUOptimizer`, `DG-TPU-MUON-05`):** Regressed `opt` (`14.8–15.1s` vs `TransientSlab` `13.2–14.8s`) from Python GIL/OpenMP contention.
- **Sequence-chunked vocabulary cross-entropy head (`head_chunks=2`, `DG-TPU-MUON-05`):** Introduced `4.23e-2` `adamw_m` and `1.70e-4` weight drift vs canonical unchunked BF16 backward reduction; rejected.
- **Aggressive Round-1 outer step sizes (`alpha ≥ 1.5`, `DG-HET-DILOCO-01`):** Overshot the constant-LR loss valley (`1.5 → 2.2388`, `1.75 → 2.2891`, `2.0 → 2.3545`).

### 8.2 Completed Milestones & Post-Training Handoff

1. **Pretraining 100% Complete (`11.309B` tokens, `shard_104`):** Both the permanent un-decayed **`10.001B` checkpoint (`shard_91`, `2.1631`)** and the final WSD cosine-annealed **`11.309B` terminal checkpoint (`shard_104`, `2.0031`, `rt = 2.9180`, `tc = 2.1584`, `swe = 1.3736`, `ot3 = 1.5625`)** are verified (`130/130` files each) and archived on private Hugging Face (`AlephFunk/aleph-10b-stage-100m-checkpoints` @ squashed head `1457d4357e1d`).
2. **Multi-round post-merge convergence validated:** Production Het DiLoCo completed `>12` sequential merged rounds (`shard_53 → shard_103`) across both constant-LR plateau (`2.5e-4`) and C0-continuous cosine cooldown (`2.5e-4 → 2.88e-5`) with monotonic branch-distance contraction (`244 → 55`) and consistent merge lift over solo workers.
3. **Next phase — Post-Training & Downstream Evaluation:** Downstream SFT/RL/dyadic post-training (including curated `openai/math`, `TwinGoldFqt`, `Lucid-Computing`, `Downloads/sites`, `Thinking Machines`, and BPD/TraceFixer verification gyms) and unrolled 24-layer GGUF/NPU export now proceed directly from canonical `shard_104` (`v2_step_43144_dea91a630487`).

---

## 9. Reproducibility & Immutable Provenance Ledger

| Artifact / Pin | Immutable Identifier |
| :--- | :--- |
| **Frozen Recipe (`RECIPE.json`)** | SHA-256 `58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87` |
| **Frozen Tokenizer (`SmolLM2`)** | SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| **Held-Out Dev Panel (`dev_panel_gold`)** | `AlephFunk/aleph-10b-stage-400m-gold-v1` @ `615c72f4dc72bd1c8f9fc8247ae31b45461fc6f2` (`dev_index.json` SHA-256 `727c93abc865...`) |
| **Curated Corpus (`shard_32..91`)** | `AlephFunk/aleph-next-6b-v1` @ `8039c3c1c9eeaa092032a07e30d61c4ae79822a7` (`10,000,761,856` positions) |
| **Cooldown Corpus (`shard_92..97`)** | `AlephFunk/aleph-next-6b-v1` @ `5c07d544c881ba08488c1bf15d27c58571e2b4cf` (`10,604,741,632` positions) |
| **Full Monty Final Corpus (`shard_98..104`)** | `AlephFunk/aleph-next-6b-v1` @ `873a3c4aa4ccd8bc30c491d79ecdb3ffff4ff10a` (`11,309,384,704` positions) |
| **Checkpoint Repo (Squashed Head)** | `AlephFunk/aleph-10b-stage-100m-checkpoints` @ `1457d4357e1d6ec2d2b335694c34abe9abbb5eff` |
| **Immutable v1 Parent (`shard_18`)** | `runs/stage_neon3110m_tpu_v5e1/shard_18/group_10159_47197f52e40d` (SHA-256 `223ae9b59360...`) |
| **Permanent 10B Un-decayed (`shard_91`)** | `runs/dg_cuda_overnight_01_prime_v012/shard_91/v2_step_38152_da1872132917` (SHA-256 `4df5cf62b6a7...`) |
| **Cooldown Pivot (`shard_97`, `10.605B`)** | `runs/dg_cuda_overnight_01_prime_v012/shard_97/v2_step_40456_18489b21ec1c` (SHA-256 `a35072fb098b...`, NLL `2.049093`) |
| **Cooldown B (`shard_100`, `10.907B`)** | `runs/dg_cuda_overnight_01_prime_v012/shard_100/v2_step_41608_b415376c2e33` (SHA-256 `1e79895fb60a...`, NLL `2.032953`) |
| **Cooldown C1 (`shard_103`, `11.209B`)** | `runs/dg_cuda_overnight_01_prime_v012/shard_103/v2_step_42760_85d0aa797945` (SHA-256 `d48e33601599...`, NLL `2.005021`) |
| **Terminal 11.309B Final (`shard_104`)** | `runs/dg_cuda_overnight_01_prime_v012/shard_104/v2_step_43144_dea91a630487` (SHA-256 `eed8151422bf...`, NLL **`2.003061`**) |
| **`DG-TPU-MUON-04` Qualification Commit** | [`38beff67`](https://github.com/MoralityLabAI/DataGoblin/commit/38beff67b1b5794a94fb3e50e05d6b90402e60a0) (`research/dg-tpu-muon-03-gram-buckets`) |
| **`DG-TPU-MUON-05` Isolated & `core4_ch1` Commit** | [`eee24984`](https://github.com/MoralityLabAI/DataGoblin/commit/eee249841b4d260ddfde84b44b936e9b60044823) (`research/dg-tpu-muon-03-gram-buckets`) |
| **`DG-HET-DILOCO-01` Dual-Replicate Commit** | [`fc1e4279`](https://github.com/MoralityLabAI/DataGoblin/commit/fc1e42796f07dc40f1034431dd23a94ad09d7b02) (`research/dg-tpu-muon-03-gram-buckets`) |

To deterministically regenerate all three figures from the committed JSON ledgers:
```bash
python papers/pretraining/generate_figures.py
```

---

## References

- Allal, L. B., et al. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*. HuggingFaceTB.
- Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2019). *Universal Transformers*. ICLR 2019.
- Douillard, A., Feng, Q., Rusu, A. A., Chhaparia, R., Donchev, Y., Kuncoro, A., Ranzato, M., Szlam, A., & Shen, J. (2023). *DiLoCo: Distributed Low-Communication Training of Language Models*. arXiv:2311.08105.
- Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv:2502.05171.
- Hu, S., et al. (2024). *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies* (Warmup-Stable-Decay / WSD). arXiv:2404.06395.
- Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization* (SWA). UAI 2018.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024). *Muon: An optimizer for hidden layers in neural networks*.
- Prime Intellect (2025). *prime-rl* Muon v0.12.0 optimizer reference (`0c846e03b025a65b3c9a62a439f547a48ecc938a`).
- Templar / Covenant AI (2025–2026). *SparseLoCo & Covenant-72B: Communication-Efficient Decentralized Pretraining over Commodity Internet*.
