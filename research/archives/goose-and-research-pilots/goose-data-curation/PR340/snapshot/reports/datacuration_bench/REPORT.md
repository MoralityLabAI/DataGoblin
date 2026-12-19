# DataCuration-Bench v1: Skill Execution, InkyMini/Data Ogre Hill-Climb, and Basil-1B BPD-Signal NPU Round-Trip

## Executive Summary

We executed the upgraded `/data-curation` Goose GDK skill end-to-end, built a deterministic exact-verifier benchmark environment (`DataCuration-Bench v1`, aligned with GoblinBench split-custody, anti-saturation, retention, and Thinking-Channel Fidelity controls), and ran a three-plane adapter hill-climb campaign across:

1. **Plane 1 — Tinker Free Tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `$0.00` paid spend):** Head-to-head against `inkymini_base` and three standing Data Ogre adapters (`data_ogre_01_positive`, `data_ogre_01_native`, and `data_ogre_gb5_champion @ 5fee39eb`). Authentic Context-Distilled Best-of-4 STaR (`inky_curation_star_r1`) internalizes the `/data-curation` rulebook into LoRA weights, lifting closed-book untouched OOD exact-match from **`0.0000–0.0278` to `0.5556` (`20/36`, `+52.8` to `+55.6 pp`, `19W/0L` to `20W/0L` paired wins, reason F1 `0.7898`)** while holding **`1.0000` (`12/12`)** formal-series retention and cutting prompt length by ~700 tokens/call.
2. **Plane 2 — Live AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM, `< 1` CPU core):** Evaluated vanilla `Basil-1B` (`Q4_1+Q8_0`, `0.72 GB`) via Dexy's `BasilNPURunner.generate_batched` (`bs=4`, `eb_t030`, `n_loops=4`). Vanilla Basil-1B exhausts its 192-token budget inside `<think>` (`0/24` exact, `0/24` valid JSON, `1.04 sys_tps`, matching BF16 GPU behavior).
3. **Plane 3 — RTX 5080 GPU (`vramorama`-scheduled) BPD-Signal Basil-1B LoRA Hill-Climb + Live XDNA2 NPU Round-Trip:** Compared vanilla BF16, a matched uniform DUO LoRA control (`basil_1b_lora_std`), Round 1 BPD-signal LoRA (`basil_1b_lora_bpd_r1`), and failure-first Round 2 BPD hill-climb (`basil_1b_lora_bpd_r2`). Standard uniform LoRA suffers majority-class collapse (`35/36` `"rejected"` on `dev`, `0/36` OOD exact). BPD-guided two-round hill-climbing shifts sensitivity from coda layers (R1) to prelude layers (R2) under 4-visit Recurrent Trajectory Protection (`layers["6"]`), reaching **`4/36` (`0.1111`)** untouched OOD exact-match (`+0.1111` vs both vanilla and uniform LoRA, `4W/0L/32T`, 95% CI `[0.0278, 0.2222]`, reason F1 `0.1944`). Converting the merged BF16 winner to `Q4_1+Q8_0` (`0.72 GB`) and running it **live on AMD XDNA2 NPU (`0 MiB` GPU VRAM)** yields **`3/36` (`0.0833`)** untouched OOD exact-match (`3W/0L` vs vanilla, statistically indistinguishable from BF16 GPU `[-0.1389, +0.0556]`), **`0.9167` valid JSON**, and a **`9.83×` live NPU wall-time speedup** over vanilla Basil-1B on the matched 24-task `dev` slice (`450.6s` vs `4,429.9s`).

---

## Decision Gates

| Gate | Status | Evidence |
|---|---|---|
| `SKILLS_INTEGRITY_PASS` | **PASS** | `skills/` tree audit clean (`11` files, `0` errors: `data-curation`, `datagoblin-hillclimb`) |
| `ZERO_LEAKAGE_PASS` | **PASS** | Real `curate()` split-custody manifest: `curate_leakage_roots = 0`, zero train/dev/ood root overlap |
| `ORACLE_PARITY_PASS` | **PASS** | Executable `curate()` + `curation_audit` oracle scores `1.0000` on `dev` (36), `ood` (36), `retention` (12) |
| `ANTI_SATURATION_PASS` | **PASS** | Random-legal exact-match: `dev=0.1111`, `ood=0.0278`, `retention=0.0000` (`<= 0.50` gate) |
| `INKY_HILLCLIMB_PASS` | **PASS** | Dev-selected `inky_curation_star_r1` beats all 4 standing baselines on untouched OOD by `+52.8` to `+55.6 pp` (`0` paired losses, `12/12` retention, `$0.00` spend) |
| `INKY_RLVR_R2_GAIN_PASS` | **FAIL (preserved)** | `inky_curation_rlvr_r2` (`cispo`, 6 rounds) regressed on `dev` (`0.8333 -> 0.7222`) and `ood` (`0.5556 -> 0.4722`); correctly rejected by the frozen `dev` gate |
| `BASIL_BPD_HILLCLIMB_PASS` | **PASS** | Dev-selected `basil_1b_lora_bpd_r2` beats vanilla BF16 and matched uniform LoRA control on untouched OOD (`4/36` vs `0/36`, `4W/0L`, 95% CI `[+0.0278, +0.2222]`) |
| `BASIL_RETENTION_EXACT_PASS` | **FAIL (preserved)** | All Basil-1B arms scored `0/12` exact on `retention_formal_series` under the 192-token budget (format_valid improved `0.667 -> 1.000`, but 1B DUO lacked arithmetic chain-of-thought precision) |
| `NPU_ROUNDTRIP_PASS` | **PASS** | Converted `Q4_1+Q8_0` `basil_1b_bpd_r2_npu` runs live on AMD XDNA2 NPU at **`0 MiB` GPU VRAM**, achieving **`9.83×` wall speedup** vs vanilla NPU on matched `dev_24` and **`3/36` (`0.0833`)** untouched OOD (`3W/0L` vs vanilla) |

---

## 1. Skill Execution & DataCuration-Bench v1 Design

- **Frozen Pack SHA-256:** `8d47a1ed3d5e39940608feaf82941d462b97e2f157abd8ea4e69a798090e51d5`
- **Splits:** `train = 96`, `dev = 36` (6 per family), `ood = 36` (6 per family, held-out unseen parameter regimes & combinations), `retention = 12` (exact `Fraction` formal power-series coefficients).
- **Six Exact-Verifier Task Families:**
  1. `split_custody_curate` (backed directly by `datagoblin.hillclimb.curate.curate`)
  2. `compact_rsi_saturation_conditioning` (`audit_row` CompactRSI anti-saturation, relational features, conditioning tax, `det < 0` cliff)
  3. `compact_rsi_separatrix_consortium` (`audit_row` jet foldback, saddle-node ghost, consortium loci, sleep mining)
  4. `lean_cleanroom_provenance_axioms` (`audit_row` provenance, 64-hex SHA-256, `autoImplicit`, registered axioms, compiler trust)
  5. `lean_vacuity_bounds_mutations` (`audit_row` vacuity conflict, nonvacuity witness, weaker bound mismatch, mutation controls, joint import, Rosetta links)
  6. `atlas_monotonicity_and_triage` (`audit_atlas_history` monotone loci/bound regression across cycles)
- **Why Closed-Book Skill Internalization (`--closed-book`)?**
  - On the **Open-Book reference ceiling** (`openbook_inkymini_ref.json`, full ~850-token `SKILL_RULEBOOK` pasted verbatim in the prompt), `inkymini_base` already achieves **`34/36` (`0.9444`)** on `dev` (`disp=1.0000`, `f1=0.9852`, `fa=0`, `mean_tokens=630.53`, `ret=12/12`), leaving only 2/36 headroom and masking skill internalization behind prompt copying.
  - On **Closed-Book Skill Internalization** (~160-token compact prompt, ~700 prompt tokens saved per call), `inkymini_base` drops to **`2/36` (`0.0556`)** on `dev` and **`1/36` (`0.0278`)** on `ood`, providing massive anti-saturated headroom to test whether adapters truly internalize the `/data-curation` rulebook into weights.

---

## 2. Plane 1: InkyMini & Standing Data Ogre Hill-Climb (Tinker Free Tier, `$0.00`)

All evaluations used bit-exact `HfInkling2Renderer` (`effort=0.2`, `temperature=0.0`, `seed=0`, `cap=2048`) on `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Training obeyed the **Thinking-Channel Fidelity Law**: Round 1 rolled out the live parent (`data_ogre_01_positive`) with the `/data-curation` rulebook in context (unprivileged authentic Inkling `<think>` traces, zero oracle hints), filtered to concise verified exact hits (`<= 1,100` tokens), passed them through real DataGoblin `curate()` split-custody (`101` curated datums, `0` leakage roots, `94,057` total tokens, `49,825` supervised tokens), and paired them with the compact closed-book student prompt for 6 epochs (`78` steps, peak LR `1.2e-4`, cosine decay). Round 2 mined R1's failing closed-book `train` roots (`12` hard roots; R1 `train[:48]` exact = `0.7708`) and ran 6 live `seed=None` `cispo` RLVR rounds (`lr=3.0e-5`, 4 rollouts/task). All run-owned temporary Tinker checkpoints were deleted (`0` leftover).

### Closed-Book Benchmark Table (Plane 1)

| Arm | `dev` Exact (36) | `dev` Disp | `dev` F1 | `ood` Exact (36) | `ood` Disp | `ood` F1 | `ood` FA | `ood` Mean Tok | `ood` Exact/1k Tok | Retention (12) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: `inkymini_base` (open-book)* | *0.9444 (34/36)* | *1.0000* | *0.9852* | — | — | — | — | — | — | *1.0000* |
| `inkymini_base` | `0.0556` (2/36) | `0.3611` | `0.0556` | `0.0278` (1/36) | `0.3611` | `0.0556` | `1` | `857.6` | `0.0324` | `1.0000` |
| `data_ogre_01_positive` (parent) | `0.0556` (2/36) | `0.3333` | `0.0741` | `0.0000` (0/36) | `0.3611` | `0.0139` | `2` | `742.4` | `0.0000` | `1.0000` |
| `data_ogre_01_native` | `0.0833` (3/36) | `0.3889` | `0.1157` | `0.0278` (1/36) | `0.3889` | `0.0556` | `2` | `581.7` | `0.0478` | `1.0000` |
| `data_ogre_gb5_champion` (`5fee39eb`) | `0.0556` (2/36) | `0.3333` | `0.1019` | `0.0278` (1/36) | `0.3889` | `0.0556` | `2` | `629.2` | `0.0442` | `1.0000` |
| **`inky_curation_star_r1` (Dev Winner)** | **`0.8333` (30/36)** | **`0.8889`** | **`0.8833`** | **`0.5556` (20/36)** | **`0.6944`** | **`0.7898`** | `2` | `749.8` | **`0.7409`** | **`1.0000`** |
| `inky_curation_rlvr_r2` (`cispo`) | `0.7222` (26/36) | `0.8333` | `0.7833` | `0.4722` (17/36) | `0.6667` | `0.6491` | `4` | `754.3` | `0.6261` | `1.0000` |

### Paired Untouched OOD Bootstrap Comparisons (`n = 36`, 4,000 resamples)

| Comparison | Exact-Match Delta | Wins / Losses / Ties | 95% Bootstrap CI |
|---|---:|---:|---|
| `inky_curation_star_r1` vs `inkymini_base` | **`+0.5278`** | **`19 / 0 / 17`** | **`[+0.3611, +0.6944]`** |
| `inky_curation_star_r1` vs `data_ogre_01_positive` | **`+0.5556`** | **`20 / 0 / 16`** | **`[+0.3889, +0.7222]`** |
| `inky_curation_star_r1` vs `data_ogre_01_native` | **`+0.5278`** | **`19 / 0 / 17`** | **`[+0.3611, +0.6944]`** |
| `inky_curation_star_r1` vs `data_ogre_gb5_champion` | **`+0.5278`** | **`19 / 0 / 17`** | **`[+0.3611, +0.6944]`** |

### Per-Family Untouched OOD Breakdown (`inky_curation_star_r1`)

- `atlas_monotonicity_and_triage`: exact `1.0000` (`6/6`), F1 `1.0000`, FA `0`
- `split_custody_curate`: exact `0.8333` (`5/6`), F1 `0.8333`, FA `0`
- `compact_rsi_separatrix_consortium`: exact `0.6667` (`4/6`), F1 `1.0000`, FA `0`
- `compact_rsi_saturation_conditioning`: exact `0.3333` (`2/6`), F1 `0.9167`, FA `0` (high reason recall; remaining misses are quarantine-vs-reject precedence boundary slips)
- `lean_cleanroom_provenance_axioms`: exact `0.3333` (`2/6`), F1 `0.5778`, FA `0`
- `lean_vacuity_bounds_mutations`: exact `0.1667` (`1/6`), F1 `0.4111`, FA `2` (hardest closed-book multi-flag Lean family)

**Honest R2 Negative Result:** Round 2 `cispo` RLVR degraded both `dev` (`0.8333 -> 0.7222`) and `ood` (`0.5556 -> 0.4722`, FA `2 -> 4`). With only 12 mined hard train roots and 6 off-policy-clipped RLVR steps on top of a tightly fit context-distilled SFT checkpoint, RLVR over-sharpened on noisy negative advantages. The frozen `dev` gate cleanly caught and rejected R2 before opening `ood`.

---

## 3. Planes 2 & 3: Basil-1B on AMD XDNA2 NPU & BPD-Signal GPU LoRA Hill-Climb

We adapted `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` (14-layer looped DUO block-diffusion Transformer, `block_size=32`, 4 recurrent core visits per forward pass) using pure-PyTorch Rank-16 LoRA (`alpha=32`, `57` wrapped linear modules including `loop_write.proj`, `7,405,568` trainable parameters) scheduled via `vramorama` on RTX 5080 (`~2.96 GiB` peak VRAM using `no_grad` prompt KV prefill and per-block `.backward()`).

### BPD Training Signal Architecture (vs Matched Uniform Control)

Both `basil_1b_lora_std` and `basil_1b_lora_bpd_r1` shared the exact same deterministic LoRA init (`seed=2026`), training split (`96` train + `12` train-retention), `steps=120`, `grad_accum=4`, `lr=2e-4`, and matched `eb_t030` batched decoding (`max_new_tokens=192`, `think=True`):

1. **Per-Module BPD Sensitivity LR Allocation:** Before each BPD round, compute decision-margin vs retention gradient-energy contrast ratios $s_m = \|g_{\text{dec}, m}\| / (\|g_{\text{ret}, m}\| + \varepsilon)$ normalized to mean `1.0` in `[0.5, 1.8]` (matched total LR budget).
   - **Round 1 automatically targeted coda output layers** (`layers.12.attn_out=1.683`, `layers.13.attn_qkv=1.683`, `layers.13.attn_out=1.598`, `layers.11.attn_out=1.369`, `layers.12.mlp.2=1.302`) to acquire schema & verdict tokens.
   - **Round 2 automatically shifted to prelude input layers** (`layers.0.attn_out=1.655`, `layers.0.mlp.0=1.655`, `layers.0.mlp.2=1.655`, `layers.1.attn_qkv=1.655`, `layers.1.attn_out=1.655`) to separate input rule predicates.
2. **4-Visit Recurrent Trajectory Protection (RTP):** Hooked `backbone.layers["6"]` across all 4 core loop visits and penalized drift against frozen vanilla base trajectories on retention anchors (`mean_rtp_loss`: `0.0372` in R1 -> `0.0342` in R2).
3. **Loop-Contraction Residual Weighting & False-Admit Margin:** Upweighted examples with slower recurrent contraction $\|h^{(3)} - h^{(2)}\| / \|h^{(2)}\|$ (`mean_contraction_res`: `0.1847 -> 0.1724`), paired with `2.5×` decision-span token weighting and a `0.35` contrastive margin against emitting `"admitted"` tokens on unsafe gold rows.
4. **Failure-First Round 2 (`basil_1b_lora_bpd_r2`):** Evaluated R1 on `train[:48]` (`47` misses), upsampled missed train roots `3×`, and ran `60` additional BPD steps (`lr=1e-4`).

### Complete Basil-1B Benchmark Table (GPU BF16 + Live AMD XDNA2 NPU `Q4_1+Q8_0`)

| Arm & Hardware | GPU VRAM | `dev` Exact | `dev` Disp | `dev` F1 | `ood` Exact (36) | `ood` Disp | `ood` F1 | `ood` Valid JSON | `ood` Mean Tok | `ood` Wall / `sys_tps` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `basil_1b_vanilla_npu` (XDNA2 NPU, `dev_24`) | **`0 MiB`** | `0.0000` (0/24) | `0.0000` | `0.0000` | — | — | — | — | — | `4,429.9s` / `1.04` (`dev_24`) |
| `basil_1b_vanilla_bf16_gpu` (RTX 5080 BF16) | `2.96 GiB` | `0.0000` (0/36) | `0.0000` | `0.0000` | `0.0000` (0/36) | `0.0000` | `0.0000` | `0.000` | `192.0` | `446.0s` / `15.50` |
| `basil_1b_lora_std` (RTX 5080, NO BPD) | `2.96 GiB` | `0.0278` (1/36) | `0.6111`* | `0.1111` | `0.0000` (0/36) | `0.5000`* | `0.0556` | `1.000` | `47.5` | `138.1s` / `13.32` |
| `basil_1b_lora_bpd_r1` (RTX 5080, BPD R1) | `2.96 GiB` | `0.0278` (1/36) | `0.3611` | `0.1111` | `0.0000` (0/36) | `0.4444` | `0.0556` | `1.000` | `44.4` | `115.1s` / `13.90` |
| **`basil_1b_lora_bpd_r2` (RTX 5080, Winner)** | `2.96 GiB` | **`0.1111` (4/36)** | `0.5000` | **`0.1944`** | **`0.1111` (4/36)** | **`0.5000`** | **`0.1944`** | **`1.000`** | **`39.4`** | **`103.1s` / `13.78`** |
| **`basil_1b_bpd_r2_npu` (XDNA2 NPU `Q4_1+Q8_0`)** | **`0 MiB`** | `0.0278` (1/36) | `0.3056` | `0.1667` | **`0.0833` (3/36)** | `0.3611` | `0.1667` | `0.917` | `43.6` | **`534.4s` / `2.94` (`5.19` steady)** |

*\*Majority-class collapse: `basil_1b_lora_std` predicted `"rejected"` on `35/36` `dev` items (`0` `"quarantined"`), producing `fa=0` on `dev` purely by rejecting everything, whereas `basil_1b_lora_bpd_r1` predicted all three classes (`22` rejected, `10` admitted, `4` quarantined).*

### Live AMD XDNA2 NPU Round-Trip (`0 MiB` Discrete GPU VRAM, `< 1` CPU Core)

Merging `basil_1b_lora_bpd_r2` into BF16 (`3a484cc4...`) and quantizing via `npu_deli.converter.convert_model("basil")` produced a `0.72 GB` `Q4_1+Q8_0` checkpoint (`2.78×` smaller than `2.00 GB` BF16; `mean Q4_1 rel_l2 = 0.07891`; load time `3.17s`).

- **Matched First-24 `dev` Live NPU Head-to-Head (`bs=4`, `eb_t030`, `max_new_tokens=192`, `0 MiB` GPU VRAM):**
  - `basil_1b_vanilla_npu`: `0/24` exact, `0.000` disp, `0.000` valid JSON, `192.0` mean tok, `4,429.9s` (`1.04 sys_tps`).
  - `basil_1b_bpd_r2_npu`: **`1/24` (`0.0417`) exact**, **`0.4167` disp**, **`0.1667` F1**, **`0.9583` valid JSON**, **`45.5` mean tok**, **`450.6s` (`9.83×` wall speedup**, `2.45 sys_tps`, `4.00–4.33 steady sys_tps`).
- **Untouched OOD Paired Comparisons (`n = 36`):**
  - `basil_1b_lora_bpd_r2` (BF16 GPU) vs `basil_1b_vanilla_bf16_gpu`: **`+0.1111`** (`4W/0L/32T`, 95% CI **`[+0.0278, +0.2222]`**).
  - `basil_1b_lora_bpd_r2` (BF16 GPU) vs `basil_1b_lora_std` (uniform LoRA control): **`+0.1111`** (`4W/0L/32T`, 95% CI **`[+0.0278, +0.2222]`**).
  - `basil_1b_bpd_r2_npu` (`Q4_1+Q8_0` NPU) vs `basil_1b_vanilla_bf16_gpu`: **`+0.0833`** (`3W/0L/33T`, 95% CI `[0.0000, +0.1944]`).
  - `basil_1b_bpd_r2_npu` (`Q4_1+Q8_0` NPU) vs `basil_1b_lora_bpd_r2` (BF16 GPU): `-0.0278` (`1W/2L/33T`, 95% CI `[-0.1389, +0.0556]` — retains 75% of BF16 exact-match and 86% of reason F1 at `0 MiB` GPU VRAM).
- **Retention Speedup on XDNA2 NPU:** `basil_1b_bpd_r2_npu` evaluated all `12` retention tasks in `44.3s` at **`6.75 sys_tps` (`10.32 steady sys_tps`, `6.95` tokens/forward-pass)** with `1.000` format validity (`0/12` exact arithmetic).

---

## 4. Honest Limitations & Negative Findings

1. **RLVR Round 2 Regression on InkyMini:** 6 rounds of `cispo` RLVR on 12 mined hard train roots dropped `inky_curation_star_r1` from `0.8333 -> 0.7222` (`dev`) and `0.5556 -> 0.4722` (`ood`). Authentic Context-Distilled STaR SFT was strictly superior for closed-book multi-rule memorization.
2. **Basil-1B 1B Scale & Safety-Recall Trade-off:** While BPD-guided two-round LoRA broke majority-class collapse and delivered statistically significant OOD gains (`4/36` vs `0/36` for vanilla and uniform LoRA, F1 `0.1944` vs `0.0556`), a 1B model trained for only 180 LoRA steps on 96 examples still exhibits `false_admit_count = 8` on OOD (vs `1` for the majority-class-collapsed uniform control) and `0/12` exact formal-series arithmetic under 192 tokens.
3. **Q4_1 Quantization Cliff Diagnostic:** Quantizing `basil_1b_lora_bpd_r2` from BF16 to `Q4_1+Q8_0` (`mean rel_l2 = 0.07891`) reduced `dev` exact-match from `4/36 -> 1/36` (`valid_json 1.000 -> 0.833`) and `ood` from `4/36 -> 3/36` (`valid_json 1.000 -> 0.917`), validating quantization-aware BPD fine-tuning as a concrete follow-up target.
4. **Bounded Vanilla NPU Slice:** Live vanilla `Basil-1B` on XDNA2 NPU ran `24/36` `dev` tasks across 4 families (`73.8 min` at `1.04 sys_tps` due to high-entropy 192-token `<think>` rambling); full `36 dev + 36 ood + 12 retention` vanilla parity was verified on RTX 5080 BF16 (`0/36` exact, `0/36` valid JSON).
5. **Historical Tinker Anchor Drift:** `data_ogre_01_positive` showed `max_abs_diff = 0.443291` against the frozen Dec-02 33-token reference logprobs due to upstream Tinker serving drift; live parent anchor logprobs were captured at campaign start (`0.0000` self-drift) for all R1/R2 comparisons.

---

## 5. Archived Artifacts & Reproduction

### Pinned Hugging Face Adapter Weights (`adapter_manifests.json`)

- **`inky_curation_star_r1` (`364.7 MB`, PEFT LoRA on `Inkling-2-Mini`):**
  - Tree: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/8124b0d09df8fe44568b79e57c41ad7007f9a055/training_exports/data_ogre/2026-12-16/datacuration_bench_inky_star_r1`
  - Manifest: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/8124b0d09df8fe44568b79e57c41ad7007f9a055/data_ogre/2026-12-16/datacuration_bench_inky_star_r1.json`
  - Weights SHA-256: `a40e3cf978aaadb56fabecd16b1b2e4bcd7872f0586c6a9cca6328218b1982cc`
- **`basil_1b_lora_bpd_r2` (`29.6 MB`, Rank-16 BPD LoRA on `Rhine-AI/basil-1b@4a6f256d`):**
  - Tree: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/e5e8bf06aad0c35ec52fde9c24bf334236cafdee/training_exports/basil_1b/2026-12-16/datacuration_bench_basil_1b_lora_bpd_r2`
  - Manifest: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/e5e8bf06aad0c35ec52fde9c24bf334236cafdee/basil_1b/2026-12-16/datacuration_bench_basil_1b_lora_bpd_r2.json`
  - Weights SHA-256: `a736f2cfc141cbdaa6eff30fdf34f1d9e1d09d6506257834c751217796e02c7b`

### Committed Receipts (`reports/datacuration_bench/`)

- `skill_run_receipt.json` — live `/data-curation` skill audit, `curate()`, `curation_audit`, oracle & anti-saturation gates
- `openbook_inkymini_ref.json` — open-book ceiling reference (`34/36` dev, `12/12` retention)
- `tinker_hillclimb_report.json` — full Plane 1 Tinker closed-book tournament & paired bootstrap CIs
- `basil_npu_vanilla_report.json` — live AMD XDNA2 NPU vanilla Basil-1B baseline (`dev_24`, `0 MiB` GPU VRAM)
- `basil_bpd_hillclimb_report.json` — Plane 3 RTX 5080 BF16 BPD vs uniform LoRA ablation & paired OOD CIs
- `basil_npu_bpd_winner_report.json` — live AMD XDNA2 NPU round-trip of converted `Q4_1+Q8_0` winner (`0 MiB` GPU VRAM)
- `adapter_manifests.json` — canonical HF commit URIs and file SHA-256 digests

### Independent Replay Commands

```bash
# 1. Run skill qualification & regenerate deterministic benchmark pack
PYTHONPATH=src python -m datagoblin.datacuration_bench.skill_runner --out ./runs/pack_v1

# 2. Run Plane 1 Tinker free-tier closed-book hill-climb
PYTHONPATH=src python -m datagoblin.datacuration_bench.tinker_hillclimb \
  --pack ./runs/pack_v1/datacuration_bench_pack.json --out ./runs/tinker_cb --closed-book --export-winner

# 3. Run Plane 3 RTX 5080 Basil-1B BPD-signal LoRA hill-climb (schedule via vramorama)
PYTHONPATH=src python -m datagoblin.datacuration_bench.basil_npu_and_bpd train-bpd-hillclimb \
  --pack ./runs/pack_v1/datacuration_bench_pack.json --bf16-dir Rhine-AI/basil-1b \
  --basil-upstream /path/to/basil-upstream/src --out ./runs/basil_bpd_gpu --closed-book \
  --export-merged-dir ./runs/basil_bpd_merged_bf16

# 4. Run Plane 2 / NPU Round-Trip live on AMD XDNA2 NPU (0 MiB GPU VRAM)
PYTHONPATH=src python -m datagoblin.datacuration_bench.basil_npu_and_bpd eval-npu \
  --pack ./runs/pack_v1/datacuration_bench_pack.json --model-dir /path/to/basil-npu-ckpt \
  --dexy-repo /path/to/Dexys-NPU-Runners --out ./runs/basil_npu --basil-mode eb_t030 \
  --batch-size 4 --max-new-tokens 192 --closed-book

# 5. Run unit & lint verification
ruff check src/datagoblin/datacuration_bench tests/unit/test_datacuration_bench.py
PYTHONPATH=.;src pytest -q tests/unit/test_datacuration_bench.py tests/unit/test_curation_audit.py
```
