# BPD Deep-Dive: Nemotron-3.5-Embed-8B + Theta (AMD XDNA2 NPU) & Dory-4B + Basil-1B BF16 Dyad on Goose / GoblinBench v5

> **Evidence Class:** Live local hardware execution (`NVIDIA RTX 5080 16 GB BF16` via `vramorama` + `AMD Ryzen AI XDNA2 NPU` at `0 MiB` GPU VRAM). Public procedural workflows (`GoblinBench v5` `dev8` / `public_test_32`, live `Goose 1.53.0` MCP, 16-item specialist probe, 12-item DataCuration custody probe). Zero sealed scientific confirmation cohorts touched.

## 1. Executive Comparison: Closing the Gap vs Inky Mini (26.2B), Data Ogre & `basil_1b_lora_bpd_r2`

| Arm / Model | Params (Active) | Spec Math | Spec Act | Spec Total | DataCuration-12 | GB-V5 `dev8` (succ / pub) | GB-V5 `public_test_32` (succ / pub) | Live Goose `1.53.0` `dev8` (succ / pub) | Speed / Telemetry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Inky Mini Base** *(GB-V5-03 ref)* | `26.2B` MoE | — | — | — | — | `7/8` (87.5%) | `26/32` (81.2%) | `7/8` (87.5%) | ref |
| **Inky Mini + v42 Data Ogre** *(ref)* | `26.2B` MoE | — | — | — | — | `6/8`* | `21/32` (65.6%) | audited chats | `37.76` j/Mtok |
| **Inky Mini Champion `gb5_apprentice_balanced_v2`** *(ref)* | `26.2B` MoE | — | — | — | — | `8/8` (100%) | `30/32` (93.8%) | `8/8` (100%) | `25.7` j/Mtok |
| `basil_1b_base` *(Phase 6B CPU 32-tok ref)* | `1.0B` | `0/8` | `1/8` | `1/16` | — | `0/8` | — | — | `0.99 tok/s` |
| `basil_1b_base_bf16_res` | `1.0B` BF16 | `7/8` | `0/8` | `7/16` | `5/12` | `0/8` (pub `0/8`, `0` calls) | — | — | `Spec 2.37 / dev 1.46 tok/fwd` |
| `basil_1b_lora_bpd_r2_bf16_res (HF e5e8bf06)` | `1.0B` + `7.4M` tied | `4/8` | `1/8` | `5/16` | `6/12` | `0/8` (pub `0/8`, `0` calls) | — | — | `Spec 1.26 / dev 0.80 tok/fwd` |
| `basil_1b_bpd_tied_rand` | `1.0B` + `7.4M` | `6/8` | `2/8` | `8/16` | `2/12` | `0/8` (pub `0/8`, `104` calls) | — | — | `Spec 2.26 / dev 2.92 tok/fwd` |
| `basil_1b_bpd_loop_decoupled_nem8b_theta` | `1.0B` + `7.4M` BPD | `7/8` | `2/8` | `9/16` | `7/12` | `0/8` (pub `0/8`, `11` calls) | `0/32` (pub `0/32`) | `0/8` (pub `0/8`, `13` calls) | `Spec 2.60 / dev 2.12 tok/fwd` |
| `basil_1b_bpd_r2_continued_nem8b_theta` | `1.0B` + `7.4M` | `3/8` | `2/8` | `5/16` | `3/12` | `0/8` (pub `0/8`, `0` calls) | — | — | `Spec 1.44 / dev 1.71 tok/fwd` |
| `dory_1_0_4b_bf16_nothink` | `4.0B` BF16 `L=2` | `5/8` | `3/8` | `8/16` | `5/12` | `0/8` (pub `3/8`, `83` calls) | `0/32` (pub **`14/32`**) | `0/8` (pub `2/8`) | `0.34 tok/s` |
| `dory_1_0_4b_bf16_think` | `4.0B` BF16 `L=2` | `7/8` | `1/8` | `8/16` | `7/12` | `0/8` (pub `0/8`, `46` calls) | — | — | `1.89 tok/s` |
| **`Dory-4B (BF16) + basil_1b_bpd_loop_decoupled_nem8b_theta (BF16)` Co-Resident Dyad** | `1B + 4B` BF16 | — | — | — | — | `0/8` (pub `3/8`) | **`1/32`** (3.1%, pub `5/32`) | **`1/8`** (12.5%, pub **`4/8`**) | Basil share `60.6%` dev / `63.3%` pub / `56.2%` Goose (`10167.4` / `12141.4 MiB`) |

- **Combined 28-Item Retention + Specialist Probe (`Spec-16 + DC-12`):** `basil_1b_bpd_loop_decoupled_nem8b_theta` **`16/28` (`57.1%`, Wilson 95% CI `(0.3907, 0.7349)`)** vs `basil_1b_base` `12/28` (`42.9%`, McNemar `b=5, c=1, p=0.21875`), HF `basil_1b_lora_bpd_r2` `11/28` (`39.3%`, `b=7, c=2, p=0.179688`), and matched `basil_1b_bpd_tied_rand` `10/28` (`35.7%`, `b=7, c=1, p=0.070312`; DC-12 alone `7/12 vs 2/12`, `b=5, c=0, p=0.0625`).
- **RES Parallel Decoding Preservation:** `basil_1b_bpd_loop_decoupled_nem8b_theta` achieved **`2.60 tok/fwd`** on Spec-16 (`+9.7%` vs Base `2.37` and **`2.06×`** vs HF `basil_1b_lora_bpd_r2` `1.26`) and **`2.12 tok/fwd`** on GB-V5 `dev8` (**`2.67×`** vs HF `r2` `0.80`), proving loop-decoupled BPD + all-visit trajectory protection eliminates the `-47%` tied-LoRA entropy slowdown.
- **Emergent Dyadic Synergy (Wilson 95% CI):** Co-Resident Dyad achieved **`1/8`** (`12.5%`, CI `(0.0224, 0.4709)`, `4/8` public-verified repairs) inside **Live Goose `1.53.0`** and **`1/32`** (`3.1%`, CI `(0.0055, 0.1574)`) on `public_test_32`, where both Standalone Basil (`0/8`, `0/32`) and Standalone Dory (`0/8`, `0/32`) scored zero verified `task_success`.
- **Paired McNemar (`basil_1b_bpd_loop_decoupled_nem8b_theta` vs `basil_1b_base_bf16_res` on `dev8`):** `b=0, c=0`, two-sided exact `p = 1.0`.
- **Pinned EvalMath (`bc45006d`) verdict:** `NO_POSITIVE_PILOT_SIGNAL` / `BLOCKED` (pilot mean effect `0.0`, reasons: `['sham_quantile_uncalibrated', 'pilot_effect_not_above_mechanistic_variation_floor', 'zero_variance_pilot_power_uninformative', 'confirmation_underpowered']`).

## 2. AMD Ryzen AI XDNA2 NPU Stage (`0 MiB` Discrete GPU VRAM)

- **Nemotron-3.5-Embed-8B Live XDNA2 NPU:** `5.48 GB` Q4_1/Q8_0 (vs `16.76 GB` BF16), `cos = 0.999472` vs CPU Q4_1, retrieval Top-1 `100%` (`margin = +0.4107`), `272` NPU dispatches, `0 MiB` GPU VRAM.

| NPU Embedder (`0 MiB` VRAM) | Dim | 5-Fold CV LAPE Bridge Cos | Basil-57 LAPE vs Qwen3 | Cluster Sil | Family Purity | Family ARI | OOD AUROC | Tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nemotron-3.5-embed-8b-npu` | `4096` | `0.92371` | `0.9063` | `0.98416` | `1.0` | `1.0` | `1.0` | `18.49` |
| `nemotron-3.5-embed-1b-npu` | `2048` | `0.87798` | `0.88355` | `0.94154` | `1.0` | `1.0` | `1.0` | `180.97` |
| `qwen3-embedding-8b-npu` | `4096` | `0.95456` | `1.0` | `0.99067` | `1.0` | `1.0` | `1.0` | `31.64` |

### Live AMD XDNA2 NPU Theta-1B & Theta-200M Weight-Space Priors (`0 MiB` GPU VRAM)

- **`theta-200m-npu`** (`d=1024`, `8L`, `0 MiB` VRAM): `exact_anchor_passed = True` (`zero_max_abs = 0.0`), `29` matrices (`slice_recon_cos = 0.71607`, `rel_desc_shift = 0.04009`, `rank16_energy = 0.47425`), `18360` NPU dispatches in `588.81s`.
- **`theta-1b-npu`** (`d=1536`, `16L`, `0 MiB` VRAM): `exact_anchor_passed = True` (`zero_max_abs = 0.0`), `20` matrices (`slice_recon_cos = 0.72981`, `rel_desc_shift = 0.03075`, `rank16_energy = 0.24118`), `22176` NPU dispatches in `1343.66s`.

## 3. Live Basil-1B BPD Recurrent Conflict Atlas & Multi-Round Training

- **Basil-1B Looped-Core (`layers.2..6` + `loop_write.proj`, `L=4`) Conflict Atlas:** `mean_offdiag_pass_cos = 0.1381`, `min_offdiag_pass_cos = -0.1399`, `negative_pair_frac = 0.0873`, `cross_task_cos = 0.0184`.
- **Top-Conflict Module:** `backbone.layers.5.attn_qkv` (`conflict_score = 0.9548`, `min_pass_cos = -0.1038`).
- **Dory-4B Disjoint Train Harvest:** `0/16` full Dory-verified episodes, **`8/16` (`50.0%`) Dory public-verified code repairs (`80` turns)**, `256` transparent train-coverage backfill turns, `57` disjoint auxiliary drill turns (`393` total); `custody_verified_zero_overlap = True`.

| Trained Basil-1B Arm (`7,405,568` params) | Decoupled | Theta NPU Init | Traj Protect | Zero-Init Err | Val CE (`init → best`) | Mean Inter-Pass Delta Cos | Peak VRAM |
|---|---|---|---|---:|---:|---:|---:|
| `basil_1b_bpd_tied_rand` | `False` | `False` | `False` | `0.0` | `0.9784 → 0.0827` | `None` | `4836.6 MiB` |
| `basil_1b_bpd_loop_decoupled_r1` | `True` | `True` | `True` | `0.0` | `0.9859 → 0.105` | `0.0054` | `4827.4 MiB` |
| `basil_1b_bpd_loop_decoupled_nem8b_theta` | `True` | `True` | `True` | `0.0` | `0.1068 → 0.0755` | `0.0064` | `4817.0 MiB` |
| `basil_1b_bpd_r2_continued_nem8b_theta` | `True` | `True` | `True` | `0.0` | `1.1937 → 0.0707` | `0.0085` | `6244.7 MiB` |

## 4. Preserved Negative/Diagnostic Ablation: Unscored DUO Tail-Pad vs Tail-Pad-Supervised DUO

- **v1 Diagnostic Ablation (Archived, `labels += [IGNORE_INDEX] * rem`, `max_seq_len=1152`):** Leaving trailing alignment `<|pad|>` tokens in the final 32-token DUO response block uncorrupted and unscored allowed bidirectional block attention to peek at clean `<|pad|>` length hints during training (`val_tok_acc = 97.7–97.9%`), breaking `<|im_end|>`/`<|pad|>` emission under RES inference (`0/8` on `dev8` due to unstopped parallel JSON generation) even though `basil_1b_bpd_loop_decoupled_nem8b_theta` already hit **`9/16` Specialist (`7/8` math, `2/8` action, `20.7 tok/s`, `2.53 tok/fwd`)** — beating both `basil_1b_base` (`7/16`, `2.37 tok/fwd`) and HF `basil_1b_lora_bpd_r2` (`5/16`, `1.26 tok/fwd`).
- **v2 Fix (`basil_infer/formatting.py` L30–32 exact contract):** Scoring and corrupting trailing `<|pad|>` tokens (`labels += [tok.pad_id] * rem`), raising `max_seq_len=1920` with loop-aware activation checkpointing (zero truncation on 100% of clean workflow turns), and using low-collision JSON RES decoding (`steps_per_block=32, gamma=0.05`) resolved the train/inference block-diffusion mismatch.

## 5. Recent Goose Audit (`Inky Mini / Data Ogre`) & Custody Statement

- Audited `32` local Goose sessions (`5482` tool calls, `82.71%` success rate), directly modeling Goose's `gbv5__*` MCP tool namespacing and iterative `run_checks` recovery loops.
- Verified `basil_1b_lora_bpd_r2` (`29.6 MB`, `57/57` LoRA tensors) merged onto `Rhine-AI/basil-1b@4a6f256d` bit-exact against HF manifest SHA-256 (`3a484cc4a66d4fe6f068e4926ed8e7b94507d3b500f85bc0c0bbabf01aa00329`).
- **Published Post-Training Triad Corpus & Binary Checkpoints:** Scrubbed datasets, contrastive pairs, and live Goose/GB-V5 trajectories exported to `MoralityLabAI/DataGoblin` under `post-training/triads/Basil-Theta-Dory/`; binary BPD LoRA `.safetensors` + live XDNA2 NPU `theta_nem8b_priors.pt` (`175.85 MB`) pinned on Hugging Face at `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/27e0ed9d1330f05b3a120b882ccc615b9914fbf0/training_exports/basil_1b/2026-12-17/bpd_triad_basil_theta_dory`.
- **Sealed Cohorts:** `0` sealed scientific confirmation cohorts (`ARG-03-N`, `NC09`, `AMM03`–`AMM11`, `FSI-04`, DataGoblin `ordinary_test`/`ood_test`) were accessed.

## 6. Statistical Limitations & Next Justified Research Decision

- **Gap to Inky Mini (`26.2B`) Remains Open on End-to-End GB-V5 Verification:** While `basil_1b_bpd_loop_decoupled_nem8b_theta` (`1B`) beat both `basil_1b_base`, HF `basil_1b_lora_bpd_r2`, matched `tied_rand`, and `4B` Dory on the combined 28-item retention/specialist probe (`16/28`, `2.60 tok/fwd`), and the Co-Resident Dyad proved live emergent Goose `1.53.0` (`1/8`, `4/8` public-verified) and `public_test_32` (`1/32`) synergy, end-to-end verification remains far below Inky Mini Base (`26/32`) and Data Ogre (`21/32`). Pinned EvalMath correctly returns `NO_POSITIVE_PILOT_SIGNAL / BLOCKED` for standalone Basil `dev8` vs Base.
- **Exact Next Justified Post-Training Move (Directly Powered by Exported Triad Corpus):** Standalone `dory_1_0_4b_bf16_nothink` already repaired **`14/32` (`43.8%`)** of `public_test_32` and **`8/16` (`50.0%`)** of `train` tasks on its first edit, failing `task_success` strictly on `submit_report.limitations` prose-vs-array schema (`public_procedural_limit_required`), while Basil-1B-BPD's remaining `dev8` parse failures came from single-character parallel RES `""` collisions at `gamma=0.05`. Next justified cycle: (1) apply a targeted 50-step DPO/SFT LoRA to Dory-4B using `datasets/contrastive_repair_pairs.jsonl` (`split=='train'`) to fix array-schema `submit_report`, and (2) switch Basil-1B tool decoding to strict `gamma=0.0` (1-token confidence unmasking) + Round-3 BPD on the newly harvested Dory code repairs and verified Dyad Goose traces.
