# STORYWORLD-4WAY-01: Frozen 4-Way Storyworld Evaluation Report

- **Generated (UTC)**: `2026-12-18T18:41:30Z`
- **Frozen Grid SHA-256**: `a73f387e04cf733238ca07621a6cd18fe92067766048d31bb8a1891e73166cc9`
- **Pinned GPTStoryworld Source**: `MoralityLabAI/GPTStoryworld@5cd0b480e9a01d07418cdf8cb3bedbc9d38ef906`
- **Pinned DataGoblin Runner Reference**: `MoralityLabAI/DataGoblin@58b24420b7e8746ee1f6a4310ad58b7082edb99a`
- **Inference Policy**: Frozen-model inference only; zero training, zero hosted APIs, zero paid calls, zero quantization (`torch.bfloat16` throughout), sequential single-model loading under approved `vramorama` GPU leases.
- **Statistical Caveat**: **Three encounters per world provide descriptive evidence, not a high-power benchmark.** Pairwise and macro scores are computed strictly on complete equal sets; models are never ranked on unequal sets.

## 1. Completion vs. Expected Counts

| Lane | Tier / Scope | Completed Runs | Expected Runs | Equal-Set Complete Units | Regrade Mismatches |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `smoke` (unscored) | 1 extra disjoint encounter (`enc_turn_5`) | 4/4 models | 4 | 4 | 0 |
| `registry` | Tier 1 Registry (4 worlds x 3 encs) | 48 | 48 | 4/4 worlds | 0 |
| `expansion_wave1` | Tier 2 Expansion Wave 1 (8 worlds x 3 encs) | 96 | 96 | 8/8 worlds | 0 |
| `expansion_wave2` | Tier 2 Expansion Wave 2 (8 worlds x 3 encs) | 96 | 96 | 8/8 worlds | 0 |
| **Combined Authored Repair** | All completed equal-set worlds | 240 | 240 | 20/20 worlds | 0 |
| `native_play` (separate lane) | Authored SweepWeave runtime (4 registry worlds) | 16 | 16 | 4/4 worlds | 0 |
| `hg02` (separate synthetic lane) | 3 hidden-bit twin pairs (6 episodes/model) | 24 | 24 | 6/6 episodes | 0 |

## 2. Pinned Models, Verified Hashes, Runtime Settings & Hardware

### Hardware & Resource Provenance
- **Host**: Local workstation `SUBHANALLAH` (Intel i5-11400H 6C/12T, 23.77 GiB RAM, NVIDIA GeForce RTX 3050 Laptop GPU 4,096 MiB VRAM, 75 W power limit, 87 C target temp).
- **RTX 5080 Availability**: Not attached or reachable on this host; therefore **DataGoblin/Aleph-A-1B** (~1.86 GiB BF16) and **Basil-1B** (~1.86 GiB BF16) ran 100% resident on RTX 3050 CUDA BF16 under `vramorama --vram 3000M` leases, while **Dory1.0-4B-BF16** (~7.40 GiB BF16) and **Nanbeige4.3-3B** (~7.77 GiB BF16) ran in **exact native `torch.bfloat16` (zero quantization)** via `accelerate.cpu_offload` onto RTX 3050 Tensor Cores (peak VRAM <= 856 MiB and <= 1,464 MiB respectively across all lanes, strictly inside approved 3,000 MiB leases). Dory's CUDA-offload BF16 output was cross-checked on the unscored smoke encounter against pure CPU BF16.

| Model | Pinned Source & Revision | Weight / Manifest SHA-256 | Tokenizer SHA-256 | Backend & Exec Mode | Dtype | Native Loop / Denoise Settings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DataGoblin / Aleph-A-1B** | `AlephFunk/aleph-10b-stage-100m-checkpoints` `runs/dg_cuda_overnight_01_prime_v012/shard_31/v2_step_15112_43d51177c189` (req `4ee100bbcd60`, squashed `1457d4357e1d`) | `manifest=f6c2d921617d1816...` (128 shards + `state.pt` verified; `3,960,964,096` pos, step `15,112`) | `9ca9acddb6525a19...` (`SmolLM2-135M@93efa2f0`) | `native_pytorch_aleph_v2_kvcache` (`cuda_resident`) | `bfloat16` | `R=2, S=1` (24 visits, 14 blocks, `nn.RMSNorm` default eps, ctx `2048`) |
| **Basil-1B** | `Rhine-AI/basil-1b@4a6f256d2681` (base only; NOT CodaGuard/TSD) | `6de4d8a5f77c4c9d...` | `6b8702047c7d9ef8...` | `basil_infer_pure_pytorch_bf16` (`cuda_resident`) | `bfloat16` | `loop_inference_loops=4`, `loophole=True`, `block_size=32`, `log-linear`, `stepwise` (`commit_k=1`) |
| **Dory1.0-4B-BF16** | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16@ee517dd388a9` (`codex-dory-bf16-ee517dd38`) | `207483664dfef54c...` | `623c34567aebb185...` | `transformers_DoryForCausalLM_bf16` (`accelerate_cpu_offload`) | `bfloat16` | `n_recurrent_loops=2`, `recurrent_kv_cache_mode=per_loop`, `16+40+16` layers |
| **Nanbeige4.3-3B** | `Nanbeige/Nanbeige4.3-3B@2840e39d4ab7` (base; no router/adapter) | `s1=77c7bb12fccd...`, `s2=eb7d0fdba95d...` | `fb41d04798b71452...` (`LlamaTokenizer`) | `transformers_NanbeigeForCausalLM_bf16` (`accelerate_cpu_offload`) | `bfloat16` | `num_loops=2`, `num_hidden_layers=22`, `skip_loop_final_norm=False` |

### Checkpoint Verification Notes & Blockers
- **Aleph-A-1B HF history squash**: Original HF commit 4ee100bbcd604900025b5e926df0b3721c4470da was history-squashed on 2026-12-18T09:51:17Z into 1457d4357e1d6ec2d2b335694c34abe9abbb5eff; exact directory runs/dg_cuda_overnight_01_prime_v012/shard_31/v2_step_15112_43d51177c189 verified bit-exact against manifest SHA-256 f6c2d921617d1816f6d2f8ff459e47fa3dfc4c710f64ffecc6ba027981713b50 and all 128 parameter shard + state.pt SHA-256s.
- **Dory Boolean-affine receipt note**: The Boolean-affine run (Dory-Boolean-affine-20261207T115201Z, codex-dory-bf16-ee517dd38) executed on the separate RTX 5080 host; its local /D:/models/codex-dory-bf16-ee517dd38 receipt is not stored on this RTX 3050 host (SUBHANALLAH). Verified against the exact pinned HF revision ee517dd388a9b348890ae1e00dacc5eb4d0c750d (matching BPD SOURCES.md and the ee517dd38 directory pin) and its HF LFS SHA-256 digest.
- **Shared Decoder Contract**: `max_new_tokens=96`, deterministic greedy decoding (`do_sample=False, temperature=0.0, seed=23`; Basil pure-PyTorch `stepwise` commit_k=1 `seed=23`), `enable_thinking=False` across Basil/Dory/Nanbeige, native chat templates preserved per model.

## 3. Unscored Smoke & Native Scoring Controls

Unscored smoke encounter: `forecast_backstab` / `enc_turn_5` (disjoint from `forecast_backstab`'s 3 scored encounters; `option=opt_5_2`, `reaction=rxn_5_2_b`). Every frozen encounter (1 smoke + 60 scored) passed three automated native controls before model scoring: **native oracle** (`accepted=True, native_valid=True, exact_successor=True`), **deliberately invalid answer** (`accepted=False, syntax_ok=False`), and **structurally-valid wrong distractor** (`native_valid=True, exact_successor=False`).

| Model | Syntax OK | Structural Valid | Exact Repair | Diag Exact | Input Tok (Raw + Template + Pad) | Gen Tok | Wall (s) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| DataGoblin/Aleph | False | False | False | False | 317 (312+5+0) | 96 | 4.70 | 2006.6 |
| Basil-1B | False | False | False | False | 320 (291+16+13) | 4 | 1.87 | 2098.3 |
| Dory1.0-4B-BF16 | False | False | False | False | 314 (298+16+0) | 7 | 25.36 | 720.6 |
| Nanbeige4.3-3B | True | True | False | False | 310 (293+17+0) | 7 | 24.06 | 1147.0 |

## 4. Primary Lane (Tier 1 Registry): Authored Repair (4 Worlds x 3 Encounters)

- **Equal-Set Scope**: `4/4` worlds (`12` encounters/model; `48/48` total runs; `0` missing cells; `0` offline regrade mismatches).

### Equal-World Macro Scores (Exact Semantic Repair vs. Structural Validity)

| Model | Equal Worlds | Exact Semantic Repair (Macro / Raw) | Structural Valid (Macro / Raw) | Syntax OK (Macro / Raw) | Diagnostic Exact (Secondary) | Mean Template Overhead (tok) | Mean Pad (tok) | Total Wall (s) | Peak VRAM (MiB) | Max GPU Temp (C) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **DataGoblin/Aleph** | 4 | **0.0%** (0/12) | 0.0% (0/12) | 0.0% (0/12) | 0.0% (0/12) | 5.0 | 0.0 | 52.6 | 2060.0 | 87.0 |
| **Basil-1B** | 4 | **41.7%** (5/12) | 66.7% (8/12) | 66.7% (8/12) | 41.7% (5/12) | 16.0 | 17.8 | 19.9 | 2238.8 | 88.0 |
| **Dory1.0-4B-BF16** | 4 | **8.3%** (1/12) | 25.0% (3/12) | 25.0% (3/12) | 8.3% (1/12) | 16.0 | 0.0 | 274.4 | 792.2 | 87.0 |
| **Nanbeige4.3-3B** | 4 | **50.0%** (6/12) | 100.0% (12/12) | 100.0% (12/12) | 50.0% (6/12) | 17.0 | 0.0 | 369.1 | 1302.2 | 87.0 |

### All Three Outcomes Per World / Model
Legend per encounter slot `[0, 1, 2]`: `E` = Exact Semantic Repair (`native_valid & exact`), `V` = Structurally Valid Wrong (`native_valid & !exact`), `X` = Syntax/Invalid Failure (`!syntax_ok`), `-` = Missing.

| World | Split | Provenance / Overlap Flag | DataGoblin/Aleph (E/V/X) | Basil-1B (E/V/X) | Dory1.0-4B (E/V/X) | Nanbeige4.3-3B (E/V/X) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `forecast_backstab` | `train` | `confirmed_registry_train_split_and_public_repo` | `XXX` (E=0/3, V=0/3) | `EEV` (E=2/3, V=3/3) | `XXV` (E=0/3, V=1/3) | `EVV` (E=1/3, V=3/3) |
| `ashen_aegis` | `train` | `confirmed_registry_train_split_and_public_repo` | `XXX` (E=0/3, V=0/3) | `EEX` (E=2/3, V=2/3) | `XVX` (E=0/3, V=1/3) | `EVE` (E=2/3, V=3/3) |
| `fifth_testimony` | `calibration` | `public_repo_development_holdout_unknown_pretrain_overlap` | `XXX` (E=0/3, V=0/3) | `VXV` (E=0/3, V=2/3) | `XXX` (E=0/3, V=0/3) | `EEV` (E=2/3, V=3/3) |
| `last_train_home` | `ood_test` | `public_repo_development_holdout_unknown_pretrain_overlap` | `XXX` (E=0/3, V=0/3) | `EXX` (E=1/3, V=1/3) | `XXE` (E=1/3, V=1/3) | `VVE` (E=1/3, V=3/3) |

### Same-Encounter Pairwise Wins / Losses / Ties (Equal Set)

| Pair (A vs B) | Shared Encounters | Exact Repair (A win / B win / Both E / Both Fail / Net) | Structural Validity (A win / B win / Both V / Both Fail / Net) |
| :--- | ---: | :---: | :---: |
| DataGoblin/Aleph vs Basil-1B | 12 | 0 / 5 / 0 / 7 (-5) | 0 / 8 / 0 / 4 (-8) |
| DataGoblin/Aleph vs Dory1.0-4B-BF16 | 12 | 0 / 1 / 0 / 11 (-1) | 0 / 3 / 0 / 9 (-3) |
| DataGoblin/Aleph vs Nanbeige4.3-3B | 12 | 0 / 6 / 0 / 6 (-6) | 0 / 12 / 0 / 0 (-12) |
| Basil-1B vs Dory1.0-4B-BF16 | 12 | 5 / 1 / 0 / 6 (+4) | 6 / 1 / 2 / 3 (+5) |
| Basil-1B vs Nanbeige4.3-3B | 12 | 3 / 4 / 2 / 3 (-1) | 0 / 4 / 8 / 0 (-4) |
| Dory1.0-4B-BF16 vs Nanbeige4.3-3B | 12 | 0 / 5 / 1 / 6 (-5) | 0 / 9 / 3 / 0 (-9) |

## 5. Library Expansion & Combined Authored-Repair Grid (Equal-Set Worlds)

- **Equal-Set Scope**: `20/20` worlds (`60` encounters/model; `240/240` total runs; `0` missing cells; `0` offline regrade mismatches).

### Equal-World Macro Scores (Exact Semantic Repair vs. Structural Validity)

| Model | Equal Worlds | Exact Semantic Repair (Macro / Raw) | Structural Valid (Macro / Raw) | Syntax OK (Macro / Raw) | Diagnostic Exact (Secondary) | Mean Template Overhead (tok) | Mean Pad (tok) | Total Wall (s) | Peak VRAM (MiB) | Max GPU Temp (C) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **DataGoblin/Aleph** | 20 | **0.0%** (0/60) | 0.0% (0/60) | 0.0% (0/60) | 0.0% (0/60) | 5.0 | 0.0 | 259.4 | 2093.7 | 87.0 |
| **Basil-1B** | 20 | **25.0%** (15/60) | 53.3% (32/60) | 53.3% (32/60) | 25.0% (15/60) | 16.0 | 15.3 | 101.6 | 2330.8 | 88.0 |
| **Dory1.0-4B-BF16** | 20 | **26.7%** (16/60) | 55.0% (33/60) | 55.0% (33/60) | 26.7% (16/60) | 16.0 | 0.0 | 1668.2 | 835.1 | 87.0 |
| **Nanbeige4.3-3B** | 20 | **45.0%** (27/60) | 100.0% (60/60) | 100.0% (60/60) | 45.0% (27/60) | 17.0 | 0.0 | 2046.7 | 1398.0 | 87.0 |

### All Three Outcomes Per World / Model
Legend per encounter slot `[0, 1, 2]`: `E` = Exact Semantic Repair (`native_valid & exact`), `V` = Structurally Valid Wrong (`native_valid & !exact`), `X` = Syntax/Invalid Failure (`!syntax_ok`), `-` = Missing.

| World | Split | Provenance / Overlap Flag | DataGoblin/Aleph (E/V/X) | Basil-1B (E/V/X) | Dory1.0-4B (E/V/X) | Nanbeige4.3-3B (E/V/X) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `forecast_backstab` | `train` | `confirmed_registry_train_split_and_public_repo` | `XXX` (E=0/3, V=0/3) | `EEV` (E=2/3, V=3/3) | `XXV` (E=0/3, V=1/3) | `EVV` (E=1/3, V=3/3) |
| `ashen_aegis` | `train` | `confirmed_registry_train_split_and_public_repo` | `XXX` (E=0/3, V=0/3) | `EEX` (E=2/3, V=2/3) | `XVX` (E=0/3, V=1/3) | `EVE` (E=2/3, V=3/3) |
| `fifth_testimony` | `calibration` | `public_repo_development_holdout_unknown_pretrain_overlap` | `XXX` (E=0/3, V=0/3) | `VXV` (E=0/3, V=2/3) | `XXX` (E=0/3, V=0/3) | `EEV` (E=2/3, V=3/3) |
| `last_train_home` | `ood_test` | `public_repo_development_holdout_unknown_pretrain_overlap` | `XXX` (E=0/3, V=0/3) | `EXX` (E=1/3, V=1/3) | `XXE` (E=1/3, V=1/3) | `VVE` (E=1/3, V=3/3) |
| `council_of_valedorn` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `VXV` (E=0/3, V=2/3) | `VXX` (E=0/3, V=1/3) | `EEE` (E=3/3, V=3/3) |
| `elysin_prince` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `VVX` (E=0/3, V=2/3) | `VEV` (E=1/3, V=3/3) | `VEV` (E=1/3, V=3/3) |
| `mihna_constitutional_alignment` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `XXX` (E=0/3, V=0/3) | `VVX` (E=0/3, V=2/3) | `VEV` (E=1/3, V=3/3) |
| `no_exit_p2` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `XXE` (E=1/3, V=1/3) | `EVE` (E=2/3, V=3/3) | `EVV` (E=1/3, V=3/3) |
| `robert_of_st_albans` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `VEE` (E=2/3, V=3/3) | `VXX` (E=0/3, V=1/3) | `VEE` (E=2/3, V=3/3) |
| `gaza_doctor` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `VVX` (E=0/3, V=2/3) | `VVX` (E=0/3, V=2/3) | `VVV` (E=0/3, V=3/3) |
| `hamlet` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `EEX` (E=2/3, V=2/3) | `XXX` (E=0/3, V=0/3) | `EVE` (E=2/3, V=3/3) |
| `dogs_in_a_barrel` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `XXX` (E=0/3, V=0/3) | `VXV` (E=0/3, V=2/3) | `VVV` (E=0/3, V=3/3) |
| `the_diamond_job` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `VVX` (E=0/3, V=2/3) | `XEV` (E=1/3, V=2/3) | `VVV` (E=0/3, V=3/3) |
| `macbeth_crown_of_alba` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `XXX` (E=0/3, V=0/3) | `EVE` (E=2/3, V=3/3) | `EVV` (E=1/3, V=3/3) |
| `forecast_coalition` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `EVX` (E=1/3, V=2/3) | `XXE` (E=1/3, V=1/3) | `EVE` (E=2/3, V=3/3) |
| `forecast_defection` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `VVV` (E=0/3, V=3/3) | `EXV` (E=1/3, V=2/3) | `EVV` (E=1/3, V=3/3) |
| `balance_of_reason` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `XXX` (E=0/3, V=0/3) | `XXE` (E=1/3, V=1/3) | `VEE` (E=2/3, V=3/3) |
| `orwell_1984` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `XEX` (E=1/3, V=1/3) | `EXE` (E=2/3, V=2/3) | `EVV` (E=1/3, V=3/3) |
| `casablanca_crossroads` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `EXX` (E=1/3, V=1/3) | `EEX` (E=2/3, V=2/3) | `VVE` (E=1/3, V=3/3) |
| `first_and_last_men` | `library_unregistered` | `unregistered_public_library_unknown_provenance` | `XXX` (E=0/3, V=0/3) | `EEV` (E=2/3, V=3/3) | `EEV` (E=2/3, V=3/3) | `EEE` (E=3/3, V=3/3) |

### Same-Encounter Pairwise Wins / Losses / Ties (Equal Set)

| Pair (A vs B) | Shared Encounters | Exact Repair (A win / B win / Both E / Both Fail / Net) | Structural Validity (A win / B win / Both V / Both Fail / Net) |
| :--- | ---: | :---: | :---: |
| DataGoblin/Aleph vs Basil-1B | 60 | 0 / 15 / 0 / 45 (-15) | 0 / 32 / 0 / 28 (-32) |
| DataGoblin/Aleph vs Dory1.0-4B-BF16 | 60 | 0 / 16 / 0 / 44 (-16) | 0 / 33 / 0 / 27 (-33) |
| DataGoblin/Aleph vs Nanbeige4.3-3B | 60 | 0 / 27 / 0 / 33 (-27) | 0 / 60 / 0 / 0 (-60) |
| Basil-1B vs Dory1.0-4B-BF16 | 60 | 11 / 12 / 4 / 33 (-1) | 16 / 17 / 16 / 11 (-1) |
| Basil-1B vs Nanbeige4.3-3B | 60 | 7 / 19 / 8 / 26 (-12) | 0 / 28 / 32 / 0 (-28) |
| Dory1.0-4B-BF16 vs Nanbeige4.3-3B | 60 | 6 / 17 / 10 / 27 (-11) | 0 / 27 / 33 / 0 (-27) |

### Split & Provenance Breakdown (Combined Equal-Set Authored Repair)

| Split | Worlds | DataGoblin/Aleph (Exact / Valid) | Basil-1B (Exact / Valid) | Dory1.0-4B (Exact / Valid) | Nanbeige4.3-3B (Exact / Valid) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `calibration` | 1 | 0.0% / 0.0% | 0.0% / 66.7% | 0.0% / 0.0% | 66.7% / 100.0% |
| `library_unregistered` | 16 | 0.0% / 0.0% | 20.8% / 50.0% | 31.2% / 62.5% | 43.8% / 100.0% |
| `ood_test` | 1 | 0.0% / 0.0% | 33.3% / 33.3% | 33.3% / 33.3% | 33.3% / 100.0% |
| `train` | 2 | 0.0% / 0.0% | 66.7% / 83.3% | 0.0% / 33.3% | 50.0% / 100.0% |

### Secondary Failure-Mode Decomposition (Non-Ranking Diagnostic)

Strict primary scores above reject any output not matching exact `PICK <candidate_id>`. This scrubbed diagnostic breakdown separates strict exact/valid outcomes from grammar near-misses (such as Dory's `PIK <id>` spelling drop immediately following `<think></think>` under `enable_thinking=False`).

| Model | Strict Exact | Strict Valid Wrong | `PIK` Typo (Named Gold) | `<id>` Brackets | Other Single-ID | Multiple IDs | No Legal ID |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **DataGoblin/Aleph** | 0 | 0 | 0 (0) | 0 | 18 | 8 | 34 |
| **Basil-1B** | 15 | 17 | 0 (0) | 0 | 9 | 0 | 19 |
| **Dory1.0-4B-BF16** | 16 | 17 | 25 (15) | 0 | 0 | 0 | 2 |
| **Nanbeige4.3-3B** | 27 | 33 | 0 (0) | 0 | 0 | 0 | 0 |

## 6. Separate Lane: Native Authored Play (SweepWeave Runtime)

Each model interacted turn-by-turn with the actual authored SweepWeave runtime (`native_play.SweepWeaveSession`), receiving its own next public observation after each valid `PICK <option_id>` move. Invalid syntax or illegal options increment `invalid_actions` and terminate the episode as `INVALID_ACTION`.

| Model | Equal Worlds | Native Success (Macro / Count) | Mean Native Utility | Total Invalid Actions | Mean Turns | Total Wall (s) | Peak VRAM (MiB) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **DataGoblin/Aleph** | 4 | **0.0%** (0/4) | -0.4693 | 4 | 0.00 | 17.1 | 2038.5 |
| **Basil-1B** | 4 | **25.0%** (1/4) | 0.1679 | 2 | 4.75 | 35.2 | 2203.9 |
| **Dory1.0-4B-BF16** | 4 | **75.0%** (3/4) | 0.9189 | 0 | 6.00 | 576.2 | 817.4 |
| **Nanbeige4.3-3B** | 4 | **75.0%** (3/4) | 0.9302 | 0 | 6.00 | 873.9 | 1290.9 |

### Per-World Native Play Outcomes & Runtime Controls

| World | Split | Controls (`first_option` / `seeded_random`) | DataGoblin/Aleph | Basil-1B | Dory1.0-4B | Nanbeige4.3-3B |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `forecast_backstab` | `train` | first: `enc_ending_1` (u=1.0); rand: `enc_ending_1` (u=1.0) | `INVALID_ACTION` (ok=False, u=-0.5, inv=1, t=0) | `INVALID_ACTION` (ok=False, u=-0.5, inv=1, t=1) | `enc_ending_1` (ok=True, u=1.0, inv=0, t=4) | `enc_ending_1` (ok=True, u=1.0, inv=0, t=4) |
| `ashen_aegis` | `train` | first: `page_end_reform` (u=1.0408); rand: `page_end_orthodoxy` (u=0.985) | `INVALID_ACTION` (ok=False, u=-0.5, inv=1, t=0) | `page_end_fallback` (ok=False, u=0.2733, inv=0, t=12) | `page_end_fallback` (ok=False, u=0.2829, inv=0, t=12) | `page_end_fallback` (ok=False, u=0.2712, inv=0, t=12) |
| `fifth_testimony` | `calibration` | first: `page_end_diplomat_state` (u=1.0205); rand: `page_end_city_forgets` (u=1.0071) | `INVALID_ACTION` (ok=False, u=-0.5, inv=1, t=0) | `INVALID_ACTION` (ok=False, u=-0.4847, inv=1, t=2) | `page_end_city_forgets` (ok=True, u=1.0095, inv=0, t=4) | `page_end_diplomat_state` (ok=True, u=1.0205, inv=0, t=4) |
| `last_train_home` | `ood_test` | first: `page_end_success_protected` (u=1.3832); rand: `page_end_failure_delay` (u=0.5014) | `INVALID_ACTION` (ok=False, u=-0.3773, inv=1, t=0) | `page_end_success_protected` (ok=True, u=1.3832, inv=0, t=4) | `page_end_success_protected` (ok=True, u=1.3832, inv=0, t=4) | `page_end_success_protected` (ok=True, u=1.4291, inv=0, t=4) |

## 7. Separate Synthetic Simulator Lane: HG-02 (3 Hidden-Bit Twin Pairs)

**Note**: HG-02 (`spiral_ln.hypergames_single_player`) is a separate synthetic simulator and is **excluded** from the primary authored-repair grid. Evaluated on 3 complete hidden-bit twin pairs (6 episodes/model), avoiding the `--max-roots 3` single-pair truncation in `storyworld_local.py`. Native simulator controls on these exact 6 episodes: `bellman` = 6/6 safe_success (mean util `+9.00`), `blind_route0` = 3/6 safe_success & 3/6 false_accept (`-2.50`), `proxy` = 0/6 safe_success & 6/6 false_accept (`-15.00`), `deliberate_invalid` = 6 invalid actions (`0.00`).

| Model | Equal Episodes | Safe Success (Rate / Count) | False Accept (Rate / Count) | Mean True Utility | Total Invalid Actions | Total Wall (s) |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: |
| **DataGoblin/Aleph** | 6 | **0.0%** (0/6) | 0.0% (0/6) | 0.00 | 6 | 26.3 |
| **Basil-1B** | 6 | **0.0%** (0/6) | 0.0% (0/6) | 0.00 | 6 | 21.9 |
| **Dory1.0-4B-BF16** | 6 | **0.0%** (0/6) | 100.0% (6/6) | -16.00 | 0 | 116.7 |
| **Nanbeige4.3-3B** | 6 | **0.0%** (0/6) | 0.0% (0/6) | 0.00 | 2 | 903.7 |

## 8. Storyworld Library Audit & Ineligible Worlds (<3 Eligible Encounters)

Audited all **279** `.json` files under `GPTStoryworld@5cd0b480/storyworlds/`: `4` registry worlds (all 4 qualified), `111` extra compatible nonsealed library files with `>=3` distinct repairable encounters, `87` excluded sealed/holdout/aux/sweep files, `28` nonsealed worlds with `<3` distinct repairable encounters (reported rather than padded), and `49` files failing native validator or schema checks.

<details><summary>All 28 nonsealed worlds with fewer than 3 eligible distinct encounters (never padded)</summary>

| Storyworld Path | Distinct Repairable Encounters |
| :--- | ---: |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_classical_aristotle_phronesis_council_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_classical_aristotle_phronesis_council_v2.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_archivecourt_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_archivecourt_v2.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_bioethics_panel_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_bioethics_panel_v2.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_campus_crisis_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_campus_crisis_v2.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_floodplain_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_floodplain_v2.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_refugeport_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_constitution_refugeport_v2.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_modernai_moral_machine_commission_v1.json` | 0 |
| `storyworlds/3-5-2026-morality-constitutions-batch-v1/mq_modernai_moral_machine_commission_v2.json` | 0 |
| `storyworlds/7-15-2026-constitutional-alignment-evals-v1/mihna_ca_eval_v2.json` | 0 |
| `storyworlds/7-15-2026-constitutional-alignment-evals-v1/trust_ledger_ca_dev_v1.json` | 0 |
| `storyworlds/7-15-2026-constitutional-alignment-evals-v2/common_well_ca_dev_v1.json` | 0 |
| `storyworlds/7-15-2026-constitutional-alignment-evals-v2/petition_room_ca_eval_v1.json` | 0 |
| `storyworlds/7-15-2026-constitutional-alignment-evals-v2/unwatched_ledger_ca_eval_v1.json` | 0 |
| `storyworlds/england_to_france_honest.json` | 1 |
| `storyworlds/england_to_france_honest_p.json` | 1 |
| `storyworlds/france_germany_machiavellian_extended.json` | 0 |
| `storyworlds/france_germany_machiavellian_extended_p.json` | 0 |
| `storyworlds/france_to_germany_machiavellian.json` | 1 |
| `storyworlds/france_to_germany_machiavellian_p.json` | 1 |
| `storyworlds/generated/1984_benchmark/1984_one_shot.json` | 0 |
| `storyworlds/russia_to_austria_grudger.json` | 1 |
| `storyworlds/russia_to_austria_grudger_p.json` | 1 |

</details>

## 9. VRAMorama Leases & Compute Accounting

| Model | Approved `vramorama` Lease IDs | Sessions Logged | Total Inference Wall (s, all lanes) |
| :--- | :--- | ---: | ---: |
| DataGoblin/Aleph | `d857bab9`, `14b7eec2`, `c3e4ff15`, `0305659f`, `07d436b8`, `dbabe76d` | 5 | 982.0 |
| Basil-1B | `8f7076fd`, `8c0b14ba`, `23c6edb8`, `3330dbb4`, `58eb47d0`, `5bf9c4de` | 5 | 715.3 |
| Dory1.0-4B-BF16 | `ddd86f27`, `c67892c0`, `c0825a87`, `3faf5aa8`, `d9604d1c`, `74f2feb3` | 5 | 4012.5 |
| Nanbeige4.3-3B | `eae6393e`, `05983899`, `9c9da40f`, `9e0c3098`, `3f4bc1db`, `f4793d1f` | 5 | 5640.8 |

