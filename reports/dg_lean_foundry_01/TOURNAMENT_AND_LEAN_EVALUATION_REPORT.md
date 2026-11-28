# DG-LEAN-01 — Matched 18-Arm Tournament, 3-Seed Fable Falsifiers & Native Lean 4.19.0 Verification Report

**Protocol Scope:** CPU-first execution (`0 GB` GPU VRAM, single Torch thread during training, verified working set `198.72 MiB`, Aleph pretraining uninterrupted).  
**Corpus Pack SHA-256:** `b346988a618236dac38958fbc0bc606cc76e330dc71cc1df5707297f3c2684e0` (`teacher_data_included: false`)  
**Trained Checkpoints (46 `.pt` files, `123.94 MB`):** `https://huggingface.co/datasets/AlephFunk/dg-lean01-pilot-checkpoints` (`reports/dg_lean_foundry_01/pilot_checkpoints_manifest.json`)  
**Pinned Native Lean Binary (`lean 4.19.0`):** SHA-256 `f59b0c515f65...` (strict `#print axioms` empty-axiom audit)

## 1. Matched 18-Arm CPU Tournament (`seeds = 137, 163`, `steps = 120`, `batch = 8`, `width = 64`, `slots = 8`)

All 36 planned cells completed (`36/36` completed, `0` censored, `1,208.81 s` total wall time). Common weights initialized from the exact tied anchor; identical example order per seed (`215,783.5` lexical positions/cell).

| Arm | Category | Unique Params | Visits | Est. Train GFLOP | Wall (s) | Dev K=4 Top-1 | Dev K=4 Cond. Regret | Dev K=4 Root Macro | Dev K=8 Top-1 | K=8 - K=4 | Step C2W / W2C | Eff (Top-1 / 100k pos) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dual_clock_hrm` | Novel | 712,002 | 3,840 | 287.87 | 77.88 | **0.7178** | 0.4518 | **0.7009** | 0.7119 | -0.0059 | 0.0073 / 0.0063 | **0.33281** |
| `mlp_bag` | Nonrecurrent | 670,210 | 960 | **0.19** | **2.94** | 0.7148 | **0.4486** | 0.6940 | 0.7148 | 0.0000 | 0.0000 / 0.0000 | 0.33136 |
| `tied` | Canonical | 653,506 | 3,840 | 27.22 | 8.76 | 0.7148 | 0.4570 | 0.6971 | 0.7178 | +0.0029 | 0.0103 / 0.0115 | 0.33136 |
| `bpd_aux` | Novel | 657,666 | 3,840 | 109.95 | 23.41 | 0.7139 | 0.4591 | 0.6945 | 0.7080 | -0.0059 | 0.0084 / 0.0093 | 0.33085 |
| `coprime` | Canonical | 653,506 | 3,840 | 109.95 | 27.52 | 0.7129 | 0.4686 | 0.6932 | 0.7129 | 0.0000 | 0.0080 / 0.0091 | 0.33049 |
| `untied` | Canonical | 804,226 | 3,840 | 27.22 | 9.79 | 0.7129 | 0.4696 | 0.6927 | **0.7188** | **+0.0059** | 0.0105 / 0.0138 | 0.33052 |
| `value_aux` | Canonical | 653,506 | 3,840 | 109.95 | 36.73 | 0.7129 | 0.4612 | 0.6938 | 0.7080 | -0.0049 | 0.0084 / 0.0093 | 0.33039 |
| `answer_rlt` | Canonical | 653,506 | 3,840 | 109.94 | 34.16 | 0.7119 | 0.4654 | 0.6901 | 0.7158 | +0.0039 | 0.0084 / 0.0110 | 0.32997 |
| `plastic_memory` | Novel | 669,956 | 3,840 | 111.55 | 35.04 | 0.7119 | 0.4644 | 0.6919 | 0.7100 | -0.0020 | 0.0089 / 0.0093 | 0.33003 |
| `reread` | Canonical | 653,506 | 3,840 | 109.94 | 27.17 | 0.7109 | 0.4654 | 0.6912 | 0.7139 | +0.0029 | 0.0087 / 0.0105 | 0.32957 |
| `answer_damp` | Canonical | 653,506 | 3,840 | 109.94 | 36.20 | 0.7109 | 0.4665 | 0.6888 | 0.7139 | +0.0029 | 0.0084 / 0.0105 | 0.32950 |
| `shuffled_aux` | Canonical | 653,506 | 3,840 | 109.95 | 42.90 | 0.7109 | 0.4623 | 0.6908 | 0.7061 | -0.0049 | 0.0075 / 0.0087 | 0.32950 |
| `adaptive_alloc` | Novel | 655,619 | 3,840 | 109.95 | 26.45 | 0.7100 | 0.4790 | 0.6914 | 0.7129 | +0.0029 | 0.0049 / 0.0058 | 0.32910 |
| `learned_halt` | Novel | 653,571 | 3,840 | 109.95 | 34.47 | 0.7100 | 0.4780 | 0.6901 | 0.7100 | 0.0000 | **0.0002** / 0.0000 | 0.32915 |
| `hier_trm_ldt` | Novel | 686,786 | 3,840 | 110.23 | 39.06 | 0.7080 | 0.4748 | 0.6901 | 0.7090 | +0.0010 | 0.0070 / 0.0063 | 0.32824 |
| `flat` | Canonical | 653,506 | 960 | 22.54 | 7.83 | 0.7070 | 0.4507 | 0.6875 | 0.7100 | +0.0029 | 0.0089 / 0.0086 | 0.32776 |
| `typed_workspace` | Novel | 654,083 | 3,840 | 109.95 | 28.28 | 0.7031 | 0.4759 | 0.6842 | 0.7031 | 0.0000 | 0.0093 / 0.0072 | 0.32594 |
| `cont_sufficient` | Novel | 661,858 | 3,840 | 110.70 | 30.34 | 0.6992 | 0.4864 | 0.6770 | 0.7041 | +0.0049 | 0.0159 / 0.0150 | 0.32405 |

Public development candidate-pool coverage: `0.9316` (`477/512` rows).

## 2. Independent Held-Out OOD, Family, Mirror, BPD-LG-02 & Mathlib Transfer (2-Seed Means)

| Arm | `test_id` | `test_depth` (K=4) | `test_depth` (K=8) | `test_family` | `test_dep` | `test_mirror_id` | `test_mirror_deep` | `BPD-LG-02` (`test`) | `Mathlib` (`test_file`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dual_clock_hrm` | 0.8008 | 0.7539 | 0.7539 | 0.7148 | 0.8477 | 0.7578 | 0.7032 | **0.9922** | 0.2422 |
| `cont_sufficient` | 0.7969 | 0.7812 | **0.7969** | 0.7070 | 0.8438 | 0.7695 | 0.7070 | 0.3203 | 0.2344 |
| `answer_rlt` | 0.8008 | 0.7656 | 0.7930 | 0.7070 | 0.8398 | 0.7695 | 0.7266 | 0.7734 | 0.2383 |
| `answer_damp` | 0.8047 | 0.7656 | 0.7891 | 0.7070 | 0.8398 | 0.7695 | 0.7305 | 0.7656 | 0.2383 |
| `learned_halt` | 0.8008 | **0.7852** | 0.7852 | 0.7031 | 0.8477 | 0.7656 | 0.7305 | 0.7891 | 0.2344 |
| `reread` | 0.8047 | 0.7578 | 0.7852 | 0.7031 | 0.8398 | 0.7695 | **0.7344** | 0.8047 | 0.2383 |
| `tied` | 0.8125 | **0.7852** | 0.7812 | 0.7148 | 0.8320 | 0.7617 | 0.7266 | 0.7344 | 0.2383 |
| `typed_workspace` | **0.8164** | 0.7812 | 0.7812 | 0.6992 | 0.8477 | 0.7734 | 0.7305 | 0.6250 | 0.2344 |
| `adaptive_alloc` | 0.7969 | 0.7695 | 0.7812 | 0.7070 | 0.8438 | 0.7578 | 0.7227 | 0.8438 | 0.2305 |
| `mlp_bag` | 0.7852 | 0.7695 | 0.7695 | 0.7109 | **0.8555** | 0.7734 | 0.7266 | 0.5000 | **0.2578** |
| `coprime` | 0.8047 | 0.7656 | 0.7734 | 0.7070 | 0.8398 | 0.7695 | 0.7227 | 0.7500 | 0.2383 |
| `flat` | 0.8008 | 0.7617 | 0.7617 | 0.7031 | 0.8438 | **0.7773** | 0.7266 | 0.7188 | 0.2344 |
| `untied` | 0.8086 | 0.7656 | 0.7695 | **0.7188** | 0.8398 | 0.7500 | 0.7266 | 0.7734 | 0.2383 |

## 3. Direct 3-Seed Audit of Phase 2 Fable Frozen Predictions & Falsifiers (`seeds = 137, 163, 211`)

| Arm | Mirror-Deep K=1 | Mirror-Deep K=4 (sd) | Mirror-Deep K=8 | Comb (`K8 - mean(K5,K6)`) | `C2W (4->8)` | `W2C (4->8)` | Radius-Tracking Index (`test_depth`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tied` | 0.7213 | 0.7318 (0.0554) | **0.7422** | +0.0091 | 0.0104 | **0.0208** | -0.0234 |
| `reread` | 0.7266 | **0.7370** (0.0549) | 0.7396 | +0.0052 | 0.0104 | 0.0130 | -0.0134 |
| `coprime` | 0.7292 | 0.7292 (0.0596) | 0.7344 | +0.0039 | 0.0104 | 0.0156 | -0.0566 |
| `typed_workspace` | 0.7344 | 0.7344 (0.0358) | 0.7292 | -0.0013 | 0.0130 | 0.0078 | -0.0560 |
| `value_aux` | 0.7057 | 0.7318 (0.0531) | 0.7266 | -0.0039 | 0.0078 | 0.0026 | -0.0462 |
| `shuffled_aux` | 0.7057 | 0.7292 (0.0705) | 0.7292 | -0.0013 | 0.0078 | 0.0078 | -0.0238 |
| `flat` | 0.7240 | 0.7240 (0.0627) | 0.7240 | 0.0000 | 0.0000 | 0.0000 | -0.0736 |
| `mlp_bag` | 0.7240 | 0.7240 (0.0393) | 0.7240 | 0.0000 | 0.0000 | 0.0000 | -0.0570 |
| `untied` | 0.7188 | 0.7266 (0.0704) | 0.7214 | -0.0091 | 0.0208 | 0.0156 | -0.0169 |
| `cont_sufficient` | 0.7396 | 0.7136 (0.0369) | 0.7057 | -0.0117 | 0.0208 | 0.0130 | -0.0935 |

Key paired 3-seed contrasts (`mirror_deep`):
- `coprime - reread`: **-0.0026** (K=3), **-0.0078** (K=4), **-0.0026** (K=5), **-0.0053** (K=6), **-0.0052** (K=8) -> **Falsifies mixed-depth advantage (`H-B`) at pilot scale.**
- `value_aux - shuffled_aux` (K=4): **+0.0026** (`[+0.0157, -0.0235, +0.0156]`) -> **Falsifies auxiliary label content advantage (`±2pp` threshold) at 120 steps.**
- `coprime - flat` (K=4): **+0.0052** -> Within 5pp threshold; recurrence is not yet separating from local cues on `mirror_deep` at 120 steps, consistent with negative Radius-Tracking Index (`-0.0566`).

## 4. Archived Proof-Graph Replay vs Independent Native Lean 4.19.0 Kernel Certification

Every closed proof across all 39 policies (`36` trained checkpoints + `lexical`, `symbolic_horn_bfs`, `shortest_oracle`) on `development`, `test_depth` (depth 7–12 OOD), and `test_mirror_id` (12 roots/split, budget = 48 actions) was independently compiled with local `lean.exe` (v4.19.0) and audited for empty axioms. **100% of archived graph closures passed standalone native Lean 4.19.0 kernel certification with zero axioms.**

| Policy | `development` Certified / 12 (Actions/root, Failed) | `test_depth` Certified / 12 (Actions/root, Failed, Len) | `test_mirror_id` Certified / 12 (Actions/root, Failed, Len) |
| --- | --- | --- | --- |
| `symbolic_horn_bfs` (symbolic) | **12.0** (5.2, 0.0) | **12.0** (14.7, 0.0, 14.67) | **12.0** (5.3, 0.0, 5.33) |
| `shortest_oracle` (hindsight) | **12.0** (5.2, 0.0) | **12.0** (14.7, 0.0, 14.67) | **12.0** (5.3, 0.0, 5.33) |
| `lexical` (DFS baseline) | 12.0 (11.2, 55.0) | 8.0 (32.8, 250.0, 18.00) | 12.0 (13.0, 92.0, 5.33) |
| `dual_clock_hrm` (novel) | 11.0 (**12.8**, **80.5**) | 8.5 (31.1, 240.5, **15.65**) | **11.5** (**14.1**, **103.0**, **5.80**) |
| `cont_sufficient` (novel) | 11.0 (13.2, 84.5) | 8.5 (31.3, 230.0, 17.07) | **11.5** (14.6, 105.0, 6.15) |
| `tied` (canonical) | 11.0 (13.5, 93.5) | **9.5** (30.6, 202.5, 17.40) | **11.5** (15.5, 118.5, 5.92) |
| `untied` (canonical) | 11.0 (13.5, 93.5) | **9.5** (**30.5**, **198.5**, 17.66) | **11.5** (15.2, 114.0, 6.00) |
| `flat` (canonical) | 11.0 (13.0, 89.0) | **9.5** (30.7, 202.0, 17.54) | 11.0 (17.3, 141.5, 6.05) |
| `learned_halt` (novel) | 11.0 (13.8, 99.0) | 9.0 (31.1, 218.0, 17.28) | **11.5** (14.6, 105.5, 6.06) |
| `reread` (canonical) | 11.0 (13.8, 95.5) | 9.0 (31.5, 223.0, 17.28) | **11.5** (15.2, 115.5, 5.84) |
| `coprime` (canonical) | 11.0 (13.9, 96.5) | 9.0 (32.0, 226.0, 17.56) | 11.0 (17.1, 139.5, 5.95) |
| `mlp_bag` (nonrecurrent) | 11.0 (14.3, 100.0) | 9.0 (30.5, 213.5, 17.04) | 11.0 (16.8, 134.5, 6.05) |
