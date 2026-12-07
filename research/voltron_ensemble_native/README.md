# VOLTRON-NATIVE-01 — Stages D, G, H (`DataGoblin`)

- **Repository / Branch**: `MoralityLabAI/DataGoblin` (`research/voltron-native-01-20261207`)
- **Pinned Protocol**: [PROTOCOL.md](./PROTOCOL.md)
- **Execution Bundle**: [EXECUTION_BUNDLE.md](./EXECUTION_BUNDLE.md)

---

## Executive Verdict & Provisional Gate Status

| Stage | Target | Outcome | Gate Status | Key Quantitative Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Stage D** | `GOBLIN-ENSEMBLE-01` (`n=10` dev / `n=10` eval) | Executed (`bnb_nf4_cpu_mmap` Voltron + Step-8751 `NativeAlephModel`) | **NOT MET** (`+0.0 pp`) | Eval: `A_goblin_alone=0.0%` (`G_extra=10.0%`), `B_voltron_alone=60.0%` (`H_2x=70.0%`), `C_both_verifier=60.0%`, `I_router_frozen=30.0%` at `57.7%` latency; `voltron_critique_repair=40.0%`, `goblin_repair=0.0%` (`100%` pass damage). |
| **Stage G** | Opt-In `CausalMemory` + `ThermoRouter` (`MemoryAlephModel`) | Executed (`240`-step controlled run + Step-8751 attachment) | **CLEARED (Tasks) / MIXED (LM NLL)** | Held-out overall accuracy **`41.5%`** vs `9.5%` backbone, `5.0%` param-matched dense, `4.0%` compute-matched dense, `23.5%` random retrieval, `21.5%` addr permutation; tokens to solution `10.43` vs `12.11–12.60`; Step-8751 `disabled_mode_max_diff=0.0`. Unregularized LM NLL `3.3034` vs `2.4949–2.5335`. |
| **Stage H** | Ensemble Distillation Shard Export | Executed | **COMPLETED** | Exported `6` verified `dev`-only candidates (`2` Voltron repairs + `4` verified Voltron alternatives) with `dedup_verified_zero_overlap_with_eval=true` across `10` excluded eval roots. |

---

## 1. Checkpoint Recovery & Tokenizer Alignment

- **Recovered Checkpoint**: `AlephFunk/aleph-10b-stage-100m-checkpoints` (`runs/stage_neon3110m_tpu_v5e1/shard_15/group_8751_aea36bde788b`, `step=8751`, `absolute_positions=2,293,466,112`, `128` tensors, `999,352,320` params, `1,998,716,992` bytes BF16 safetensors, SHA256 `ea20028927dcbf7bb9cd54ece026832da8cc58dfdb01d684ad0625141d092d5d`, kept outside Git). Receipt: [goblin_step8751_recovery_receipt.json](./receipts/goblin_step8751_recovery_receipt.json).
- **Native Framing & Tokenizer Comparison** ([stage_d_ensemble.json](./receipts/stage_d_ensemble.json)):
  - DataGoblin (`SmolLM2`): vocab `49,152` (`bos=0`, `eos=0`, `pad=null`), mean prompt tokens `352.7`.
  - Voltron 1.2 Mini (`LFM3` ChatML): vocab `125,033` (`bos=124894`, `eos=124900`, `pad=124893`), mean prompt tokens `299.95` (Goblin/Voltron ratio `1.0765`).
- **Sequential Residency Overhead**: `goblin_load=10.811s`, `goblin_offload=0.360s`, `voltron_load=21.053s`, `voltron_offload=3.075s`, `goblin_reload=16.507s`.

---

## 2. Stage D: `GOBLIN-ENSEMBLE-01` Results

Executed sequentially on local RTX 5080 (16 GB) using Voltron `bnb_nf4_cpu_mmap` (`table_device=cpu`, `max_voltron_tokens=480`) and Step-8751 `NativeAlephModel` (`r=2`, `max_goblin_tokens=128`), strictly partitioned into 10 `dev` roots and 10 held-out `eval` roots across all 10 domains.

| Arm | Dev Acc (`n=10`) | Dev Toks / Calls / Time | Eval Acc (`n=10`) | Eval Toks / Calls / Time |
| :--- | :---: | :---: | :---: | :---: |
| **A: DataGoblin alone (`r=2`)** | `0.0%` | `1280` / `10` / `47.921s` | `0.0%` | `1280` / `10` / `118.535s` |
| **B: Voltron alone** | `40.0%` | `4480` / `10` / `641.012s` | `60.0%` | `4381` / `10` / `940.037s` |
| **C: Both + exact verifier** | `40.0%` | `5760` / `20` / `688.933s` | `60.0%` | `5661` / `20` / `1058.572s` |
| **D: Goblin selective Voltron** | `0.0%` | `1280` / `10` / `47.921s` | `10.0%` | `2240` / `12` / `312.031s` |
| **E: Voltron critiques Goblin** | `20.0%` | `5908` / `20` / `690.912s` | `40.0%` | `5884` / `20` / `1010.604s` |
| **F: Goblin repairs Voltron** | `10.0%` | `5760` / `20` / `727.620s` | `0.0%` | `5661` / `20` / `1024.422s` |
| **G: Goblin extra compute (`r=4`+)** | `0.0%` | `3840` / `30` / `182.382s` | `10.0%` | `3840` / `30` / `551.196s` |
| **H: Voltron extra compute (`2x`)** | `50.0%` | `8991` / `20` / `1527.941s` | `70.0%` | `8808` / `20` / `1824.613s` |
| **I: Learned router (frozen on eval)** | `30.0%` | `2942` / `14` / `264.219s` | `30.0%` | `2789` / `14` / `542.770s` |
| **J: Oracle upper bound (explicit)** | `50.0%` | — | `70.0%` | — |

- **Joint & Conditional Diagnostics**:
  - Joint contingency (`both_pass / goblin_only / voltron_only / both_fail`): Dev `0 / 0 / 4 / 6`; Eval `0 / 0 / 6 / 4` (`paired_error_phi = 0.0`).
  - Conditional repair (Eval): `voltron_critique_repair_of_goblin_fail = 40.0%` (`damage = 0.0%`), whereas `goblin_repair_of_voltron_fail = 0.0%` (`damage = 100.0%`). On Dev, Goblin solved `0/10` on `A` and Voltron extra compute solved `bpd_01`, while on Eval `G_goblin_extra_compute` solved `sw_02`.
  - Frozen logistic router weights (`dev`-only): `[0.371137, 0.151087, 0.023156, 0.0, -0.098328, -0.047987]`, threshold `0.360599`; routed `4/10` eval items to Voltron (`542.770s` vs `940.037s`).

---

## 3. Stage G: Goblin `MemoryAlephModel` Integration ([stage_g_memory.json](./receipts/stage_g_memory.json))

- **Architecture & Parity Verification**: Implemented `MemoryAlephModel` with causal n-gram hashing, packed-sequence segment isolation (`segment_ids`), loop-specific `ThermoRouter` gating, incremental KV + n-gram decoding cache parity, CPU-resident tables, and symmetric INT8 table quantization (`cosine = 0.999999`).
- **Step-8751 Opt-In Attachment**: Verified exact disabled-mode equivalence (`disabled_mode_max_diff = 0.0`, `load_and_verify_s = 17.703s`, `cpu_int8_table_device = "cpu"`, `initial_mean_beta = 1.0`).
- **240-Step Experimental Training Comparison**:

| Arm | Active Params | Train Time | LM NLL | Factual | Comp | Reasoning | Overall Acc | Toks / Sol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `backbone_only` | `4,748,736` | `48.185s` | `2.5335` | `22.39%` | `1.49%` | `4.55%` | `9.5%` | `12.11` |
| `memory_augmented` | `4,817,478` | `47.590s` | `3.3034` | `47.76%` | `13.43%` | `63.64%` | **`41.5%`** | **`10.43`** |
| `param_matched_dense` | `5,264,832` | `43.926s` | `2.4949` | `13.43%` | `0.00%` | `1.52%` | `5.0%` | `12.60` |
| `compute_matched_dense` | `4,748,736` | `70.909s` | `2.4963` | `8.96%` | `1.49%` | `1.52%` | `4.0%` | `11.88` |
| `ctrl_random_retrieval` | `4,817,478` | `48.276s` | `3.6988` | `59.70%` | `2.99%` | `7.58%` | `23.5%` | `12.36` |
| `ctrl_address_permutation` | `4,817,478` | `48.863s` | `3.8566` | `55.22%` | `1.49%` | `7.58%` | `21.5%` | `12.42` |

---

## 4. Stage H: Distillation Shard Export ([distillation_manifest.json](./receipts/stage_h_distill/distillation_manifest.json))

- **Shard**: [distillation_shard.jsonl](./receipts/stage_h_distill/distillation_shard.jsonl) (`6` candidates, SHA256 `aae586884342d824fe889deb7388914ceb3b26601b09c6ffd14c66fd71a1d3bf`).
- **Category Breakdown**: `voltron_repairs_goblin = 2` (`bpd_01`, `ctx_ret_01`), `verified_alt_voltron = 4` (`bool_fresh_01`, `ctx_ret_01`, `if_01`, `lean_pub_01`), `goblin_repairs_voltron = 0`, `multi_recurrence_goblin = 0`.
- **Leakage Guard**: `10` eval roots excluded; `dedup_verified_zero_overlap_with_eval = true`.

---

## Next Experiment Recommendations

1. **Instruction-Tune / SFT Step-8751 on Stage H + Synthetic Verifiable Traces**: Because un-aligned Step-8751 scores `0%` on zero-shot instruction-following prompts (`Arm A`), evaluate `GOBLIN-ENSEMBLE-01` after lightweight instruction SFT (and re-test conditional repair `Arm F`).
2. **Regularize `CausalMemory` Gate & Pretrain NLL Loss**: Add KL/entropy penalty on the memory gate and balanced LM mixing during memory-augmented training so NLL matches `backbone_only` (`2.53`) alongside the `41.5%` compositional/reasoning lift.
3. **Full 40-Task BF16 Sequential Ensemble Re-Run**: Re-run Stage D with `--voltron-config bf16_cpu_mmap` once disk/VRAM headroom permits comparison against NF4 (`60%` vs `67.5%` Stage B).
