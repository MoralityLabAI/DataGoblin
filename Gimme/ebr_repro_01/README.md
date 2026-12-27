# `EBR-REPRO-01` — Faithful Native EBR Pretraining, Hardware Audit & Stagecraft Transfer

Reproducible artifact package for `EBR-REPRO-01` under `Gimme/ebr_repro_01/`:

- **Phase A (PASS — Local Verification & Full 16-Shard Silico H100 Reproduction Complete):** Exact SHA-256 verification of the released Sudoku-Extreme checkpoint (`sudoku.pth`, `step=60000`, `1,775,624` params) against `scripts/download.sh`, first- and second-order gradient fidelity (`dE/dz`, `d2E/dz2`, `d2E/dtheta dz`), compiled-vs-eager parity, and fused-vs-reference BF16/FP32 rollout parity (`all_verification_checks_passed: true`). Full 16-shard evaluation across all `422,786` official Sudoku-Extreme test boards (`D64`, Silico H100, `receipts/phase_a/silico_phase_a_merged.json`) reproduced and exceeded the paper references: **`N=1 = 99.55%`** (`420,863/422,786`), **`N=5 = 99.96%`** (`422,612/422,786`), **`N=8 = 99.97%`** (`422,678/422,786`).
- **Phase B (PASS — Full 1-Seed 60K Faithful Pretraining & 16-Shard Eval on Silico H100 + Blackwell Laptop Hardware Audit):** Quantifies two exact RTX 5080 Laptop (`16 GiB`, `sm_120`) hardware limits (`_bob_col_kernel` `149.5 KiB > 99 KiB` SMEM; monolithic `B=768` math `~36 GiB` causing `20.3 GiB` RAM spill) and completes the unmodified `train/sudoku` `60,000`-step random-init pretraining (`seed=0`, `global_batch_size=768`, `d=256`, `1,775,624` params, Muon+AdamW+EMA, `0` non-finite steps, `13,772.5 s` / `3.826 H100-h`, `12` banked 5K checkpoints) on Silico NVIDIA H100 80GB HBM3. Full 16-shard (`422,786` boards, `D64`) evaluation (`receipts/phase_b/silico_phase_b_merged.json`) achieved **`N=1 = 99.3645%`** (`420,099`, rounds to `99.4%`), **`N=5 = 99.8945%`** (`422,340`, rounds to `99.9%`), **`N=8 = 99.91%`** (`422,414`), matching the paper's printed precision for a single seed.
- **Phase C (Complete — `HOLD_DEV_GATE_BLOCKED`, Sealed Confirm Strictly Unopened):** Fresh root-disjoint Stagecraft transfer benchmark (`720` train / `72` dev / `72` unopened fresh `sealed_confirm` roots; `3` depth tiers `D1/D2/D3`; `UNIQUE`/`MULTIPLE`/`UNSAT`; binding/voided counterfactual flips & 4-way paraphrase quads; zero overlap with `BLC-24` and `BLC-17` sealed reserve intact). Evaluates all 5 mandatory arms (4 neural arms matched within `0.0142%` params and `0.0366%` training FLOPs across 3 seeds + Arm 5 Exact Symbolic Solver) across Stage 1 (Compiled Symbolic), Stage 2A (Learned 2.72M Neural Narrative Extractor), and Stage 2B (Strict Indexed `[S1]..[Sk]` Evidence-Binding Extractor), scored on the EvalMath `MAM-02` 3-axis `(Utility, Assurance, -Cost)` frontier and unmodified pinned `evalmath_preflight.py --strict --report`.

## Key Documents

- `REPORT.md` — Full technical report covering Phase A (local verification + 16-shard Silico reproduction), Phase B (60K Silico H100 pretraining, 5K–60K learning curve, 12 banked checkpoints, 16-shard eval, RTX 5080 hardware audit), and Phase C (5-arm Stagecraft transfer, paired contrasts, EvalMath `MAM-02` frontiers & preflights).
- `VERDICT.md` — Concise `PASS` / `HOLD` decision sheet and governance summary.
- `THEORY_NOTE.md` — Theoretical mapping between native EBR convergence supervision, false stationary attractors, and EvalMath `MAM-02` dominance.
- `silico/run_silico_ebr_repro01.sh` & `silico/SILICO_PROMPT.md` — Turnkey high-VRAM runner and runbook for Phase A (16-shard `422,786`-board eval) and Phase B (full `60K`-step `global_batch_size=768` pretraining).
- `receipts/` — Machine-readable SHA-256-verified JSON receipts (`phase_a/phase_a_verification.json`, `phase_a/silico_phase_a_merged.json`, `phase_a/silico_phase_a_merged_receipt.json`, `phase_b/silico_phase_b_merged.json`, `phase_b/silico_phase_b_merged_receipt.json`, `phase_b/silico_final_manifest.json`, `phase_c/*`, `evalmath/*_{pilot,preflight}.json`, `hf_artifact_manifest.json`).
- `MANIFEST.json` & `SHA256SUMS.txt` — Deterministic integrity & hygiene manifest (`<= 100 MB`, LF-only, zero local paths/secrets, unmodified `evalmath_preflight.py` SHA-256 & git blob SHA-1 verified).

## Reproducing CPU Tests & Manifest Audit

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_ebr_repro01.py
PYTHONDONTWRITEBYTECODE=1 python generate_manifest.py
```

## Governance & Seals

- Historical `Gimme/ebr_toy_02/` (`f2b0c27c67a0e14bffb2ed9b723df776628d34b7`) is untouched and explicitly treated as a `4`-step / `3.9K`-param toy negative control, NOT an EBR reproduction.
- Existing sealed reserves (`BLC-17`: `72` records, `evaluated: false`) and fresh Stagecraft `stagecraft_sealed_confirm.json` (`72` roots, `opened: false`, SHA-256 `839c109c4ad41ccf4572741fc8c9bc1e1228f02ae447b56c7295a72bd4417c9b`) remain **strictly unopened**.
- Heavy artifacts (`> 100 MB`) are archived on Hugging Face with commit-pinned SHA-256 manifests:
  - Phase A & B 12 checkpoints (`5K..60K`), `metrics.jsonl`, 32 shard receipts, and the `1.38 GB` built Sudoku-Extreme train/test arrays (`13` files, `1,001,000` train / `422,786` test): [`AlephFunk/ebr-repro-01-sudoku-checkpoints`](https://huggingface.co/datasets/AlephFunk/ebr-repro-01-sudoku-checkpoints/tree/b29b702c6917ac03da59aa37613f5ab94a6c1c87/phase_ab_silico_seed0) (indexed in `receipts/phase_b/silico_final_manifest.json` and `receipts/phase_b/silico_dataset_publish_manifest.json`).
  - Phase C Stagecraft splits (`stagecraft_train.json`, `stagecraft_dev.json`; excluding unopened `stagecraft_sealed_confirm.json`) & 13 trained `.pt` checkpoints: [`AlephFunk/ebr-repro-01-artifacts`](https://huggingface.co/datasets/AlephFunk/ebr-repro-01-artifacts) (indexed in `receipts/hf_artifact_manifest.json`).
