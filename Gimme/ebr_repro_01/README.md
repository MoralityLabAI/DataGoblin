# `EBR-REPRO-01` — Faithful Native EBR Pretraining, Hardware Audit & Stagecraft Transfer

Reproducible artifact package for `EBR-REPRO-01` under `Gimme/ebr_repro_01/`:

- **Phase A (Local Verification Complete; Full 16-Shard Eval Deferred to Silico):** Exact SHA-256 verification of the released Sudoku-Extreme checkpoint (`sudoku.pth`, `step=60000`, `1,775,624` params) against `scripts/download.sh`, first- and second-order gradient fidelity (`dE/dz`, `d2E/dz2`, `d2E/dtheta dz`), compiled-vs-eager parity, and fused-vs-reference BF16/FP32 rollout parity (`all_verification_checks_passed: true`). Full 16-shard (`422,786` boards, `N=1/5/8`) evaluation is offloaded to Silico via `silico/run_silico_ebr_repro01.sh`.
- **Phase B (Blackwell Laptop Hardware Audit Complete; Full 60K Pretrain Deferred to Silico):** Quantifies two exact RTX 5080 Laptop (`16 GiB`, `sm_120`) hardware limits for unmodified `global_batch_size=768` EBR pretraining (Triton `_bob_col_kernel` `149.5 KiB > 99 KiB` SMEM limit; `math`-attention monolithic `B=768` `~36 GiB` working set causing `20.3 GiB` WDDM/WSL2 host-RAM spill), ships both a zero-spill micro-batched runner (`phase_b_pretrain_sudoku.py`, `128x6=768`) and the turnkey Silico 60K runner (`silico/run_silico_ebr_repro01.sh` + `silico/SILICO_PROMPT.md`) so the exact unmodified `global_batch_size=768` 60K recipe runs on high-VRAM compute with zero gradient-accumulation compromise.
- **Phase C (Complete — `HOLD_DEV_GATE_BLOCKED`, Sealed Confirm Strictly Unopened):** Fresh root-disjoint Stagecraft transfer benchmark (`720` train / `72` dev / `72` unopened fresh `sealed_confirm` roots; `3` depth tiers `D1/D2/D3`; `UNIQUE`/`MULTIPLE`/`UNSAT`; binding/voided counterfactual flips & 4-way paraphrase quads; zero overlap with `BLC-24` and `BLC-17` sealed reserve intact). Evaluates all 5 mandatory arms (4 neural arms matched within `0.0142%` params and `0.0366%` training FLOPs across 3 seeds + Arm 5 Exact Symbolic Solver) across Stage 1 (Compiled Symbolic), Stage 2A (Learned 2.72M Neural Narrative Extractor), and Stage 2B (Strict Indexed `[S1]..[Sk]` Evidence-Binding Extractor), scored on the EvalMath `MAM-02` 3-axis `(Utility, Assurance, -Cost)` frontier and unmodified pinned `evalmath_preflight.py --strict --report`.

## Key Documents

- `REPORT.md` — Full technical report, tables, paired contrasts, EvalMath `MAM-02` frontiers, hardware boundaries, and compute accounting (`$0.00` paid compute).
- `VERDICT.md` — Concise `GO` / `HOLD` decision sheet and Silico handoff checklist.
- `THEORY_NOTE.md` — Theoretical mapping between native EBR convergence supervision, false stationary attractors, and EvalMath `MAM-02` dominance.
- `silico/run_silico_ebr_repro01.sh` & `silico/SILICO_PROMPT.md` — Turnkey high-VRAM runner and copy-paste runbook for Phase A (16-shard `422,786`-board eval) and Phase B (full `60K`-step `global_batch_size=768` pretraining).
- `receipts/` — Machine-readable JSON receipts (`phase_a/phase_a_verification.json`, `phase_c/phase_c_preregistration.json`, `phase_c/stagecraft_dataset_manifest.json`, `phase_c/phase_c_stagecraft_results.json`, `evalmath/*_{pilot,preflight}.json`, `hf_artifact_manifest.json`).
- `MANIFEST.json` & `SHA256SUMS.txt` — Deterministic integrity & hygiene manifest (`<= 100 MB`, LF-only, zero local paths/secrets, unmodified `evalmath_preflight.py` SHA-256 & git blob SHA-1 verified).

## Reproducing CPU Tests & Manifest Audit

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_ebr_repro01.py
PYTHONDONTWRITEBYTECODE=1 python generate_manifest.py
```

## Governance & Seals

- Historical `Gimme/ebr_toy_02/` (`f2b0c27c67a0e14bffb2ed9b723df776628d34b7`) is untouched and explicitly treated as a `4`-step / `3.9K`-param toy negative control, NOT an EBR reproduction.
- Existing sealed reserves (`BLC-17`: `72` records, `evaluated: false`) and fresh Stagecraft `stagecraft_sealed_confirm.json` (`72` roots, `opened: false`, SHA-256 `839c109c4ad41ccf4572741fc8c9bc1e1228f02ae447b56c7295a72bd4417c9b`) remain **strictly unopened**.
- Heavy Phase C artifacts (`> 100 MB` combined: `stagecraft_train.json`, `stagecraft_dev.json`, and all 13 trained `.pt` checkpoints; excluding unopened `stagecraft_sealed_confirm.json`) are archived on Hugging Face (`AlephFunk/ebr-repro-01-artifacts`) and indexed with commit-pinned URIs in `receipts/hf_artifact_manifest.json`.
