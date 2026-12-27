# `EBR-REPRO-01` Decision Sheet & Verdict

| Phase | Scope | Local Outcome | Status / Verdict | Next Authorized Action |
| :--- | :--- | :--- | :--- | :--- |
| **Phase A — Verification & Parity** | SHA-256 (`sudoku.pth`, `sudoku-extreme`), 2nd-order attention, directional FD `dE/dz`, compiled-vs-eager, fused-vs-ref BF16/FP32 parity | **ALL CHECKS PASSED** (`phase_a_verification.json`: `all_verification_checks_passed: true`; `16/16` exact & `100%` cell parity on `ref_fp32`, `ref_bf16`, `fused_bf16`) | **PASS (Verification)** | None needed locally |
| **Phase A — Full 16-Shard Eval** | Sudoku-Lite (`2,048`) & Full Sudoku-Extreme (ALL 16 shards, `422,786` boards, `N=1, N=5, N=8`) | Stopped locally per direct operator Silico-offload directive (`0` full-test claims made) | **`DEFERRED_TO_SILICO`** | Run `silico/run_silico_ebr_repro01.sh` (`RUN_PHASE_A=1`) on high-VRAM GPU |
| **Phase B — 60K Pretraining** | Random-init `d=256`, `1.78M` params, `global_batch_size=768`, `60K` steps, `K=2` SXM, Muon+AdamW+EMA | Quantified RTX 5080 `sm_120` limits (`_bob_col_kernel` `149.5 KiB > 99 KiB` SMEM; monolithic `B=768` math `~36 GiB` -> `20.3 GiB` RAM spill); shipped zero-spill micro-batcher + Silico turnkey runner | **`DEFERRED_TO_SILICO`** | Run `silico/run_silico_ebr_repro01.sh` (`RUN_PHASE_B=1`) on high-VRAM GPU (`AlephFunk/ebr-repro-01-sudoku-checkpoints`) |
| **Phase C — Stagecraft Transfer** | 5 arms × 3 seeds × 3 stages (`72` independent dev roots = `288` quad plays), matched params (`0.0142%`) & FLOPs (`0.0366%`, `1.43e16`/seed), EvalMath `MAM-02` & unmodified preflight | `exact_symbolic_solver` is sole global `MAM-02` frontier across Stages 1/2A/2B (`100%` solve in `0.57–1.68 ms/quad`); `recurrent_transformer` is sole neural frontier (`4.28%` vs `0.00%` EBR, `sign_p=1.22e-4`), while EBR achieved `0/288` false stationary attractors; all 5 EvalMath preflights `BLOCKED` (`exit=2`) | **`HOLD_DEV_GATE_BLOCKED`** | Keep fresh `stagecraft_sealed_confirm.json` **strictly UNOPENED (`opened: false`)**; do not promote EBR on Stagecraft at `1.43e16` FLOPs. Re-test only if `>= 10–50×` training FLOPs (Silico-scale) crosses EBR's basin-formation transition on `dev` first. |

## Seal, Governance & Budget Compliance

- **Paid Cloud Compute Spent:** **`$0.00 USD`**
- **Historical `Gimme/ebr_toy_02/`:** Untouched (`git diff` clean); explicitly documented as negative control only
- **Existing Sealed Reserves (`BLC-17`):** Untouched (`72` records, `evaluated: false`)
- **Fresh Stagecraft Sealed Confirm (`stagecraft_sealed_confirm.json`):** Strictly **UNOPENED (`opened: false`)** and excluded from public HF uploads
- **Local GPU State:** `0` active leases / `0 MiB` local GPU allocated
- **External Repository Conduct:** Zero external contributors tagged, mentioned, or contacted; PR opened strictly on user-controlled `MoralityLabAI/DataGoblin`
