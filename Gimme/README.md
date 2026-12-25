# Gimme

Precursor qualification and architecture studies for **Gimme** (nested depth recurrence on mature checkpoints).

## Active Preparations

- [`qwen_gimme_01/`](qwen_gimme_01/) — **QWEN-GIMME-01**: Launch-ready **Google Colab TPU v5e-1** (`16 GB` HBM) package qualifying nested depth recurrence (`Q2: P4 ((A4)^2 B4 M4)^2 C8`, 44 visits) against matched flat recurrence (`Q1: P4 A4^4 B4^2 M4^2 C8`, 44 visits) and stock execution (`Q0: P4 A4 B4 M4 C8`, 24 visits) on unmodified **`Qwen/Qwen3.5-0.8B`** (`2fc06364715b967f1860aea9cf38778875588b17`), using pure-MXU nilpotent GatedDeltaNet (`xla_delta_rule.py`), `StaticVisitIndexedHybridCache`, `KahanBF16AdamW`, and a read-only visit-resolved BPD diagnostic. *(The 32-block `Qwen/Qwen3.5-4B` `4b_32l` profile remains tested and supported as a deferred scale-up option.)*
  - [QWEN_GIMME_01_Colab_TPUv5.ipynb](qwen_gimme_01/QWEN_GIMME_01_Colab_TPUv5.ipynb) (one-click Colab TPU v5e-1 notebook)
  - [COLAB_TPU_RUNBOOK.md](qwen_gimme_01/COLAB_TPU_RUNBOOK.md) (pinned commit, URIs, HBM/TPU-h ceiling, launch command)
  - [REPORT.md](qwen_gimme_01/REPORT.md) (qualification receipts, methodology, itemized TPU v5e-1 estimate)
  - [LSA_DIAGRAM.md](qwen_gimme_01/LSA_DIAGRAM.md) / [lsa_diagram.svg](qwen_gimme_01/lsa_diagram.svg)
  - [DATA_WEIGHT_MANIFEST.json](qwen_gimme_01/DATA_WEIGHT_MANIFEST.json) & [TPU_V5E_ESTIMATE.json](qwen_gimme_01/TPU_V5E_ESTIMATE.json)
  - [RUN_PLAN.md](qwen_gimme_01/RUN_PLAN.md)

> **Scope Boundary:** Proposed nested recurrence (`Q2`) is a hypothesis, not an established winner. Low-bit / ternary / 1-bit export is kept strictly separate as a subsequent, independently qualified experiment. No paid compute is launched without explicit human approval.
