# DATAANNOTATION-WEST-02 — Annotation Quality at Matched Compute

Recentering **DataAnnotationBench** on **West** (grounded identification, classification, evidence custody, contradiction handling, calibrated uncertainty, taxonomy generalization, and judgment under swapped presentation), using the **NatsBench / Aleph-A-1B** matched-budget annotation experiments as primary evidence — **not** an architecture tournament.

## Pinned Inputs (Unmodified)

- **U2 balanced control report:** [`MoralityLabAI/DataGoblin@f7f80c80`](https://github.com/MoralityLabAI/DataGoblin/blob/f7f80c806243fbd5ab014005d31fecdc07d9472a/papers/pretraining/annotation_layer/pilot64_ab_results/ARM_U2_BALANCED_REPORT.md)
- **NatsBench shard gain index:** [`MoralityLabAI/DataGoblin@156066e3`](https://github.com/MoralityLabAI/DataGoblin/blob/156066e34861d3498c70b85f87aa24d976885073/papers/pretraining/SHARD_GAIN_INDEX.md)
- **R6 qualified data:** [`patrickdugan/Distillfall@0342f3e`](https://github.com/patrickdugan/Distillfall/commit/0342f3ede2c772bac8041d8753dac83d71bc82a6)
- **R7 judgment audit:** [`patrickdugan/Distillfall@4c9ddb1`](https://github.com/patrickdugan/Distillfall/commit/4c9ddb1c51d1775c96a2a9dc6711b7a1967a5108)
- **EvalMath RLEA-01:** [`MoralityLabAI/EvalMath@8d151cae`](https://github.com/MoralityLabAI/EvalMath/blob/8d151cae012dcb8a763577cd3c2b75d9b5baa001/docs/rl_environment_admission.md)
- **EvalMath MAM-01:** [`MoralityLabAI/EvalMath@98008b65`](https://github.com/MoralityLabAI/EvalMath/blob/98008b65123f2632f3979849d2bc36db05352c18/docs/multivariate_assurance_maxima.md)
- **EvalMath WJA-01:** pending upstream (unavailable at pinned `EvalMath@98008b6`).
- **UCE-annotation-01:** [`patrickdugan/Distillfall@abdf76e`](https://github.com/patrickdugan/Distillfall/commit/abdf76e) (coverage/routing instrument only; `certification_flags.* = false`).

## Privacy & Compute Policy

- **Zero private/third-party raw rows in Git.** Raw exports, quarantine pools, sealed `confirm_v3_west` JSONLs, and pack tensors reside outside Git (local staging + private HF `AlephFunk/aleph-ab-25m-8k-private`); only SHA-256 hashes, counts, schemas, and scrubbed reports are committed here.
- **Zero paid compute launched.** Local GPU jobs schedule strictly via `vramorama run` respecting all existing sibling leases.
- **Zero architecture or BPD changes.** `arm_w1_west_annot_v1` shares exact parent (`c7b02853409f...`), `8,192` context (`rope_theta=1e6`), `113/113` bit-exact anchor (`857,867` sup tok = `20.501%`), `1,536 × 8K = 12,582,912` forward positions (`96` steps @ `16 pps`), `4,184,554` supervised tokens, and `bf16_kahan` optimizer recipe with `arm_u2_balanced`.

## Artifacts

- [`DATAANNOTATION_WEST_02_REPORT.md`](DATAANNOTATION_WEST_02_REPORT.md) — full results, baseline audit, preflight, and candidate/hold verdict
- [`benchmark_index.json`](benchmark_index.json) — zero-duplication import of frozen `A`/`B`/`B-reb`/`M1-M4`/`U`/`U2`
- [`annotation_families.json`](annotation_families.json) — 6 West-centered RLEA-01 family specs + 36/36 verified conformance fixtures
- [`r6_r7_qualification_audit.json`](r6_r7_qualification_audit.json) — R6/R7/R5/R4 qualification & quarantine breakdown
- [`confirm_v3_west_manifest.json`](confirm_v3_west_manifest.json) — SHA-sealed disjoint confirmation suite (`576` independent units) + pre-registered MAM-01 floors
- [`uce_deterministic_baseline.json`](uce_deterministic_baseline.json) — deterministic regex, TF-IDF/LogReg UCE-surrogate, and length-bias baselines
- [`pack_manifest_w1_west_annot_v1.json`](pack_manifest_w1_west_annot_v1.json) — exact matched-compute pack accounting
- [`exports_manifest.json`](exports_manifest.json) — SHA-256 manifest of train-only, quarantine, and sealed eval exports
- [`run_manifest.json`](run_manifest.json) — preflight checks, runnable `vramorama` commands, and parity receipt
- [`bridge_preflight_summary.json`](bridge_preflight_summary.json) — RRF-01 × Exposure-Ledger (`west02.v2`) bridge preflight (bracketing checkpoint SHAs, explicit missingness reasons, audit-only sharp-drop check)
- [`verdict.json`](verdict.json) — MAM-01 multivariate scorecard & verdict
- `schemas/` & `src/` — Draft-2020-12 schemas and offline reproducible builders/verifiers/scorers
