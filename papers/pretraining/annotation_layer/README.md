# DataGoblin Annotation Layer v1 (Auditable 3-Level Join & Pack Manifests)

Turns the Aleph-A-1B shard gain index into an auditable, receipt-backed annotation layer and reproducible packing pipeline **without** launching API generation, spending GPU compute, modifying existing indexes, or committing private rows to Git.

## Pinned Inputs & Cross-References

- **Baseline shard gain index (preserved unmodified):**
  [`MoralityLabAI/DataGoblin@156066e348`](https://github.com/MoralityLabAI/DataGoblin/blob/156066e34861d3498c70b85f87aa24d976885073/papers/pretraining/SHARD_GAIN_INDEX.md)
  - `SHARD_GAIN_INDEX.md` SHA-256: `6eb2267a2ae0ac69b26f57b60418722c7c57c93e60ea9f47a517cf0437cf7dd8`
  - `shard_gain_index.json` SHA-256: `abda01df10dbc61aef477a45c6b9b6fc5ee8da40006f8714735bfe41e4af3ccb`
- **Extended shard gain index (preserved unmodified):** [`../SHARD_GAIN_INDEX.md`](../SHARD_GAIN_INDEX.md) (`shard_20`–`shard_103`, `11.209B` tokens)
- **Completed Distillfall manifests (read-only inputs):**
  [`patrickdugan/Distillfall@63164a0b6a`](https://github.com/patrickdugan/Distillfall/commit/63164a0b6a52b8b42aafccc9efae543eb3318b5b)
  - `AlephFunk/distillfall-intellect4-100m` (Prime R1: `25,508` local rows / `100,001,501` served tokens; HF scrubbed `24,068` rows / `93,158,217` tokens; `unique_cached_api_tokens = 80,442,781`)
  - `AlephFunk/distillfall-inky-r2-free` (InkyMini R2: `51,934` local rows / `100,002,428` served tokens; HF scrubbed `51,684` rows / `99,583,293` tokens)
  - Note: Active collection job (`distillfall_prime_extract_02`) was left untouched and running.
- **Privacy boundary:** Level-1 row-level annotations (`trajectories.jsonl`, `77,442` rows) and selected UID lists are stored strictly **outside Git** and referenced only by digest in [`layer_manifest.json`](layer_manifest.json).

## 1. Three-Level Join Architecture

| Level | Artifact | Records | Key Epistemic Rule |
|---|---|---:|---|
| 1 — Trajectory | *(private local `trajectories.jsonl`, SHA-256 in `layer_manifest.json`)* | `77,442` | `shard_gain_attribution = "not_attributable_to_row"` (enforced) |
| 2 — Packed Shard | [`packed_shards.json`](packed_shards.json) | `103` | `29` Distillfall JSONL shards + `73` Aleph `s32..s104` shards + `1` Stage-1 anchor pack |
| 3 — Checkpoint Transition | [`checkpoint_transitions.json`](checkpoint_transitions.json) | `96` | `51` direct + `26` leg-1 + `16` canonical rounds + `2` Phase-5 10M arms + `1` `shard_104` (`unknown_pending_eval`) |

Draft-2020-12 JSON Schemas live under [`schemas/`](schemas/). Every claim carries `source_revision`, `verifier_id`, `verifier_version`, and `receipt_sha256`. Missing receipts (e.g., `dg_gym`, `dyads`, `goose_fillout` task outcomes, and `shard_104` eval) are explicitly marked `unknown`.

## 2. Five-Stage Token Accounting & Key Forensic Findings

Full table: [`LANE_YIELD_TABLE.md`](LANE_YIELD_TABLE.md) / [`lane_yield_table.json`](lane_yield_table.json).

- **Totals across `77,442` rows:** served **`200,003,929`** → unique **`145,005,577`** → clean **`112,764,225`** → Aleph-retokenized **`164,099,498`** → loss-bearing **`22,241,168`**.
- **Exact duplication exposed in InkyMini R2 round-robin:** `distill_bench_train` (`8,528/8,657 = 98.5%` exact dup), `agonist_train` (`7,832/8,656 = 90.5%` exact dup), `mrmb_train` (`7,788/8,657 = 90.0%` exact dup).
- **Valid JSON ≠ valid evidence:** `distill_bench_train` yielded **`0 / 8,657`** rows passing both `decision_exact` and `reason_exact` (`0` loss-bearing tokens); `agonist_train` had `8,011/8,656` valid-JSON rows tripping forbidden clichés (`4` unique clean rows survived).
- **Token-cap vs failure:** `constellation_train` (`1,573/8,654`), `dg_gym` (`1,124/6,596`), and `goose_fillout` (`902/6,570`) hit `finish_reason="length"`.
- **Rights/privacy gate unchanged:** Distillfall `safety.py` + `DECONTAM_RX` applied verbatim; **`1,140` rows (`4,364,493` served tokens)** triggered `_PII_RE` *solely* on the word `diagnosis` — recorded as `diagnosis_fp_flag` for audit without relaxing the gate.

## 3. Stratified Independent-Checker Audit (`n = 203`)

Full report: [`stratified_audit_report.json`](stratified_audit_report.json).

| Dimension | Pre-Fix `v1.0` κ | Post-Fix `v1.1` κ | Post-Fix Agreement |
|---|---:|---:|---:|
| `eligibility` | `0.9312` | **`1.0000`** | `203/203` |
| `rights_status` | `1.0000` | **`1.0000`** | `203/203` |
| `task_outcome` | `0.8843` | **`1.0000`** | `203/203` |
| `truncation_or_infra_failure` | `1.0000` | **`1.0000`** | `203/203` |
| `schema_validity` | `0.7494` | **`0.9335`** | `193/203` |

Pre-fix `v1.0` caught two real bugs fixed before tagging the full corpus: (1) `constellation_train` letting `valid_json=True` mask `finish_reason="length"`, and (2) `agonist_train` treating `valid_json=True` with forbidden clichés as `pass`. The `10` residual `schema_validity` diffs are `dg_gym`/`dyads` prose vs inline-Python heuristics (0 impact on eligibility).

## 4. Receipt-Backed Meta Examples & Counterfactual Twins

Dataset: [`meta_examples_dg.jsonl`](meta_examples_dg.jsonl) (`35` examples; `train=18`, `dev=9`, `sealed_eval=8`; `13` counterfactual twin pairs).

- **Decisions:** `KEEP=13`, `REMIX=10`, `RE-EVAL=8`, `INSUFFICIENT_EVIDENCE=4`.
- **Counterfactual twin families:**
  - `lower_nll_worse_behavior`: `8` (`4` pairs)
  - `wrong_evidence_valid_json`: `6` (`3` pairs)
  - `token_cap_vs_genuine_failure`: `6` (`3` pairs)
  - `gains_vanish_on_new_projects`: `6` (`3` pairs)
  - `standard_decision`: `9`
- **Causal & split hygiene:** Decision-time facts only inside `prompt_context`; later outcomes isolated in `grading_evidence`; strictly disjoint `project_id`, `source_lineage_id`, and `root_id_hash` across splits.

## 5. Reproducible Matched Pack Manifests (`A` / `B` / `C`)

All three packs share:
- **Parent checkpoint:** `aleph_a_1b_s104_native_bf16.safetensors` (`1,998,716,768` bytes)
- **Old-data anchor:** `stage1_v4_s3_replay20_math25_100m` (`5,225,664` supervised tokens, manifest SHA-256 `b3a917893495b289d496138ad7f934339b1cc688d00975bcd60f95744594febf`)
- **Exact matched supervised-token budget:** **`25,471,790`** tokens

| Arm | Pack ID | Rows (DF) | Positive | Repair | Audit/Dup | Meta Slice Tok |
|---|---|---:|---:|---:|---:|---:|
| `A_current` | `dgpack-9c8e166e3b694847` | `27,083` | `12,392` | `1,554` | **`13,137`** (`2,880` audit + `10,257` dup) | `0` |
| `B_receipt_aware` | `dgpack-eb05aec1a97d880c` | `36,784` | `34,147` | `2,637` | `0` | `0` |
| `C_receipt_plus_index` | `dgpack-6e629460b743b08d` | `36,058` | `34,147` | `1,911` | `0` | `199,594` (`0.986%` of DF; `18` train × `46` repeats) |

Top exclusions in Pack B/C: `exact_content_duplicate` (`28,512` rows / `52.73M` served tok), `truncated_length_token_cap` (`3,466` / `25.06M`), `rlm_unverified_or_failed` (`2,906` / `16.26M`), `blocked_pii` diagnosis-term-only (`1,140` / `4.36M`), `constellation_bad_stop` (`1,061` / `2.39M`), `blocked_exploit` (`726` / `2.14M`).

**Leakage checks ([`leakage_check_report.json`](leakage_check_report.json)):** **`9/9 PASS`**.

## 6. Runnable Verification Commands (No Training Launch)

```bash
python -m datagoblin.annotation_layer.cli --verify-pack A_current --seed 20261222 --dry-run
python -m datagoblin.annotation_layer.cli --verify-pack B_receipt_aware --seed 20261222 --dry-run
python -m datagoblin.annotation_layer.cli --verify-pack C_receipt_plus_index --seed 20261222 --dry-run
```
