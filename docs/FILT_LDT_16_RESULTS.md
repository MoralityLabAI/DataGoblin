# FILT-LDT-16 Qualification Report

- **Branch:** `research/filt-ldt-15-acquisition-screen` (PR #263, draft; stacked on PR #229 `edc8cddf35b482346b6f5537e80731236b707756`, independent of PR #257)
- **Evaluated checkout SHA:** `ebb519d0`
- **GDK lane / move:** `research_loop` / `m0001` (verdict: `explored`, no promotion metric, `training_ready=false`, `promotion_eligible=false`)
- **Resource envelope:** 1 CPU worker (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), `vramorama` hard RAM cap `1024 MiB` (`below_normal` priority), `300s` recipe timeout, **0 GPU calls, 0 model calls**
- **Machine-readable aggregate receipt:** `docs/receipts/filt_ldt_16_stage_a_public_aggregate.json`

## Stage-by-Stage Status

| Stage / Gate | Status | Summary |
| --- | --- | --- |
| Stage A: offline reproducibility | **PASS** | `ldt_acquisition_screen_bench(roots=8)`, `ldt_acquisition_transfer_gym(1,1)`, `(8,3)`, and `(24,3)` all exited 0 under `1024 MiB` `vramorama` cap |
| Gate A: exact parity & negative controls | **PASS** | Exact byte-digest parity across all arms/repeats, nonvacuous cover selection, nonempty acquisition export, all 4 negative custody controls triggered, `training_ready=false`, `promotion_eligible=false` |
| Stage B: actual local agent receipts | **BLOCKED** | Missing approved running Inkling-2-Mini endpoint and missing operator-supplied custody/receipts bundle (details below) |
| Gate B | **BLOCKED** | Unresolved due to Stage B blocker (first unresolved gate) |
| Stage C: student transfer | **BLOCKED** | Conditional on Gate B; also missing curated Stage B train-only receipts and configured Baby Goblin checkpoint/runner |

## CI & Lint Verification (`ebb519d0`)

- Focused FILT-LDT-15/16 suite (`tests/test_acquisition_screen.py`, `tests/unit/test_ldt_acquisition_screen.py`, `tests/unit/test_ldt_acquisition_transfer.py`, `tests/unit/test_ldt_acquisition.py`, `tests/unit/test_ldt_rollout_audit.py`): **36 passed** in `15.80s`.
- GDK workflow LDT & hillclimb Python suite (`test_ldt_service.py`, `test_ldt_dispatch.py`, `test_ldt_rollout_audit.py`, `test_ldt_acquisition.py`, `test_ldt_controller.py`, `training/rlt_gym/ldt35/test_gym.py`, `test_hillclimb.py`, `test_hillclimb_resources.py`): **85 passed** in `53.51s`.
- `ruff check .` and GDK-scoped Ruff checks: **0 violations** (`All checks passed!`).
- Full `python -m pytest` on Windows host: **762 passed, 13 skipped, 1 failed** in `212.74s`.
  - **Preserved negative CI note (unrelated, out-of-scope):** `tests/unit/test_rlt_gym_pretrained_exit_ingest.py::test_cross_split_leakage_rejected` failed on Windows because the pre-existing test writes `controller_sft.jsonl` via `Path.write_text(text)` (translating `\n` to `\r\n`) while hashing `text.encode()` (`\n`), triggering `corrupt BPD corpus` before the custody check. Left untouched to keep PR #263 scoped; Linux CI (`ubuntu-latest`) is unaffected.

## Stage A: Isolated Selector Benchmark (`r0001`: `ldt_acquisition_screen_bench(roots=8)`)

- **Coverage:** 216 paired cover fixtures (864 trials, all 216 nonempty, `max_words=280`, `max_incidences=280`) + 72 dense overlap stress fixtures (288 trials).
- **Resource receipt:** `run_seconds=23.687s`, `waited_seconds=0.016s`, `limit_mib=1024`, `peak_mib=13`, `limit_hit=false`.

| Arm | Cover effect reads | Cover CPU ms | Stress effect reads | Stress CPU ms |
| --- | ---: | ---: | ---: | ---: |
| `legacy` | 301,085 | 1312.500 | 9,305,808 | 14687.500 |
| `scan` | 54,713 | 234.375 | 1,104,506 | 703.125 |
| `lazy` | 9,394 | 46.875 | 769,808 | 437.500 |
| `indexed` | 7,576 | 0.000* | 225,792 | 1234.375 |

*\*Windows `time.process_time_ns()` has `15.625 ms` tick quantization; `0.000 ms` indicates sub-tick aggregate CPU measurement.*

## Stage A / Gate A: Full-Service Replay & Export Parity (`ldt_acquisition_transfer_gym`)

Every run in every campaign (`r0002` `1x1` = 3 runs; `r0003` `8x3` = 9 runs; `r0004` `24x3` = 9 runs) satisfied:
- `status=pass`, `byte_digest_parity=true`, `nonvacuous_cover_selection=true`, `nonempty_acquisition_export=true`, `negative_controls_pass=true`, `training_ready=false`, `promotion_eligible=false`.
- Identical `trace_sha256`, identical 5 output file SHA-256 digests (`sft.jsonl`, `repair_candidates.jsonl`, `acquisition_candidates.jsonl`, `acquisition_audit.json`, `manifest.json`), and identical `manifest` across all arms (`legacy`, `scan`, `lazy`) and repeats.

### Exact Digest Parity & Export Counts

| Metric | `r0002` (`count=1, repeats=1`) | `r0003` (`count=8, repeats=3`) | `r0004` (`count=24, repeats=3`) |
| --- | --- | --- | --- |
| Receipts / verified captures | 7 / 3 | 28 / 24 | 76 / 71 |
| Accepted SFT / repair / acq rows | 2 / 1 / 2 | 16 / 8 / 22 | 47 / 24 / 64 |
| Unique candidate roots (total / acq) | 1 / 1 | 8 / 8 | 24 / 24 |
| Negative controls (`duplicate`, `observation_mismatch`, `non_train`, `split_collision`) | 1, 1, 1, 1 | 1, 1, 1, 1 | 1, 1, 1, 1 (+ `no_terminal_proof`: 1) |
| Acq audit counts (`audited` / `accepted` / `duplicate`) | 3 / 2 / 4 | 24 / 22 / 35 | 71 / 64 / 116 |
| Acquisition membership calls / symbols | 154 / 213 | 37,461 / 126,965 | 94,834 / 342,937 |
| `next_batch_calls` (`query` / `ready`) | 9 (6 / 3) | 129 (105 / 24) | 352 (281 / 71) |
| `selector_calls` (all nonempty) / `selected_words` | 3 / 9 | 42 / 477 | 153 / 1,638 |
| `custody` input SHA-256 | `b0e26e7b0f56...` | `58b1db83440e...` | `bf4771ea9591...` |
| `receipts` input SHA-256 | `e1e40301efdc...` | `a2deb6dc3997...` | `54a6686747ba...` |
| `trace_sha256` (identical across all runs) | `96ac819f7585...` | `ba3335d00e8a...` | `8240c9a38833...` |
| `sft.jsonl` SHA-256 | `706de5c9c83c...` | `9dcb948c316b...` | `3bdd83f48c18...` |
| `repair_candidates.jsonl` SHA-256 | `ef4c939422a6...` | `5286e7cf675e...` | `2ad516666839...` |
| `acquisition_candidates.jsonl` SHA-256 | `49d16148ee19...` | `c417ac08a84d...` | `95f41e600022...` |
| `acquisition_audit.json` SHA-256 | `218ca8ccb0e7...` | `2328ab2c7679...` | `0d3a4dba43f9...` |
| `manifest.json` SHA-256 | `71e6e9ab764d...` | `8a3858dd0d1c...` | `27a02dc872e6...` |
| Resource receipt (`run_seconds` / `peak_mib` / `limit_hit`) | `2.312s` / `22 MiB` / `false` | `32.594s` / `26 MiB` / `false` | `77.156s` / `28 MiB` / `false` |

*(Full 64-character SHA-256 digests are recorded in `docs/receipts/filt_ldt_16_stage_a_public_aggregate.json`.)*

### Complete Pipeline Cost Comparison (Selector vs End-to-End)

#### `r0002` (`count=1, repeats=1`)

| Arm | `effect_reads` | `heap_pops` / `rechecks` | Selector CPU ms | Total CPU ms | Total Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 18 | 0 / 0 | 0.000 | 171.875 | 222.612 |
| `scan` | 18 | 0 / 0 | 0.000 | 156.250 | 257.251 |
| `lazy` | 15 | 9 / 6 | 0.000 | 156.250 | 262.378 |

#### `r0003` (`count=8, repeats=3`)

| Arm | `effect_reads` | `heap_pops` / `rechecks` | Selector CPU ms (r0, r1, r2; mean) | Total CPU ms (r0, r1, r2; mean) | Total Wall ms (r0, r1, r2; mean) |
| --- | ---: | ---: | --- | --- | --- |
| `legacy` | 14,760 | 0 / 0 | `62.500, 46.875, 78.125` (mean `62.500`) | `2203.125, 2359.375, 2906.250` (mean `2489.583`) | `2833.024, 2949.785, 3925.205` (mean `3236.005`) |
| `scan` | 18,285 | 0 / 0 | `31.250, 78.125, 31.250` (mean `46.875`) | `1906.250, 2250.000, 2640.625` (mean `2265.625`) | `2506.697, 2738.275, 3816.414` (mean `3020.462`) |
| `lazy` | 2,019 | 639 / 597 | `15.625, 0.000, 62.500` (mean `26.042`) | `1828.125, 1796.875, 2875.000` (mean `2166.667`) | `2254.288, 2365.577, 4090.634` (mean `2903.500`) |

#### `r0004` (`count=24, repeats=3`)

| Arm | `effect_reads` | `heap_pops` / `rechecks` | Selector CPU ms (r0, r1, r2; mean) | Total CPU ms (r0, r1, r2; mean) | Total Wall ms (r0, r1, r2; mean) |
| --- | ---: | ---: | --- | --- | --- |
| `legacy` | 45,035 | 0 / 0 | `312.500, 156.250, 171.875` (mean `213.542`) | `8750.000, 4343.750, 4312.500` (mean `5802.083`) | `12746.201, 5620.442, 5837.345` (mean `8067.996`) |
| `scan` | 57,113 | 0 / 0 | `234.375, 109.375, 125.000` (mean `156.250`) | `7656.250, 4406.250, 4984.375` (mean `5682.292`) | `10348.579, 5706.189, 6699.962` (mean `7584.910`) |
| `lazy` | 6,728 | 2,316 / 2,163 | `46.875, 15.625, 62.500` (mean `41.667`) | `6375.000, 4109.375, 4468.750` (mean `4984.375`) | `9149.373, 5049.414, 6476.195` (mean `6891.661`) |

### Preserved Negative Timing & Scope Disclosures

1. **Service/replay overhead dominates (>96% of end-to-end CPU):** Although `lazy` reduced selector `effect_reads` by `7.31x` vs `legacy` (`9.06x` vs `scan`) on `count=8` and `6.69x` vs `legacy` (`8.49x` vs `scan`) on `count=24`, selector CPU itself is only `2.5%` (`legacy`) / `1.2%` (`lazy`) of total CPU on `count=8` and `3.7%` (`legacy`) / `0.8%` (`lazy`) on `count=24`.
2. **Per-repeat slowdowns observed:**
   - On `r0002` (`count=1, repeats=1`), `lazy` wall time (`262.378 ms`) was slower than both `legacy` (`222.612 ms`) and `scan` (`257.251 ms`).
   - On `r0003` (`count=8`, repeat 2), `lazy` wall time (`4090.634 ms`) was slower than both `legacy` (`3925.205 ms`) and `scan` (`3816.414 ms`), and `lazy` total CPU (`2875.000 ms`) was slower than `scan` (`2640.625 ms`).
   - On `r0004` (`count=24`, repeat 2), `lazy` total wall (`6476.195 ms`) and total CPU (`4468.750 ms`) were slower than `legacy` (`5837.345 ms` wall, `4312.500 ms` CPU).
3. **No acceleration or training claim:** End-to-end wall/CPU differences fall within host contention variance at `below_normal` priority (`vramorama` cap). Gate A establishes exactness and custody preservation only; it grants **no** end-to-end speedup claim, **no** training readiness, and **no** promotion.

## Stage B & Stage C Blockers (First Unresolved Gate: Gate B)

- **Stage B (`BLOCKED`):**
  1. No approved running local Inkling-2-Mini endpoint is present (`DATAGOBLIN_ENDPOINTS` unset; `suite_status.endpoints == []`; documented `http://127.0.0.1:18090/v1/models` actively refused connection). Per protocol, no undocumented endpoint was probed and no new model server was launched (host GPU also holds an active unrelated `vramorama` lease which was left undisturbed).
  2. No operator-supplied immutable `custody.json` + `receipts.jsonl` pair or train-only task inventory was provided for `ldt_acquisition_transfer_audit` or live `data-goblin ldt` capture.
- **Stage C (`BLOCKED`):**
  1. Conditionally gated on Gate B passing.
  2. No curated Stage B eligible train-only receipts exist, and no approved Baby Goblin student checkpoint / CPU-compatible training runner is configured in this session (`external_roots.adapter_bits == null`).
