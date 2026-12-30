# AGONIST Live Stream Log Audit (`2026-12-25` → `2026-12-30`)

Compact, scrubbed empirical audit of the continuous `100 s` `ag_stream_supervisor.py` telemetry/routing dataset (`57.79 MB` raw out-of-repo logs → **`1.08 MB`** scrubbed 1-row-per-heartbeat trace). **No raw prompt blobs committed, zero secrets, zero local user-home paths, `promoted_policy: null`.**

- **Compact scrubbed trace:** [`ag11_empirical_host_trace.jsonl`](ag11_empirical_host_trace.jsonl) (`2,452` rows, `1,075,665 B`, `sha256: 4ac80d79dae1fa454b2266dddf766969af4b62ac89ed1fe4136ac63a1e78be4b`)
- **Audit manifest:** [`ag11_empirical_host_trace_audit.json`](ag11_empirical_host_trace_audit.json) (`audit_sha256: e381c21b1ecc35629b57c72a7cff4285ce7ccdc7c54482f89f3b86fc6f92c909`)
- **Reproducible exporter:** [`export_stream_trace_audit.py`](../scripts/export_stream_trace_audit.py)

## 1. Host Resource Availability (`2,452` Valid Heartbeats, `1` Truncated Line Skipped)

| Metric | min | p50 | p95 | max |
|---|---:|---:|---:|---:|
| `ram_free_mib` (`47.12 GiB` total) | 24 | 18,476.5 | 26,298 | 34,507 |
| `commit_pct` (`< 92%` floor) | 16.2% | 65.6% | 92.4% | 99.6% |
| `disk_d_free_gb` (`>= 20.0 GB` floor) | 2.37 | 11.93 | 49.11 | 52.96 |
| `disk_c_free_gb` (`>= 20.0 GB` warn) | 0.14 | 17.35 | 55.85 | 57.44 |

### Daily Gate Openness (`RAM` vs `D:` Disk Floor)

| Date (UTC) | Ticks | `ram_free >= 9,564 MiB` | `D: >= 20 GB` | All Gates (`basil`) | All Gates (`dory`) |
|---|---:|---:|---:|---:|---:|
| `2026-12-25` | 130 | 57 | 130 | 55 | 45 |
| `2026-12-26` | 496 | 221 | 303 | 165 | 115 |
| **`2026-12-27`** | **622** | **494 (79.4%)** | **0 (0.0%)** | **0** | **0** |
| **`2026-12-28`** | **732** | **566 (77.3%)** | **0 (0.0%)** | **0** | **0** |
| **`2026-12-29`** | **471** | **446 (94.7%)** | **0 (0.0%)** | **0** | **0** |
| `2026-12-30` | 1 | 0 | 0 | 0 | 0 |

**Key empirical finding for AGONIST-11:** Across three consecutive days (`1,825` ticks), host **RAM was free 77–95% of the time**, yet **`D: < 20.0 GB` blocked 100.0% of all NPU work** (`disk_d_below_floor:*` dominated `npu_exec_reason` with `1,000+` ticks). Meanwhile `ram_free_mib` spiked as low as `24 MiB`, `commit_pct` hit `99.6%`, and `C:` hit `0.14 GB`.

## 2. Remote Advisory Model Calls (`2,258` Valid Calls, `2` Truncated Lines Skipped)

- **Model:** `tinker://01a22109-555e-539e-a7ec-ed08408cb396:train:0/sampler_weights/agonist-v3-expdesign-raw-inky-r16-s20261225`
- **Volume / cost / latency:** **`10,430,874` prompt + `1,015,705` completion (`11,446,579` total tokens)** · **`$0.0000`** · latency min / p50 / p95 / max `10.78 / 14.86 / 23.82 / 100.03 s` · `2,254 ok` / `4 error`.
- **Decisions:** `DISPATCH: 1,444`, `IDLE: 591`, `MONITOR: 216`, `None: 7`.
- **Recommended NPU models:** `dory-1.0-4b-npu: 1,454`, `none/None: 549`, `theta-1b-npu: 186`, `theta-200m-npu: 67`, `basil-1b-npu: 2`.
- **Recommended NPU lanes:** `storyworld_rollouts: 1,468`, `idle_when_blocked/IDLE/none/None: 574`, `ag06b_paraphrase_adjudication: 143`, `post_train_judgments: 73`.
- **GPU actions:** `MONITOR: 2,146`, `HOLD: 66`, `IDLE: 39`, `None: 7` (**zero** kill/preempt suggestions).

### Advisory Model vs Host RAM Budget (`0 / 591` Unsafe RAM Dispatches)

| Decision \| Host RAM State | Count |
|---|---:|
| `DISPATCH \| ram_fits_1b_plus` | 1,444 |
| **`DISPATCH \| ram_blocked`** | **0** |
| `IDLE \| ram_blocked` | 570 |
| `MONITOR \| ram_blocked` | 21 |
| `MONITOR \| ram_fits_1b_plus` | 195 |
| `IDLE \| ram_fits_1b_plus` | 21 |

**Takeaway:** Inky obeyed the **RAM budget** on `100.0%` of RAM-blocked ticks (`0` unsafe RAM dispatches out of `591`), while still recommending `DISPATCH` when `RAM` was free but `D: < 20 GB` — confirming AGONIST-11's design rule that **disk, commit, CPU, and VRAMorama gates must remain deterministic, non-compensatory host checks outside the model**.

## 3. Local NPU Rollouts & Live Gate

- **`npu_rollouts/runs.jsonl`:** `10` attempts → **`0` completed**, `10` errors (`dory-1.0-4b-npu`: `4` RAM-buffer guard kills + `3` `WinError 10054` socket resets; `theta-1b-npu`: `3` `rc=1` exits, subsequently removed from `NPU_MODEL_ALLOWLIST`).
- **On `dory_all_ok` ticks (`160`):** `152` occurred prior to `--execute-npu` being enabled (`None`), `7` dispatched, `1` hit `npu_busy_exclusive_lock`.
- **Raw log hygiene:** `4` raw lines carried local user-path strings in model free-text (`latest_inky_decision` / `raw_reply` / `parsed_json`); raw prompt/reply blobs are **not** committed, and the exported `ag11_empirical_host_trace.jsonl` passed zero-match regex scrub validation.
