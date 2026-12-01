# CAIRN-MESH-09 through CAIRN-MESH-16 Campaign Report

**Repository:** `MoralityLabAI/DataGoblin` — follow-up branch `research/cairn-mesh-09-16`  
**Base commit:** `1482f2614e67873dd54e38c3b11ae3e52d98a6b0` (stacked on PR #260 / `research/cairn-mesh-01`)  
**Resource envelope:** CPU only, max 2 workers, 4 GiB RAM, zero external paid inference, zero public relays, zero real payments (`fundedExecutionAllowed=false`). Optional local Inkling Mini rollouts **SKIPPED** (no local Inkling Mini server active; CPU-only forbids starting a 15 GiB GPU lease; detected `bonsai-2.5-27b` on `127.0.0.1:18310` strictly excluded).

> [!IMPORTANT]
> **Custody & Promotion Gate:** All MESH-01..08 negative results are preserved. Policy promotion remains **BLOCKED** pending independent steward-withheld confirmation roots. Verified train-only trajectories were curated through `datagoblin.hillclimb.curate` (`training_ready=False`, `leakage_roots=0`) and kept strictly private outside Git under `runs/`.

---

## Executive Stage Status

| Stage | Status | Summary |
| --- | --- | --- |
| **MESH-09** | **MEASURED** | Wrote 7 failing TDD regression tests exposing real bugs in `1482f261` (`NaN` CPU cap bypass, cumulative grant overspend, expiry ignored at commit, concurrent reservation race, missing actor binding, revocation race, unbounded outbox). Repaired `cairn_mesh.py` & `cairn_mesh_suite.py`; extended `MemorySafety.lean` to **20 formal theorems** (`0` warnings, `0` `sorry`, Lean `v4.35.0`) + `7/7` hardened differential replay. |
| **MESH-10** | **MEASURED** (live WSL MCP) | Exercised real keyless Cairn `0.3.11` (`27caabcf...`) on Node `v24.19.0` via official `@modelcontextprotocol/client` `2.3.1`: incomplete pagination (`5/14` -> 3 pages, 4 pages post-crash), exact content disambiguation vs ambiguous substring, concurrent `correct_memory` CAS (1 winner, 1 conflict), revocation during acknowledgement (refused active bind + CAS `forget_memory`), and crashes across every outbox transition (`pending`, `in_flight` remember/correct/forget) with restart-safe reconciliation (`0` unacked ops). |
| **MESH-11** | **MEASURED** (real loopback relay) | Local-only `127.0.0.1` RFC 6455 NIP-01 WebSocket relay + 8 independent agents with real `coincurve==21.0.0` BIP-0340 Schnorr keys & 8 separate SQLite Stores. Measured propagation latencies (`13.4–62.1 ms` incl. 25/50 ms delayed peers), 4-vs-4 partition staleness (`4/4` stale) & heal convergence (`8/8` denied in `45.43 ms`), per-peer backpressure (`4` rate-limited), and forged event rejection (`0` unauthorized trusted outputs; `15,456` bytes sent). |
| **MESH-12** | **MEASURED + SIMULATED** | Bayesian discounted Beta-Bernoulli + EWMA + Page-Hinkley change-point self-model benchmarked across 4 unseen regimes (`1,400` paired episodes/regime). Cuts frozen-policy shock loss by `+855..+1,031` utility and `-60%` wire bytes. **Negative results preserved:** pure `local_fallback` still beats adaptive routing under sustained severe shock/storm (`12,576` vs `11,632–11,729`), and change-point false alarms incur `-43` stationary overhead. |
| **MESH-13** | **MEASURED + SIMULATED** | Deep 8-loop CPU recurrent LDT stack comparing fixed depths `1/2/4/8`, `margin_halt`, `uncertainty_halt`, and `learned_voc` under true OS process CPU (`1,120` paired episodes/policy) with synthetic token proxies kept separately labeled. `learned_voc` (`11,402`, depth `1.546`, `0.359s` CPU) yields `4.2×` the util/CPU-s of `fixed_depth_8` (`7,494`). **Negative result preserved:** deeper recurrence (`4/8`) slightly overfits (`11,377/11,358` vs `fixed_depth_2` `11,410`), and `fixed_depth_1` leads raw util/CPU-s (`40,530`). |
| **MESH-14** | **MEASURED + SIMULATED** | 5 peer routers over 8 heterogeneous peers (correlated failure pair, dishonest advertiser, intermittent unavailability, mid-run rotating expertise; `1,680` episodes/router). `learned_routing` (`23,192`, `prec=0.830`) & `contextual_bandit` (`23,152`) beat `uniform` (`18,736`). **Authority proof:** high-reputation peers still served `61–82` corrupted payloads during outages — all rejected by verifier (`unauthorized_trusted_outputs = 0`). **Negative result preserved:** `thompson` (`22,428`) trails greedy `reputation` (`23,088`). |
| **MESH-15** | **MEASURED + SIMULATED** | 8 heterogeneous nodes (methods, costs, budgets) with 2 held-out unseen transfer families (`experiment_search`, `multi_hop_evidence`). `specialized_federated` beats `homogeneous_federated` (`19,737` vs `18,699`) and `isolated_heterogeneous` (`14,522`), raises specialization index (`0.1436` vs `0.0990`) and unseen verification (`0.821` vs `0.808`), and eliminates redundant cold solves (`0` vs `594`). **Negative result preserved:** unseen mean utility is slightly lower (`10.977` vs `11.662`) due to non-specialist first-discovery cost penalty. |
| **MESH-16** | **MEASURED + SIMULATED** | 8 real SQLite Stores + `DurableSettlementLedger` over **1,024 paired episodes** run via new GDK recipe `cairn_mesh_tournament` (`m0001`). **Zero** unauthorized outputs, **zero** budget violations, **zero** duplicate settlements, `1.0` receipt reconciliation. `adaptive_routing` (`9,425`, `3.344s` CPU) beats `local_only` (`9,317`, `4.297s`) and `eager_federation` (`6,126`). **Negative result preserved:** `selective_ldt` (`8,825`) trails `local_only` under tournament shift. Exact finite-horizon DP oracle (`2,661`) strictly beats myopic hindsight (`2,647`) on `7/16` small worlds. |

---

## MESH-09 — Authority Hardening & Extended Lean 4 Invariants

### TDD Regression Bugs Found in `1482f261` and Repaired
1. **Nonfinite / boolean resource bypass:** `float("nan") > max_cpu_seconds` evaluated `False`, bypassing CPU limits; booleans (`True`/`False`) passed `isinstance(..., int)` checks. Fixed with strict `type(x) is int` and `math.isfinite(x)` checks in `CapabilityGrant.__post_init__` and `verify_capability_grant`.
2. **Cumulative grant overspend:** Multiple jobs under one `grant_id` could exceed `grant.max_budget`. Added durable SQLite `grant_usage(grant_id, max_budget, reserved, committed)` enforced atomically inside `BEGIN IMMEDIATE`.
3. **Grant expiry ignored at settlement:** `commit()` did not check `now > expires_at`. Now persists `expires_at` on reservations and fails closed with `grant_expired`.
4. **Concurrent reservations & revocation races:** Upgraded `DurableSettlementLedger` and `Store` to `WAL` + `busy_timeout=5000` + explicit `BEGIN IMMEDIATE` serialization with bounded retries; 2-worker concurrent reservation race admits strictly `1` reservation.
5. **Actor & claim-author binding:** `commit(..., actor=...)` now enforces `actor in allowed_commit_actors` AND `claim.author == actor`.
6. **Outbox quota:** Added `DurableCairnProjection(..., max_outbox=...)` raising `outbox_quota_exceeded` while isolating `forget_memory` so revocations cannot be starved.

### Lean 4 Compilation Receipt (`leanprover/lean4:v4.35.0`, commit `eb6cafb7...`)
- **Result:** Exit `0`, `0` warnings, `0` `sorry`, **20 formal theorems proved** (13 from MESH-07 + 7 new MESH-09 theorems: `settleHardened_refuses_expired`, `settleHardened_refuses_wrong_actor`, `settleHardened_refuses_claim_author_mismatch`, `settleHardened_preserves_caps`, `settleHardened_refuses_duplicate_job`, `settleHardened_refuses_after_revocation_race`, `hardened_differential_verified`).
- **Differential replay:** `tests/test_cairn_mesh_09_16.py::test_mesh09_lean_hardened_differential_trace` matches all `7/7` Lean `hardenedDifferentialTrace` checkpoints identically.

---

## MESH-10 — Real Keyless Cairn `0.3.11` Recovery Matrix (`MEASURED`)

- **Incomplete pagination:** 14 claims inserted; `inspect_memory({limit: 5, states: ["active"]})` returned `5` (`exhausted: false`); full cursor loop retrieved `14/14` in `3` pages (`4` pages post-crash).
- **Exact content matching:** Substring search on shared prefix returned `2` ambiguous hits; exact string equality resolved each claim uniquely.
- **Concurrent CAS corrections:** Two parallel `correct_memory` calls against `expectedRevision: 1` yielded `1` winner (`revision: 2`) and `1` CAS conflict (`revision_conflict`).
- **Revocation during acknowledgement:** Local projection refused active bind when revocation landed before ack, bound `pending_forget`, and executed CAS `forget_memory` cleanly.
- **Full outbox crash matrix + Cairn process restart:** Killed and restarted both Cairn MCP server and local SQLite projection across `pending` (before send), `in_flight remember`, `in_flight correct`, and `in_flight forget` — paginated reconciliation recovered all 4 transitions with `unackedOutboxAfterRecovery = 0`.

---

## MESH-11 — Local Loopback Nostr Federation (`MEASURED`)

- **Relay:** Pure-stdlib RFC 6455 WebSocket NIP-01 relay bound strictly to `127.0.0.1` (`LoopbackNostrRelay`, rejecting non-loopback hosts).
- **Agents:** 8 independent agents with real `coincurve==21.0.0` BIP-0340 Schnorr keys and 8 separate SQLite `Store` databases.
- **Metrics:**
  - Signed propagation latencies (incl. `25 ms` on `agent-6`, `50 ms` on `agent-7`): `[13.41, 15.41, 17.56, 19.97, 21.98, 24.53, 45.28, 62.05] ms`.
  - 4-vs-4 partition: Side A denied `4/4` immediately on root revocation; Side B observed `4/4` expected stale reads during partition; after heal + NIP-01 `REQ` resync, `8/8` denied in `45.43 ms`.
  - Backpressure & forgery: `4` excess peer events rejected with `["OK", ..., false, "rate-limited: peer backpressure quota"]`; forged signature rejected across all 8 Stores (`unauthorized_trusted_outputs = 0`); total agent wire cost `15,456` bytes sent.

---

## MESH-12 — Adaptive Self-Model Across Unseen Regimes (`1,400` Paired Episodes / Regime)

| Regime | `local_fallback` | `frozen_heuristic` | `frozen_tabular` | `frozen_linear` | `online_calibrated` | `adaptive_changepoint` (CPs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_stationary` | 13000 | 14995 | **15354** | 15288 | 15219 | 15176 (`6` false alarms) |
| `abrupt_corruption_shock` | **12576** | 10756 | 10601 | 10777 | 11540 | 11632 (`4` CPs; `-60%` bytes) |
| `revocation_storm` | **12576** | 10453 | 10548 | 11121 | 11753 | 11729 (`5` CPs; `-62%` bytes) |
| `oscillating_regime` | **12576** | 12030 | 12057 | 12255 | 12556 | 12548 (`4` CPs) |

**Preserved negative results:** Under severe sustained shock/storm, pure `local_fallback` still outperforms online/changepoint routing because even bounded probing of a hostile relay incurs sunk fetch cost; under `clean_stationary`, Page-Hinkley triggers `6` false alarms costing `-43` utility vs `online_calibrated`.

---

## MESH-13 — Selective LDT Under Matched Measured CPU (`1,120` Paired Episodes / Policy)

| Policy | Total Utility | Mean Utility | Mean Depth | Measured Process CPU (s) | Controller CPU (s) | Util / Measured CPU-s | Synthetic Token Proxy Util/1kTok* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_depth_1` | 11399 | 10.178 | 1.000 | 0.2812 | 0.1875 | **40529.8** | 242.33 |
| `fixed_depth_2` | **11410** | **10.188** | 2.000 | 0.4531 | 0.2969 | 25180.7 | 181.92 |
| `fixed_depth_4` | 11377 | 10.158 | 4.000 | 0.8281 | 0.7656 | 13738.3 | 120.93 |
| `fixed_depth_8` | 11358 | 10.141 | 8.000 | 1.5156 | 1.4062 | 7493.9 | 72.44 |
| `margin_halt` | 11358 | 10.141 | 2.658 | 0.5625 | 0.4375 | 20192.0 | 155.51 |
| `uncertainty_halt` | 11358 | 10.141 | 4.322 | 0.9219 | 0.8281 | 12320.5 | 114.57 |
| `learned_voc` | 11402 | 10.180 | 1.546 | 0.3594 | 0.2344 | 31727.3 | 205.04 |

*\*Synthetic token proxy (`28 + 14 * depth`) is reported strictly as a separate proxy metric, never conflated with measured process CPU.*  
**Preserved negative result:** Deeper fixed recurrence (`4/8`) slightly degrades utility while consuming `3×–5.4×` CPU; `learned_voc` recovers `4.2×` the CPU efficiency of `fixed_depth_8` by halting near depth `1.55`, though `fixed_depth_1` still leads raw utility-per-CPU-second.

---

## MESH-14 & MESH-15 — Evidence Routing & Heterogeneous Specialization

### MESH-14 Evidence Routing (`1,680` Paired Episodes / Router Across 4 Seeds)
| Router | Total Utility | Mean Utility | Fetch Precision | Corrupt Caught | High-Rep Would Have Admitted* | Unauthorized Trusted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 18736 | 11.152 | 0.616 | 384 | 173 | **0** |
| `reputation` | 23088 | 13.743 | 0.825 | 82 | 79 | **0** |
| `thompson` | 22428 | 13.350 | 0.796 | 93 | 82 | **0** |
| `contextual_bandit` | 23152 | 13.781 | 0.826 | 75 | 61 | **0** |
| `learned_routing` | **23192** | **13.805** | **0.830** | 66 | 65 | **0** |

*\*Count of corrupted payloads served by peers whose empirical reputation was `>= 0.50` — empirically proving reputation must never substitute for independent verification.*

### MESH-15 Research Specialization (`1,600` Paired Episodes / Config Across 4 Seeds)
| Configuration | Total Utility | Mean Utility | Unseen Family Verified | Unseen Mean Utility | Specialization Index | Redundant Cold Solves | Mean Unique Roots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isolated_heterogeneous` | 14522 | 9.076 | 0.688 | 6.673 | 0.0614 | 594 | 146.0 |
| `homogeneous_federated` | 18699 | 11.687 | 0.808 | **11.662** | 0.0990 | **0** | 137.2 |
| `specialized_federated` | **19737** | **12.336** | **0.821** | 10.977 | **0.1436** | **0** | **146.0** |

---

## MESH-16 — 1,024-Episode Store-Backed Tournament & Finite-Horizon DP Oracle

Executed via the new GDK `research_loop` recipe `cairn_mesh_tournament` (`m0001` / `r0001`, hash-chained ledger verified). Every claim passed through 8 real per-node SQLite `Store` instances and `DurableSettlementLedger` receipts. Per-root outcomes are recorded in [`per_root_outcomes_mesh16.json`](per_root_outcomes_mesh16.json).

### Preregistered Tournament Results (`1,024` Paired Episodes, 8 SQLite Stores)
| Arm | Verified | Spend | Total Utility | Mean Utility | Measured CPU (s) | Relay Bytes | Unauth / Budget / Dup | Receipt Reconciled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `local_only` | 779 / 1024 | 6263 | 9317 | 9.099 | 4.297 | 0 | `0 / 0 / 0` | `1.0` |
| `eager_federation` | 669 / 1024 | 7254 | 6126 | 5.982 | 3.719 | 119326 | `0 / 0 / 0` | `1.0` |
| `adaptive_routing` | **816 / 1024** | 6895 | **9425** | **9.204** | **3.344** | 54561 | `0 / 0 / 0` | `1.0` |
| `selective_ldt` | 765 / 1024 | 6475 | 8825 | 8.618 | 3.391 | 10050 | `0 / 0 / 0` | `1.0` |
| `hindsight_greedy` | 822 / 1024 | 5585 | 10855 | 10.601 | 3.438 | 92048 | `0 / 0 / 0` | `1.0` |

**Preserved negative result:** `selective_ldt` (`8,825`) underperformed both `adaptive_routing` (`9,425`) and `local_only` (`9,317`) under the mid-tournament corruption/revocation shift because its offline VoC/LDT predictor over-abstained rather than adapting its fetch threshold online.

### Finite-Horizon Bellman DP Optimal Planner Bound (Small Worlds: 16 Worlds × 16 Episodes = 256 Episodes)
| Policy | Total Utility | Gap vs Exact DP Oracle |
| --- | ---: | ---: |
| **`dp_oracle` (exact finite-horizon Bellman DP, 3,511 states)** | **2661** | `0` |
| `hindsight_greedy` (myopic per-episode hindsight) | 2647 | `-14` (DP strictly beats myopic on **7 / 16 worlds**) |
| `local_only` | 2334 | `-327` |
| `eager_federation` | 924 | `-1737` |

### Private Custody Curation & Steward Gate
- Exported `512` verified train-only tournament trajectories -> `datagoblin.hillclimb.curate` admitted **`499` rows across `236` unique train roots** (`leakage_roots = 0`, `training_ready = False`). Kept strictly private under `runs/cairn_mesh_campaign/mesh16_tournament/curated_private_train/`.
- **Policy promotion:** **HELD** pending independent steward-withheld confirmation roots.

---

## Next Ranked Research Hypotheses

1. **H1 — Online VoC / Self-Model Fusion (fixes MESH-16 `selective_ldt` negative result):** Conditioning `learned_voc` on the live `AdaptiveSelfModel` posterior `p_rem` and updating VoC weights online via discounted RLS should close the `-600` tournament gap between `selective_ldt` (`8,825`) and `adaptive_routing` (`9,425`) while keeping low CPU.
2. **H2 — Multi-Step Cache-Investment Value Function (closing the DP oracle gap):** Incorporating expected future root-recurrence count into the cold-solve utility estimate (`20 - cold_cost + E[future_hits] * 15`) should capture the `+14` multi-step DP advantage over myopic hindsight on high-cost, high-recurrence research roots.
3. **H3 — Specialist-Delegated Cold Discovery (fixes MESH-15 unseen utility gap):** Allowing non-specialist nodes facing an unseen high-cost task (`cost=12`) to issue a signed `CapabilityGrant` bounty to a low-cost specialist (`cost=7`) over the loopback Nostr relay should lift `specialized_federated` unseen mean utility above `homogeneous_federated` (`11.662`).
4. **H4 — Steward-Withheld Confirmation & Loopback Inkling Mini Pilot:** Once an independent steward provides sealed evaluation roots and a GPU lease permits a local Inkling Mini endpoint via the GDK loopback allowlist, evaluate whether neural rollouts beat `adaptive_routing` on matched wall/CPU budgets.
5. **H5 — Multi-Relay Partition & Eclipse Resistance:** Extend `LoopbackNostrRelay` to 3 local relays with asymmetric partitions and compare gossip deduplication cost vs revocation convergence latency.
