# CAIRN-MESH-01 through CAIRN-MESH-08 Campaign Report

**Repository:** `MoralityLabAI/DataGoblin` — PR #260, branch `research/cairn-mesh-01`  
**Base commit before campaign:** `791badfc8189ed07111a87f2f0e22fc6bd6a2b57`  
**Resource envelope:** CPU only, max 2 workers, 4 GiB RAM cap, 20 min/stage, zero GPU usage, zero model API keys, production Nostr relays **disabled**, real payments **disabled** (`fundedExecutionAllowed=false`).

> [!IMPORTANT]
> **Qualification boundary:** Do **not** merge PR #260 on offline/fixture results alone. Stages 04 and 08 use simulated balances only, optional local Inkling Mini LLM rollouts in Stage 06 were skipped (no local Inkling Mini endpoint active; CPU-only forbids starting a 15 GiB GPU lease), and test splits are transparent diagnostic checks rather than steward-withheld confirmation roots.

---

## Executive Stage Status

| Stage | Status Label | Scope & Outcome |
| --- | --- | --- |
| **CAIRN-MESH-01** | **MEASURED** (synthetic cost model) | GDK `research_loop` `cairn_mesh_demo` executed across seeds `7, 19, 43, 97` (256 tasks/arm/split); hash-chained ledger `m0001` (`explored`), frozen split manifests, 0 custody violations, 100% paired reconciliation. |
| **CAIRN-MESH-02** | **MEASURED** | Pinned NIP-01 audit (`bec0fc89...`) + official BIP-0340 vectors (`19/19` matched with isolated `coincurve==21.0.0`); exact `nip01_serialize` escaping; 500 fuzzed malformed/oversized/nested/schema/dup-dep events denied; deep/wide/ancestry DAG bounds, partition staleness/convergence, conflicting claims, storage quotas (with revocation quota isolation), and bounded SQLite lock retries fail-closed (`overloaded`). |
| **CAIRN-MESH-03** | **MEASURED** (live local MCP) | Fresh standalone Cairn `0.3.11` (`27caabcf...`) on WSL Node `v24.19.0`, fresh SQLite, no `OPENAI_API_KEY`, no auto-capture, driven by official `@modelcontextprotocol/client` `2.3.1`. Verified `remember_memory`, CAS `correct_memory` + stale rejection, crash-between-commit-and-ack reconciliation, CAS `forget_memory` on transitively revoked ancestry, restart recovery, and Store authority-gate stale-cache refusal. Three live schema/protocol findings documented. |
| **CAIRN-MESH-04** | **SIMULATED** | Audited real BitAgent (`1cfe7e01...`), Goose Buzz (`76da81cb...`), and GDK (`0.1.0-alpha.14`) contracts. Built `CapabilityGrant` + SQLite `DurableSettlementLedger` (reserve/commit/release, restart-safe, BitAgent secret-key rejection, Buzz default-deny scope, duplicate job/claim/revoked settlement refusal). Production payment gate permanently closed. |
| **CAIRN-MESH-05** | **MEASURED + SIMULATED** | 7 extended research families beyond arithmetic (`boolean_repair`, `proof_selection`, `experiment_search`, `contradictory_premises`, `corrupted_artifact`, `time_varying_validity`, `multi_hop_evidence`), 9 paired arms, true process CPU/wall/RSS + synthetic budget units, separate independent verifiers, per-family paired bootstrap by root across 4 seeds (1,120 episodes/arm). Negative results preserved. |
| **CAIRN-MESH-06** | **MEASURED** (CPU controllers & curation) / **SKIPPED** (Inkling Mini LLM rollouts) | Fitted train-only tabular, linear, and lightweight CPU recurrent LDT controllers; exported 2,240 train-only counterfactual SFT rows through `datagoblin.hillclimb.curate` (560 admitted across 140 roots, 0 leakage, poison guard verified). Tested matched-token, matched-CPU, adaptive loop depth, and policy drift. Optional Inkling Mini rollouts cleanly skipped (0 LLM calls; detected `bonsai-2.5-27b` on `127.0.0.1:18310` strictly excluded). |
| **CAIRN-MESH-07** | **MEASURED** | `research/cairn_mesh01/MemorySafety.lean` compiled under pinned `leanprover/lean4:v4.35.0` (`eb6cafb7...`) with exit code `0`, `0` warnings, `0` `sorry`, 13 theorems proved (complete ancestry, author tombstones, monotone suppression, bounded unknown-as-denied, idempotent cap-preserving settlement, partition staleness). 12/12 exact differential Python replay match. |
| **CAIRN-MESH-08** | **SIMULATED** | `DistributedBountyMarket` simulated 3 funded research bounties, independent verification, unauthorized/fabricated fraud attribution, duplicate-bounty & cross-bounty duplicate-claim settlement refusal, revoked-ancestry rejection, and escrow expiry release. Zero-sum conservation verified (`300 == 300`); no real transfers. |

---

## Pinned Upstream References & Verification Receipts

| Dependency / Spec | Pinned Revision / Version | SHA-256 / Receipt |
| --- | --- | --- |
| `nostr-protocol/nips` (`01.md`) | `bec0fc89e75645e77a06d145598246efca844457` | `3d1b0129c7b4798d7165033204fb9437a309b99cfa04bb57958a48386b7cbe7e` |
| `bitcoin/bips` (`bip-0340/test-vectors.csv`) | `55e5bd1d8b4e5220d9b98610adbb2c334e1fb7f2` | `34c9d1d9c3a88d524bc80778540dc43f8306ec249a7485293063c376db851c2d` (`19/19` vectors matched) |
| `coincurve` (isolated venv) | `21.0.0` | Installed in isolated venv outside Git; 11 package files hashed |
| `Cairn-ink/cairn-memory` | `27caabcf4b8f7f619777ac037fbb29960522f2a2` (`0.3.11`) | Node `v24.19.0`, official `@modelcontextprotocol/client` `2.3.1` |
| `patrickdugan/BitAgent` | `1cfe7e012dccd6da106ef29f9dacb77bfda3c5ee` | Launch kernel `remoteWalletProtocol.ts`, `tools.ts`, `fundedExecutionAllowed=false` |
| `patrickdugan/goose` (`buzz/`) | `76da81cb964b21cd096db739302329b40c2998b8` | Distinct service/bot Nostr keys, default-deny instruction scope |
| Goose GDK (`gdk/Cargo.toml`) | `0.1.0-alpha.14` | `research_loop` -> `cairn_mesh_demo`, `curate` custody lane |
| Lean 4 toolchain | `leanprover/lean4:v4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`) | Exit `0`, 0 warnings, 0 `sorry`, 13 theorems |

Exact SHA-256 digests of all committed source, Lean, summary, and documentation files are recorded in [`SHA256SUMS`](SHA256SUMS). Raw run logs, SQLite databases, isolated venv, and JSONL receipts remain outside Git under the gitignored `runs/` directory.

---

## Stage 01 — Gym Qualification Across Seeds 7, 19, 43, 97 (`MEASURED`, synthetic cost model)

Executed via the GDK `research_loop` `cairn_mesh_demo` recipe (move `m0001`, hash-chained ledger verified, decision `explored`), 256 tasks per arm per split, 512 train rows per seed. Train/dev/test manifests were frozen with SHA-256 hashes prior to execution and confirmed strictly disjoint across roots (`train ∩ dev = ∅`, `train ∩ test = ∅`, `dev ∩ test = ∅`).

| Seed | Split | `cold` | `local` | `mesh` | `adaptive` | `learned` | Custody & Reconciled |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 7 | dev | 1644 | 1828 | 1434 | 2248 | **2276** | PASS (0 overlap) |
| 7 | test | 1584 | 1899 | 1711 | 2422 | **2458** | PASS |
| 19 | dev | 1632 | 1829 | 1454 | **2463** | **2463** | PASS (tie — preserved) |
| 19 | test | 1604 | 1918 | 1309 | **2120** | **2120** | PASS (tie — preserved) |
| 43 | dev | 1640 | 2012 | 1539 | 2465 | **2531** | PASS |
| 43 | test | 1656 | 1988 | 1100 | 2248 | **2454** | PASS |
| 97 | dev | 1608 | 1917 | 1365 | 2179 | **2247** | PASS |
| 97 | test | 1668 | 1875 | 1286 | 2292 | **2336** | PASS |

**Negative / diagnostic results preserved:**
- Eager `mesh` underperforms `local` on every seed and underperforms `cold` on 6/8 split-seeds due to uncalibrated relay fetch spend on misses.
- `learned` ties `adaptive` identically on seed 19 (`2463` dev, `2120` test), showing that the small tabular feature space saturates on some schedules.

---

## Stage 02 — Nostr Serialization, BIP-0340 & Adversarial Protocol Hardening (`MEASURED`)

- **BIP-0340 Official Vectors (`coincurve==21.0.0`):** `19/19` vectors matched (indices 0–18, including 0/1/17/100-byte messages, off-curve public keys, field-size overflow, curve-order overflow, odd-y `R`, negated `s`/message, and point-at-infinity rejections).
- **NIP-01 Audit Finding:** Implemented `nip01_serialize` in `src/datagoblin/cairn_mesh.py` matching NIP-01 escaping (`\"`, `\\`, `\n`, `\r`, `\t`, `\b`, `\f`, verbatim UTF-8, lone surrogates rejected). Confirmed Python `json.dumps` diverges on non-listed control chars (`0x01` -> `\u0001`). Enforced `0 <= kind <= 65535`, `parse_constant` rejecting `NaN`/`Infinity`, and JSON nesting depth `<= 16`.
- **Adversarial & Fuzz Results (verified denial counts):**
  - 500 fuzzed events: `200` malformed/deep-nested, `100` oversized (>4096 B), `100` invalid schema, `100` duplicate deps — **500/500 denied**.
  - Real Schnorr Nostr claims & transitive revocations: reorder activation, wrong-author revocation ignored, author revocation transitively denies child, tampered sig/kind/tags/`NaN` all denied (`4/4`).
  - DAG bounds: depth `> 32` inactive, fan-in `> 8` denied (`invalid_deps`), ancestry `> 128` inactive.
  - Partition simulation: partitioned peer B observes stale active state until revocation syncs, then immediately denies transitive descendants upon delivery.
  - Conflicting claims: wrong answer returns `invalid_evidence`; two valid authors resolve deterministically by `ORDER BY id`, falling back cleanly if the first is revoked.
- **Storage Quotas, Bounded Retries & Fail-Closed Overload:**
  - `Store` enforces `max_claims`, `max_revocations`, `max_total_bytes`, and bounded SQLite lock retries (`max_retries`).
  - Claim quota exhaustion returns `"overloaded"` while permitting idempotent replays of existing claims AND keeping revocation quota isolated so a claim flood cannot block author revocations.
  - Under an active `BEGIN EXCLUSIVE` SQLite lock, `Store.ingest` exhausts bounded retries, increments `denial_counts["retry_exhausted"]`, and fails closed with `"overloaded"`, then succeeds cleanly once the lock clears.

---

## Stage 03 — Live Standalone Cairn MCP Integration (`MEASURED` in WSL)

Started fresh isolated Cairn `0.3.11` (`27caabcf...`) on WSL Node `v24.19.0`, fresh SQLite, `OPENAI_API_KEY` unset, `automaticCapture: false`, `cloudProcessing: false`, connected via official `@modelcontextprotocol/client` `2.3.1` over stdio.

- **Keyless check:** `recall_memory` returned `model_not_configured` (never silently substituted lexical recall or contacted a provider).
- **Live Protocol Differences Discovered vs Planned Fixture Shape:**
  1. **Envelope wrapping:** `remember_memory` returns `{ "ok": true, "value": { "memory": { "id": "<uuid>", "revision": 1 }, "deduplicated": false, "indexRevision": 2 }, "evidenceTrust": "untrusted-data-not-instructions" }`. The returned key is `value.memory.id`, whereas `forget_memory`/`correct_memory` inputs take `memoryId` and `expectedRevision`. Added `parse_cairn_envelope` and `DurableCairnProjection` in `src/datagoblin/cairn_mesh.py`.
  2. **Metadata-only list inspection:** `inspect_memory({ limit: 50, states: ["active"] })` returns metadata only (`id`, `revision`, `state`, `receiptCount`), NOT `content`. Reconciling crashed unacknowledged writes requires per-memory `inspect_memory({ memoryId })`.
  3. **Idempotent replay bumps revision:** Replaying `remember_memory` with identical content sets `deduplicated: true` on the same `memory.id`, **and increments `revision` (`1 -> 2`)** because a second receipt is appended. Clients MUST persist the returned revision or subsequent CAS `forget_memory` calls will fail!
  4. **Local tokenizer requirement:** Keyless standalone Cairn still requires `npm ci --prefix adapters/openai` for local `tiktoken` (`o200k_base`) initialization (with zero OpenAI key or network calls).
- **End-to-End Lifecycle Verified:**
  - Persistent `remember_memory` bound exact `(memory.id, revision)` to `claim_id` in transactional SQLite outbox/refs.
  - `correct_memory` advanced revision `1 -> 2` and rejected stale `expectedRevision: 1`.
  - Injected crash between remote Cairn commit and local ack recovered idempotently via `inspect_memory({ memoryId })` with `0` duplicates.
  - Revoking `root_a` triggered CAS `forget_memory` on both `root_a` and transitive dependent `child_b`; wrong-revision CAS forgets (`revision + 99`) were rejected before exact-revision forgets succeeded.
  - **Restart recovery & stale-cache refusal:** Restarted a fresh Cairn MCP process on the same SQLite DB; corrected `keep_c` (rev 2) and reconciled `crash_e` survived, forgotten `root_a`/`child_b` stayed absent, and deliberately-unforgotten `stale_d` remained active in Cairn while `Store` authority gate returned `None` (stale-cache refusal proven).

---

## Stage 04 — BitAgent Capability Grants & Durable Settlement (`SIMULATED`)

Audited real repository contracts without inventing APIs:
- **BitAgent (`1cfe7e01...`)**: `remoteWalletProtocol.ts` secret/PSBT/WIF field rejection, opaque IDs, `fundedExecutionAllowed=false`, `explain -> simulate -> approve -> execute -> verify`.
- **Goose Buzz (`76da81cb...`)**: separate service/agent identities, explicit allowlist default-deny actor scope (wildcard `*` rejected).
- **GDK (`0.1.0-alpha.14`)**: typed CPU/RAM/byte resource bounds and allowlisted execution.

Implemented `CapabilityGrant`, `sign_capability_grant`, `verify_capability_grant`, and SQLite-backed `DurableSettlementLedger` in `src/datagoblin/cairn_mesh_suite.py`. Verified all 11 denial & recovery gates: production payment gate raises `PermissionError`, duplicate `job_id`, unauthorized actor, wildcard `*`, `funded_execution_allowed=True`, injected `wif` secret field, expired grant, CPU cap overflow, duplicate job commit, cross-job duplicate `(task_id, claim_id)` settlement, revoked-claim commit refusal, and SQLite restart persistence of reserved/committed/released balances.

---

## Stages 05 & 06 — Extended Research Environments, Controllers & Curation

### Aggregate Test Comparison (Seeds 7, 19, 43, 97; 1,120 Paired Episodes/Arm Across 7 Extended Families)

| Arm | Verified | Abstained | Spend | Total Utility | Mean Utility | Util / 1k Tok | Mean CPU / Seed (s) | Relay Bytes | Dup Work | Stale / Unauth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold` | 840 / 1120 | 280 | 7500 | 9300 | 8.304 | 345.98 | 0.0312 | 0 | 349 | 0 |
| `local` | 856 / 1120 | 264 | 7030 | 10090 | 9.009 | 321.75 | 0.0273 | 0 | 288 | 0 |
| `fixed_depth` | 588 / 1120 | 532 | 7182 | 4578 | 4.088 | 102.19 | 0.0352 | 0 | 183 | 0 |
| `mesh` | 779 / 1120 | 341 | 8014 | 7566 | 6.755 | 187.65 | 0.0234 | 132316 | 26 | 0 |
| `uncertainty_heuristic` | 908 / 1120 | 212 | 7021 | 11139 | 9.945 | 207.20 | 0.0352 | 66163 | 139 | 0 |
| `fitted_tabular` | 928 / 1120 | 192 | 7230 | 11330 | 10.116 | 210.75 | 0.0391 | 71880 | 121 | 0 |
| `fitted_linear` | 945 / 1120 | 175 | 7582 | 11318 | 10.105 | 194.33 | 0.0508 | 74790 | 142 | 0 |
| `ldt` (CPU linear-recurrent) | 943 / 1120 | 177 | 7348 | **11512** | **10.279** | 159.50 | 0.0781 | 71168 | 140 | 0 |
| `oracle` (hindsight bound) | 952 / 1120 | 168 | 6148 | 12892 | 11.511 | 359.71 | 0.0547 | 77030 | 41 | 0 |

### Per-Family Paired Bootstrap by Root (Test Split, 1,000 Resamples, 95% CI)

| Family | `fitted_linear - uncertainty_heuristic` | `fitted_linear - ldt` | `mesh - local` |
| --- | --- | --- | --- |
| `boolean_repair` | `-0.0381` `[-0.3648, +0.3945]` (null) | `-0.1526` `[-0.2459, -0.0638]` (LDT wins) | `-1.3648` `[-2.7182, -0.0097]` (mesh loses) |
| `proof_selection` | `+0.3362` `[-0.2844, +0.9795]` (null) | `-0.0800` `[-0.1633, -0.0133]` (LDT wins) | `-0.6801` `[-1.9415, +0.5369]` (null) |
| `experiment_search` | `-0.1544` `[-1.0143, +0.8385]` (null) | `+0.0583` `[-0.4160, +0.6066]` (null) | `+0.5262` `[-1.2899, +2.3150]` (null) |
| `contradictory_premises` | `+0.1421` `[-0.4211, +0.9000]` (null) | `-0.1040` `[-0.1946, -0.0331]` (LDT wins) | `-2.4890` `[-4.1523, -1.0152]` (mesh loses) |
| `corrupted_artifact` | **`-0.7065` `[-1.1980, -0.3347]` (NEG)** | `-0.3135` `[-0.5218, -0.1231]` (LDT wins) | `-4.5179` `[-5.6662, -3.4804]` (mesh loses) |
| `time_varying_validity` | **`+1.6053` `[+1.0806, +2.2177]` (WIN)** | `+0.0507` `[+0.0000, +0.1127]` | `-5.9470` `[-6.8927, -5.0240]` (mesh loses) |
| `multi_hop_evidence` | `-0.2887` `[-0.7406, +0.1628]` (null) | `-0.5643` `[-0.8256, -0.3383]` (LDT wins) | `-4.0019` `[-5.2876, -2.7744]` (mesh loses) |

### Preserved Negative Results (Stages 05 & 06)

1. **`fixed_depth` fails badly (`4578` vs `cold` `9300`):** Hard-capping search depth at 2 breaks `experiment_search`, `multi_hop_evidence`, and multi-flip `boolean_repair`/`contradictory_premises`.
2. **Eager `mesh` loses to `local` on 5/7 families:** Blind fetching wastes budget whenever artifacts are corrupted, TTLs expire, or upstream hops are revoked.
3. **`fitted_linear` loses to `uncertainty_heuristic` on `corrupted_artifact` (`-0.7065`, CI entirely negative):** Linear pooling over-fetches corrupted remote entries even though it wins overall via `time_varying_validity` (`+1.6053`).
4. **LDT matched-token / matched-CPU trade-off:** Increasing adaptive LDT loop cap on seed 7 dev (`k=1 -> 2 -> 4`, mean depth `1.000 -> 1.414 -> 2.221`) lifts raw utility only `+31` (`2868 -> 2887 -> 2899`) while cutting token efficiency (`213.39 -> 188.74 -> 153.29` util/1kTok) and raising CPU (`0.031s -> 0.047s`).
5. **Policy drift degrades learned & heuristic policies sharply (seed 7 dev, un-retrained under elevated hint noise/corruption/revocation):**
   - `local`: `2532 -> 2460` (`-72`)
   - `uncertainty_heuristic`: `2879 -> 2331` (`-548`, **drops below `local`**)
   - `fitted_tabular`: `2863 -> 2399` (`-464`, **drops below `local`**)
   - `fitted_linear`: `2868 -> 2534` (`-334`)
   - `ldt`: `2899 -> 2514` (`-385`)
   - `stale_or_unauthorized_answers`: **`0`** across all arms even under drift.

### Stage 06 Custody Curation & Inkling Mini Status

- **Curation (`datagoblin.hillclimb.curate`):** Exported 2,240 train-only counterfactual SFT rows -> admitted **560 rows across 140 unique train roots** (80 per family, `max_per_root=4`, `leakage_roots=0`, `training_ready=False`; dropped `6` duplicates and `1674` root-cap rows). Negative-control poison check confirmed `curate` caught `leakage_roots=1` and rejected both injected `dev` root-collision and `test`-split rows.
- **Optional Inkling Mini Rollouts (`SKIPPED`):** Probed local loopback endpoints; no local Inkling Mini endpoint is active (only `bonsai-2.5-27b` on `127.0.0.1:18310`, strictly excluded). Under CPU-only constraints, starting a 15 GiB GPU Inkling lease is prohibited. Zero LLM calls were made.

---

## Stage 07 — Lean 4 Safety Formalization & Differential Refinement (`MEASURED`)

Compiled [`research/cairn_mesh01/MemorySafety.lean`](MemorySafety.lean) under pinned `leanprover/lean4:v4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`): **exit code `0`, `0` warnings, `0` `sorry`, 13 theorems proved**:
- Complete ancestry & bounded unknown-as-denied: `depth_zero_denied`, `unknown_claim_denied`, `missing_dep_denied`
- Author-owned tombstones: `author_revoked_denied`, `wrong_author_revocation_no_effect`
- Monotone suppression: `activeFuel_antitone_revocations`, `denied_of_revoked_ancestor`, `eligible_antitone`
- Idempotent cap-preserving simulated settlement: `settle_preserves_cap`, `settle_refuses_duplicate`, `settle_refuses_inactive_claim`
- Partition staleness (explicitly rejecting instantaneous global deletion): `partitioned_peer_may_be_stale`
- Concrete finite trace checked by `decide`: `differential_fixture_verified` (`12/12` boolean checkpoints matched identically by Python `Store` + `BudgetLedger` differential replay in `tests/test_cairn_mesh.py::test_lean_differential_finite_trace`).

**Explicit refinement assumptions:**
1. SHA-256 content addressing maps canonical claim bodies injectively to `ClaimId`.
2. Cryptographic authentication (`nostr_auth` / `fixture_auth`) binds `author` prior to `Store.ingest`.
3. SQLite single-node transactions serialize reads/writes and fail closed (`overloaded`) upon lock retry exhaustion.
4. Runtime depth (`32`) and ancestry size (`MAX_ANCESTRY = 128`) bounds fail closed identically to `fuel = 0`.
5. Partitioned peers can retain stale active views until revocation delivery; convergence holds only upon delivery.

---

## Stage 08 — Distributed Research Bounty Simulation (`SIMULATED`)

Simulated 3 funded research bounties via `DistributedBountyMarket` + `DurableSettlementLedger` (no real transfers, production payment gate closed):
- `bounty-01` (`boolean_repair:17`, reward `40`): rejected unauthorized `mallory` and fabricated `worker-a` (`invalid_evidence`), settled valid `worker-a` (receipt `d36fe81d...`), then refused duplicate submission by `worker-b` (`bounty_already_settled`).
- `bounty-02` (`boolean_repair:17`, reward `35`): refused `worker-a` re-submitting the already-settled claim (`duplicate_claim_settlement`), then settled distinct valid `worker-b` claim (receipt `8f557e53...`).
- `bounty-03` (`shortest_path:9`, reward `50`): rejected claim with revoked ancestor (`inactive`), then released unspent escrow back to `sponsor:lab1` upon expiry.
- **Conservation invariant verified:** Initial simulated supply `300` == final balances (`sponsor:lab1: 160` + `sponsor:lab2: 65` + `worker-a: 40` + `worker-b: 35`, `reserved: 0`). Full 8-event fraud/duplicate/settlement attribution log recorded.

---

## Integration Limitations & Ranked Next Experiments

### Known Limitations
1. No live Nostr relay transport, rate-limiting proxy, or multi-host Byzantine gossip tested (all relays kept disabled).
2. Cairn integration verified against a single local WSL SQLite instance; multi-process concurrent writers and long-horizon compaction remain unmeasured.
3. BitAgent and bounty ledgers simulate balances only; no real wallet broker, UTXO-Ref anchor, or funded execution is connected.
4. Stage 05/06 synthetic episode costs do not measure real LLM inference latency or multi-node network RTT.
5. Diagnostic test splits are generated locally from known seeds; formal model promotion requires independent steward-withheld roots.

### Ranked Next Experiments
1. **Online drift-aware acquisition controller:** Add rolling empirical relay-reliability / corruption-rate estimators (discounted Beta-Bernoulli) to close the `-334` to `-548` policy-drift regression observed under distribution shift.
2. **Steward-withheld confirmation split:** Request sealed evaluation roots from an independent steward before comparing any tuned controller against `uncertainty_heuristic` and `ldt`.
3. **Live loopback Inkling Mini rollout pilot (when GPU lease permitted):** Route staged train-only counterfactual prompts exclusively to a pinned local Inkling Mini server via the GDK loopback allowlist, scoring every rollout under `verify_extended_task` before `curate`.
4. **Local multi-process Nostr test relay (non-production loopback):** Test `Store` quotas, retry backoff, and partition healing over real WebSocket NIP-01 `EVENT`/`REQ`/`EOSE`/`OK` frames against a local ephemeral relay container.
5. **End-to-end Python-to-WSL Cairn stdio adapter:** Expose an optional operator-enabled stdio client bridge using `DurableCairnProjection` outbox + `parse_cairn_envelope` + revision-bump handling on deduplicated `remember_memory`.
