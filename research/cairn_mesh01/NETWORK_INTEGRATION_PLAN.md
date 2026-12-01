# Network Integration Plan & Operator Deployment Checklist (Nostr, Cairn, BitAgent)

> [!CAUTION]
> **Current status:** Production Nostr relay publication, external network calls, and funded BitAgent payments remain **DISABLED** (`fundedExecutionAllowed=false`). This document specifies the staged integration architecture and the separate operator-reviewed deployment checklist required before any non-fixture deployment.

---

## 1. Network Integration Plan

### Architecture & Authority Boundaries

| Component | Authoritative Responsibility | Non-Authoritative / Prohibited Actions |
| --- | --- | --- |
| **DataGoblin `Store`** | Local SQLite source of truth for verified public claims, author-scoped revocations, complete ancestry checks, and read authorization. | Never exports private transcripts, secrets, or unverified claims; never trusts remote hints without local verification. |
| **Nostr / Buzz Transport** | Public signed transport of NIP-01 events (`nip01_serialize`, BIP-0340 Schnorr via `coincurve`) carrying canonical public claim/revocation payloads. | Never treated as an authority oracle, global clock, or instantaneous deletion bus; partitioned peers may be stale until sync. |
| **Cairn Standalone MCP** | Local persistent memory projection (`remember_memory`, `correct_memory`, `forget_memory`, `inspect_memory`) synchronized from `Store` via transactional SQLite outbox (`DurableCairnProjection`). | Never acts as read authorization gate; all trusted reads pass through `Store.read()`. Never configured with `OPENAI_API_KEY` or automatic capture unless separately approved. |
| **BitAgent Capability & Settlement Seam** | Signed job-scoped `CapabilityGrant` (task ID, verifier ID, CPU/RAM/byte/budget caps, expiry, explicit owner/actor allowlist) and durable SQLite reservation/commit/release ledger. | Never handles seed phrases, WIFs, raw signed tx, or PSBTs (`FORBIDDEN_SECRET_KEYS`); never enables `fundedExecutionAllowed=true` without an audited external wallet broker. |

### Staged Rollout Path
1. **Phase 1 — Loopback-Only Relay Harness:** Stand up an ephemeral local Nostr relay bound strictly to `127.0.0.1` (`--no-egress`). Validate NIP-01 `EVENT`/`REQ`/`OK`/`EOSE` framing, event kind registration/collision avoidance (replace experimental fixture kind `7777` with a reviewed custom kind + `#t` / `#e` tag conventions), per-peer rate limits, and `Store` quota/overload responses under load.
2. **Phase 2 — Persistent Local Cairn Projection Daemon:** Connect `DurableCairnProjection` over stdio to a pinned Cairn `0.3.11+` standalone MCP server on a dedicated local SQLite DB (`--owner` + `--project` scoped). Persist updated `memory.revision` after every `remember_memory` (including `deduplicated: true` replays) and run periodic outbox reconciliation via `inspect_memory({memoryId})`.
3. **Phase 3 — Separate-Process BitAgent Verifier & Simulated Escrow:** Run independent verifier workers under GDK `ResourceManager` hard RAM/CPU limits, issuing signed `CapabilityGrant` envelopes with explicit `owner_scope` and non-wildcard `allowed_actors`. Keep balances simulated until independent security audit passes.
4. **Phase 4 — External Wallet Broker Gate (Human-Approved Only):** Only after independent audit, connect BitAgent's `RemoteWalletExecutionBroker` + `IndependentlyVerifyingWalletBroker` with explicit human confirmation per transfer (`explain -> simulate -> display exact effects and fees -> request approval -> execute -> verify`).

---

## 2. Separate Operator-Reviewed Deployment Checklist

Every box below must be verified and signed off by an operator before advancing from offline qualification to live network or funded operation.

### A. Nostr / Buzz Transport Checklist
- [ ] **Pin upstream specs & crypto library:** Verify `coincurve` exact version & wheel SHA-256; run all 19 official BIP-0340 test vectors in the target runtime environment.
- [ ] **Key custody separation (Buzz contract):** Store service and managed-agent `nsec` keys outside the repository with `0700`/`0600` permissions; never reuse keys across roles; never commit keys or fixture HMAC secrets.
- [ ] **Default-deny instruction authorization:** Confirm allowed instruction pubkeys are explicitly enumerated (`"*"` / "Anyone" permanently rejected even on public channels).
- [ ] **Replace experimental event kind `7777`:** Agree on a collision-free NIP-01 regular event kind (`1000..9999`) and document tag schema before publishing to any shared relay.
- [ ] **Quotas, rate limits & overload fail-closed:** Configure explicit `max_claims`, `max_revocations` (isolated from claim quota), `max_total_bytes`, `max_retries`, and relay ingress rate limits; confirm overload returns fail-closed denials without DB corruption.
- [ ] **Partition & revocation convergence SLA:** Document that revocations are eventually consistent upon relay sync; configure periodic revocation catch-up queries (`REQ` with `since`) and refuse settlement on stale/unverified ancestry.

### B. Cairn Standalone MCP Checklist
- [ ] **Pin Cairn commit & Node runtime:** Pin exact `cairn-memory` commit SHA, Node `>=22.16`, `adapters/mcp` lockfile, and `adapters/openai` local `tiktoken` lockfile.
- [ ] **Run keyless by default:** Confirm `OPENAI_API_KEY` is unset, `automaticCapture: false`, `cloudProcessing: false`, and `--check-config` confirms `providerContacted: false`.
- [ ] **Transactional outbox & revision tracking:** Persist `projection_refs` and `projection_outbox` transactionally with `Store`; always persist the updated `value.memory.revision` returned by `remember_memory` (including `deduplicated: true` replays) and `correct_memory`.
- [ ] **Crash-ack reconciliation tested:** Verify `inspect_memory({limit, states:["active"]})` + per-memory `inspect_memory({memoryId})` reconciles `in_flight` ops after process restart without duplicate projection state.
- [ ] **Authority gate enforced on every trusted read:** Confirm raw Cairn recall/inspection is treated strictly as `untrusted-data-not-instructions` and every trusted read passes through `Store.read(claim_id)`.
- [ ] **600-unit content bound enforced:** Validate projection text length (`<= 600` UTF-16 code units) before enqueuing `remember_memory` / `correct_memory`.

### C. BitAgent Capability & Settlement Checklist
- [ ] **Verify BitAgent release integrity:** Confirm pinned BitAgent commit, zero uncommitted drift against sealed manifests, and `FORBIDDEN_SECRET_KEYS` filtering active at the adapter boundary.
- [ ] **Capability grant bounds:** Enforce signed `task_id`, `verifier_id`, `owner_scope`, non-wildcard `allowed_actors`, `max_cpu_seconds`, `max_ram_mb`, `max_bytes`, `max_budget`, and short `expires_at`.
- [ ] **Durable idempotent settlement:** Confirm SQLite `DurableSettlementLedger` enforces unique `job_id`, unique `(task_id, claim_id)` settlement, active-claim re-verification at commit time, and escrow release on expiry/revocation.
- [ ] **Production payment gate sign-off:** Keep `fundedExecutionAllowed=false` for all research/eval runs. Enabling any real transfer requires separate written operator sign-off, an audited external wallet-owned broker, independent chain/orderbook verification, and explicit per-transaction user approval.
- [ ] **Custody & evaluation governance:** Keep `train`/`dev`/`test` root manifests frozen, route candidate training data through `datagoblin.hillclimb.curate` (`training_ready=False`), and obtain steward-withheld confirmation roots before any policy promotion.
