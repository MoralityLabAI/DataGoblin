# CAIRN-MESH-01/08: federated research memory

Offline qualification only. DataGoblin owns research policy; a BitAgent boundary owns delegated budget; Cairn projects already verified records; Buzz/Nostr transports signed public records. No private transcript export, network calls, wallet keys or payments.

## Run

```sh
python -m pytest tests/test_cairn_mesh.py
python -m datagoblin.cairn_mesh --seed 7 --tasks 256 --out /tmp/cairn-mesh
```

Install optional coincurve in a disposable reviewed environment for the real BIP340 test. Missing coincurve rejects Nostr events and skips that test. Experimental event kind 7777 is a fixture convention, not a registered interoperable protocol. Native event ID authenticates NIP-01 wire bytes; internal claim ID is the SHA256 of canonical typed content. Both are distinct. HMAC fixture keys are shared and deterministic; never trust them outside the offline gym.

## Stages

| Stage | Implemented scope |
| --- | --- |
| 01 | Eight local SQLite nodes, signed toy claims, deterministic checks |
| 02 | Strict small envelope, optional coincurve NIP-01 verification, distinct content ID |
| 03 | Cairn MCP remember/forget request planning plus local read gate |
| 04 | Simulated capped debit and replay-resistant job settlement |
| 05 | Budgeted heuristic acquisition with noisy availability hints |
| 06 | Train-only counterfactual utility table fitted on distinct task-root ranges |
| 07 | Adversarial unit cases, bounded ancestry, author-scoped tombstones, abstract Lean theorem |
| 08 | Fixture bounty admission/settlement, no funds movement |

Every claim stores typed fixture arithmetic evidence. Verification checks the arithmetic and artifact hash; source receipts do not attest external experiment truth. Revocations are author-scoped and retained before receipt; dependency closure is rechecked on each trusted read. Out-of-order valid claims remain inactive until closure exists. No guarantee of global revocation until messages reach each replica. Store and relay are not production hardened: bounded individual events and ancestry only, no global storage/traffic quota or concurrent writer qualification. Cairn projection mapping and budget ledger are in memory and not crash-safe. Never use raw Cairn recall as authorization.

## Evaluation

Five paired arms: cold, local, eager mesh, adaptive heuristic, fitted tabular policy. Eight nodes, six task families (arithmetic, bounded Boolean repair and small shortest-path fixtures), 256 tasks per arm per split, 512 train rows by default. Train/dev/test root ranges disjoint; same task schedule across arms within each split. Each task has an equal synthetic cost budget drawn from 4/8/12/20. Local read=1, relay fetch=4, cold solve=8 or 12 (fixture units). Reward=20*verified_completion - cost. Counterfactual labels account for fallback; runtime assertion reconciles costs. Training exports only train rows. Per-episode eval.jsonl contains paired diagnostic outcomes, never training labels. Dev and test use separate schedule seeds. These are synthetic toy costs, not measured GPU/CPU economics. The learned arm is a fitted table, not an LLM or real LDT. Test output is a transparent diagnostic, not secret held-out evidence. Independent evaluation custody required before selecting models.

## Live qualification gates

Pin exact upstream revisions. Use official MCP client to execute planner requests against a separate keyless local Cairn store; persist mappings and verify response schema, CAS revisions, crash recovery and stale projection refusal before live use. Separate BitAgent host must grant a job-specific budget and verify independent receipts, with durable idempotent accounting and explicit payment approval. No production relay access or transfers in this gym. Lean file proves the abstract predicate, not correspondence to Python or distributed delivery; compile with pinned toolchain before claiming proof.

References: https://github.com/Cairn-ink/cairn-memory/blob/main/docs/standalone-mcp.md ; https://github.com/nostr-protocol/nips/blob/master/01.md .

## Campaign deliverables (CAIRN-MESH-01..08)

- [`CAMPAIGN_REPORT.md`](CAMPAIGN_REPORT.md): Full 8-stage execution report (measured, simulated, and skipped labels; preserved negative results; live Cairn MCP schema diffs; per-family bootstrap; Lean 4.35.0 proof receipt).
- [`NETWORK_INTEGRATION_PLAN.md`](NETWORK_INTEGRATION_PLAN.md): Staged network integration architecture and separate operator-reviewed deployment checklists for Nostr, Cairn, and BitAgent.
- [`campaign_summary.json`](campaign_summary.json): Scrubbed structured summary across Stages 01–08.
- [`SHA256SUMS`](SHA256SUMS): SHA-256 checksums for all campaign code, tests, Lean proofs, and scrubbed reports.

## Follow-up campaign deliverables (CAIRN-MESH-09..16)

- [`CAMPAIGN_REPORT_09_16.md`](CAMPAIGN_REPORT_09_16.md): Authority hardening, live Cairn recovery matrix, 8-agent loopback Nostr federation, adaptive self-model, selective LDT VoC, evidence routing, specialization, 1,024-episode Store-backed tournament, finite-horizon DP oracle, and ranked next hypotheses.
- [`campaign_09_16_summary.json`](campaign_09_16_summary.json): Scrubbed structured summary across MESH-09..16.
- [`per_root_outcomes_mesh16.json`](per_root_outcomes_mesh16.json): Per-root diagnostic outcomes across all 5 tournament arms.
- [`SHA256SUMS_09_16`](SHA256SUMS_09_16): SHA-256 checksums for all MESH-09..16 code, tests, GDK config, Lean proofs, and scrubbed docs.
