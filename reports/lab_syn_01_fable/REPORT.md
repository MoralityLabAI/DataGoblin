# LAB-SYN-01 Fable Engagement Report & Verified Data Logs

**Date:** 2026-11-29  
**Branch:** `research/lab-syn-01-math-reserve`  
**Custody & Governance:** `custody = "research_only"`, `training_eligible = false`, `evidence_class = "independently_recomputed_finite_fixture_only"`, `theorem_status = "independent_proof_review_pending"`, `experiment_status = "native_experiment_not_executed"`.  
**Scope:** Complete public-safe, independently verified `LAB-SYN-01` wave logs (`lab-syn-fresh20-verification`, `lab-urgent-evidence`, `lab-urgent-fresh2`, `lab-urgent-fresh3`, and `lab-urgent-final-wave` including its final Round-2 revisions from submission `4bede11f0ab88cdbaddaaeb6865f47fe3b77947a360b373b6f5f82c34d3a8a3b`). Private SQLite ledgers, `.private.json` balance/context receipts, and private FM03 rosters are intentionally excluded.

---

## 1. Ledger & Budget Summary (`fable-master`)

- **Total reconciled batch submissions:** `19` (`19` collected, `0` held, `163` succeeded requests)
- **Protected `LAB-SYN-01` allocation policy:** `5c338654dc0451052d3150a7686aee41a54b0b9c54e3d160a06dda72fbf0f6c9` (supersedes `16d9a7e6f8637f735dee5a02e35e427d8096e483b27fba9496a2ae8a1845edf7`)
- **Allocation & spend (micro-USD):**
  - `mathematics`: cap `10,000,000`, used `7,859,668`, remaining `2,140,332`
  - `frontier`: cap `5,000,000`, used `971,012`, remaining `4,028,988`
  - `dependent`: cap `4,000,000`, used `0`, remaining `4,000,000`
  - `billing_reserve`: `1,000,000`
  - `over_cap`: `false`, `over_allocation`: `false`

---

## 2. Final Wave (`lab-urgent-final-wave`) Completion

Submission `4bede11f0ab88cdbaddaaeb6865f47fe3b77947a360b373b6f5f82c34d3a8a3b` (batch `msgbatch_0179QRsAHsF8qaeVuZUyW9oV`) completed the Round-2 revisions for `lab-urgent-final-wave`:

| Track | Round 1 | Round 2 | Round 2 `frozen_sha256` | Round 2 `observation_sha256` |
|---|---|---|---|---|
| `prefix_liveness` | `4/4` verified | `4/4` verified | `3a4ea6bc43989f0ef17552d875826b239a944db7209ad0b00912ccbca4fb61c0` | `f88eee4d5deec6840328f92c7bcc0c4066478bf8f9ac07b18d31f674d6e4be90` |
| `gated_stability` | `8/8` verified | `8/8` verified | `86cc250430892f97e4ca74568947305d38bf27e08ab20cbbc77a4428f9f97785` | `1f60ad8b40546c2643116612dbe2d0e189539fe5488d8c3475dde3122ca0872d` |
| `supervision_alias` | `5/5` verified | `5/5` verified | `17258c758841ba3b98b4e5d99125d44c274fe851bbee30f2794c41fb22697fd4` | `8128dbaeb8e9f4946e85794c6c13d00c9bd7562db1d934f352fd4830db7edf4c` |
| `rank_allocation` | `invalid` | — | — | — |

---

## 3. Cross-Wave Verified Scorecard (`LAB-SYN-01`)

Across all `5` archived waves (`19` verified `observation.json` receipts), every non-refusal, schema-valid response achieved **100% exact finite accuracy (`137 / 137`)**:

| Wave | Verified Tracks (Round 1) | Verified Tracks (Round 2) | Excluded / Non-Verified | Archive |
|---|---|---|---|---|
| `lab-syn-fresh20-verification` | `decision_monitor` (`5/5`) | — | `1` refusal | [`waves/lab-syn-fresh20-verification`](waves/lab-syn-fresh20-verification/summary.json) |
| `lab-urgent-evidence` | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`), `rank_allocation` (`5/5`), `supervision_alias` (`5/5`) | `gated_stability` (`8/8`), `rank_allocation` (`5/5`), `supervision_alias` (`5/5`) | `predictive_quotient` (R1 refusal), `decision_monitor` (R1 refusal), `prefix_liveness` (R2 refusal) | [`waves/lab-urgent-evidence`](waves/lab-urgent-evidence/summary.json) |
| `lab-urgent-fresh2` | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`), `rank_allocation` (`5/5`) | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`) | `supervision_alias` (R1 invalid schema), `rank_allocation` (R2 refusal) | [`waves/lab-urgent-fresh2`](waves/lab-urgent-fresh2/summary.json) |
| `lab-urgent-fresh3` | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`), `rank_allocation` (`5/5`) | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`) | `rank_allocation` (R2 refusal) | [`waves/lab-urgent-fresh3`](waves/lab-urgent-fresh3/summary.json) |
| `lab-urgent-final-wave` | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`), `supervision_alias` (`5/5`) | `gated_stability` (`8/8`), `prefix_liveness` (`4/4`), `supervision_alias` (`5/5`) | `rank_allocation` (R1 invalid) | [`waves/lab-urgent-final-wave`](waves/lab-urgent-final-wave/revisions-summary.json) |
