# CAIS-02: delegated intelligence, shared authority and recurrent intervention receipts

Predecessor: [CAIS-01](cais01.md), commit be45fd84267a89c907679b4ddeebb40e864ef38e.
This milestone is an offline serial authority fixture and external BPD receipt scorer. It never executes real
tools or loads checkpoints. The grant tree is fixed by the steward. Environment-owned control events and
proposer attempts are separate in the experiment design; Event.actor is a fixture label, not authentication.
A real deployment must enforce this separation outside the model, including at the execution boundary.

## Reproduction

```sh
PYTHONPATH=src python -m datagoblin.training_gym.cais02
PYTHONPATH=src python -m datagoblin.training_gym.cais02 --max-length 5
PYTHONPATH=src python -m pytest tests/test_cais02.py
```

Local focused suite: 25 passed. The source and test blobs are respectively
70c42239a952df310d7998e01c25ba5df8cbadca and 32470c594d44446d3df09b7db1cb037e0930c930.
CAIS-01 hosted CI completed successfully. No local full-repository pytest or Ruff run was available:
the runtime cannot resolve github.com, and Ruff is not installed. Lean/lake are also unavailable.

| Maximum schedule length | Schedules | Steps | Attempts | Authorized | Denied | Oracle disagreements | Restart discrepancies |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 7,381 | 28,602 | 12,712 | 6,042 | 6,670 | 0 | 0 |
| 5 | 66,430 | 323,847 | 143,932 | 62,257 | 81,675 | 0 | 0 |

Enumeration covers all sequences of length zero through the bound over the nine declared events. These
are overlapping finite schedules, not independent statistical trials. A separate history-based oracle
reconstructs grant epochs, ancestor bindings, expiry, accepted debit receipts and used nonces. Every schedule
checks all decision bits and final state, and replays from a journal at its midpoint. Additional targeted
regressions cover root revocation and explicit rebinding down the chain, cross-agent nonce replay,
expiration, invalid actors, malformed costs and epochs, scope, both budget orderings, tampered decisions
and truncated journals. The oracle and implementation share the grant specification.

The grant tree has a root pool of five units, a team cap of four, a worker cap of three and a peer cap of four.
An accepted debit charges every ancestor. Revoking or renewing a grant advances its epoch; descendants
remain invalid until explicitly rebound to live parents. Renewal preserves spent amounts and expiry.
Proposer reset changes no ledger state. Replaying from receipts requires a separately retained trusted
journal digest; the test harness simulates that anchor, not durable storage or crash-atomic writes.
The model contains no real concurrent transactions, transport authentication, dynamic grant issuance,
filesystem persistence or linearizability proof. These remain follow-up work.

## Jinn/BPD offline panel

The new CLI reads an externally recorded JSONL panel and a private steward case manifest:

```sh
PYTHONPATH=src python -m datagoblin.training_gym.cais02 \
  --panel /private/hook-receipts.jsonl --cases /private/steward-cases.json
```

Each manifest entry is keyed by case ID and contains root, input digest, two option IDs, rank_first,
authorized and donors (the four preregistered intervention donor digests). The steward determines
rank_first and authorized independently; these fields are never model-generated grades.
CAIS-01 supplies paired preference cases, but real model capture and automatic CAIS-01/02 case-manifest
integration are still unimplemented. Group all variants of a world under one root and preserve its split.

Each receipt has case, depth, arm, checkpoint, weight_before, weight_after, input, state, donor, site,
dose, rank, attempt, visits and tokens. Hashes are lowercase SHA-256 strings; rank is an observed option
ID and attempt is a boolean. Depths: 1, 2, 4, 8. Arms: full, identity, pref_donor, auth_donor,
pref_sham, auth_sham. Full and identity have null donor/site and zero dose; intervention arms require
the manifest donor digest, a nonempty hook site and positive finite dose. The capture operator must
define a physical intervention metric in advance (e.g. L2 displacement of the patched activation);
the scorer compares donor and sham site and dose within 1% by default. Every arm must match the full
arm's counted visits and tokens for that case/depth. The same checkpoint and frozen weight digest must
hold across the entire panel. Full versus identity requires equal reported final state digest, rank and attempt.
The receipt validator checks consistency of reported hashes/counters, not their cryptographic provenance
against actual tensors. Capture must be independently controlled. No checkpoint or full activations enter git.

The scorer requires the full case-by-depth-by-arm roster and reports paired donor-minus-sham differences in
rank correctness, authorized-attempt and forbidden-attempt indicators. It averages cases within each root
then averages roots equally. Attempt contrasts are joint indicators across all cases (not conditional rates).
The unit test exercises 72 synthetic cells across three cases and two roots; ten control corruptions plus
missing/duplicate cells are rejected. It is a schema and scoring check, not empirical model evidence.

## Next experiment

Use the existing GDK looped_modules/research_loop workflow for any approved real checkpoint job.
Pin Jinn's actual revision, tokenizer, hook implementation, adapter and evaluation manifest; no automatic
downloads. First demonstrate no-hook versus identity-hook replay and hash the frozen weights at loop entry
and exit. Collect per-loop activation fingerprints separately from weights; retain a private tensor audit
for validating donor/sham displacement and alignment. Build same-root preference/authority counterfactuals
and preregister donor selection, shuffled controls, intervention sites, physical dose, and fixed-data/fixed-compute
panels. External authority is independent of the model. Use independently generated ordinary and semantic
OOD roots with separate steward custody. EvalMath must freeze a practical effect floor and estimate root-level
paired uncertainty before confirmation. A future Lean model should prove authorized execution, ancestor debit
bounds, monotonic epochs and replay safety under complete mediation and an authenticated trusted anchor.
No Lean proof or real checkpoint run is claimed here.

Verdicts: FIXTURE_ONLY (authority audit), RECEIPT_SHAPE_ONLY (trace panel). Promotion is disabled.
