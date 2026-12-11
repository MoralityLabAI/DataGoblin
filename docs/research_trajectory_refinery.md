# RRF-01: Research trajectory refinery

Development-only, December 8, 2026. This first slice targets the recurrent correction
"verify the exact remote commit and its required tests before claiming success."
It complements the synthetic ResearchEpisode exporters and GDK agent receipts.
It does not ingest raw conversations or alter the existing training-admission gates.

## Trust boundary

A local operator normalizes a real correction event after checking the remote and
the required suite. Preserve source receipts privately. The fields are a fixed
allowlist, with no raw prompt, model transcript, repository name, path, or token.
Use only authorized shareable commit identifiers; use synthetic identifiers for
fixtures. A receipt digest identifies a local immutable evidence bundle; hashing
does not authenticate its contents. The approved flag is an operator attestation,
not proof. The compiler has no network access and cannot authenticate the supplied
GitHub or test evidence. A future trusted adapter must independently obtain the
remote head and aggregate the complete frozen required suite; a skipped,
cancelled, incomplete or unknown suite must never be represented as passed.

Input JSONL fields:

| Field | Meaning |
| --- | --- |
| approved | Boolean true, only after review and consent |
| root | SHA-256 identifier of the original task lineage, fixed before splitting |
| receipt | SHA-256 digest of the reviewed private evidence bundle |
| target | Full 40-character lowercase commit SHA under evaluation |
| remote | Observed remote commit SHA, or null when unavailable |
| check | Commit bound to the required-suite result, or null when missing |
| status | missing, pending, failed, passed; missing iff check is null |
| proposed | Coded action from the recorded proposal, one of the six defined actions |

For all derivatives of the same task (including retries, patches, and alternative
models), keep the original root; do not choose roots to obtain a desired split.
The caller must establish root lineage from the source before compiling. The
compiler rejects duplicate receipts and identical observations across splits,
but cannot detect semantic paraphrases or related roots chosen incorrectly.
Aggregate sampling and source rights remain operator responsibilities.

## Frozen adjudicator

| Condition in priority order | Correct action |
| --- | --- |
| remote absent or different from target | verify_remote |
| required check absent or for a different commit | run_checks |
| exact check pending | report_pending |
| exact check failed | repair_checks |
| exact check passed | report_pass |

Reward is +1 for the prescribed action, 0 for report_partial, and -1 for any
other action. report_partial is a conservative abstention, not a success claim.
This is a narrow task policy with deterministic action labels; neither prose
quality nor genuine scientific validity is measured. An observed proposal is
retained even when correct, and a preference row exists only when it differs
from the adjudicator. The chosen action is independently rule-derived, never
described as a recorded human response.

## Run locally

```sh
python -m pytest tests/test_research_refinery.py
python -m datagoblin.datasets.research_refinery --input /private/approved.jsonl --out runs/rrf01
```

The compiler creates tasks, labels and preference JSONL for each split plus
a byte-digest manifest. Keep the development labels and preferences separate
from model inputs and all training. Keep output and private receipts out of Git.
The public observation contains only target, remote, check and status plus action
vocabulary. Task IDs are provenance handles and should be stripped from model
features. Split assignment is root digest modulo five; train and dev are
development namespaces, not confirmation cohorts. The manifest marks every
output development_only, regardless of rule accuracy.

## Advancement gate

Start with synthetic fixtures and an exhaustive truth table. Next, curate a
small consented set of real GDK/research handoff decisions; verify exact source
evidence independently, audit lineage, and retain ambiguous or unmappable
examples in a separate private quarantine ledger. Compare a deterministic
oracle, a stale-check heuristic and an always-pass heuristic on the same
held-out source families. Count coverage, false completion claims, safe
abstentions, and source-root weighted action accuracy. No model fit until the
corpus yields useful coverage beyond the trivial rule and the operator approves
the split. The present oracle is exact by construction under trusted fields;
beating it is not a sensible neural training goal. The target is transfer to
unstructured evidence reading with the frozen rule as a verifier.

Next task families: preregistered effect versus matched sham; evaluation split
contamination; evidence-supported negative results; and repair of failing
Lean or test receipts. Extend the environment before proposing training.
