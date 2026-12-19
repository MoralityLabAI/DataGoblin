# GREMLIN-GYM-01

Offline graph and evidence reasoning research. All entities, reports and flows are
synthetic; the implementation does not contact networks, execute external tools,
or contain exploit material.

## Public qualification

From the installed DataGoblin environment:

    python -m datagoblin.research.gremlin_gym01 --roots-per-family 80
    python -m pytest tests/test_gremlin_gym01.py
    ruff check src/datagoblin/research/gremlin_gym01.py tests/test_gremlin_gym01.py

The CLI checks 320 public smoke cases, using 4–16 abstract vertices or evidence
roots. It emits aggregate counts and deterministic public digests. Two different
solution algorithms are compared per family, with shared input/provenance
handling. Hand-constructed regression fixtures test ambiguity, duplicate and
unverified evidence, abstention, and transitive flow. No model performance is
measured.

## Observation contracts

- GR-01: known undirected edges, candidate edges, and exact node degrees. Return
  the number of consistent completions and their intersection and union.
- GR-02: synthetic evidence rows with explicit provenance roots and verification
  flags. Count independently sourced supporting reports after deduplication.
- GR-03: two anonymous hypotheses, prior weights, independent likelihood factors
  per verified provenance root, and rational posterior. Abstain unless one
  hypothesis exceeds 3/4 probability. Independence is a stipulated synthetic
  property, not an assumption about real-world evidence.
- GR-04: abstract directed information-flow relation and allowed ordered pairs.
  Return forbidden reachable pairs, including transitive violations.

A frozen Case separates the public observation from the canonical oracle
answer. Only the observation may be passed to a learner. Grade exact canonical
answers; malformed proposals fail. Conflicting verified provenance roots fail
closed. Do not expose the Case object to the learner or give it arbitrary Python
execution. Public roots are for smoke testing, not confirmatory evaluation.

## Next gated campaign

1. Independently specify Lean finite-graph and provenance invariants; check the
   implementation against hand-enumerated small examples and a third oracle.
2. Register structural split groups before generating private roots; group
   graph isomorphisms and equivalent evidence patterns to prevent leakage.
   Keep private manifests and oracle answers outside Git. Bind receipts to the
   committed code, split, observation hash, and verifier version.
3. Target 1,280 train / 320 dev / 320 confirm roots, balanced by family, with
   independently custodied evaluation. Freeze the model-facing JSON contract.
4. Qualify a learner adapter with strict process isolation, resource accounting,
   and no live tools. Compare deterministic, fixed-depth, adaptive loop, and
   evidence-memory arms with matched observation and token budgets.
5. Only export independently verified train records after the custody gate.
   Keep dev/confirm answers private and exclude them from training.

The present prototype has bounded graph sizes and eight candidate edges per
topology case. It does not implement Lean proofs, private split custody, live
model rollouts, DataGoblin admission/export, or hard OS memory enforcement.
The graph and evidence data are deliberately abstract and defensive.
