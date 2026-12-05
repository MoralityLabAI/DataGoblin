# GODEL-RLT-01: verified state-transition distillation

Status: proposed protocol, executable quarantine audit and synthetic fixtures.
No V3 corpus downloaded, source revision pinned, proofs replayed or models fit.
The project and dataset URLs were inaccessible on the follow-up source lookup.
Earlier release counts and license claims remain unverified here.

## Source custody

Candidate: https://princeton-pli.github.io/Goedel-Prover-V3/
Candidate dataset: https://huggingface.co/datasets/PrincetonPLI/Goedel-Prover-V3-train
Candidate harness: https://github.com/princeton-pli/Goedel-Prover-V3

Run from an installed DataGoblin checkout:

    python -m datagoblin.training_gym.goedel_rlt_intake inspect > source.json
    python -m pytest tests/test_goedel_rlt_intake.py

The metadata probe never downloads model weights or corpus shards.
Before fetching data, review the pinned dataset card and source-specific rights;
keep any share-alike data separately attributed and do not assume model licenses
cover trajectories. Inspect the actual raw schema and toolchain. Select 64
trajectories by stable hash of original problem lineage after deduplication,
with at most one trajectory per lineage for this pilot. Keep raw trajectories
local and immutable. Record dataset commit, shard hashes, extraction code hash,
Lean/mathlib/REPL versions and executable hashes. Do not execute arbitrary
teacher shell commands; extract structured tactic candidates and replay only
inside an isolated verifier with no credentials, no network and bounded resources.

Existing DataGoblin integration points:
- training/data/formal_game_catalog.json (V2 source already cataloged).
- src/datagoblin/training_gym/rlt_lean_ldt.py and rlt_lean_labels.py.
- docs/rlt_external_lean_mcp_verifiers.md (LeanKernelChecker and trusted root SID).

The normalized input schema is an operator contract, not a claim about V3
fields. JSONL rows carry trajectory_id, root (original problem lineage),
source_revision (40 hex), statement (frozen statement bytes as UTF-8), and
events (ordered before-state and candidate tactic strings). Each independent
receipt carries trajectory_id, visit (zero-based), source_revision,
verifier_sha256, theorem_sha256, before_sha256, candidate_sha256, outcome
(reject/progress/closed) and next_state. The trusted verifier must check the
original proposition, forbid sorry and unauthorized axioms, and derive the
next state; invalid, timeout and unsupported events are quarantined or rejected.
The separate cohort JSON contains source_revision, verifier_sha256,
rights_receipt_sha256, train_roots and reserved_roots. Receipt digests bind
inputs but do not prove authenticity. The operator is responsible for trusted
replay and a complete, independently audited family-level split. Exact statement
hash checks in this module are insufficient for semantic contamination.

    python -m datagoblin.training_gym.goedel_rlt_intake audit --rows normalized.jsonl --receipts receipts.jsonl --cohort cohort.json

This reports candidate counts only. It cannot release training data.
Future schema adapter and independent replay must pass a dedicated review.
Reserve PutnamBench, FATE, ArXivLean, miniF2F and all existing BPD/LCD/Lean-CGRT
evaluation lineages. Unknown ancestry is quarantined. Group all restatements,
segments, compaction boundaries, and alternate proofs from one problem together.
Check normalized expression hashes, dependency provenance and near duplicates.

## Research hypothesis

The recurrent model learns a sufficient representation of the proof state for
selecting productive next tactics and predicting independently checked state
transitions. Compiler failures paired with successful same-state repairs may
improve causal repair efficiency. Raw proof success alone is insufficient.

Define S as the serialized local hypotheses, goal list and accessible premises,
a a tactic, and V(S,a) an isolated verifier yielding rejection, progress or
closure with successor state S'. Compare learning objectives:

- A: final proof text only.
- B: full successful assistant trajectory, excluding environment output from loss.
- C: failed candidate + error context -> accepted same-state repair.
- D: (S,a) -> canonical successor state/status, with no future state in policy input.
- E: D plus recurrent-visit auxiliary supervision and fixed-depth matched ablations.
- F: adaptive sampling with a difficulty gate and held-out transfer signal.

First run A-D with the same base, TRAIN roots and assistant-loss-token budget.
Run E only when actual internal visit activations are available. External tool
steps are not recurrent visits. For F compare adaptive versus random selection
at matched training and teacher budgets. Use held-out families, fixed budgets,
and at least three seeds. Report per-root paired outcomes, bootstrap intervals,
proofs per million generated tokens, verified repair rate, verifier calls,
invalid closure claims, wall time, and peak memory. Report censored attempts and
all inference token costs. Run independent verifier rechecks at final closure.

Pilot: 64 TRAIN lineages, 32 fresh dev lineages, 32 fresh confirm lineages
subject to successful source and lineage audit. Freeze confirm before tuning.
Use CPU-only deterministic fixtures first, no paid model calls; actual Lean
replay requires the independently pinned environment. Model fit starts only
after receipts and rights review. Prefer local Inkling-2-Mini for bounded
evaluation if its endpoint supports the required inputs; no assumption of
internal activation access. For recurrent interventions use an inspectable
local RLT checkpoint. Keep teacher output, diagnostic context, and target
spans separately attributed. Export through DataGoblin's normal release gate
only after the new corpus lane is approved.

For the Timaeus-inspired program, estimate transfer efficiency as held-out
change in verified solve probability per measured training and generation
cost. Distinguish external context summarization, policy distillation, and
internal recurrent depth. A positive result on a bounded proof-state family
does not establish general mathematical reasoning.
