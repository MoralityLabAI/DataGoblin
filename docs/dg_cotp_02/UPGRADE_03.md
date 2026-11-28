# DG-COTP-03: evidence upgrade of the Research Policy Foundry

Stacked successor to DG-COTP-02 (PR #126, commit 6493d81251ce0532527af0a2436b00d30d045a62). Keep the prior campaign immutable. This change is a preflight and repair branch, not a new paid campaign.

## Why the gate changed

- The previous 90.45/100 was a structural rubric (keywords, length, artifacts), not measured scientific correctness. The observation-pass fraction did not count all asserted claims. Legacy scores are retained for historical comparison and labeled as structural; claim precision is withdrawn until a reviewed claim inventory exists.
- The archived EvalMath receipt list has 16 entries, while the report described 18. The audit records both actual and declared counts; it makes no claim about missing receipts.
- The archived Lean receipts contain placeholder IDs such as lean-DG2-018. Their candidate source comments and the report disagree. Replay the exact files and every named theorem, bind actual source bytes and axiom output, and establish semantic correspondence to the intended mathematical statement. Passing a small arithmetic lemma does not certify an activation-funnel mechanism.
- Several Fable prints received titles and paths rather than substantive pinned source excerpts. Every new paid wave requires operator-reviewed excerpts bound to the original Git object and excerpt digest.
- The Inky runner previously replaced parse failures with invented actions/predictions and auto-filled rationales. Those records cannot substantiate teacher transfer. Recollect actual outputs; quarantine historical records without attested raw response lineage. Do not infer genuine decisions from a fixed verifier route.
- The synthetic recurrent control used different initializations, loss scaling and corrupted labels. It did not consume proxy text. Withdraw it as a transfer result.

## Offline preflight

From the repository root:

```sh
python -m pytest tests/test_dg_cotp_02.py tests/test_dg_cotp_03_upgrade.py -q
python scripts/audit_dg_cotp_03.py --out runs/dg_cotp_03/preflight.json
```

The audit inventories the 22 archived prints and checks missing/malformed evidence IDs, without replaying Lean or claiming novelty. The allocation control computes an exact finite-horizon Bellman value for independent stationary Bernoulli research opportunities, under integer budget and one reward per completed root. The XOR control independently enumerates a four-world counterexample in which next-observation TV is epsilon and decision regret is 1/2 - epsilon.

For independently reviewed claims, supply --claim-ledger and --artifact-root. Each ledger claim has claim_id, statement, scope, optional universal flag and receipt_ids. Each receipt has receipt_id, claim_sha256 (canonical JSON SHA-256 of statement and scope), evidence_type, verdict, independent_review, reviewer, scope_match, reviewer_note, artifact_path and artifact_sha256. The gate checks the recorded joins and bytes. Reviewer identity, completeness of the claim inventory and semantic scope require independent review. Conflicts or missing evidence remain unresolved. A finite example cannot establish a universal theorem.

## Paid continuation gate

Existing paid commands require --confirm-paid and --source-review PATH. The JSON file is a local operator-reviewed manifest with keys:

- checkouts: mapping from repository short name to local checkout path.
- selections: mapping from root ID to a list of source excerpts. Each item contains repo, commit, relpath, first_line, last_line, excerpt_digest (canonical JSON SHA-256 of the exact joined lines), approved_for_actor: true, reviewer, review_note.

Review every excerpt for secrets, data-use permissions and hidden evaluator answers before approving. The code validates exact pinned file bytes and reviewed excerpt digests, requires context for every anchor, and caps context length. Keep local checkout paths and review manifests private. The gate is an operator attestation, not automatic leakage detection. The paid campaign still uses the prior ledger and must keep the original $80 cap and $8 reserve, with remaining credits verified locally. Default continuation effort is now high. No new spend is authorized by this branch.

## Execution plan

1. Replay DG2-018 and DG2-057 in a separate trusted environment with no API keys or network; preserve failed attempts and exact source hashes. Generated Lean candidates are now quarantined by the campaign runner. Independently enumerate each candidate claim and its evidence before revising the report.
2. Review DG2-013, DG2-003, DG2-002, DG2-001, DG2-006 and DG2-014 against substantive pinned source material. Record known/novel/conjectural claims separately.
3. Validate the offline allocation controller, then calibrate action success/cost probabilities on development-only records. Randomize matched high/xhigh cohorts before any efficiency claim. Extend the toy oracle to unknown reliability and posterior updates in a separate experiment.
4. Recollect Inky decision trajectories from genuine public choices among at least two feasible actions with independent regret measurement. Include actor-visible state, raw response hash, frozen choice, realized observation and teacher provenance. Use family-disjoint roots and no Fable data in training. The current runner still has fixed verifier choices; it is collection infrastructure only.
5. Run actual CoT-Proxy SFT arms using identical action targets and matched initial weights, batch schedules, token budgets and at least eight seeds. For A/B/E, use no proxy, real proxy text, and a genuine cross-example derangement, respectively. Use common held-out action regret and depth curves, 15% general replay, token-level masks and a frozen student. Do not count a synthetic loss-scaling control as transfer. The current upgrade stores conditioning state and removes the previous confounded control from finalization; student training remains a follow-up.
6. Build bounded sandboxed Python/Lean tool feedback and preregister before revealing independent confirmation. No model-authored code is executed in the API-key process.

No sealed confirmation root is released here. Research-only Fable outputs stay outside student training.

## Status

This branch contains code and tests for the evidence gate, freeze, source review, offline controller and custody changes. Local test execution and integration review are required before any paid rerun; no Fable calls were made in preparing this branch.
