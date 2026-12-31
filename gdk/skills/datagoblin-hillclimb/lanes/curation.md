# Lane: curation (training data for looped models and adapters)

**Climbs** admitted_roots: unique train roots admitted by `curate`. Gate: up, min_delta 1, patience 3,
max 20 moves. Curation decides what is safe to train on; whether the data helps is decided in the lanes
that train on it.

## The curate rules, in order

1. A row needs a root (`root`, `root_id`, `lineage_id`, `task_id` or `request_id`) and a `split`.
2. Only `train` rows are admitted.
3. A root that appears under more than one split anywhere in the inputs is dropped entirely: that is
   leakage (`leakage_roots` in the manifest).
4. Exact duplicate content is dropped.
5. A root keeps at most `max_per_root` presentations (default 4, DataGoblin's cap per root).

Admitted rows keep `training_ready: false`; rows needing rights review are counted in
`rights_review_pending`. Promotion to training is a separate decision for the operator.

## A move

`curate` with `inputs` (up to 16 JSONL paths, usually `run:<run_id>/<file>`) and `max_per_root`, then
`record_result` and `decide`.

Good inputs:

- `train_candidates.jsonl` from an `agonist_audit` run (agonist_evals);
- `aleph.jsonl`, `sft.jsonl` or `repairs.jsonl` from a `rollout_score` run (agonist_rollouts);
- `sft.jsonl` from an `export_driver_sft` run (self_adapter).

Adding a new verified source is the usual promoting move. Mixing sources that share roots across splits
lowers the admitted count, which tells you the sources disagree about custody: report which.

## CompactRSI & Lean formal-proof custody gates

For periodic learning on mechinterp-steered looped consortiums or any stream carrying formal Lean
verification claims, load the companion `/data-curation` skill before admitting candidates:

- `load_skill(name: "data-curation")`
- `load_skill(name: "data-curation/references/compact_rsi_consortium.md")`
- `load_skill(name: "data-curation/references/lean_cleanroom_audit.md")`
- `load_skill(name: "data-curation/references/curation_audit_schema.md")`

Before calling `curate` on CompactRSI or formal-proof streams, run the offline stdlib auditor
(`python -m datagoblin.hillclimb.curation_audit --inputs <jsonl> --out <dir>`) and enforce:

1. **Anti-saturation & relational structure:** Reject/quarantine curricula whose `random_legal_rate`
   exceeds `0.50` at tight budget $K$; preserve relational/symbolic deficit features and sharp OOD
   boundary refutation slices.
2. **Conditioning-tax separation:** Quarantine adapter updates where conditioning tax (`wq50` or
   $\frac{1}{2}\log_2 \lambda_{\max}(H)$) climbs without positive `info_bits` gain, or where
   $\operatorname{Det} < 0$ blocks introduce real-rank-3 quantization cliffs.
3. **Separatrix & 3-locus consortium safety:** Reject second-order jet steering (`jet_order >= 2`)
   applied outside curvature radius $R_{\text{curv}}$ (quadratic fold-back), reject consensus rows
   justified only by local contraction without cavity-box/SAW or exact checks, and route
   $Z_{\text{spec}} \cup Z_{\text{readout}} \cup Z_{\text{bethe}}$ or saddle-node ghost traces to
   quarantine/abstention.
4. **Sleep-phase invariant mining & monotone atlas:** Admit mined failure loci $Z_{\text{new}}$ only
   from Regime-3 hybrid numerical SVD + exact BigInt post-certification (`0%` false positives), and
   keep atlas consolidation monotone ($Z_{k+1} \supseteq Z_k$, $B_{k+1} \ge B_k$).
5. **Cleanroom Lean custody:** Admit formal-proof training rows only with `fresh_kernel` provenance
   (quarantine `historical_receipt` and `Lean.ofReduceBool`/`Lean.trustCompiler` compiler-trust
   rows separately), valid SHA-256 source pins, `autoImplicit := false`, standard axioms only
   (`{propext, Classical.choice, Quot.sound}`, zero `sorryAx`), zero vacuity conflicts plus checked
   concrete nonvacuity witnesses on conditional theorems, exact bound fidelity, `100%` rejection on
   statement/metadata mutation controls, passing joint-import regression, and Proof Rosetta
   declaration links. Preserve all rejected and quarantined records alongside the ledger.
