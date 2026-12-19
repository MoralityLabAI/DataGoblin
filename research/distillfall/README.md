# Distillfall

Distillfall will turn evidence-routing decisions into reviewable DataGoblin post-training candidates. The first recipe is offline and synthetic. It does not run a teacher, train a model, or promote data.

## First slice: route or abstain

Use Pocket Goblin as the source of observable curation decisions, not as the DataGoblin worker. Start with current versus superseded evidence, aged-out code references, completed versus open tasks, and missing evidence. Future LDT/TRM selectors are alternative proposers, not trusted annotators. Open-weight teachers can propose alternatives on approved inputs.

1. Freeze a private custody and review ledger **outside the proposer workspace**. Each root has a family and a split; protected rows need only identity and split, never prompts or target labels. Audit roots are not train. On train roots, an independent reviewer or exact verifier supplies the route/abstain decision, evidence IDs and reason, and the operator records source rights. Independently pin the ledger hash. The hash proves which file was used, not that the reviewer was independent or that the rights claim is valid. The operator must verify both.
2. Capture only proposed `root_id`, `teacher_id`, `action` and `evidence_ids`. The candidate cannot supply a split, approve its rights, mark itself verified, or change the reviewed explanation. An action matches only when the exact labeled evidence set matches. Record mismatches and abstention separately, with no raw proposer text in the exclusion file.
3. Run Distillfall, then the existing `curate` lane. One accepted decision per training root; any family spanning train and another split is blocked. The output is compatible with `curate` but remains `training_ready: false`. An operator still owns promotion and the choice of training recipe.

## Reproduce the synthetic gate

From the repository root, use the parameter-free `distillfall_fixture` recipe in the DataGoblin GDK research_loop lane, or run:

```bash
PYTHONPATH=src python -m datagoblin.hillclimb.distillfall \
  --review research/distillfall/review.synthetic.jsonl \
  --review-sha256 d39d6c7d8b1bc6072fbb086e7a25583723499c8b0ebed8cee1e3715529fe9ef1 \
  --candidates research/distillfall/candidates.synthetic.jsonl \
  --out /tmp/distillfall-demo
```

Use a new output directory. The run emits `candidates_for_curate.jsonl`, `excluded.jsonl` and a manifest with input/output SHA-256s, action counts and rejection reasons. The fixture has two expected admissions (one route and one abstention), and eight expected rejections. This is a custody and wiring check, not a research-taste result.

## First real study, not started

- Label hard cases for training: wrong-source choices, conflicts, and borderline abstentions. Keep a separately randomized, independent audit sample; do not import its prompts or teacher completions into training. Report routing errors and abstention at fixed coverage, separate from hard-case accuracy.
- Ingest only opt-in, rights-cleared Pocket Goblin traces. Index the observable decision, source identity, candidate alternatives, and reviewer outcome. Before scaling, test session-scoped memory and compare selectors with the same rendered prompt budget. Redact credentials and private paths before any export; this program does not scrub arbitrary inputs.
- Freeze a project- and family-disjoint eval. Compare equal assistant training tokens of curated decisions versus ordinary verified solutions with the same student checkpoint and update budget. Score held-out decision-token NLL in nats and whole-decision behavior: correct evidence selection, wrong-route rate, abstention and coverage, and cost per verified decision. No claimed improvement or 99.99% qualification comes from the fixture.

Inspiration: Prime Intellect's [INTELLECT-4 report](https://www.primeintellect.ai/papers/intellect-4.pdf), especially its separation of task generation, verification, rollout and training. No Prime dataset, code, or traces were imported.
