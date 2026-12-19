# Quality-pruned LSA candidate v1

Source: verified 19,998,326-token candidate from run 46274513255, manifest SHA-256 12e8311d762f0304108f13f57c5353b0b30a50c453195df640dafdabd759b1b4. The quality audit in run 46275160500 found 4,952,562 standalone repeated instruction-prefix tokens, only 16 complete optimizer-guard answers, and an all-negative factorial OOD decision field. Segment tokenizer counts are not additive. The original artifacts remain unchanged.

## Train-only selection

- Cap optimizer-guard records at 16 per distinct complete answer and sign-test records at eight per distinct complete answer. Choose by deterministic root hash without oversampling.
- Retain every positive factorial decision and at most two negatives per positive, cycling across the three gate-failure patterns. This sacrifices some otherwise useful numeric decomposition exercises to reduce the decision shortcut. Retain the original source for a future arithmetic-only view.
- Preserve the remaining nine training families without changes.
- Copy original development and OOD public/gold files byte-for-byte. Report all counts and token yield with the frozen Aleph tokenizer, including the deliberate shortfall relative to 20M.

A separate synthetic factorial diagnostic contains 64 passing and 64 failing examples in each of dev and OOD. Generate thresholds before outcomes, construct new panels conditional on gate patterns, shuffle label order, replay exact labels, and exclude all exact and registered equivalent roots of the full source candidate (including discarded train rows). This outcome-conditioned challenge is evaluation-only, not an unbiased draw from the original OOD distribution. It does not replace the original heldouts.

The workflow checks the source manifest pin, replays source and selected data, preserves heldout hashes, verifies deterministic selection, caps, challenge balance and measured token counts. No automatic admission or changes to the live model. These heuristics address the observed shortcut risks; they do not establish training utility or semantic novelty. Broader corpus deduplication and independent review remain required.

    python -m pytest tests/test_lsa_candidate_prune.py -q
    python -m datagoblin.training_gym.lsa_candidate_prune --source runs/lsa_candidate --out runs/lsa_pruned --tokenizer-path runs/aleph-tokenizer.json
