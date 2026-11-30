# Checked-v2 original data

All 63,098 original candidate rows are stored as Git shards under checked-v2-payload. The generation receipt binds the original generator commit; subsequent formatting changes do not alter original provenance. The diversity adapter fully regenerates every instance, checks the original source hash and token count, screens empty-word DFA disagreements, and applies the production sampled-window overlap thresholds to the earlier procedural candidate dataset and the surviving new rows. It stages review-only by default.

Run after reconstructing the first-tranche bundle:

```sh
python audit_checked_v2_diversity.py --indexes /data/aleph-source-indexes --work /data/aleph-next1150m
```

On the authorized corpus host, the optional `--approve-original-generated` flag promotes the checked, selected original rows to candidate intake. Actual private historical/eval admission is still mandatory. Do not treat candidate-only overlap results as verified novelty against the historical training corpus.
