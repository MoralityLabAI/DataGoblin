# BPD-INFER-02 / 06B frozen-checkpoint transfer

Run from PR #147-compatible code. This campaign fits weighted-delta and logit predictors on train, selects fixed K and adaptive thresholds on dev, and freezes them for ood. The evaluation panel has eight INFER-01 capability families. Every policy uses only current-depth telemetry. The cost proxy includes an entry block, 10 core blocks per loop, and a three-block tail at each evaluated adaptive depth. Report accuracy, regret, optimal option mass, mean K, visits and paired per-root utility. Trace collection runs the complete depth grid for each root; replay cost estimates are not measured adaptive latency. Distinct root IDs and cross-split tokenized prompts are checked; semantic duplicates still need audit for native evaluation.

BPD-INFER-06B first tests last-token hidden-state predictive sufficiency: rank-matched weighted-delta BPD proxy, continuation-supervised ridge/SVD, ordinary PCA, shuffled future targets and random subspace. Fit only on train, measure direct option-distribution agreement and RMSE on test, fit an autonomous one-loop linear predictor on equally spaced K1..K4 and evaluate through K8. This is a partial-state diagnostic, not a closed native recurrence; each forward pass still needs the full prompt and visit-specific attention. Higher rank/horizon combinations with insufficient columns are omitted jointly across all arms. Fit ranks and thresholds remain prespecified.

```sh
python -m Agonist.bpd_infer.transfer --fixture --per-family 2 --out runs/bpd-transfer/fixture.json
python -m Agonist.bpd_infer.transfer --checkpoint /path/to/model.safetensors \
  --checkpoint-sha256 FULL_SHA256 --tokenizer /path/to/tokenizer.json \
  --tokenizer-sha256 FULL_TOKENIZER_SHA256 --per-family 16 --rank 32 \
  --threads 2 --max-rss-gib 8 --min-free-gib 2 --out runs/bpd-transfer/milestone.json
```

Use new output paths for 500M, 1B, 5B and 10B immutable milestones. Smaller pilot runs may expose model competence or leakage issues. Report all failures. A real runtime stopping implementation must compare matched quality and wall time with calibration-selected fixed depth. Native activation compression and causal restoration are future stages.
