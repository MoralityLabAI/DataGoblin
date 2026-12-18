# LSA-WR-02: trace supervision and forecast calibration

Stacked on LSA-WR-01 (716d281b). Research-only, CPU-only, zero GPU allocation. No automatic provider calls, no live Aleph mutation, no actor-derived student labels. Prior work used two model seeds and changing data seeds/recipes; its Round 2 effects cannot identify the causal effect of trace weight.

## Registered protocol

Use the Round 1 candidate architecture and matched baseline for each target family. Same model initialization, data order, optimizer, steps, mixture (uniform), loss attachment sites, and final labels across the five trace conditions within each architecture. All eight family architectures are supported. Prioritize horn, belief, modular and retention; add pointer, xor, dag_peak and revocation before claiming generality. Retention and DAG have no own trace labels, so effects on those families are transfer effects.

| Condition | Weight | Auxiliary labels |
|---|---:|---|
| T0 | 0 | None |
| T25 | 1/4 | Exact algorithm traces |
| T50 | 1/2 | Exact algorithm traces |
| T100 | 1 | Exact algorithm traces |
| S25 | 1/4 | Within-family/depth/trace-length rotated donors |

S25 preserves trace label marginals at each site in the dataset. Some donors have identical traces; report actual corruption. It is an imperfect control for auxiliary loss gradient scale, and matching marginal distributions does not imply matched gradient norms. T25 vs S25 measures the effect of changing label correspondence, not proof of a specific circuit. T25 vs T0 measures adding the true loss. Gradient cosine between terminal and unit-weight trace gradients is a local diagnostic, not a mechanistic causal identification. Report each paired seed, macro and target-family OOD effects, and costs. A single panel controls test-root variation but cannot estimate data-panel variance.

| Profile | Seeds | Updates measured | Models per architecture family |
|---|---:|---|---:|
| smoke | 1 | 2 | 10 |
| pilot | 4 | 100, 300 | 40 |
| confirm | 8 fresh | 100, 300, 1000 | 80 |

Pilot and confirmation exclude exact roots from all sixteen WR01 training/dev/OOD panels and all archived actor probe IDs. Historical split digests are reconstructed and verified. A bounded rejection sampler draws fresh balanced roots. Confirmation additionally excludes the supplied matching pilot host. The generator is unchanged, so this is fresh-root depth OOD, not sealed unseen-family transfer. Each confirmation must be registered before outcome inspection. Model-seed uncertainty and data-panel uncertainty remain separate.

Native LSA identity may be rechecked with --lsa-root pointing at a trusted checkout containing the WR01 pin. Otherwise check the full architecture hash against the prior frozen native identity, explicitly recording that the native proof was not rerun.

## Actor prompt

Send only request.json and any approved public, research-only aggregate context (no host rows, raw gold, or confirmation outcomes). Require a single JSON object with the exact key sets:

- distributions: every forecast_keys entry maps to ten probabilities summing to one, for the OOD accuracy bins in request.json. Predict variation across model seeds; the metric is macro or named target family.
- benefit_probability: every pair_keys entry maps to the probability that this condition strictly exceeds T0 for the same architecture and seed; ties count as false.
- mechanism: scientific explanation of the schedule, hypothesized role of intermediate representations, expected learning curves and uncertainty, and why each intervention should affect performance.
- falsifier: specific predictions whose failure would cause revision, including a feasible intervention on a recurrent workspace or a trace loss site.

Proposals are strictly data; no executable model-authored code. Freeze the complete returned forecast before launching training. Keep full provider-returned response and paid ledger separately under the WR01 custody policy. No teacher output is eligible for pretraining under this campaign.

Score the forecast with normalized ranked probability score across ordered accuracy bins, and Brier score for the paired benefit event. Lower is better. Uniform bins and a 0.5 benefit probability are plumbing references. The historical persistence reference now matches exact architecture hashes and uses only completed 100-step AB/BB uniform-recipe cells from WR01, with 0.5 pseudo-count per accuracy bin. It repeats that distribution at later steps and all trace weights; the confounded prior results cannot identify a causal trace effect. Its paired-benefit probability remains 0.5. Report scores against both references. A seed bootstrap interval is descriptive only at four/eight seeds. Preserve all forecast misses.

## CPU commands

From the repository root, install editable package and CPU PyTorch:

    python -m pip install -e '.[dev]'
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pytest tests/test_lsa_wr02.py -q

Set a process-tree RAM/time cap externally. The runner writes receipts at each checkpoint; a killed process has incomplete receipts, not a completed campaign. Do not resume into the same output directory.

    python -m datagoblin.training_gym.lsa_wr02 prepare --family horn --profile pilot --data-seed 260201 --out runs/lsa_wr02/horn
    # Submit only request.json to the approved actor harness, with a separate spending approval.
    python -m datagoblin.training_gym.lsa_wr02 freeze --request runs/lsa_wr02/horn/request.json --forecast runs/lsa_wr02/horn/forecast.json --out runs/lsa_wr02/horn/frozen.json
    python -m datagoblin.training_gym.lsa_wr02 run --request runs/lsa_wr02/horn/request.json --host runs/lsa_wr02/horn/host.json --frozen runs/lsa_wr02/horn/frozen.json --out runs/lsa_wr02/horn/results

The eight-family historical pilot runs in the separate [CI workflow](../../.github/workflows/lsa-wr02-pilot.yml), using fresh model seeds 181, 199, 223 and 251, registered generator seeds 260201–260208, and 40 models per family. The pilot freezes the reference with --historical in place of --forecast. No external model call is made. Retain pilot outcomes as public feedback for subsequent actor forecasts and keep confirmation fresh. Do not upload host.json as a CI artifact; reproduce it from the registered data seed for confirmation and keep it host-side.

For confirmation use --profile confirm, a new registered seed, --prior-host pointing to the pilot host, and a fresh output directory. Freeze a new forecast with pilot aggregates only. For smoke use --profile smoke and omit --forecast; the mock reference is restricted to smoke.

## Corpus

The 20M unique-token target remains a plan: 5M formal LSA work problems, 4M independent executable recipes, 4M machine-derived experiment records, 3M independent revision problems, 2M mechanistic intervention problems, and 2M failed-hypothesis/calibration problems. Require independent authorship or permission, exact verifier lineage, tokenizer-measured unique tokens, root-disjoint heldouts, and explicit corpus admission before training. WR02 receipts are research-only and require separate lineage review before any independently derived corpus record can be admitted. No automatic export of teacher prose or actor forecasts.

## Promotion

Pre-register an effect threshold and multiple-comparison policy before confirmation. Require paired seed intervals, true-vs-shuffled and true-vs-zero comparisons, replication on another data panel, and cost reporting before any recommendation for Baby Goblin. Negative or null effects are useful research outcomes. This finite classifier is not a native language-model transfer result.
