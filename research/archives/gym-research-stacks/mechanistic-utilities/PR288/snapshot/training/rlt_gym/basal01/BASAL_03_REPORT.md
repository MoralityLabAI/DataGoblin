# BASAL-03: calibrated recovery pilot results

Protocol frozen at [70f52bb](https://github.com/MoralityLabAI/DataGoblin/blob/70f52bb310ceb8d1aceba8917c47eb8c802b1a95/training/rlt_gym/basal01/BASAL_03_PROTOCOL.md). Source core executed in CPU V8: 16 fits, 850 parameters each, 4,608 Adam updates per fit, 73,728 total. Four new fit seeds on a common split of 128/48/64 pair groups (256/96/128 binary words, respectively), disjoint across split. Test roots are shared across models; this is public development, not independent prospective confirmation.

Sampled central differences with fixed perturbation: worst absolute error 5.002e-11 (30 coordinates across clean/patched objectives). The generated patch is intentionally stop-gradient, so this checks the differentiated objective with patch held fixed. Training uses the same optimizer updates and six-step differentiated unroll per arm; B/C/D calculate an extra clean two-step prefix on perturbed episodes to generate the detached dose/direction. Actual total compute therefore differs. Corruption scheduling is Bernoulli rather than exactly 50%.

## Registered fixed relative-dose results

Counts pooled across four seeds, 512 evaluated patterns per arm per visit; model-level replication n=4.

| Arm | Clean exact | Target at visit 2 | Target at visit 4 | Random at visit 2 | Null at visit 2 | Gate both |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | 511 | 19 | 13 | 486 | 512 | baseline |
| B | 477 | 30 | 24 | 430 | 474 | fail |
| C | 362 | 107 | 107 | 301 | 351 | fail |
| D | 443 | 62 | 52 | 380 | 420 | fail |

At relative dose 0.5, B/C/D clean deltas versus A: -6.64, -29.10, -13.28 pp. Target gains at visit 2: +2.15, +17.19, +8.40 pp; visit 4: +2.15, +18.36, +7.62 pp. None passes both practical gates. C passes the perturbation gain floor at both visits but fails clean noninferiority. Do not select a winning recipe or retune on these public evaluation outcomes.

Per seed fixed dose, 128 patterns per cell (clean / targeted at visit 2 / targeted at visit 4):

| Seed | A | B | C | D |
| --- | --- | --- | --- | --- |
| 20261207 | 128/11/9 | 121/8/5 | 88/29/30 | 94/21/16 |
| 20261208 | 128/1/1 | 112/8/6 | 78/20/20 | 105/23/19 |
| 20261209 | 128/3/2 | 125/6/7 | 88/32/35 | 125/9/7 |
| 20261210 | 127/4/1 | 119/8/6 | 108/26/22 | 119/9/10 |

At the strong common dose, initial damage is nearly saturated: visit 2 A/B/C/D 511/510/495/505 out of 512. Selected-bit conditional recovery at visit 6: 19/511, 28/510, 144/495, 72/505. Sustained selected-bit recovery (every visit 6 through 10): 19/511, 27/510, 141/495, 71/505. This differs from whole-word exactness, and the conditional denominators differ across arms. No significance claim from these pooled counts.

## Dev-calibrated dose

All 32 arm/seed/visit calibrations select relative dose 0.25 from the registered grid. This is a coarse grid: evaluation damage rates range from 25.6% to 44.5%, so this is not exactly damage matched.

| Arm | Target exact, visit 2 | Target exact, visit 4 | Conditional selected-bit recovery, visit 2 | Sustained, visit 2 |
| --- | ---: | ---: | ---: | ---: |
| A | 395/512 | 383/512 | 64/131 | 63/131 |
| B | 378/512 | 374/512 | 91/165 | 89/165 |
| C | 299/512 | 292/512 | 130/214 | 128/214 |
| D | 353/512 | 364/512 | 115/190 | 115/190 |

The clean-only baseline retains the highest whole-word exactness at the milder dose, while C/D recover the attacked bit more frequently among their initially damaged cases. These conditional rates are selection-sensitive and are not causal comparisons across matched damage strata.

All run-specific nullspace readout checks passed at tolerance 1e-9. Largest observed immediate logit change across the fixed/calibrated summaries was 1.066e-14. Null directions are output-preserving at intervention, not guaranteed inert. Full per-root outcome rows, dose, visit, calibration grid and donor checks are emitted in the receipt.

## Information-theoretic boundary: reachable donor substitution

Let S be the complete recurrent state available to the continuation, U its permitted future inputs, Y the intended exact answer, and Q a perturbation channel. Any decoder operating only on (S',U), S'=Q(S), has exact accuracy at most

    E[max_y P(Y=y | S',U)].

For finite distributions this is immediate: conditional on (S',U), each possibly randomized decoder chooses a distribution over labels and its success is a convex combination of their conditional probabilities, hence at most the maximum. The Bayes decoder attains the bound with unlimited decision capacity. If two equiprobable distinct labels have the same (S',U), accuracy on that pair cannot exceed 1/2. This theorem uses the entire continuation-accessible state and future input; treating a residual stream alone as the whole state is invalid if the transformer can re-access a prefix, KV cache, external memory, or other side channel.

BASAL-03 deliberately replaces the complete toy hidden state with the reachable clean state for an input differing in the low bit and having the same observation jitter. It executes two identical deterministic continuations, one scored against the recipient target and one against the donor target. Fixed-dose evaluation reports zero output mismatches and zero joint exact successes across 16 fits x 2 visits x 128 cases = 4096 paired checks. Calibrated-mode receipt repeats the donor control (same initial state construction, no dose dependence); it is not an additional independent experiment. This is a constructed collision witness, not evidence of spontaneously created cognitive organization. A partial donor interpolation need not be an exact reachable state.

For recovery training, distinguish local damage with information still available from complete semantic state replacement. The latter cannot generally be repaired by more autonomous recurrence. A residual goal anchor, protected memory, parity syndrome, or access to the original observation can change the conditional distribution and the bound. Native RLT studies must inventory which state is accessible before interpreting a recovery failure.

## Next experiment proposal: BASAL-04 (not executed)

Use independent groups and training seeds. Compare the current autonomous architecture with a parameter-budgeted recurrent learner that receives a bounded read-only anchor each visit. Separate input reinjection, parity-only syndrome, and matched uninformative anchor controls; report side-channel capacity in bits. Include clean-only and mixed repair training, matched update budgets and a separately measured compute budget. Register intact-anchor vs erased-anchor, full donor replacement, partial donor interpolation, decoder-targeted and norm-matched random interventions. Evaluate both clean exactness and corruption recovery; score against the information ceiling induced by anchor and corruption, not just the unconstrained teacher. Quantify recurrence-dependent recovery against a compute-matched direct decoder that sees the same anchor.

This pilot does not justify an RLT training recipe. No transformer, GPU, external API, or sealed dataset used. Native BPD implementation and powered confirmation remain open.
