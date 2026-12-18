# LSA-WR-03: adaptive trace supervision

WR02's exploratory pilot found a dose-dependent early macro accuracy penalty from trace supervision and smaller average effects at 300 steps. This motivates a direct test of a time-dependent coefficient. WR02's two-panel confirmation remains independent; WR03 does not select settings from its unreported results.

## Local descent bound

Let f be the final-answer loss, t the trace loss, g = grad f, h = grad t, and d = g + lambda h. For an infinitesimal Euclidean SGD step along -d, the negative directional derivative of f is ||g||² + lambda <g,h>.

Choose lambda as the largest nonnegative value satisfying:

- lambda <= 1/4;
- lambda ||h|| <= (1/2)||g||;
- ||g||² + lambda <g,h> >= (9/10)||g||².

For nonzero g,h this gives min(1/4, ||g||/(2||h||), (1/10)||g||²/(-<g,h>)) when <g,h> < 0. Omit the third cap when the dot product is nonnegative. Use zero if either norm vanishes. This solves the scalar feasible-weight problem exactly (up to floating-point arithmetic). The norm cap also limits orthogonal auxiliary updates. It does not establish a finite-step decrease in f, an AdamW descent guarantee, or better generalization. AdamW momentum, diagonal preconditioning, weight decay and gradient clipping change the actual update.

## Registered comparison

Use the WR01 frozen candidate architectures for belief and Horn, identical initial weights and ordered batches, a uniform family mixture, and four arms:

| Arm | Trace coefficient |
|---|---|
| terminal | 0 |
| fixed | 1/4 |
| delayed | 0 through step 100, then 1/4 |
| budgeted | local bound above |

All arms calculate both gradients on a common forward graph, even controls, to isolate the effect of the rule. Record nominal/effective weights, conflict rates, below-bound counts, raw directional derivative fraction, forward/gradient visit accounting, and elapsed time including prior evaluations. This is matched algorithmic overhead for the experiment, not a production throughput benchmark. The auxiliary gradient and raw dot-product measurement cost extra compared with ordinary single-loss training.

Smoke: one seed, two updates, both families, eight real CPU models. Pilot: four fresh model seeds (557,563,577,587), one new data panel, 100 and 300 updates, 32 models. The pilot panel excludes reconstructed WR01 training/dev/OOD roots, actor probes, all eight WR02 pilot panels and both registered confirmation panels. Data generator is unchanged; exact root exclusion does not establish structural novelty. Report each seed's paired macro and target OOD effect, including budgeted vs delayed and fixed. Test whether the budgeted arm reduces conflict-related degradation at 100 steps without sacrificing later accuracy, and whether it improves beyond the simpler delayed arm. Do not tune thresholds on this panel or claim confirmation from four seeds.

## Run

    python -m pytest tests/test_lsa_wr03.py -q
    python -m datagoblin.training_gym.lsa_wr03 --family belief --profile pilot --out runs/lsa_wr03/belief
    python -m datagoblin.training_gym.lsa_wr03 --family horn --profile pilot --out runs/lsa_wr03/horn

Use CPU PyTorch and an external process-tree time/RAM cap. Only the smoke workflow is automatic; the pilot requires a separate execution decision. No paid API calls, no live Aleph changes, no student labels derived from actor outputs, no corpus admission. Research-only receipts include evaluator root predictions and should remain separate from any training export. Native identities are checked against WR01 frozen hashes without rerunning the upstream parser.
