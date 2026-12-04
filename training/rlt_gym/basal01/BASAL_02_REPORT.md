# BASAL-02: learned recurrence and latent damage

## Evidence scope and configuration

Exploratory public development, executed in V8 on CPU. Twelve independently fitted toy tied tanh RNNs (four arms per three paired initialization/data seeds). No transformer checkpoints, API inference, or BPD component decomposition. The network receives the noisy eight-bit input only in its encoder; every subsequent visit shares a 16x16 recurrent matrix. The eight-bit binary target is the underlying clean pattern. 552 learned parameters. Six visits during training, a patch immediately after visit two, and evaluation through visit ten. 160 distinct target words train, 32 reserved dev (unused), 64 public eval per seed, disjoint within seed. The same words can recur across seeds. Input jitter is uniform in [-0.2,0.2]. Adam at 0.003, 18 epochs, 2,880 online updates per run, total 34,560. Initial weights and data order match within seed. All arms use six recurrent visits per update; intermediate losses require additional readouts, so total FLOPs and target exposures are not identical.

| Arm | Perturbation during training | Loss |
| --- | --- | --- |
| A | None | Terminal binary cross entropy |
| B | None | 0.5 terminal, 0.5 spread over visits 1-5 |
| C | Random normalized cube direction, L2=2.5, after visit 2 | Terminal |
| D | Same as C | Same as B |

The training corruption is random direction noise at every update in C/D, not a mixture of clean and corrupted episodes or oracle repair trajectories. This is a deliberately simple perturbation-exposure test. The directions are normalized uniform-cube draws, not uniform on the sphere. No tuning on the reserved dev set took place. Treat the choices as exploratory.

At evaluation, use the same held-out word, jitter and selected bit across arms within seed. Compare clean, equal-L2 random, target direction opposing the sign of the current selected-bit readout, and a random direction projected into the full decoder row-space nullspace. The last control preserves every immediate logit to tolerance 1e-9 but may have a delayed effect, so it is a readout-preserving comparison, not a guaranteed causally inert sham. Patches may put state outside the native tanh range; no manifold-membership claim. Target strength is matched in L2, not in margin units or immediate accuracy across arms.

## Public results

Source core executed in V8; maximum central finite-difference gradient error 2.17e-10 across 30 checks covering the encoder, recurrent weights, decoder and biases, including a perturbed/intermediate objective. These are sampled checks. Full hosted replay pending when written.

| Arm | Clean exact at visit 6 | Target exact | Random exact | Readout-null exact | Clean exact at visit 10 | Initially damaged selected bits | Recovered at visit 6 | Recovered at visit 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 161/192 | 13/192 | 71/192 | 124/192 | 45/192 | 156 | 20/156 | 45/156 |
| B | 183/192 | 4/192 | 129/192 | 178/192 | 179/192 | 191 | 3/191 | 9/191 |
| C | 19/192 | 9/192 | 17/192 | 17/192 | 14/192 | 152 | 41/152 | 46/152 |
| D | 106/192 | 9/192 | 85/192 | 107/192 | 103/192 | 179 | 8/179 | 10/179 |

Recovery is conditional on a correct clean selected-bit readout at the patch visit and an incorrect immediate target-patched selected-bit readout. Denominators differ across arms. It is endpoint correctness, not permanent recovery; at later visits the corresponding clean trajectory may also fail. The unconditioned exact-task metric avoids selecting on immediate damage. Other interventions use the same target-damaged cohort when reporting conditional selected-bit correctness; those numbers are not recovery rates for those other interventions.

Per-seed exact-task counts at visit 6 (64 public patterns per seed):

| Seed | A clean/target | B clean/target | C clean/target | D clean/target |
| --- | --- | --- | --- | --- |
| 20261204 | 58/2 | 64/0 | 6/2 | 39/2 |
| 20261205 | 39/3 | 55/4 | 5/3 | 20/3 |
| 20261206 | 64/8 | 64/0 | 8/4 | 47/4 |

No formal statistical significance claim: three paired training seeds, repeated pattern universe across seeds. Avoid treating bits, visits or pooled patterns as independent model fits.

## Interpretation

Intermediate supervision improves clean exact accuracy and stability at extrapolated depth in this experiment. It also makes the specific readout-aligned corruption particularly damaging. At the trained depth, A's selected-bit accuracy recovers for 20/156 initially damaged cases even without perturbation exposure; whole-task recovery is poor, and longer rollout harms clean performance. C shows a larger conditional selected-bit recovery rate with much worse clean accuracy, so it is not a successful robustness recipe. B's immediate-logit-null perturbation is comparatively benign at visit six (5/192 exact-task difference from clean); A has a 37/192 difference. That motivates testing whether trajectory supervision suppresses task-relevant delayed-visible directions, but does not establish a causal dark fiber mechanism. No claim about consciousness, intrinsic goals, or general intelligence.

## Reproduce

    node training/rlt_gym/basal01/basal02.mjs --check > basal02.json

The runner emits per-seed split IDs, losses, aggregate curves, patch norm and protected readout invariants, and gradient-check error. Replay checks exact equality within a runtime. Host CI is configured to retain the JSON. No raw weights or per-example intervention outcomes are exported in this first version.

## BASAL-03 preregistration proposal

Use fresh seed sets and a larger procedural task universe; freeze before training. Include zero-dose baseline, calibrated doses (fraction of clean state norm and matched immediate-damage levels), mixed clean/corrupted training, held-out patch directions and visits, and explicit reachable-donor recovery targets. Compare at matched optimizer updates and separately at matched measured CPU/label budgets. Use a clean accuracy noninferiority gate before claiming repair improvement; register a 5 pp maximum clean degradation and 10 pp minimum improvement in whole-task perturbed accuracy as pilot design targets, then power by independently trained seed, not by bit. Report paired per-root outcomes, clean-conditioned endpoint and sustained recovery, readout gaps across all visits, and uncertainty. Add a compute-matched nonrecurrent baseline and native BPD writer/reader interventions only after this qualification. Keep ARG-03-N sealed.

A useful mathematical objective for the next experiment is clean risk plus a recovery-risk term on a bounded perturbation distribution, with the perturbation scale selected on dev only. A local finite-horizon Jacobian may identify directions that decay while preserving task-relevant separation, but the actual finite intervention and task outcomes remain the evidence gate.
