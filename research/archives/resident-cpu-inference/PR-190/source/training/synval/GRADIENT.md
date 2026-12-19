# SYNVAL-06: gradient-based valuation of budget-neutral synthetic supervision

Public CPU development campaign, 2026-11-29. PyTorch 2.10.0+cpu, NumPy 2.3.5. Three calibration seeds (0–2) and four fresh assessment seeds (200–203). 51 calibration continuation rows and 64 assessment measurement rows (32 continuation branches with two marks each); 115/115 audited. Additional 33/33 smoke rows. No external model calls, GPU usage, production checkpoint changes or paid generation.

## Design

Reuse the exact SYNVAL-04 joint.py source (Git blob 5ffad0441f2bfff1e1ff7f16b3febe4397bb58d7), all 16 public procedural families, independent scalar/composition consistency checks, and the fixed disjoint train/screen/test skeleton partitions. Each family has four deterministic maps on seven states. The model is the shared 23,639-parameter GRU with symbolic causal prefix readout. All families occur in every training batch: eight examples per family, 128 examples overall. Intermediate targets are never fed back into the input. This is supervised symbolic state prediction, not autoregressive generation of natural-language reasoning traces.

The experiment uses a 480-batch endpoint-only pilot, followed by a fresh AdamW optimizer for each continuation (lr .003). For this CPU campaign, the finite calibration horizon is 60 batches and assessment continuations are 320 batches with measurements at 160 and 320. These are smaller budgets than SYNVAL-05 and the script's optional default settings; use explicit flags for reproduction. All compared continuations use paired example-stream and mask-RNG prefixes, same checkpoint, exact family exposure, and 2.5 labels per example. Soft routing assigns all three prefix labels to six of eight examples in each of eight selected families, two of eight in the others. Uniform assigns four of eight in each. Endpoints always supervised.

## Gradient estimator

Let g_i be the gradient of the mean verified prefix-label cross-entropy of family i on 128 training examples, sampled without replacement. Let h_j be the gradient of mean final-state cross-entropy on 256 length-eight screening examples from family j, also sampled without replacement. Samples use an independent seeded generator and no final-test labels. Every training example contributes three prefix targets to g_i; every screen example contributes one endpoint to h_j.

The budget-neutral direction is d_i = g_i − mean_{k != i} g_k, since an increase in family i must be financed by reducing other families' supervision. Define D_ij = d_i dot h_j. A small gradient-descent displacement −epsilon d_i predicts CE change −epsilon D_ij, so positive D predicts improvement in negative CE. This is a first-order Euclidean proxy for a relative update, not a literal multi-step AdamW prediction. Cosine normalizes by both gradient norms. Gradient norm refers to the uncentered training-prefix gradient g_i.

A separate numerical sanity check used calibration seed 0 after the 480-batch pilot, the same samples, and symmetric finite differences of the screen CE at theta ± .001 d_i for every i,j. Correlation of analytic dot entries and finite differences was .99999956; maximum absolute difference .000244. This checks the derivative and sign only, not the quality of the proxy after training.

Finite calibration control: 17 continuation branches per calibration seed, one uniform and one per recipient. Each probe raises the recipient quota from four to eight examples per step and rotates a one-example reduction across four donors, yielding an exactly balanced 15-step donor cycle. At 60 steps, 720 extra prefix labels for the recipient and 48 fewer for each of the other 15 families. The finite matrices are screen L8 accuracy difference and negative CE difference (probe minus uniform for accuracy; uniform minus probe for CE). Average across calibration seeds for the finite routing policy, selecting eight families by macro accuracy benefit. Assessment uses only frozen finite selection or the new checkpoint's own pilot diagnostics/gradients. All eight policies were defined in the script before the run:
- uniform, gap (largest L4 minus L8 accuracy gap), random soft;
- grad_macro (mean raw dot across evaluated families), grad_self (diagonal raw dot), grad_cosine (mean normalized alignment), grad_norm (largest prefix-gradient norm);
- finite (top eight mean macro finite accuracy improvements from the separate calibration seeds).

Policies are judged on final-test skeletons disjoint from the screening skeletons. All seeds reuse the same public task specifications and splits. This is an assessment on new model seeds, not an independent-family or cross-domain transfer evaluation.

## Does alignment predict measured learning gains?

Pearson correlations across 256 entries of each gradient matrix and the measured finite reallocation matrix, or across 16 row means/diagonal entries of the seed-averaged matrices. Positive is desirable. No scaling by learning rate is needed for these correlations.

| Estimator and target | Seed 0 matrix | Seed 1 matrix | Seed 2 matrix | Mean matrix | Row means | Diagonal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw dot → accuracy gain | -.1080 | -.2432 | .0121 | -.2145 | .1886 | -.1564 |
| Raw dot → negative CE gain | -.1890 | -.3785 | .1064 | -.2972 | .0933 | -.2421 |
| Cosine → accuracy gain | -.0360 | -.0218 | -.0992 | -.1318 | -.0026 | -.3879 |
| Cosine → negative CE gain | -.0435 | -.1371 | -.0212 | -.1575 | .0998 | -.3945 |

Pairwise flattened-matrix correlations across calibration seeds (0/1, 0/2, 1/2): raw dot -.0024, -.4501, .6686; measured accuracy .2969, .0382, .2444. The finite target itself is noisy. Dot correlations are weak or negative even for the CE quantity to which the local derivative applies. The 60-step AdamW contrast involves optimizer geometry, movement of gradients, minibatch and mask variation and higher-order effects; the experiment does not identify which factor explains the poor correlation. Neither dot nor cosine is a calibrated predictor in this setting.

## Fresh-seed policy assessment

Mean L8 final-state accuracy (%) and mean L8 endpoint cross-entropy (nats), macro over 16 families and four seeds. Assessment screen pilot L4 32.5544%, L8 27.9820% (screen metrics, not final-test metrics).

| Policy | L8 160 | CE 160 | L8 320 | CE 320 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 30.0546 | 1.64858 | 31.4131 | 1.63193 |
| Gap | 30.3432 | 1.64742 | 31.8438 | 1.62638 |
| Random | 29.8924 | 1.65459 | 31.5892 | 1.63485 |
| Gradient macro | 29.8331 | 1.65295 | 31.2744 | 1.63812 |
| Gradient self | 29.9186 | 1.64798 | 31.1925 | 1.63743 |
| Gradient cosine | 29.4948 | 1.65343 | 30.8332 | 1.64023 |
| Gradient norm | 30.3920 | 1.64729 | 31.7784 | 1.63712 |
| Finite | 29.6561 | 1.65014 | 31.2544 | 1.62866 |

Paired accuracy differences relative to uniform (pp), at 320, seed order 200/201/202/203:

| Policy | Seed 200 | Seed 201 | Seed 202 | Seed 203 |
| --- | ---: | ---: | ---: | ---: |
| Gap | +.4395 | +.1535 | +.5580 | +.5720 |
| Random | +.6383 | +.7638 | -.3069 | -.3906 |
| Gradient macro | +.2581 | -.2511 | +.1151 | -.6766 |
| Gradient self | +.5824 | -.6104 | +.0628 | -.9173 |
| Gradient cosine | -.7185 | -1.1161 | +.1918 | -.6766 |
| Gradient norm | +.2581 | +.5266 | +.2860 | +.3906 |
| Finite | +.3906 | +.1988 | -.2267 | -.9975 |

Gap (+.431 pp) and norm (+.365 pp) improve accuracy in all four paired seeds at 320. Norm worsens CE relative to uniform at 320; gap improves both. The four-seed paired design has limited inferential power, and absolute performance remains modest. The expensive finite router fails to improve mean accuracy here, despite improving CE. Earlier SYNVAL-05 used a different pilot and continuation budget and different assessment seeds; this is a boundary result, not an exact replication. Do not interpret norm success as establishing a token difficulty or intrinsic importance rule.

## Calibration cost

Given an existing pilot checkpoint, the gradient calculation processes 53,248 symbolic input tokens, 10,240 supervised targets and 32 backward calls per seed. The finite calibration uses 17×60=1,020 training steps/backward calls, 783,360 input symbols and 326,400 supervised targets per seed, before counting screen evaluation. This is about 14.71x as many input symbols and 31.88x as many backward calls. Different batch sizes and sequence lengths prevent interpreting these as FLOP or wall-time ratios. A new endpoint pilot costs 368,640 symbols/61,440 labels. Across three calibration seeds the finite branches and pilots cost 3,456,000 input symbols and 1,163,520 targets, excluding evaluation and the separate gradient calculation. The fitted finite router can be amortized across assessment checkpoints, whereas a checkpoint-specific gradient router must score the new checkpoint.

Every 320-batch continuation uses 40,960 examples, 245,760 input symbols and 102,400 targets. Gradient scoring is extra work; equal training budget does not imply equal end-to-end policy cost. Measured gradient calculation times (seconds) across the seven seeds: .1846, .2041, .2005, .1978, .1974, .2142, .2621. Calibration worker elapsed 11.397/11.918/11.521s; assessment 18.987/18.253/18.777/19.212s. Runs used at most four simultaneous one-thread workers. Times include per-worker data construction/evaluation and vary with hardware and scheduling. No GPU or paid API calls.

## Decision and next research gate

Keep uniform mixing as the reference, and soft gap as the inexpensive experimental candidate. Gradient norm merits testing on new procedural families because it improves accuracy cheaply in this suite, though it can favor large gradients from poorly learned or noisy tasks and did not improve CE at the final budget. Raw and normalized dot alignment do not justify replacing uniform or gap allocation.

Before generalizing, compare optimizer-aware and multi-checkpoint estimates against local and finite-step outcomes. For AdamW, estimate the actual relative preconditioned update vector or carry out a small matched one-step probe; compare 1/5/15/60-step gain prediction, using gradients from later checkpoints as well as the endpoint pilot. Estimate uncertainty over training batches, calibration seeds and whole independent families. Test cost-aware allocation against uniform from initialization. Actual autoregressive serialization, proof/game/research domain transfer, and preservation of natural-language competence remain necessary before any Aleph data-admission policy.

## Reproduction and audits

Run from the repository root with CPU PyTorch and NumPy:

```sh
for s in 0 1 2; do
  python training/synval/gradient.py calibrate --seed "$s" --warmup 480 --probe 60 > "/tmp/synval06-cal-$s.json"
done
python training/synval/gradient.py fit --reports /tmp/synval06-cal-{0,1,2}.json > /tmp/synval06-fit.json
for s in 200 201 202 203; do
  python training/synval/gradient.py assess --seed "$s" --warmup 480 --repair 320 --fitted /tmp/synval06-fit.json > "/tmp/synval06-assess-$s.json"
done
```

Run audits are built into the script: exact arm/mark coverage, context/label counts, per-family prefix quotas, score dimensions and finite metric ranges. All 115 rows passed. Local py_compile passed and an independent short smoke with seed 90 calibration / seed 91 assessment, warmup 4, probe 15, repair 4, train-n 8 and screen-n 8 passed 33 rows. Local executed gradient.py blob 84ba33057728c02490a88232b01ccbaac9966045 matches the GitHub blob. The recovered joint.py hash matches master. Raw generated runs and checkpoints are excluded from git. Prior hosted general and dedicated CPU CI both passed. New general pytest/Ruff not run locally; new hosted checks pending. The numeric derivative check was a separate local diagnostic, not integrated into the runner.

Limitations: small symbolic readout model, repeated public development families, only three calibration and four assessment seeds, one optimizer and probe horizon, sampled gradient noise, no hidden-family generalization, no natural-language tokens or real trace-generation costs, no statistically established transfer advantage. Do not use these proxy results as production data allocation or checkpoint reset instructions.
