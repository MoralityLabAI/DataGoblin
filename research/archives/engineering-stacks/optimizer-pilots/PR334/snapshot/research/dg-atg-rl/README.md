# DG-ATG-RL-01: spectral damping and trajectory width

Status: CPU exploratory pilot; no promotion to model training. 2026-12-13.
Base: 515dc9aa4b070d53f2f0b270f1ddb2de2eb921a2.

## Mathematical scope

OpenAI's November 24 tensor-geometry release assigns a normalized Gaussian mean width to shared-index sites. The December 12 release develops arithmetic tensor geometry and claims Schanuel's conjecture. Sources:
- https://github.com/openai/math/blob/main/history.md#december-12-2026
- https://mathcommunity.github.io/oai-math-revised/papers/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/
- https://github.com/openai/math/blob/main/preprints/Schanuels-conjecture-December-11-2026/README.md
- Related polar-update geometry: https://arxiv.org/abs/2606.08388

The optimizer adaptations below are independent elementary constructions inspired by the geometry. No learning guarantee follows from the number-theory manuscripts. The Schanuel/exponential-theory synthesis experiment remains open. We did not independently check the new proof.

### Spectral uncertainty

For an estimated ascent gradient M, uncertainty E with operator norm at most epsilon, and an update D with operator norm at most one, the worst-case linear gain is

    min_E <M+E,D> = <M,D> - epsilon * nuclear_norm(D).

By singular-value duality and von Neumann's trace inequality, the optimum is sum_i max(sigma_i(M)-epsilon,0). An optimizer is U diag(1[sigma_i>epsilon]) V^T. At a tie any singular multiplier in [0,1] is optimal. This is a conditional deterministic robust objective; the radius needs independent statistical calibration.

The smooth alternative is D = M (M^T M + epsilon^2 I)^(-1/2), equivalent to the upper block of the polar factor of the vertically stacked matrix [M; epsilon I]. Frobenius scaling puts its singular values in (0,1]; the cubic Newton-Schulz map s -> (3s-s^3)/2 converges to one. For GPU work, use the smaller Gram side and avoid explicit stacking if useful. The smooth map is not the hard minimax optimizer.

Two independent Gaussian observations A and B estimate M=(A+B)/2 and epsilon=||A-B||_op/2. Even in this idealized setting, the estimation error and the difference have the same distribution: this radius offers roughly 50% coverage, not a high-confidence bound.

### Width trust regions

Given a candidate D and a fixed state batch, let v_k be a whitened logit Jacobian-vector product. For actual depth responses, v_k uses the probabilities at that depth; for occurrence responses, each cumulative injection is propagated to the final logits and whitened under the final policy. These are distinct constructions.

For the finite set S={0,v_1,...,v_K}, define W(S)=sqrt(2*pi) E max_{v in S} <g,v> with standard Gaussian g. W is homogeneous and subadditive. Diameter <= W <= minimum spanning tree length: for every g the projected range is bounded by the sum of absolute projected edge lengths of any spanning tree, and taking the normalized Gaussian expectation gives the bound. For three sites (including zero), W=(||a||+||b||+||b-a||)/2 exactly. The small-step KL approximation at each measured policy is alpha^2 ||v_k||^2/2. A width cap is thus a local constraint, not an exact finite-step KL certificate. The actual KL check is essential. For large K a Gram matrix permits Gaussian projection sampling in at most K dimensions; compare against diameter and exact prefix KL. For affine logits the KL is convex in the step, with second derivative equal to the tilted variance. For nonlinear policies bisection retains a verified feasible endpoint, with no global maximality claim.

For an independent finite-step certificate in affine logits, Hoeffding's lemma gives KL(p||q_alpha) <= alpha^2 (max d-min d)^2/8. Schanuel is unnecessary for these bounds. Real exponential-field decidability, conditional on the relevant theorem, would permit offline existence checks for finite definable policy/update templates with quantifiers; it does not supply an efficient solver.

## Reproduce

Python 3.13.5, NumPy 2.3.5, CPU; no checkpoints, downloads, credentials or hidden roots.
From this directory:

    OPENBLAS_NUM_THREADS=1 python pilot.py
    OPENBLAS_NUM_THREADS=1 python recurrent.py
    python -m pytest -q pilot.py recurrent.py

Local result: 2 test functions passed (including 30 robust-objective identities, damped polar, width, affine KL and finite-difference gradient/JVP comparisons). Every accepted nonlinear step also checked its final-depth KL; the prefix-KL arm checked its prefix constraint. Full repository pytest and Ruff were unavailable: container DNS failed for github.com and Ruff was not installed. The isolated scripts were executed, and their Git blob hashes were checked on upload. No generated runs are tracked under the repository rules.

## ATG-01/02: synthetic noisy matrix results

128 public roots reused across six rank/noise cells, n=32. Ground-truth singular values geometrically spaced from 1 to 0.1; independent isotropic Gaussian observation errors. Entries are mean true linear ascent divided by the corresponding norm-budget optimum. Order: full exact polar, hard threshold, smooth damping, raw gradient. Equal Frobenius budget:

| Rank | Noise | Polar | Hard | Smooth | Raw |
|---:|---:|---:|---:|---:|---:|
|4|0.05|0.2765|0.7693|0.5341|0.9847|
|4|0.25|0.2498|0.7779|0.4667|0.7497|
|4|0.75|0.1893|0.5626|0.2980|0.3546|
|32|0.05|0.8339|0.8339|0.8536|0.9972|
|32|0.25|0.7830|0.8452|0.8852|0.9369|
|32|0.75|0.5408|0.5057|0.6503|0.6651|

At equal operator-norm budget, polar has the best observed mean true gain in every cell (ties hard at rank 32/noise 0.05). Hard threshold is worse at full rank/high noise under both budgets. Smooth wins every paired Frobenius comparison against polar across these cells, but raw beats smooth in five of six cell means. The split radius covers true noise in 45.3% (rank 4) and 53.1% (rank 32) of roots. This is an uncalibrated heuristic, not a confidence certificate.

Five Newton-Schulz iterations give 7.8%-40.6% mean relative Frobenius error across cells. Ten iterations: worst cell mean 0.0513%; twenty iterations: near FP64 precision. This validates the mathematical approximation, without a GPU speed claim. Explicit augmentation consumes extra memory and is only a reference implementation.

## ATG-03/04A: constructed cancellation test

256 public roots, eight actions, two affine logit injections chosen to cancel, target final KL 0.01. Extrapolate the second injection by 20% as a stress condition. The final-only rule checks the final logits, the diameter/width arms also use Fisher-coordinate caps, and prefix KL checks the final and first injection separately. No stress direction is used in selection.

| Rule | Mean reward gain | Prefix KL > 0.01 | Extrapolation KL > 0.01 |
|---|---:|---:|---:|
|Final KL|0.12505|100%|92.97%|
|Diameter|0.03508|18.75%|0%|
|Width|0.03164|0%|0%|
|Exact prefix KL|0.03775|0%|1.17%|

Width reduces the step and the reward gain. The setup deliberately creates cancellation; it cannot estimate real-world frequency. Equal-step/return controls are necessary to claim a width-specific advantage.

## ATG-04B: nonlinear shared-matrix contextual bandit

12 paired public roots (100-111), 16 hidden units, 256 trainable recurrent weights, frozen 6-action readout. Train depth 3 for 80 steps with 64 fixed training contexts, four sampled actions per context per step (two groups), binary reward for matching a synthetic teacher's depth-3 argmax. Test on 64 separate contexts per root at depths 2/3/4/6 against the same depth-3 teacher labels. All arms share the initial matrices and rollout uniforms. Different policies can produce different sampled actions. No momentum, AdamW or production Muon kernel; exact polar is a reference direction. Operator-normalize directions, cap alpha at 0.5, verify average final KL <= 0.003. Exact prefix-KL control verifies all observed depths. The width cap uses local linearizations. All arms evaluate JVPs in this implementation, so timings cannot measure marginal width cost. No hyperparameter sweep or independent confirmatory roots.

Mean held-out probability of rewarded action, in percent; final column is percentage of training steps exceeding the prefix KL target:

| Rule | K=2 | K=3 | K=4 | K=6 | Prefix violations |
|---|---:|---:|---:|---:|---:|
|Polar + final KL|38.62|39.19|37.46|35.08|8.85|
|Raw + final KL|40.40|41.45|40.46|38.60|3.65|
|Damped + final KL|39.61|40.13|39.59|37.13|9.27|
|Polar half step|38.57|39.58|39.19|37.10|0.00|
|Polar diameter|38.53|38.96|37.66|35.28|1.04|
|Polar depth width|38.32|39.40|37.77|35.75|0.00|
|Polar occurrence width|38.69|38.66|37.11|35.23|2.71|
|Polar exact prefix KL|38.42|39.22|37.40|35.17|0.00|

Raw is best on all held-out depths in this pilot, winning 10/12 roots at trained depth and 11/12 at depth 6 against polar. Smooth damping wins 8/12 and 10/12, respectively. Depth width has zero observed prefix violations, but the half-step control also has zero and beats it at depth 6; exact prefix KL uses a larger average final KL (0.00294 vs width 0.00181). Occurrence width does not reliably protect actual prefix policies. The observed improvement is not evidence of width-specific learning gains or calibrated robustness. These are public exploratory roots; no statistical promotion.

## Next gate: DG-ATG-RL-02

Prepare a bounded, offline 5-20M shared-core TRM or tiny recurrent policy qualification. Use the GDK hill-climb recipe and ledger when modifying DataGoblin lanes, following AGENTS.md. Keep separate from active pretraining runs. First reproduce both scripts, then preregister fresh disjoint roots and budget. Compare AdamW, raw/natural-policy baselines, vanilla Muon and the existing prime variant where available, hard and damped spectral rules, diameter, depth-width, occurrence-width and exact-prefix controls. Compare at matched sampled tokens and actual KL, including a matched-small-step control and equal wall-time reporting; do not promote on a single noisy rank regime. Fit uncertainty on independent rollout groups and audit coverage against independent higher-sample gradient estimates, including correlated/heavy-tailed noise. Check FP32/BF16 numerical parity and benchmark 5/10/20-step polynomial kernels versus SVD with memory and time. Transfer across unseen loop depths and contexts, and report reward, variance, KL violations, optimizer overhead and measured energy if instrumentation exists. Predeclare a meaningful effect and uncertainty interval before confirmatory roots. If simple baselines dominate, report negative results and stop. No downloads or job launches without the operator resource cap and authorization.

Future Schanuel-specific work: synthesize small optimizer polynomials with interval and real-algebraic certificates, then extend to finite softmax policy constraints if a practical exponential decision backend is available. No proof-enumeration solver or arithmetic tensor spectral-price allocation has been implemented here.
