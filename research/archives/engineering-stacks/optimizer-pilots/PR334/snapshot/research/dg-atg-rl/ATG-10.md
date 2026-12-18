# ATG-10: matrix-free and activation-span Tensor Trust

2026-12-13. Verdict: MATRIX_FREE_REFERENCE_PASS; EXACT_SPAN_REDUCTION_PASS; LEARNING_UNQUALIFIED; KEEP_INCUMBENT.
Continuation of 648e7034bb4bc95f18dcd9a6bfbe404d39637248. AGENTS.md read. Standalone deterministic public synthetic CPU experiments; no training-lane or checkpoint change, accelerator allocation, or generated runs committed.

## A. Matrix-free dual

Retain the ATG-05 local surrogate

    F(D) = <M,D> - eps ||D||_* - mu ||D||_F^2/2 - lam/2 sum_j ||L_j D||_2,
    ||D||op <= 1, eps,lam>=0, mu>0,

where L=(A,B,B-A) are the two Fisher-whitened depth JVPs and their difference. This is the exact triangle mean width of {0,AD,BD}, not the general K-site Gaussian width. The difference presupposes an aligned set of output/context coordinates. A local logit displacement is not an exact finite-step KL constraint.

The dual minimizes phi(M-L^T y) over ||y_j||_2<=lam/2, with phi the strongly regularized spectral-prox value from ATG-05. For the exact singular-value prox D_y, the gradient is -L D_y. The gap at a feasible dual y and its prox is (lam/2) sum ||L_j D_y|| - <y,L D_y>. Any best primal lower bound and best dual upper bound bound the optimum; they need not be from the same iterate. Since F is mu-strongly concave on its convex feasible set, gap g also implies ||D-D*||_F <= sqrt(2g/mu) for the returned feasible primal direction. This is an exact-real statement; the implementation checks numerical FP64 bounds and uses a small backtracking slack and a nonnegative displayed gap, not interval-certified arithmetic.

For h_k=tanh(x+h_(k-1)W), h_0=0, frozen readout R, only the second and third occurrences contribute to derivatives:
    U=(h_1 D) .* (1-h_2^2)
    V=(U W + h_2 D) .* (1-h_3^2).
Whiten U R and V R using their respective old categorical policies and the square root of the context-count normalization. Their adjoints are ordinary reverse-mode products; see matrix_free.py. No explicit parameter-by-logit Jacobian is constructed. Matrix-free storage retains activations, weights, directions and response arrays, rather than a 3*n*actions by d^2 dense edge map. This toy implementation still stores full d-by-d matrices and uses exact SVDs, including SVD-based uncertainty and step norm estimates. It is not a large-model kernel.

Use four matrix-free power iterations for a scale heuristic, projected dual gradient with backtracking majorization, optional projected warm start, and a hard iteration budget. Power iteration is not a certified upper norm bound; the line-search and feasible dual/primal values provide the check. The solver keeps the best feasible primal direction and best upper value across evaluated candidates.

Six public adjoint/finite-difference fixtures and six small dense-vs-matrix-free solves passed (two pytest functions), including objective and direction-gap checks.

### Dense vs matrix-free benchmark

One public root, 32 contexts, 6 actions, fixed same solver and budget (32 accepted iterations), median of five calls per method, one BLAS thread. Dense map construction timed once; it uses an explicit identity basis and is a reference, not an optimized dense implementation. Both solvers receive the same precomputed heuristic scale. No timing of model rollout or optimizer state here.

| Hidden width | Dense map build ms | Dense solve ms | Matrix-free solve ms | Dense map MiB |
|---:|---:|---:|---:|---:|
|8|6.68|0.709|1.313|0.28125|
|16|22.26|1.237|3.681|1.125|
|32|102.18|7.044|4.577|4.5|
|64|650.21|81.640|40.356|18|

All four paired outputs agreed to relative Frobenius error <=2.10e-15. All relative gaps <=9.00e-7 (normalized by unpenalized prox value). At width 64, solve-only ratio about 2.02x; including the reference dense build, about 18.1x. The dense byte column counts the explicit edge matrix alone; not measured peak RAM. The fixed timing order, single fixture and small shapes preclude a general speed claim.

## B. Bounded-step recurrent RL experiment

12 new public exploratory roots 1000-1011, each a 16-unit recurrent tanh network with 256 trainable shared weights, 6 actions, 32 fixed training and 32 disjoint held-out contexts, 60 updates, four sampled actions per context per update in two groups. Binary reward for matching a synthetic teacher depth-3 argmax. Evaluate expected reward at depths 2/3/4/6 against depth-3 teacher labels. Same initial weights and sampled uniforms across arms; actual actions and trajectories diverge. No momentum, AdamW, full language model, independent confirmation, or tuned production baseline. All arms operator-normalize nonzero directions before stepping, so the dual certificate refers to the original surrogate direction, not the rescaled accepted update.

All six arms verify average KL<=0.003 at depths 2 and 3 after each proposed step; step cap 0.5, feasible-endpoint bisection, actual endpoint check. Depth 1 is independent of W. KL is numerically computed, not an interval certificate. The bisection does not claim global optimality in the nonlinear model. The split-gradient eps=0.25 ||a-b||op is uncalibrated, mu=0.5 ||M||op (floor 1e-12), lam=0.25 ||M||F / estimated ||L||op. The scale estimate uses M as its initial vector. These are author-chosen exploratory settings. No tuning or holdout selection. All arms use equal sample counts, not exactly matched realized KL or wall time.

Mean held-out probability of reward (%), time per root in seconds:

| Arm | K=2 | K=3 | K=4 | K=6 | Time |
|---|---:|---:|---:|---:|---:|
| Raw + prefix KL |39.18|39.35|36.80|34.71|0.145|
| Spectral prox + prefix KL |39.84|39.68|37.61|36.40|0.160|
| Cold 1 dual step + prefix KL |40.06|39.94|38.21|36.93|0.258|
| Warm 1 dual step + prefix KL |39.99|39.94|38.30|36.88|0.253|
| Warm 8 dual steps + prefix KL |39.96|39.83|37.93|36.68|0.333|
| Warm 64 dual steps + prefix KL |39.96|39.83|37.93|36.68|0.386|

All 4320 updates passed endpoint KL checks. Cold1 at K=6 is +2.23 pp vs raw (11/12 paired wins, paired SE 0.95 pp); +0.53 pp vs prox, with no separate confirmation. Warm1 at K=6 is +2.18 pp vs raw (10/12 wins, paired SE 0.78 pp). Warm64 at K=3 is +0.48 pp vs raw (8/12 wins, paired SE 0.68 pp). These public small-sample effects cannot establish a reward-per-compute gain. Cold1 takes ~1.78x raw wall time; warm64 ~2.66x. Actual mean KL at depth3: raw 0.002734, prox 0.002804, cold1 0.002656, warm1 0.002691, warm64 0.002661.

| Arm | Mean relative surrogate gap | Max relative surrogate gap | Mean solver SVD calls |
|---|---:|---:|---:|
|Cold1|0.02392|0.21549|3.000|
|Warm1|0.05208|0.27623|3.000|
|Warm8|2.980e-7|3.198e-6|7.653|
|Warm64|2.584e-7|8.929e-7|7.656|

Relative gap normalized by unpenalized prox value with floor 1e-12. Solver SVD calls exclude separate norm/uncertainty estimates. Warm1 has worse mean gap than cold1; warm starting across noisy policy steps is not automatically useful. Larger dual budgets do not improve observed reward here. Retain cold1 as a cheap candidate only, and prox as a strong simple baseline. Keep the converged solver as a reference, not a training recommendation.

## C. Exact activation-span reduction and a projection-loss bound

Let P=QQ^T be an orthogonal projector on the input-activation span of the shared matrix. In the toy network Q spans columns of [h_1^T,h_2^T]. For this fixed batch, L(D)=L(PD) because every explicit weight perturbation enters through h_j D. Ordinary gradients on the same batch satisfy M=PM. The relation also follows from range(L^T) being inside the subspace. If eps>=0, orthogonal projection is a contraction for the nuclear and operator norms. The Frobenius penalty decreases by mu||D-PD||F^2/2. Thus with M=PM, F(PD)>=F(D), and strict concavity gives D*=PD*. The complete problem reduces exactly to Z=Q^T D in r-by-d coordinates, with unchanged spectral prox, dual and width objective. Q has orthonormal columns, so lifting QZ preserves singular values. Rank cap r<=min(d,2n) in this particular two-active-occurrence network. Compute a thin QR once per batch, use h_j Q in both JVP and VJP, then lift the final direction only.

For arbitrary momentum M, let R=(I-P)M. Even when M has a component outside the activation span, the full objective optimum obeys

    F_full* - F_restricted* <= ||R||F^2/(2 mu).

Proof: F(D)-F(PD) <= <R,(I-P)D> - mu|| (I-P)D ||F^2/2, since the width is invariant and the nuclear term can only decrease upon projection. Complete the square. Thus any restricted primal-dual gap g_r lifts to a full gap bound g_r + ||R||F^2/(2mu). The same strong-concavity direction-error inequality applies with this enlarged gap. This gives an exact-real rejection rule for compression and an explicit way to account for momentum outside the current batch span. It does not bound the change in held-out reward or real-arithmetic rounding effects. It is unnecessary to drop live optimizer momentum to use the inequality; retain it, measure the residual, and reject or expand the span when the bound is too loose.

The same derivation applies blockwise to a linear weight used at multiple sites, if every relevant perturbation is through the spanned activations and the objective/constraints respect the projection; it does not automatically cover unrelated nonlinear parameter uses. Standard transformer weight storage may require transposing the orientation. For a large token batch the activation rank may saturate, eliminating the speed benefit. QR and residual computation have costs.

Six seeds each tested exact-span and deliberately off-span gradients against full solves, including adjoint parity, objective bounds and direction bounds (one pytest function). CPU microbenchmark with synthetic M=L^T y, one public fixture per shape, same regularization and solver cap; median of 5 calls, reduced path includes QR, compression, residual and final lift:

| Matrix size d | Contexts n | Span cap r | Full ms | Reduced ms | Observed ratio |
|---:|---:|---:|---:|---:|---:|
|64|8|16|2.761|1.241|2.22x|
|128|8|16|25.999|1.747|14.88x|
|256|8|16|84.570|3.180|26.59x|
|128|32|64|12.396|7.526|1.65x|
|64|32|64|4.395|4.730|0.93x|

Each full/reduced pair used six solver SVD calls. All direction relative differences <=2.77e-15; projection allowance <6e-30 for these exact-span fixtures. Full and reduced gaps agree numerically. The full-span case is slower, as expected from the extra QR/projection. Fixed-order single-fixture timings on this CPU are illustrative, with no GPU/TPU or end-to-end throughput claim. This benchmark is a solver identity/compute study, not a training result. No compressed optimizer training was performed.

## Reproduction and next gate

Python 3.13.5, NumPy 2.3.5, CPU. From this directory:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q matrix_free.py subspace.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python matrix_free.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python subspace.py

Actual local result: 3 test functions passed in 0.15s, both experiment programs executed, py_compile passed for both. Local Git blobs: matrix_free.py 9e756a482281090c11d0f7832cb6150af9a142ab; subspace.py 85d5d7ae93941164733007e5f55f5fb2fc2ca55f. Full repo tests unavailable: git ls-remote failed with "Could not resolve host: github.com"; python -m ruff check failed with "No module named ruff". Lint is unqualified. No generated JSON, weights or private data committed.

Next: ATG-11 qualify activation-span compression with real per-layer token activation ranks and momentum residuals under the operator's offline resource cap. Compare cold1 with raw/prefix KL and clipped prox, include momentum and AdamW controls and independent roots. Gate compression by full-gap allowance, include all QR and norm costs and rank-saturated fallback, and benchmark reward per equal wall time. Consider augmenting the span with leading directions of residual momentum; any approximation must account for the remaining residual. Exact exponential-field optimizer synthesis remains a separate future experiment. These results use convex duality, matrix calculus and orthogonal projection; Schanuel is not required. No optimizer promotion or live device deployment is authorized by this report.
