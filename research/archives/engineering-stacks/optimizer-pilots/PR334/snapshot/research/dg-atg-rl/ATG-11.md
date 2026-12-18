# ATG-11: bilateral SpanMuon and residual-preserving damped polar

2026-12-13. Verdict: EXACT_FACTOR_CPU_PASS; RESIDUAL_BYPASS_CPU_PASS; SHADOW_MOMENTUM_PARTIAL_COVERAGE; NATIVE_TPU_AND_LEARNING_UNQUALIFIED; KEEP_INCUMBENT.
Continuation of 162f69a4ec06c2b76e55192cd380c5ccca64847f. Read AGENTS.md at the branch head. Public synthetic data only. No checkpoints, live workloads, optimizer-state changes, production activation capture, or accelerator allocation. This report describes experiments actually run on CPU.

## 1. Exact bilateral compression

For a matrix W stored in input-by-output orientation, the gradient for any finite number of linear uses is G=A^T B, where A stacks input activations and B stacks their output adjoints over all tokens and uses. The chain rule includes the effects of later uses in these adjoints. Compute reduced QR factorizations A^T=Q_a R_a, B^T=Q_b R_b. Then

    G = Q_a C Q_b^T, C = R_a R_b^T.

For any singular-value transformation f with f(0)=0, the transformed G is Q_a f(C) Q_b^T, where f(C) denotes the corresponding singular-value map. Both Q matrices have orthonormal columns; the nonzero singular spectrum and Frobenius norm are preserved. This also holds for the normalized Prime v0.12 five-step odd polynomial schedule in exact arithmetic: every intermediate matrix stays in the same two subspaces and the initial Frobenius normalization, including the scalar epsilon, is identical. The full momentum must satisfy this factorization for that statement to apply to momentum. Current-gradient factors alone do not establish it.

The implementation studies this identity in FP64 and uses the previously retrieved mathematical coefficient table at 61744388869340bed6a7634d0e8a6b45fd537901 (training/aleph_next/muon01/muon_variants.py). FP64 reassociation and QR are not the native BF16 Prime operation sequence; there is no BF16 bitwise or training equivalence claim.

### Exact-gradient microbenchmark

NumPy FP64, one BLAS thread, one public random fixture per shape, median of five calls after a warmup, fixed order. Full direction timing starts with an already formed G, giving the full reference that advantage; span timing starts with factors and includes both QR decompositions, core multiplication, direction calculation and lift. The script also measures full direction from factors. Prime is the FP64 polynomial transcription; damped is the SVD reference with epsilon=0.25||G||F.

| Shape | Factor rows | Full Prime ms | Span Prime ms | Full damped ms | Span damped ms |
|---|---:|---:|---:|---:|---:|
|128x128|8|1.629|0.086|1.771|0.128|
|256x256|16|14.756|0.231|11.284|0.247|
|512x128|16|6.081|0.221|10.255|0.229|
|128x512|16|4.628|0.278|7.502|0.257|
|256x256|64|14.831|1.800|13.090|2.986|
|128x128|128|2.460|4.672|5.266|5.359|

Maximum relative direction difference over the 12 rows: 4.36e-14. At 256x256 with 16 factor rows, observed ratios were 63.9x for Prime-style FP64 and 45.7x for damped SVD. Timings are noisy illustrative CPU measurements, not a matched native kernel benchmark, no overall training speed inference. At full factor rank the QR path loses its advantage. Cost of obtaining factors, backward hooks, distributed gradient accumulation, and accelerator QR is excluded. Existing autograd may already materialize G.

## 2. A bound for approximate compression

Let D_e(M)=M(M^T M+e^2 I)^(-1/2), e>0. For any fixed e, the scalar odd function f(s)=s/sqrt(s^2+e^2) has |f'(s)|<=1/e. Use the symmetric dilation H(M)=[[0,M],[M^T,0]]; f(H(M)) has off-diagonal blocks D_e(M) and its transpose. For symmetric matrices X,Y with eigenvectors u_i,v_j and eigenvalues x_i,y_j,

    ||f(X)-f(Y)||F^2 = sum_ij |f(x_i)-f(y_j)|^2 |u_i^T v_j|^2.

The same identity with the identity function bounds the left side by ||X-Y||F^2/e^2. Cancel the common factor of two for the dilations:

    ||D_e(M)-D_e(N)||F <= ||M-N||F/e.

This Frobenius Lipschitz bound does not assume operator Lipschitz continuity in a different norm. D_e(M) has norm at least ||M||F/sqrt(||M||F^2+e^2) by its singular values. Hence projecting M to N=Q_a Q_a^T M Q_b Q_b^T has relative error at most

    ||M-N||F sqrt(||M||F^2+e^2)/(e ||M||F).

The zero matrix case is trivial. Hold e fixed between full and projected transforms. This bound certifies an ideal real-arithmetic approximation to the specified damped direction, not FP64/BF16 rounding, nor the reward of an optimizer step. Undamped polar is discontinuous near rank loss: diag(1,t) vs diag(1,0) for t->0+ has a nonvanishing direction discrepancy despite a vanishing residual. This rules out a residual-only vanishing-error certificate for exact undamped polar.

## 3. New residual bypass: preserve momentum, compress only its whitening

Bilateral projection discards the off-span part of the momentum direction. Instead let P=QQ^T on one side of M, Z=Q^T M, R=(I-P)M. Put

    A=M^T M+e^2 I, B=Z^T Z+e^2 I, A-B=R^T R.

Use the approximation

    D_bypass = M B^(-1/2)
             = M/e + (M V) diag(1/sqrt(s_i^2+e^2)-1/e) V^T,

where Z=U diag(s_i) V^T is a reduced SVD. This expression needs the small rectangular SVD and thin products, and retains the full M in the leading term. Since B is SPD, right multiplication by B^(-1/2) is invertible. In particular no momentum component is zeroed by a projection of the update, although its spectral scaling changes. Transpose M and use the output-adjoint span when the original input side is larger. Use the same positive e in both reference and approximation.

The resolvent integral gives

    B^(-1/2)-A^(-1/2) =
      (1/pi) integral_0^infinity t^(-1/2) (A+tI)^(-1) R^T R (B+tI)^(-1) dt.

The singular values of M(A+tI)^(-1) are s/(s^2+e^2+t), bounded by 1/(2 sqrt(e^2+t)); ||(B+tI)^(-1)||op <= 1/(e^2+t). Bound the Frobenius norm of the integrand using these factors and integrate (the integral of t^(-1/2)(e^2+t)^(-3/2) equals 2/e^2). This proves

    ||D_bypass-D_e(M)||F <= ||R^T R||F/(pi e^2) <= ||R||F^2/(pi e^2).

The last bound needs only a Frobenius reduction. For M nonzero the relative bound used in the code is

    ||R||F^2 sqrt(||M||F^2+e^2)/(pi e^2 ||M||F).

This is quadratic in the residual, whereas discarding residual has the linear bound in Section 2. With e=0.25||M||F and a 1% relative direction-error target, the respective sufficient relative residual ceilings are 4.364% for bypass and 0.2425% for direct projection. Their residuals differ when different subspaces are chosen. The inequality is exact-real; FP64 numerical tests are separate. The subtraction in the low-rank formula can cancel in finite precision, especially with small e; a stable mixed-precision evaluation and residual rounding budget remain open. No claim about convergence or end-to-end training from this bound.

### Controlled off-span tests

Same four public shapes below, gradient generated from Gaussian factors, isotropic off-span perturbation with total norm 3% of gradient norm (not all perturbation is necessarily outside the span), damping 0.25||M||F. The direct bilateral 1% gate rejects all four. Bypass accepts all. Full timing starts from the already-formed M; bypass includes one QR, projection and residual reduction, compressed SVD and full-matrix correction. Median five calls, same CPU conditions, fixed order.

| Shape | Factor rows | Bypass bound (%) | Actual error (%) | Full SVD ms | Bypass ms |
|---|---:|---:|---:|---:|---:|
|256x256|16|0.443|0.00263|20.415|1.014|
|512x128|16|0.413|0.00230|7.779|1.328|
|128x512|16|0.411|0.00227|18.007|2.042|
|256x256|64|0.354|0.00274|17.711|3.500|

The 5.1-20.1x observed ratios are against the exact SVD CPU reference, not the adaptive XLA damped kernel or production Prime. The synthetic spectra were deliberately chosen to exercise low-rank structure. No general wall-time improvement established.

## 4. Autograd activation and shadow momentum audit

An offline randomly initialized three-loop transformer with actual causal scaled-dot-product attention, residual paths, shared QKV/out/up/down matrices, SiLU, LayerNorm and a frozen-by-neither optimizer embedding/readout. All parameters are trained by AdamW (lr .001) for the trajectory; the candidate directions are never applied. Public synthetic next-token batches follow a recurrence mod 32. No real language corpus or downloaded model. Forward and backward hooks collect activation/adjoint factors per shared use. Verify A^T B against the actual FP64 autograd gradient. Across 864 matrix-step records (three seeds, six width/batch/length settings, twelve steps, four shared matrices), maximum relative factor discrepancy 4.64e-16. No activations saved to Git.

Shadow Prime convention: m_t=.95 m_(t-1)+g_t; Nesterov input M_t=.95 m_t+g_t; full state retained. Damped comparison uses e=max(.25||M||F,1e-12), chosen as a test setting rather than a calibrated optimizer. Rank cap floor(min(matrix dimensions)/2). Reject factor row count beyond cap before QR, even if actual numerical rank might be smaller. Current-span projection uses both activation and adjoint spans; two-batch history stacks previous and current factors. Sketch expansion augments the current basis to the cap using Gaussian residual probes and orthonormalization; two-sided for direct projection, one-sided for bypass. The residual norm is measured exactly by FP64 reduction, so the gate does not depend on a probabilistic sketch guarantee. No candidate alters the shadow state.

For each shape there are 144 layer-step records, 132 after initialization. Report counts accepted after step zero to avoid making the initial fresh-gradient state look like sustained momentum coverage.

| Width | Batch x length | Stacked rows | Fresh gradient | Current momentum | History2 | Sketched bilateral | Sketched bypass |
|---:|---:|---:|---:|---:|---:|---:|---:|
|64|1x4|12|132|0|12|25|70|
|64|1x8|24|132|0|0|0|11|
|64|2x8|48|0|0|0|0|0|
|64|4x16|192|0|0|0|0|0|
|128|1x4|12|132|0|12|80|132|
|128|2x8|48|132|0|0|0|18|

The two width-64 larger batches fail the conservative row cap (32) on every matrix. Across 528 rank-eligible post-initialization records, fresh-gradient compression passes 528/528, current-span momentum projection passes 0/528, and current-span bypass also passes 0/528. The median current bilateral momentum residual by eligible shape ranges 53.7-67.8% of full momentum Frobenius norm. Sketch-augmented bilateral passes 105/528 (19.9%); sketch-augmented bypass passes 231/528 (43.75%). Across all 792 post-initialization records, bypass covers 29.17%. Its worst observed accepted relative error is 0.1663%, below the 1% gate in this bounded audit; bilateral worst accepted error 0.4231%. All accepted directions were checked against an independent full SVD calculation. This coverage excludes neither QR costs nor fallback cost in any claim of performance: no trace timings for this audit and no hybrid training speed result. More than half of eligible shadow momentum records still require a fallback.

For 12 stacked rows the median numerical factor rank is 12 across all four layers; at 48 rows it is 48 in these settings (relative threshold 1e-10 times largest singular value). Median 99%-energy ranks are lower (e.g. 14-19 at width64/48 rows). At width64/192 rows the median activation rank reaches 64 for QKV/out/up and 128 for down, showing saturation. An energy rank does not certify direction error. No production activation ranks measured.

The actual documented Prime pretrain shape classes include matrices with smaller side 512 and 2048 (ATG-09 source reconciliation). A conservative half-side cap implies at most 256 and 1024 stacked rows respectively. With three shared uses, this permits at most 85 and 341 tokens before the row-cap reject, absent structural rank reduction. This is an illustrative bound under a hypothetical three-use schedule, not a statement about the actual model loop count or token batch. A large pretraining batch is an unfavorable initial target. Small-batch RL or a truly low-rank gradient path may fit; first measure actual factors and momentum.

## 5. Reproduce and status

Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu. CPU; no downloads. From this directory:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q matrix_free.py subspace.py spanmuon.py activation_audit.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python spanmuon.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python activation_audit.py

Actual local run: seven test functions passed in 4.00s, including three prior ATG-10 tests and four new tests (two-sided equality, direct projection bound and polar discontinuity, bypass bound in both orientations and a case where direct gate rejects, actual autograd factor parity). Both experiments executed successfully; py_compile passed. The two tested source blobs were read back from GitHub and match exactly:
- spanmuon.py d4c8e4dd8d39003f062022f2ec9f05252ba4fd32
- activation_audit.py 3e2da745e8c01ada3579464268800df4bc6c7766

Full repository suite unavailable because git ls-remote failed with "Could not resolve host: github.com". python -m ruff check . failed with "No module named ruff". No generated JSON, activations, weights or private data committed. All thresholds, seed panels, damping, cap and toy architecture are author-selected exploratory choices. This is an exact-real mathematical bound evaluated numerically, not a Lean proof or a machine-rounding certificate. No Schanuel-dependent theorem was needed.

## 6. Next gate

ATG-12: prioritize the residual-preserving damped rule as a separate RL candidate. Improve the bound using a cheap upper estimate of ||R^T R||F with separately budgeted failure probability, choose rank against the measured cost of fallback, and compare against the prior blocked-poly/NS selector at matched 1% error. Pre-register fresh roots and realistic token/loop/shape panels; benchmark total QR/sketch/projection/thin products, rejected attempts, HBM and device synchronization. Require a nonfinite/low-damping fail-closed path and a mixed-precision error budget. A full SVD reference can be used offline only; use an already qualified damped kernel as the timed fallback. Any real model activation capture or device run needs the operator's resource cap and approval. A training comparison should include raw + KL, AdamW, actual Prime and full damped control at matched rollout budget and matched wall-time. No promotion from this shadow trace. For unchanged Prime pretraining throughput, the separate native bucket qualification at 61744388869340bed6a7634d0e8a6b45fd537901 remains the immediate path; do not change live momentum or assume the FP64 exact-factor identity licenses a native BF16 replacement.

ATG-13: retain the exponential-field policy synthesis study separately. Finite-step KL certificates and policy-line-search bounds can first be developed with rational interval/Taylor methods. Any genuinely Schanuel-dependent synthesis needs a verified theorem and a usable decision procedure. None has been implemented here.
