# ATG-12: trace-aware residual whitening and cost-aware rank routing

2026-12-13. Verdict: EXACT_REAL_BOUND_DERIVED; CPU_MATCHED_FIDELITY_PASS; SHAPE_GATED_CPU_CANDIDATE; TRAINING_AND_TPU_UNQUALIFIED; KEEP_INCUMBENT.
Continuation of 346061756c9a458c49c92c27713e831cd211ed6f. AGENTS.md read. Public synthetic matrix fixtures, standalone CPU kernel only. No model weights, activations, generated runs, training-lane changes, checkpoint mutation, or accelerator allocation.

## 1. Center the residual covariance

Retain full momentum M, orient to m<=n, and use an orthonormal left span Q with r columns. Z=Q^T M, R=M-QZ. Then M^T M=Z^T Z+R^T R exactly. Prior ATG-11 bypass discarded residual covariance from the whitening matrix, though not from the update numerator. Instead approximate its isotropic part:

    tau = ||R||F^2, alpha = tau/n,
    C = R^T R - alpha I,
    A = M^T M + eps^2 I,
    B = Z^T Z + (eps^2+alpha) I,
    D_shift = M B^(-1/2).

D_shift preserves the whole M. The scalar alpha minimizes ||R^T R-aI||F over scalar a, and is nonnegative. Unlike the unshifted bypass, A-B=C is generally indefinite, but both A and B are positive definite with eigenvalues >= eps^2 for eps>0. The ATG-11 resolvent argument still applies with C in place of R^T R; its proof never required a positive semidefinite difference:

    ||D_shift-D_eps(M)||F <= ||C||F/(pi eps^2).

Indeed write the inverse square root difference as the integral of (A+tI)^(-1) C (B+tI)^(-1) weighted by t^(-1/2)/pi. The singular values of M(A+tI)^(-1) are bounded by 1/(2 sqrt(eps^2+t)), while ||(B+tI)^(-1)||op <= 1/(eps^2+t). Use the Frobenius product inequality and integrate. This is a bound on an exact-real matrix approximation at fixed eps; it says nothing about training reward.

The centered covariance has trace zero and obeys the deterministic bound

    ||C||F^2 = ||R^T R||F^2 - tau^2/n <= tau^2(1-1/n).

When R has rank <= m-r, its Frobenius covariance also obeys

    ||C||F >= tau sqrt(max(0,1/(m-r)-1/n)).

The latter is used only to skip costly validation when even an optimistic bound would miss the gate, not as a lower bound on actual direction error.

## 2. Stronger relative error denominator

Write t=||M||F^2, c0=||ZZ^T||F, and let U bound ||C||F. Cauchy-Schwarz on the nonnegative squared singular values l_i of M gives

    ||D_eps(M)||F^2 = sum_i l_i/(l_i+eps^2)
      >= t^2 / (||M^T M||F^2+eps^2 t).

Since ||M^T M||F <= min(t,||Z^T Z+alpha I||F+U), define

    gamma = min(t,sqrt(c0^2+2 alpha (t-tau)+n alpha^2)+U).

For nonzero M the resulting relative bound is

    E_rel <= U sqrt(gamma^2+eps^2 t)/(pi eps^2 t).

It is monotone in U. Taking U=tau sqrt(1-1/n) gives a deterministic bound no larger than the ATG-11 tau-only bound at the same span and damping, since gamma<=t and U<=tau. These formulas use orthonormal Q and exact arithmetic. Numerical evaluation in FP32 requires a separate rounding-error budget.

## 3. Gaussian covariance sketch with a per-invocation failure budget

Let Omega have p independent standard Gaussian columns, independent of the chosen span and matrix. For fixed nonzero symmetric C, define weights w_i=lambda_i(C)^2/||C||F^2, summing to one. Then X=||C Omega||F^2/||C||F^2 is distributed as sum_i w_i chi-square_p,i with independent summands. For s>0,

    E exp(-sX) = product_i (1+2s w_i)^(-p/2)
               <= (1+2s)^(-p/2),

because the product of the positive factors is at least 1+2s. Chernoff's inequality, optimized over s, yields for 0<q<1

    Pr[X <= p q] <= exp((p/2)(1-q+log q)).

Choose q by this inequality at a desired failure level delta. Then

    U_sketch = ||R^T(R Omega)-alpha Omega||F/sqrt(p q)

is a conditional upper bound on ||C||F with probability at least 1-delta in exact arithmetic. C=0 is trivial. Only two thin matrix products are needed; no full residual covariance. Take the minimum with the deterministic upper bound. Our Python script numerically solves for q; ideal confidence assumes exact Gaussian draws, independent probes and arithmetic. Pseudorandom seeds and FP32 are experimental approximations. It is not an interval certificate or a proof that the finite-precision output is within tolerance.

The candidate ranks are fixed before validation probes, generated with independent streams. A union bound over at most three candidate ranks sets the total per-invocation ideal failure budget to 1e-9 with 32 probes, default author choice. Adaptive early exit is allowed because the guarantee is simultaneous over the fixed candidate family; an implementation must not select spans based on reused validation probes. A run with N invocations needs a separate total budget, e.g. at most N*1e-9 by a union bound (fresh independent probes conditional on each history). These experiments reuse public deterministic seeds across comparable fixtures and are not a statistical validation of a 1e-9 tail.

## 4. Small Gram evaluation without SVD of Z

Set beta=sqrt(eps^2+alpha). Using ZZ^T=U diag(s) U^T and V=U^T Z,

    B^(-1/2) = beta^(-1) I + V^T diag(g(s)) V,
    g(s) = -1/[beta sqrt(beta^2+s) (beta+sqrt(beta^2+s))].

This is the rationalized divided difference of x->x^(-1/2), defined continuously at s=0. It avoids dividing by small eigenvalues and computes the correction using an r-by-r eigendecomposition and thin GEMMs:

    D_shift = M/beta + ((M V^T) diag(g(s))) V.

The final subtraction can still suffer cancellation; FP32 PSD clamping and joint positive scaling of M and eps are engineering guards. Weak damping eps<0.025||M||F rejects the compressed path. Rank overflow, invalid factor data and unsupported dynamic range reject or fall back; invalid full-path input or exhausted NS budget raises an error. Caller must not advance state on a rejected full path. No trainer integration. The 0.75% ideal acceptance budget leaves a nominal 0.25 percentage point margin under the 1% reference gate; this margin is heuristic, not a proven roundoff allowance.

## 5. Matched-fidelity CPU experiment

Python 3.13.5, NumPy 2.3.5, FP32 direction arithmetic with FP64 reductions, single BLAS thread (OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1). Reference is FP64 SVD on the FP32 input, not included in timing. Full comparison is the same NumPy backend implementing the ATG-09 five-square-product blocked degree-11 dyadic polynomial / condition-matched coupled NS selector, retaining its 0.5% ideal NS tolerance, 12-step cap and 1.02 scale guard; this is a transcription, not native JAX/TorchTPU performance or an actual PrimeRL-Muon comparison. Damping fixed at .25||M||F in all benchmark cells. No split-gradient uncertainty estimation. All timing includes joint scaling, QR/range sketch, rank attempts, residual sketch, thin eigensolve, output reconstruction and full fallback after rejection. Factor matrices and the full M are already available; autograd hooks, memory transfers, device communication and model training are excluded. Five measured calls per method after an initial invocation, alternating order; aggregate time is the sum of per-case medians.

Development: 120 cases, three public roots 2400-2402, five shapes (128x128/8 rows, 256x256/16, 128x512/16, 512x128/16, 512x512/32), diffuse Gaussian or rank-two coherent momentum perturbation at 3/8/16/30% of fresh-gradient Frobenius norm. This is a constructed fixture panel and not a measured RL momentum distribution. Try ranks k, min(k+16,cap), cap=min(m/2,k+32). QR basis built once with nested columns; rank caps are conservative token-row caps. The diagnostic compares bounds at the same maximum span, separately from actual runtime rank scheduling.

| Equal-span criterion at 0.75% | Cases passing |
|---|---:|
| Previous ATG-11 trace-only bound |75/120|
| Centered deterministic moment bound |83/120|
| Centered 32-probe moment bound |96/120|
| Centered exact-covariance moment bound (numerical oracle) |108/120|

The new sketch bound is median 13.48% of the old bound on this panel (about 7.4x tighter). None of the 120 numerical sketch bounds fell below the corresponding numerical oracle bound. The runtime router accepts 95/120 and falls back on 25; 219 attempts and 120 validation sketches. Every routed and full output is within the 1% reference tolerance. Maximum actual routed relative error 0.06736%; maximum on compressed accepted cases 0.05563%. On coherent cases with almost-zero exact-real residual, FP32 actual errors can exceed the extremely small displayed ideal bound by orders of magnitude. This is why the gate is not a finite-precision certificate.

| Shape | Accepted | Full median ms | Routed median ms | Sum-time full/routed |
|---|---:|---:|---:|---:|
|128x128|18/24|0.573|0.655|0.760x|
|128x512|18/24|1.045|2.057|0.458x|
|256x256|20/24|3.578|1.969|1.405x|
|512x128|18/24|0.985|2.024|0.448x|
|512x512|21/24|28.814|6.126|2.715x|

Median paired speed ratio across all cases 0.880x (typical case slower). Sum-time ratio 1.894x, dominated by expensive square cases. Rejected cases have median ratio 0.351x. No broad speed claim.

### Fresh-root shape gate

Based on development timing, freeze an exploratory shape policy: only square matrices of side >=256 may attempt compression; use just one maximum-rank attempt. Other shapes use full path directly. This is an empirical CPU routing heuristic, not a theorem or TPU recommendation. Original planned three-root second run reached the container's 200-second command timeout with no complete JSON. Bounded the rerun to one fresh public root 2500 and added 256x512/16 and 384x384/24 shape transfer cells. No external preregistration or statistically independent confirmation claim. Result: 56 cases, 24 square cases attempted; 21 accept, 3 fall back; 32 direct shape rejects.

| Shape | Compressed | Full median ms | Routed median ms | Sum-time full/routed |
|---|---:|---:|---:|---:|
|256x256|7/8|3.589|1.819|1.566x|
|384x384|7/8|11.601|3.439|2.406x|
|512x512|7/8|27.587|6.418|2.862x|

The 24 attempted square cases together take 340.620 ms vs 133.536 ms (2.551x). All 56 cases together take 401.892 vs 195.202 ms (2.059x); median paired ratio across all cases 1.044x. Direct shape rejects show minor timing variation around unity. All outputs within 1%; maximum routed relative error 0.06411%, compressed accepted maximum 0.05668%. The equal-span sketch criterion passes 46/56 vs old 35/56, numerical oracle 51/56. No empirical underestimation of the numerical oracle bound in this small panel. The fresh panel contains one root only, with correlated fixtures across shapes, and cannot justify a generalization or throughput guarantee.

No new actual activation trace or training experiment in this turn. ATG-11's shadow momentum audit remains the evidence for much lower coverage on actual autograd factors. BF16, TPU lowering of QR/eigh, device HBM, end-to-end throughput, RL reward and energy all remain unqualified. No optimizer promotion.

## 6. Reproduction

From research/dg-atg-rl with NumPy, PyTorch and pytest available:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q matrix_free.py subspace.py spanmuon.py activation_audit.py residual_whiten.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python residual_whiten.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from residual_whiten import experiment; import json; print(json.dumps(experiment(roots=1,confirm=True),indent=2))'

Actual local result: 10 test functions passed in 2.71s (seven prior ATG-10/11 and three new tests). New tests include 18 FP64 projection/whitening fixtures, comparison to direct compressed SVD, FP32 routed checks, exact-real bound checks, orientation and scale extremes 1e-20/1e20, zero/invalid/weak-damping and rank rejection. py_compile passed. Both completed experimental JSONs parsed. No generated JSON committed. Local source Git blob 542baaeab397a106d9532f7de7a3cab0383ef9b6, SHA256 ce09fa67d2a54e728be83933728bf0be0b444b73ea890e5774b9df297f317e97; connector readback at 1b6e883bec52935a1b964735678a28f838e03abe matched. Full repository suite blocked by git ls-remote: Could not resolve host: github.com; python -m ruff check . failed with No module named ruff. No full lint or repository CI claim.

## 7. Next gate

ATG-12 continuation: replay on actual shared-core activation/adjoint factors and shadow momentum, with rank and residual spectra logged as scalars only; test whether the improved gate covers enough real matrix-steps to justify its costs. Include all factor capture/QR/eigh/communication costs, and compare against the full damped selector at matched update fidelity. On native TPU, expensive QR/eigh may erase the CPU gain; use fixed-rank buckets and benchmark native backend before proposing any training change. For real checkpoint or device work require operator resource cap and approval. Keep separate from the unchanged Prime throughput branch.

ATG-13: return to exponential-policy optimization. Start with a finite-dimensional softmax line search, a rational interval proof of KL feasibility and a certificate of its maximum admissible step on a bounded interval, then investigate a usable real-exponential decision procedure for offline optimizer coefficient synthesis. These ATG-12 results rely on elementary spectral calculus, concentration and matrix moments. No Schanuel-dependent algorithm has been implemented.
