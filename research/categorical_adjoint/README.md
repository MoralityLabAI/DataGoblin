# CAD-01: categorical differentiation of tied recurrent attention

Source: Conal Elliott, [The Simple Essence of Automatic Differentiation](https://arxiv.org/abs/1804.00746). Related: [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377), [Deep Learning with Parametric Lenses](https://arxiv.org/abs/2404.00408).

## Reproduce

With Python and CPU PyTorch installed, from repository root:

```sh
python research/categorical_adjoint/cad01.py > cad01-receipt.json
```

Single-thread float64, 3 tokens x 4 hidden dimensions, 48 shared parameters, seeds 11/23/37, depths 1/2/4/8/16/32/64. The fixture is residual scaled dot-product attention with tanh and input injection, not a production transformer. It compares tape autograd to a hand-written compositional VJP; only the reference calls autograd.

## Exact recurrence and error bound

For h[t+1]=F(h[t],x,w), let A[t]=D_h F, B[t]=D_w F. For a terminal-only loss and parameter-independent initial state, lambda[t]=A[t]^T lambda[t+1], and grad_w=sum_t B[t]^T lambda[t+1].

If a[t] is an approximate adjoint with a[T]=lambda[T], define r[t]=A[t]^T a[t+1]-a[t]. Then e[T]=0 and e[t]=||A[t]||_2 e[t+1]+||r[t]||_2 give ||lambda[t]-a[t]|| <= e[t] by backward induction. For an approximate parameter gradient using exact B[t], ||g-g_approx|| <= sum_t ||B[t]||_2 e[t+1]. This bound holds in exact arithmetic. The pilot computes numerical SVD norms and checks the inequality with a 1e-12 tolerance; it is not a machine-verified outward-rounded certificate. Note the initial adjoint is unnecessary when h[0] does not depend on w, so depth-one spectral error is zero by construction.

At a differentiable fixed point h*=F(h*,x,w), if I-A* is invertible, solve (I-A*^T) lambda = D_h L and return B*^T lambda. This differentiates the equilibrium map, and is compared to the finite-depth objective only as a convergence diagnostic.

## Local pilot receipt

CPU torch 2.10.0+cpu. All 21 exact parity checks and all 84 numerical spectral bound checks passed. Max exact component error 1.1102230246251565e-16; max observed equilibrium residual 0.0 in floating point; max observed local state spectral norm 0.45660721834639656. Total wall time about 1.05 s in the local test environment, including all dense diagnostic SVDs.

| Depth | Mean rank-1 relative error | Mean rank-3 relative error | Mean rank-6 relative error | Max equilibrium vs finite gradient L2 error |
|---:|---:|---:|---:|---:|
|1|0|0|0|1.1311875142901067|
|2|0.46264584|0.38705192|0.35744315|0.49932497569019585|
|4|0.32710349|0.29076392|0.25901997|0.08392144641864753|
|8|0.28727455|0.24694557|0.21865466|0.0020690567832491566|
|16|0.28702474|0.24623705|0.21791837|2.394892025953932e-06|
|32|0.28702363|0.24623649|0.21791799|8.149115453789516e-13|
|64|0.28702363|0.24623649|0.21791799|2.0106328338828638e-16|

Rank 12 agrees to displayed precision. Dense SVD is diagnostic, not a proposed efficient backward implementation. The explicit VJP retains forward caches. The experiment establishes no throughput, memory, convergence-on-task, or NPU advantage. Local equilibrium norms do not establish global contraction or validity for arbitrary looped models.

## CAD-02 gates

1. Add matrix-free JVP/VJP primitives for causal multihead attention, normalization, gated MLP, residuals, rotary embeddings, and shared trainable input/output heads. Include direct and intermediate loss terms and initial-state dependence. Run randomized duality and finite-difference tests and exact autograd parity.
2. Add exact checkpoint/recompute, compiler-fused, and structure-exploiting adjoints; profile CPU peak RSS and steady-state forward/backward separately. Compare same checkpoint policy and batch. No dense Jacobians outside oracle mode. Port proven kernels to AMD NPU2/HRX only after parity.
3. Investigate selective low-rank adjoints with a residual budget. Use a certified upper bound for state/operator norms (or label empirical estimates); fall back to exact VJP if the total gradient error budget fails. A bound using a full exact VJP is diagnostic unless its cost is included.
4. Add matrix-free equilibrium linear solve and a hybrid exact-prefix/implicit-tail arm only under a documented differentiable objective and suitable convergence/conditioning gates. Compare fixed-depth and equilibrium losses separately. Include unstable, oscillatory, halting, and non-normal stress fixtures.
5. Train on existing DataGoblin pointer-chase and Boolean-world repair tasks with immutable train/dev/confirm split, equal examples and optimizer steps, and matched initialization. Compare task exactness, gradient error, memory, wall time, and compute. Report multiple seeds and uncertainty. CPU-first; no paid rollouts.
6. Formalize finite adjoint recurrence, tied-parameter accumulation, and residual-bound induction in Lean. Prove a separate finite-precision theorem before calling a numerical bound a certificate.
7. Extend optimizer-state derivative to example weights (continuous relaxation of discrete data choice); test held-out task gain prediction under matched training budgets. Retain a discrete intervention baseline.
