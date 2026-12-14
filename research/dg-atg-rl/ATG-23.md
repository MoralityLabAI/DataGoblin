# ATG-23: separable certificate transforms and compiled batch execution

2026-12-14 (Asia/Manila). Verdict: EXACT_TRANSFORM_PARITY_PASS; SHARED_COVER_PASS; PRECOMPUTED_INT64_BATCH_PASS; NO_FP64_SPEED_SUPERIORITY; NO_OPTIMIZER_PROMOTION.

Continuation of ATG-22 at 280aebe67df243942d386af7477317a8dcea8591. AGENTS.md read. CPU reference work on public synthetic inputs. No model downloads, production checkpoint, accelerator allocation, training-lane changes, or generated runs committed. The immediately preceding truncated chat handoff did not lose ATG-22: the report and native kernel are already present at that pinned commit.

## 1. Separable rational Bernstein conversion

ATG-22 converted rational power coefficients to tensor Bernstein coefficients by explicitly summing over multivariate monomials twice. Each change of basis is separable across axes. For one axis of degree d, on [a,b], the coefficient of Bernstein basis index k contributed by x^i is

    A[k,i] = sum_(j=0)^min(i,k) binom(i,j) (a^(i-j)) (b-a)^j binom(k,j)/binom(d,j).

Proof: substitute x=a+(b-a)y, expand the binomial, and use the identity that y^j has Bernstein coefficients binom(k,j)/binom(d,j) for k>=j and zero otherwise. In three dimensions, applying A independently to each tensor fiber computes the same tensor product of linear maps. All entries and products are exact Fraction arithmetic. Degenerate intervals are supported.

For N=product_l(d_l+1), the direct dense construction of the one-axis matrices costs O(sum_l(d_l+1)^3) arithmetic operations, and the successive fiber applications O(N sum_l(d_l+1)). This counts rational operations only; bit lengths, symbolic polynomial conversion, coefficient growth, and subdivision add costs. The previous nested multivariate sums can require O(N^2) terms for a dense coefficient box. This change is a computational improvement to the existing exact certificate, not a new relaxation of its inequalities.

The reference preflights the dense coefficient count (20,000 per polynomial by default) before allocating the dense table. SymPy polynomial conversion happens before that check; there is no full resource or adversarial-parser guarantee. An exceeded budget raises an exception rather than certifying anything.

### Measured exact transform timings

One dense synthetic rational polynomial per degree, degree d in each of the three coordinates. Same box [0,1] x [1,2]^2. The coefficient fixture has signed small rational coefficients and is not intended as a feasible policy. Full old/new dictionaries compared exactly, not by tolerance.

| Degree/axis | Coefficients | Original ms | Separable ms | Observed ratio |
|---:|---:|---:|---:|---:|
|2|27|8.990|1.186|7.58x|
|4|125|78.945|5.341|14.78x|
|6|343|545.963|24.092|22.66x|
|8|729|2120.144|41.738|50.80x|

Single CPU host, old conversion timed once per dense degree, new median of three calls, fixed order. These are exact-transform timings and do not imply a 50x speedup of full optimizer synthesis. No bit-complexity or hardware scaling claim.

On the actual three positive-margin ATG-22 policy rules, reconstructed using their reported odds and precision, the total Bernstein table sizes and median-of-three initial conversion times were:

| Policy | Total coefficients | Original ms | Separable ms |
|---|---:|---:|---:|
|Complementary|25|1.666|1.300|
|Varying weights|75|6.923|3.108|
|Narrow|25|2.316|1.556|

Every table matched exactly; both checkers accepted the original one-leaf continuum certificates. Symbolic constraint construction, coefficient candidate search and quantization reserve selection were outside these conversion timings.

## 2. Shared-prefix certificate verification

The old checker starts from the root tensor for each leaf path and recomputes all subdivisions on that path. The new checker validates the same prefix-free complete binary cover and then traverses its shared tree once. Every internal node is split once, and every terminal tensor is checked for coefficient nonnegativity. Exact Kraft sum one plus prefix-freeness ensures no uncovered branch. A full binary tree with L leaves has L-1 internal nodes and 2L-1 visited nodes, versus sum_i depth_i splits in the previous leaf-by-leaf implementation. Depth and node caps are enforced. This does not change the quantifier or strengthen the claimed feasible set.

Use a positive quadratic in the three coordinates with minimum close to zero, forcing a natural 24-leaf proof. Artificially refine each valid leaf by two and four additional binary levels to stress the checker (these are deliberately enlarged proofs, not required synthesis proof sizes). Both checkers pass each cover.

| Leaves | Old splits | Shared splits | Old ms | Shared ms | Ratio |
|---:|---:|---:|---:|---:|---:|
|24|128|23|13.483|3.486|3.87x|
|96|704|95|67.462|10.296|6.55x|
|384|3584|383|352.371|42.497|8.29x|

Median of three CPU calls per method. Timing includes the initial tensor conversion, so the speedup combines separable conversion and shared-prefix reuse. The checker is a mathematical reference using the same rational operations and subdivision kernel as the solver, not independent Lean verification. Tests also reject truncated or duplicate covers, a negative polynomial, too-small node budget and an excessive coefficient request.

## 3. Precomputed native integer batch kernel

ATG-22's integer runtime recomputed state scales and odds powers for each state. For a fixed compiled rule, let H=2^state_bits, D_j=2^odds_bits_j, and E_j be the largest exponent for coefficient j. For each action, precompute homogeneous integer coefficients

    C_ik = c_ik H^(d-k) product_j N_j^e_ij D_j^(E_j-e_ij).

Then the unnormalized integer mass at represented state z is simply sum_k C_ik z^k. Checked integer Horner evaluation followed by the identical exact quotient/remainder allocation produces the same counts as ATG-22. This is an algebraic reassociation, with no approximation or extra quantization. The previous sufficient signed-bit width bound remains applicable: each coefficient and Horner partial sum is bounded in magnitude by the sum of absolute coefficient contributions at H, and total mass times the probability budget is bounded by the prior ledger. Python plan construction rejects rules whose conservative bound exceeds signed 64 bits; native arithmetic independently checks each addition and multiplication.

batch23.c includes the old native function batched over input states, the precomputed fixed integer kernel, and a matched FP64 comparator with the same precomputed mass coefficients and largest-remainder output counts. The floating comparator is not certified, nor a general floating softmax or hardware-optimized vector kernel. It operates on the same represented integer inputs with equivalent ideal arithmetic. The Python wrapper builds plan and buffers once, then dispatches the kernel and raises on failure. Native batch callers must supply valid buffers and discard all output if any state fails; earlier rows may have been written before a later rejection. No partial batch is exposed as a successful Python result. This is not a hardened arbitrary-input C API.

### Exact differential audit

For the three ATG-22 compiled rules and one 16-action degree-two positive runtime-only synthetic rule, enumerate every represented state (4097 per certified rule, 1025 for the runtime-only rule). All 13,316 count vectors matched the original native implementation and independent Fraction oracle exactly. The FP64 comparator also matched all these ordinary panel states. A separate intentionally near-tied valid-width case exposes why such agreement is not a universal floating certificate.

Set k=2^45+2^40, two constant masses (255k-1,257k+1), and Q=256. The signed-width bound is 64 bits. The exact fractional quotas lie on opposite sides of a half-count tie. The integer kernel returns (127,129); the FP64 comparator converts both masses to values that lose the one-unit distinctions and returns (128,128). The exact output is independently determined by rational largest-remainder arithmetic. This is one count of discrepancy, not evidence of a violated policy trust budget in a real workload. The case has no attached reward constraint. It establishes that the exact compiled-count certificate cannot be inherited by a floating reimplementation merely on the basis of the ordinary fixture audit.

### Warm native batch timings

GCC 14.2.0, -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC, Python 3.13.5, one CPU host. Native compilation and buffer/plan creation separate from the warm measurements. Each measurement includes a Python ctypes dispatch and writes the full native output buffer, but excludes converting the output to a Python tuple. Nine alternating-order timed groups, warm medians; group repetition count determined by batch size. The comparator uses the same batch and buffers. The 16-action rule is a synthetic runtime stress only; it has no quantified reward certificate.

| Rule | Full-grid states | Old batch us | Fixed integer us | FP64 us | Old/fixed |
|---|---:|---:|---:|---:|---:|
|Complementary|4097|230.467|180.323|140.175|1.28x|
|Varying|4097|331.351|199.858|164.489|1.66x|
|Narrow|4097|213.869|160.531|132.515|1.33x|
|Runtime16|1025|680.603|424.026|223.891|1.61x|

At batch 256, the old/fixed ratios were 2.52x, 1.26x, 2.56x, and 1.94x respectively. The FP64 comparator is faster on all four full-grid batches; fixed integer/FP64 elapsed ratios range from 1.21x to 1.89x. At the very small batches ctypes dispatch and timing noise dominate. The observed benefit is cheaper exact integer execution versus the previous integer reference, not a speed advantage over ordinary floating computation. One-time setup (all three comparator plans and buffers together) varied from about 144 us to 2.31 ms; not an isolated production-plan benchmark. Offline certificate generation is an additional cost. There is no measured training, GPU/TPU execution, inference latency, or energy advantage. Preserve the current production optimizer.

## 4. Reproduction and integrity

From research/dg-atg-rl/atg13 with Python, SymPy, mpmath, pytest and a GCC/Clang C compiler already installed:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q test_algebraic20.py test_compile21.py test_two_odds22.py scale23.py batch23.py
    OPENBLAS_NUM_THREADS=1 python scale23.py
    OPENBLAS_NUM_THREADS=1 python batch23.py
    python -m py_compile scale23.py batch23.py

Actual local combined run: **13 passed in 19.16 s** (11 prior tests and two new). Both benchmark scripts executed and parsed; py_compile passed. The final batch source adds the exact near-tie test after the timing run; the timed implementation is unchanged. The three new tested local Git blobs match connector readback at c96e1bd7cd72b856b0871f499e572ab62a6b7fec:

- scale23.py eb38a7f9c85d3c389e0cd9754407d6a9a74d1c1d
- batch23.c 5a22d966db56f664966017754b07285be11ba4cf
- batch23.py accc21a0d8b460105fd9ff8138b6337ce8b981d6

Prior tested two_odds22.py, runtime22.c and test_two_odds22.py blobs also match the pinned ATG-22 report. Full repository checkout/tests blocked: git ls-remote returned "Could not resolve host: github.com"; python -m ruff check . failed with "No module named ruff". No claim of repository-wide CI or lint success. No generated JSON, native shared objects, model weights or private data committed. Degrees, synthetic cases, caps, timing protocol and native implementation were chosen for this exploratory study.

## 5. Next gate

The exact symbolic runtime is now practical for very small fixed rules on CPU. The evidence does not establish that a general RL optimizer benefits from it. A useful next task is to construct an actual sampled-reward control problem whose policy weights and update family satisfy the compiler's restricted polynomial-odds contract, then compare a compiled robust rule with unconstrained and numerical controller baselines, charging all synthesis, execution and rollout costs. An arbitrary recurrent network's logits do not automatically satisfy that contract. Keep the conditional prime-log equality primitive (ATG-20) distinct from these elementary real-algebraic optimizations. A general Schanuel-dependent decision procedure and a measured Schanuel-dependent learning advantage remain outstanding.
