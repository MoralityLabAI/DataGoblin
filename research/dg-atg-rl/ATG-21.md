# ATG-21: compile quantified policy certificates into integer rules

2026-12-14 (Asia/Manila). Verdict: THREE_CERTIFIED_INTEGER_RULES; EQUALITY_ONLY_CASES_RETAIN_SYMBOLIC; NO_LEARNING_OR_DEVICE_PROMOTION.

Continuation of ATG-20 at 1216917ed9d6547e5e43f6822e7ce7ccf19b94a0. AGENTS.md read. This is an offline mathematical/compiler study on the restricted odds-coordinate policy family. No real model, device job, checkpoint, GDK training-lane change or generated run artifact.

## 1. Specification

Reuse ATG-20's positive polynomial weights W_i(s), fixed nonnegative integer exponents m_i after a common shift, and positive odds coefficient t. Old and ideal new policies on the true continuous state s in [0,1] are

    p_i(s)=W_i(s)/sum_j W_j(s),
    q_i(s,t)=W_i(s)t^m_i/sum_j W_j(s)t^m_j.

The desired gain constraints and exact-KL or sufficient Renyi-2 constraints are the same as ATG-20. The new problem is to compile an admissible t and implementable probability rule with a checked reserve for state and output quantization. A strict open feasible coefficient cell is useful because the exact coefficient need not be retained as an arbitrary algebraic number.

The runtime receives integer state k, 0<=k<=2^state_bits, whose represented state s_hat=k/2^state_bits must satisfy |s_hat-s|<=2^(-state_bits-1). Rounding a true state to nearest grid point, including either tie, fulfills that contract. The rule uses the chosen dyadic odds center t0 and outputs integer probability counts summing exactly to Q=2^prob_bits. Offline certification covers a closed interval [t0-2^(-odds_bits-1),t0+2^(-odds_bits-1)] inside the original coefficient domain. The actual runtime uses only its center. The wider interval establishes tolerance to coefficient perturbations in the ideal policy used for the quantization proof; it does not certify arbitrary changes to the runtime program.

## 2. Quantization reserve

For an odds interval [l,h] with l>0, use exact univariate Bernstein coefficient bounds w_i^- <= W_i(s) <= w_i^+ and |W_i'(s)|<=a_i. Reject the candidate interval if any w_i^-<=0; this conservative test can fail even when a polynomial is strictly positive. Define

    Z_min=sum_i w_i^- l^m_i,
    Z_max=sum_i w_i^+ h^m_i,
    q_min=min_i w_i^- l^m_i/Z_max,
    L=sum_i a_i h^m_i/Z_min.

For fixed t in the odds interval, set c_i=W_i t^m_i and Z=sum_i c_i. Differentiating c_i/Z gives

    sum_i |q_i'(s)| <= 2 sum_i |c_i'(s)|/Z <= 2L.

Thus TV(q(s,t),q(s_hat,t))<=L*|s-s_hat|, and each coordinate difference is bounded by the same TV (the vectors have equal total mass). Write E_s=L*2^(-state_bits-1).

The integer runtime computes exact unnormalized rational masses via common integer denominators, then uses largest-remainder apportionment to a total of Q counts. Each probability differs from its ideal value at s_hat by less than 1/Q and the counts sum to Q. Therefore, with q_hat denoting the returned distribution,

    TV(q(s,t),q_hat) <= E_s+n/(2Q),
    |q_i(s,t)-q_hat_i| <= E_s+1/Q.

Let R bound max_i r_i(s)-min_i r_i(s) via exact polynomial Bernstein ranges. The change in expected reward is bounded by R times TV. Reserve

    A=R*(E_s+n/(2Q)),
    lambda=(E_s+1/Q)/q_min.

For lambda<1, every output coordinate is at least (1-lambda)*q_i(s,t)>0. This implies

    KL(p||q_hat) <= KL(p||q)-log(1-lambda),
    sum_i p_i^2/q_hat_i <= (sum_i p_i^2/q_i)/(1-lambda).

Tighten the original gain lower bound by +A, upper bound by -A, and positive trust ratio B(s) by multiplication with (1-lambda). A certificate of these tighter polynomial constraints on the full rectangle proves the original gain and trust constraints for the actual quantized rule at every admissible true s. For varying old weights, the Renyi-2 guard itself is preserved and still implies the requested KL bound. For constant rational old probabilities, the ATG-20 exact KL polynomial equivalence applies. This theorem makes no claim for arbitrary reward tables, nonpolynomial weights, arbitrary rational KL budgets, out-of-domain states, or state-distribution shifts.

## 3. Exact Bernstein cover and runtime

Transform each tightened rational polynomial into tensor-product Bernstein form on the full rectangle using the power-to-Bernstein conversion. Nonnegative coefficients certify nonnegativity everywhere because Bernstein basis functions are nonnegative and sum to one. If needed, subdivide by exact midpoint de Casteljau along alternating axes. The finite checker requires a prefix-free set of binary leaf paths with exact Kraft sum one, reconstructs every leaf, and checks every tightened polynomial's coefficient lower bounds. It recomputes the quantization reserves and binds the complete integer rule to the input policy. A negative coefficient alone does not refute feasibility. Failed enclosure or exhausted subdivision returns UNKNOWN. The underlying ATG-20 cell selection is exact for its one-state/one-odds polynomial fragment; its projection and algebraic root work is not resource bounded by the later subdivision cap.

Search one rational sample per open feasible cell, round to dyadic odds precision in (2,4,6,8,12,16), and try probability precision in (8,12,16,24) with fixed 12 state fractional bits. These are selected engineering budgets, not a globally minimal bit search. Three equality-only fixtures have no open cell, so no rounding-neighborhood rule is emitted. This does not establish that no discrete exact implementation exists; a symbolic witness or other encoding could work for a particular case.

runtime21.py imports only the Python standard library. For integer input, it evaluates the polynomial weight numerators with integer Horner arithmetic, multiplies by integer odds powers with a common denominator, computes divmod of each mass times Q by total mass, and allocates the remaining counts by largest remainders with deterministic index tie-breaking. No exp/log, float, SymPy, or online optimization is required. The reference uses Python arbitrary-size integers. A conservative signed word-width bound follows from bounding each polynomial numerator by sum(abs(coefficients))*2^(degree*state_bits), multiplying by its odds powers, summing the mass bounds and multiplying by Q. Include all grid scales and the odds numerator in the maximum, then add a sign bit. This bounds the integer intermediates of this implementation for the stated input domain. It is an arithmetic width estimate, not a validated native int16/int32 kernel, hardware benchmark, or throughput claim.

## 4. Executed panel

Reuse the seven ATG-20 fixtures and add a deliberately narrow binary policy with gain in [1/6-1/1024,1/6+1/1024], old equal weights, exponents (0,1), ratio 2. Its positive slack admits quantization, but low precision fails the conservative gate.

| Fixture | Outcome | Odds center | Odds fractional bits | Probability fractional bits | Conservative signed bits | Attempts |
|---|---|---|---:|---:|---:|---:|
| log2 | no open cell | | | | | 0 |
| log2_gap | UNSAT | | | | | 0 |
| sqrt2 | no open cell | | | | | 0 |
| interior_contact | no open cell | | | | | 0 |
| interior_conflict | UNSAT | | | | | 0 |
| multiclass | compiled | 3/2 | 2 | 8 | 16 | 1 |
| varying_odds | compiled | 3/2 | 2 | 8 | 29 | 1 |
| narrow | compiled | 2 | 6 | 16 | 25 | 11 |

UNSAT refers to the specified polynomial problem (in sufficient-Renyi mode, it would not establish infeasibility of the weaker KL problem). All three compiled cases passed exact cover verification on a single rectangle, with no subdivision required. The separate positive-polynomial unit fixture exercises nontrivial subdivision.

| Compiled case | q_min lower bound (approx) | Gain reserve | Relative probability reserve lambda |
|---|---:|---:|---:|
| multiclass | .189911 | .005859375 | .020568848 |
| varying_odds | .104918 | .005981445 | .038394928 |
| narrow | .332468 | .000015259 | .000045896 |

The varying-odds case covers the complete true-state interval, including the specified nearest-grid quantization error. It uses a sufficient Renyi-2 trust guard. The other two use exact KL mode. For each compiled rule, 129 grid inputs and 128 half-grid true-state offsets were additionally evaluated by direct rational probability, gain and trust calculations, for 771 point checks total. These are cross-checks rather than the universal proof, which is the complete Bernstein cover and quantization argument. The narrow case with only 2 odds bits and 8 probability bits returns UNKNOWN. The selected 6/16-bit rule is a successful candidate under the search order, not an optimality certificate for minimal precision.

## 5. Reproduction and integrity

From research/dg-atg-rl/atg13, with existing Python, SymPy, mpmath and pytest:

    OPENBLAS_NUM_THREADS=1 python -m pytest -q test_algebraic20.py test_compile21.py
    OPENBLAS_NUM_THREADS=1 python compile21.py
    python -m py_compile runtime21.py compile21.py test_compile21.py

Actual local combined test rerun: seven functions passed in 10.65 s (four prior ATG-20 and three new). Full eight-fixture panel completed; 771 direct rational checks passed. Tests cover the exact tensor Bernstein enclosure, nontrivial subdivision, truncated covers, false quantization reserves, modified odds and weight payloads, equality cases, narrow-margin UNKNOWN and successful adaptive precision, and integer output checks at represented and half-grid true states. py_compile passed. Tested local Git blobs:

- runtime21.py 98ee3ab6c6351eb8adcd59f8c7df2b651af86a01
- compile21.py a3c8c0e5ed5d4d5d1f4a0ea517d3944e3bdfc19e
- test_compile21.py 57b7d433002adcfeeefbb67fd426a3ce22ec5954
- algebraic20.py 34dd8a734779e4c1f2d2c2ee21920dce6109aad3 (unchanged dependency)

Full repository checkout/test blocked by git ls-remote: Could not resolve host: github.com. python -m ruff check . failed: No module named ruff. The proof checker is a reference implementation sharing exact arithmetic and SymPy with the compiler, not independent formal verification or a hardened untrusted-input parser. The runtime trusts a verified rule; no arbitrary program or input-state encoding correctness is established. No production training or measured native speedup. All precision ladders, state bits, new narrow fixture, and reserve choices were selected for the exploratory study.

## 6. Next gate

Implement a standalone fixed-width runtime with checked overflow and an independent bit-level differential oracle; use the same complete continuum certificates. Extend from a single scalar odds coefficient to two independent odds variables and state-dependent polynomial weights, with bounded tensor Bernstein subdivision and explicit UNKNOWN for equality contacts. Compare certificate size and runtime against floating policy evaluation on realistic, operator-approved input families before any optimizer integration. Keep the exact symbolic equality path from ATG-20 for zero-margin cases. This integer compilation is real-algebraic and does not use Schanuel. The conditional prime-log equality primitive from ATG-20 remains the specific Schanuel connection; a general exponential-field optimizer decision backend and a Schanuel-dependent practical learning improvement remain unimplemented.
