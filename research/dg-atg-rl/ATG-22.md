# ATG-22: two-coefficient continuum certificates and checked native integer execution

Status: **CPU reference qualification complete; no production optimizer promotion.**

Parent research baseline: `796361afff700a86f209be57a72339e75e009bba` (ATG-21).
The experiment extends the single-odds compiler to two independent odds variables, multiple reward constraints, and one continuously varying state coordinate. A native C kernel now executes the compiled rules using checked signed 64-bit integer arithmetic.

## Algebraic construction

Let (W_i(s)>0) be rational polynomials on (s\in[0,1]), and let (a_i,b_i\) be nonnegative integer exponents. Define the old policy by (p_i=W_i/Z_0), and the proposed policy by
```text
Z0 = sum_i W_i(s)
M_i = t^a_i u^b_i
Z1 = sum_i W_i(s) M_i
q_i = W_i(s) M_i / Z1
```
Both odds variables are positive. A lower or upper bound on any polynomial reward-vector gain is polynomial after multiplication by the positive denominator (Z_0 Z_1).

Writing A=max_i a_i, B=max_i b_i, and K=t^A u^B, the order-two Renyi ratio constraint sum_i p_i^2/q_i <= C(s) becomes
```text
C(s) Z0^2 K - Z1 sum_i W_i(s) t^(A-a_i) u^(B-b_i) >= 0.
```
By Jensen's inequality, KL(p||q) <= log(sum_i p_i^2/q_i). This is a sufficient KL guard and may exclude valid updates under the exact KL constraint.

### Quantization reserve and certificates

For a closed positive odds rectangle, Bernstein bounds give lower and upper unnormalized mass bounds and hence q_min > 0. If the true state is rounded to its nearest grid point (including endpoints), a conservative derivative bound L yields state-rounding TV error e_s = L 2^(-sb-1). Largest-remainder allocation to Q=2^pb counts preserves normalization, has coordinate error at most 1/Q, and contributes at most n/(2Q) TV error.

For a reward range R, reserve R(e_s+n/(2Q)) in each gain bound. Set loss=(e_s+1/Q)/q_min and reject loss>=1. The executed probability of each action is at least (1-loss) times its ideal probability; tightening C to C(1-loss) therefore suffices for the executed Renyi constraint.

All tightened inequalities are checked over the complete three-dimensional box (state and two odds). Exact rational tensor Bernstein coefficients certify nonnegativity. If necessary, dyadic de Casteljau subdivision alternates axes. The checker recomputes coefficients and checks that leaf paths are prefix-free, distinct and have Kraft sum one. It also reconstructs the integer payload from the original problem. Search uses a finite center list and precision ladders; a missing certificate produces UNKNOWN. The default subdivision cap is 511 visited nodes and depth 12 per candidate. This is a bounded certificate search, not complete quantifier elimination or a resource guarantee for arbitrary symbolic inputs.

### Why two independent coefficients matter in this fixture

For the complementary fixture, p=(1/3,1/3,1/3), q=(1,t,u)/(1+t+u), and the two reward vectors separately reward actions 1 and 2. Both gains must be at least 1/25. With t=1 and u>=1, q_1<=1/3; the analogous obstruction holds when u=1. Neither coordinate axis in the positive-update domain can meet the requirements. The simultaneous update t=u=2 gives q=(1/5,2/5,2/5), both gains 1/15, and Renyi ratio 10/9.

For the equality-only fixture both gains must equal 1/15. The unique ideal policy is the same rational policy at t=u=2. Its denominator 5 prevents exact dyadic probability counts at any finite probability bit width. The positive-margin compiler appropriately returns UNKNOWN; the ideal feasibility and dyadic execution obstruction here follow independently by elementary algebra.

## Native execution

`atg13/runtime22.c` implements common-denominator Horner evaluation, two dyadic odds factors and deterministic largest-remainder allocation. The C11 kernel supports 1-16 actions, common polynomial degree at most 8, two exponents per action in [0,8], and bit-scale limits of 30. It uses GCC/Clang checked add/multiply intrinsics, returns -1 for invalid inputs and -2 for arithmetic overflow, and writes no output on failure. Raw C callers must supply valid buffers; the Python wrapper checks their shape and representability.

For degree d, state scale H, odds numerators N_j and denominators D_j, and exponent maxima E_j, bound all mass arithmetic using
```text
M = sum_i (sum_k |c_ik|) H^d product_j N_j^e_ij D_j^(E_j-e_ij).
```
The compiler requires signed width 1+bit_length(max(M Q,H^d,H,Q,N_j,D_j)) <= 64. This is a conservative sufficient integer bound. The native runtime independently checks intermediate arithmetic. No floating point, arbitrary-precision library, logarithms, or exponentials are required inside the kernel.

## Reproduction results

All three positive-margin rules have one-leaf continuum certificates.

| Fixture | Odds center (t,u) | Odds fractional bits (each) | Probability bits | State bits | Conservative signed bits | Attempts |
|---|---|---:|---:|---:|---:|---:|
| Complementary | (2,2) | 2 | 12 | 12 | 20 | 14 |
| State-varying | (2,2) | 2 | 8 | 12 | 30 | 13 |
| Narrow margin | (2,2) | 8 | 16 | 12 | 36 | 96 |
| Equality only | UNKNOWN | | | | | 15 |

The equality case searches only the known ideal center (2,2). The other cases search the 3x3 list of centers from {3/2,2,5/2}, odds bits (2,4,6,8,12), and probability bits (8,12,16). These are author-selected bounded search settings. The returned widths are sufficient, not proven minimal.

Native C differential checks:
- 3 new rules and 3 lifted ATG-21 rules, each evaluated at every one of 4097 representable state inputs: 24,582 exact matches against an independent rational oracle. The legacy rules also match the prior arbitrary-precision runtime.
- 200 deterministic random positive polynomial rules, five states each: 1,000 further native matches.
- 195 direct rational gain, positivity and Renyi checks at represented states and half-grid true states for the three new rules.
- Additional tests cover nontrivial tensor subdivision, truncated certificates, altered payloads, deterministic remainder ties, overflow and invalid inputs.

Local suite: **11 passed in 17.45 seconds**, including the seven previous ATG-20/21 tests and four ATG-22 tests. GCC 14.2.0, Python 3.13.5, CPU. The native shared library was built with `-std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC` in a temporary directory.

```bash
cd research/dg-atg-rl/atg13
OPENBLAS_NUM_THREADS=1 python -m pytest -q test_algebraic20.py test_compile21.py test_two_odds22.py
python -m py_compile two_odds22.py test_two_odds22.py
```

Tested Git blobs, independently read back at code commit `f4bcfc442a5ea5f53cc5f48c76f7f1fe461628a1`:
- runtime22.c: `09439bb514d2f9014983fccf924925172717400a`
- two_odds22.py: `b43432c0f79c257fefc6252ba561cad91ff5bc0c`
- test_two_odds22.py: `ccef07030e6935f15d22c427073dd40ee8d3413f`

Full-repository tests were blocked by container DNS resolution of github.com; Ruff is unavailable in the local environment. The checker shares the polynomial arithmetic implementation with the compiler, and there is no Lean proof or hardened adversarial-input parser. The native kernel was tested on CPU only; there is no measured throughput, accelerator qualification, real training, or optimizer superiority claim. This construction uses real-algebraic certificates and does not require Schanuel. The conditional prime-log equality primitive of ATG-20 remains separate.

## Next gate

Study the cost of certificate generation as dimensions and polynomial degrees grow. A fair native benchmark against equivalent floating-point policy computation should include dispatch, certificate and quantization overhead. Then qualify the certified update on a small recurrent policy under the existing operator-controlled resource gates, using sampled reward, held-out policies and matched-compute baselines. Keep production optimizers unchanged until learning and wall-time evidence supports promotion.
