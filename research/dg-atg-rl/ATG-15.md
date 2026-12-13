# ATG-15: two-direction Fisher controller and nonlinear KL transfer

2026-12-14 (Asia/Manila). Verdict: AFFINE_CONTROLLER_QUALIFIED_ON_SMALL_PANEL; REPRESENTED_NONLINEAR_ENDPOINTS_CHECKED; MIXTURE_LEARNING_UNQUALIFIED; KEEP_INCUMBENT.

Continuation of cd9c7857e994f237117a3988f5fac819ba2a8821. Read AGENTS.md. CPU-only standalone public synthetic experiments. No model download, device allocation, production training, training-lane edits, or checkpoint changes.

## 1. Cheap two-direction proposal

Let D_s be the matrix with the two candidate action-logit displacements as columns, and p_s=softmax(z_s). For a nonnegative coefficient vector x in [0,1]^2, the exact affine policy is q_s(x)=softmax(z_s+D_s x). Let r_s be immediate categorical reward. Compute

    g = mean_s D_s^T (diag(p_s)-p_s p_s^T) r_s,
    H_j = sum_s w_js D_s^T (diag(p_s)-p_s p_s^T) D_s.

These are the exact first derivative of mean reward and the Hessian of the jth KL constraint at x=0. The quadratic surrogate is max g^T x subject to x^T H_j x <= 2 delta_j and x in [0,1]^2.

For a ray b=(1-t,t), t in [0,1], its maximum quadratic-feasible scalar is

    a(b) = min(1/max_i b_i, min_j sqrt(2 delta_j/(b^T H_j b))).

A zero denominator imposes no constraint. Evaluate 65 evenly spaced t values including both axes, choose the best positive linear-gain ray, or zero. This is a bounded candidate generator for the quadratic problem, not a proof of its continuous optimum. With the selected ray fixed, numerically bisect its exact affine KL budget to 32 iterations, then compare 17 feasible points along that ray using actual categorical expected reward. Include zero. For affine KL, monotonicity on a nonnegative scalar ray follows from convexity and the zero derivative at the origin. Reward itself need not be monotone; the 17 samples are not a global ray-reward certificate.

The controller's initial quadratic constraints need an exact-exponential or actual-model check before accepting a step. The reference uses a small numerical margin. In the small affine panel, choose the best of the mixed candidate and the two individually polished axes, and recheck the selected point with the ATG-14 rational arithmetic. This demonstrates cheap candidate generation with an offline global regret bound, not certified real-time operation.

## 2. An exact-real nonlinear transfer inequality

For fixed old categorical policy p, affine prediction q and actual endpoint q'=softmax(z_aff+e), define rho=max_i e_i-min_i e_i. Let K_aff=KL(p||q) and K_actual=KL(p||q'). There is an exact identity

    K_actual - K_aff = (q-p)^T e + KL(q||q').

The first term is bounded above by rho TV(p,q), where TV is half the l1 distance; Pinsker gives TV(p,q)<=sqrt(K_aff/2). The second is log E_q exp(e)-E_q e, at most rho^2/8 by Hoeffding's lemma. Therefore

    K_actual <= (sqrt(K_aff) + rho/sqrt(8))^2.

For probability weights w_js, summing and applying Cauchy-Schwarz yields

    sqrt(K_actual,j) <= sqrt(K_aff,j) + sqrt(sum_s w_js rho_s^2/8).

Unlike a direct additive bound by rho, this retains a quadratic small-remainder term and a cross term proportional to sqrt(K_aff). For a strict budget delta_j, a sufficient condition is that the right hand side is <=sqrt(delta_j). No assumption that the remainder is independent of logits or state is necessary. This theorem concerns the specified finite observed-state policy; it gives no bound on state distribution shift, reward improvement or floating-point evaluation errors. A measured endpoint remainder is an a posteriori diagnostic and still requires a forward pass.

### Prior remainder bound for a shared tanh core

For a context x and row-vector hidden state h_k(t)=tanh(x+h_(k-1)(t)(W+tD)), t in [0,1], h_0=0. Write u_k=h'_k, v_k=h''_k. Set A=||W||op+||D||op, B=||D||op, H=sqrt(d). For k>=2, bound

    Z_k=A U_(k-1)+B H,
    U_k=Z_k,
    V_k=A V_(k-1)+2 B U_(k-1)+Z_k^2,

with U_0=V_0=U_1=V_1=0. This follows by differentiating the recurrent preactivation twice, using |tanh'|<=1, |tanh''|<=1 and ||z' .* z'||2<=||z'||2^2. The readout R is frozen. The endpoint Taylor remainder in each pair of action logits is bounded by

    rho_k <= (V_k/2) max_(i,j) ||R_i-R_j||2,

where R_i denotes the ith readout column. Combine with the preceding transfer inequality to obtain a sufficient prior KL guard for the whole fixed batch. The formula is deliberately simple and can be loose because it uses worst-case layer norms and global tanh bounds. The implementation evaluates norms and the guard in FP64, not with outward-rounded interval arithmetic; the theorem itself is exact-real. The actual represented endpoint can be certified independently by rational exp/log enclosures, which do not certify the floating computation of logits relative to an ideal real network.

## 3. New affine controller panel

Ten public fixture roots: complementary 5000 (same constructed structure as ATG-14), cancellation 5001, random 5002-5009. Two states with three or four actions, same positive mean and second-state budgets 0.05 and 0.075 as ATG-14. No tuning on these roots. The continuum reference uses the ATG-14 exact interval branch-and-bound, SLSQP proposals, 40-bit enclosures and 1500-box cap; it is checked after clearing its evaluation cache. Each selected controller point (including axis fallback) is checked at 48-bit enclosure precision. These are exact rational interval precisions, not IEEE word sizes.

| Fixture | Selected controller gain (approx) | Certified optimum upper | Certified regret upper |
|---|---:|---:|---:|
|Complementary|0.253445|0.254399|0.000954|
|Cancellation|0.270993|0.271962|0.000970|
|Random 5002|0|0.000675|0.000675|
|Random 5003|0.086404|0.087282|0.000878|
|Random 5004|0.022610|0.023612|0.001002|
|Random 5005|0.027702|0.028430|0.000728|
|Random 5006|0.098789|0.100076|0.001287|
|Random 5007|0.023416|0.024370|0.000954|
|Random 5008|0.061961|0.062935|0.000974|
|Random 5009|0.014693|0.015523|0.000831|

All ten optimum covers verified, with reference gaps <=0.000989. All ten selected controller points passed rational feasibility. Mean certified controller regret upper 0.0009254, max 0.0012867; eight of ten are within 0.001. The simple quadratic proposal before polish violates actual affine KL in five of ten cases. The polished mixed ray improves on the individually polished axes in three of ten; that comparison is numerical, not a strict certified comparison against each continuous axis optimum. Median CPU proposal+polish time 8.85 ms on these tiny fixtures, excluding axes, SLSQP reference and exact checking. No claim of a training throughput improvement.

## 4. Nonlinear recurrent replay

12 new public roots 5100-5111, each reused at delta=0.003 and 0.03. Randomly initialized 12-unit shared tanh core, 16 fixed contexts, five actions, depth 3 with a frozen readout. Reward is a binary indicator of a randomly generated synthetic teacher's depth-3 action label. Sample four actions per context to form a single REINFORCE gradient. Generate two directions from that same gradient: raw, and SVD-based damped polar with epsilon=0.25 max(sigma_max,1e-12). Both are scaled to operator norm 0.5 (zero remains zero). There is no persistent momentum, AdamW, actual Prime kernel, RB-Muon compression, or Tensor Trust direction in this experiment. It is a one-step diagnostic.

Compute depth-2 and depth-3 JVPs and use separate mean KL constraints for the two depths. Depth 1 is independent of W. The reward objective is depth-3 only. The controller knows the synthetic reward label for every action, which is oracle information compared with a real sampled-reward setting. Both baselines and the mixture receive this information. Coefficient domain [0,1]^2, same 65-ray quadratic controller and affine polish as above.

The actual nonlinear endpoint is obtained by executing the shared network at the proposed new weights. Compare: unchecked affine mixture proposal, same proposal with actual endpoint KL guard, same proposal with prior worst-case derivative-bound guard, individually polished and actual-endpoint-guarded axes, and a separate numerical control taking the best feasible endpoint on a 65-point grid along each actual nonlinear axis. The guard uses a 16-iteration feasible-endpoint bisection with 1e-8 relative budget slack if the proposal is outside. It retains a checked feasible endpoint and does not claim the largest feasible step along a potentially nonmonotone nonlinear path. The axis grid is also not a continuous global certificate.

Mean expected immediate reward improvement in percentage points, all on the same fixed contexts:

| KL budget | Affine prediction | Actual unchecked | Actual guard | Prior guard | Best guarded axis | Actual axis grid |
|---:|---:|---:|---:|---:|---:|---:|
|0.003|2.4054|2.4154|2.3911|0.7031|2.3907|2.3101|
|0.03|7.7570|7.5258|7.4820|1.3337|7.4240|7.4564|

| KL budget | Unchecked violating either depth | Guarded mixture violating | Prior guard violating | Mean prior coefficient norm / proposed |
|---:|---:|---:|---:|---:|
|0.003|9/12|0/12|0/12|0.2946|
|0.03|3/12|0/12|0/12|0.1757|

The actual-guard mixture beats the best actual-guarded axis in only 1/12 and 2/12 roots, respectively, using a 1e-10 gain difference threshold. It beats the discretized nonlinear axis grid in 12/12 and 6/12 roots, respectively; much of the small-budget grid advantage comes from finer step selection, and the continuously polished axis control is more informative. No established mixture learning advantage.

All 48 selected nonlinear endpoints (actual and prior guard, 24 root-budget cases) passed the ATG-13 exact rational KL classifier at precision 48 using rationalized old and new represented FP64 logits with exact subtraction, not their rounded FP64 differences. Equal state weights and decimal rational budgets are supplied to the classifier. This is a certificate of KL for the represented endpoint logits only. The analytic remainder and both transfer inequalities were also numerically checked at every evaluated endpoint, including the axis-grid controls. The prior norm guard is far too conservative to serve as the default optimizer on this panel; it shrinks every proposal. The actual endpoint guard uses the budget much more effectively.

## 5. Verification and next gate

From research/dg-atg-rl/atg13 with Python, NumPy, SciPy, pytest and mpmath already installed:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q test_policy_cert.py test_mixture_cert.py controller15.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python controller15.py

Local test invocation used the identical prior test_policy_cert.py from the prior sandbox directory: 9 test functions passed (clean rerun 3.22 s). py_compile passed. The combined test/panel command reached its 200 s container timeout, but the complete panel JSON was present and parsed with all 10 affine rows and 24 nonlinear rows; every replay row is returned after both exact endpoint assertions. No claim of a successful process exit for that combined command. The standalone clean test rerun exited successfully. No generated JSON, activation tensors, weights or private data committed.

Tested controller15.py Git blob 9cdb8f0f899e53e8f246ea595aafcb05ef7199b4, matched connector readback at 0aa092eeaf8a61d3eb843d0553f19e2f1663dd7b. Local unchanged dependencies mixture_cert.py, panel14.py, policy_cert.py and test_mixture_cert.py matched the prior report's Git blobs. Full repository suite blocked by git ls-remote "Could not resolve host: github.com"; python -m ruff check . failed with "No module named ruff". No full lint or CI claim. All architecture, public seeds, budgets, ray counts, damping and safety margins were selected for the exploratory experiment.

Next: develop a sampled-reward controller that does not use the full categorical reward table (independent rollout groups, variance and held-out bias audit). Include actual Tensor Trust or RB-Muon directions, compare raw/natural/AdamW/Prime baselines with independently tuned feasible steps, and measure fixed rollout and wall-time budgets in a small recurrent training study. Separate the numerical endpoint guard from the costly rational offline checker. Investigate tighter per-context remainder bounds only if a pre-evaluation certificate is needed. Robust quantified coefficient synthesis over continuous input families is a separate mathematical study: the current results use finite rational intervals, convexity, Pinsker and Hoeffding, not Schanuel. No general exponential-field decision procedure or Schanuel-dependent algorithm has been implemented. No optimizer promotion.
