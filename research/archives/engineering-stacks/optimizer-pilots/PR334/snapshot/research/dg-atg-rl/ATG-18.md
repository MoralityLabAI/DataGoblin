# ATG-18: certified cost-constrained minimax exploration

2026-12-14 (Asia/Manila). Verdict: RATIONAL_MINIMAX_AND_INVERSE_COST_CERTIFICATES_PASS; ENVELOPE_VARIANCE_DOMINATED_ON_FIXTURE_PANEL; LEARNING_UNQUALIFIED; KEEP_INCUMBENT.

Continuation of 9759ffbd4ebe7a16e241ddb9697e8c7325e63ba1. Read AGENTS.md. Standalone synthetic finite-context CPU study. No model downloads, training-lane changes, checkpoint mutation, accelerator allocation, or generated runs committed.

## 1. Cost-constrained behavior design

ATG-17 proposed mixing the old policy with a candidate-displacement envelope. Here we solve the actual convex minimax variance-proxy problem instead of its envelope surrogate. Fix n contexts, old categorical probabilities p_s, a finite candidate family q_k,s including identity, and nonnegative known action costs c_sa in [0,1]. Let d_ksa=q_ksa-p_sa. The proposal group and candidate family are fixed before independent selection rewards are drawn.

For any positive behavior distribution b_s and bounded policy-invariant contextual reward Y in [0,1], the centered estimator X_k=(d_ksa/b_sa)(Y-1/2), with a drawn from b_s, has the desired mean immediate reward difference after stratified averaging. The ATG-17 variance proxy is

    V_k(b) = (1/(4n)) sum_(s,a) d_ksa^2 / b_sa.

It bounds the average sample variance, not necessarily its exact value. Define C(b)=(1/n) sum_(s,a)c_sa b_sa, a separate known exploration cost, and require b_sa>=kappa p_sa with 0<kappa<1. The old policy is assumed strictly positive. With Cmax>=C(p), solve

    minimize_b max_k V_k(b)
    subject to sum_a b_sa=1, b_sa>=kappa p_sa, C(b)<=Cmax.

All V_k are convex, and the feasible set is compact with positive coordinates. The epigraph is convex. This is a finite policy-design problem, not a general trajectory-policy or online reward-optimization theorem. Known action cost is distinct from the unknown reward and from KL.

For a single candidate with no support floor or cost constraint, minimizing its variance proxy over each simplex gives b_sa proportional to |d_ksa| on nonzero support. For multiple candidates, any nonnegative simplex multiplier lambda defines the weighted coefficients A_sa=sum_k lambda_k d_ksa^2/(4n). With cost multiplier nu>=0, the interior stationarity equation for positive A_sa is

    b_sa = sqrt(A_sa/(xi_s+nu*c_sa/n))

where xi_s is the context normalization multiplier. For a fixed valid positive denominator, impose the support floor by taking max(kappa p_sa, that expression). Zero coefficients or degenerate multiplier cases require the full KKT conditions. This expresses why an envelope is not generally optimal: the squared displacements combine with dual weights on the active variance constraints. The reference solver does not depend on a special-case water-filling implementation.

## 2. Exact rational continuum certificates

Write b0 for a feasible rational proposal and g for the gradient of V_lambda=sum_k lambda_k V_k at b0. Convexity yields V_lambda(b)>=V_lambda(b0)+g dot (b-b0). For every feasible b and any rational lambda>=0 with sum lambda=1, nu>=0,

    max_k V_k(b) >= V_lambda(b)+nu(C(b)-Cmax)
                 >= V_lambda(b0)-g dot b0-nu Cmax
                    + sum_s [kappa sum_a p_sa h_sa+(1-kappa) min_a h_sa],

where h_sa=g_sa+nu c_sa/n. The last line minimizes the tangent over each support-constrained simplex independently: put all free simplex mass on a minimum h coordinate. This is a rigorous lower bound for the full continuous optimum. max_k V_k(b0) is an upper bound. No strong-duality or floating solver correctness assumption is needed to check the two bounds.

Use SciPy SLSQP to propose b0, rationalize and normalize the rows with Fraction, and mix back toward old p if needed to meet floor and budget exactly. A small LP proposes rationalized lambda and nu by maximizing the tangent lower bound. Their quality affects gap size only. The exact checker evaluates rational feasibility, nonnegative multipliers, simplex sum and bounds; it never trusts the reported SLSQP objective. The implementation assumes rational inputs of the described shapes and cost domain. It is a Python arithmetic reference, not an independently formalized checker.

The inverse Pareto problem is also convex:

    minimize_b C(b)
    subject to b in support-constrained simplexes, V_k(b)<=T for every k.

Set T to the exact rational maximum proxy of the cost-limited envelope behavior. For any nonnegative multipliers lambda (no sum-to-one constraint in this inverse problem), C(b)+sum lambda_k(V_k(b)-T) lower-bounds the cost of every feasible b. Its supporting tangent minimizes in closed form on the same simplex floors. SLSQP proposes a feasible cost witness, a known strictly feasible variance witness repairs rounding, and a linear program proposes nonnegative multipliers. The final feasible cost upper bound and tangent lower bound are exact rational calculations. This gives a certificate of cost at matched variance, rather than comparing arbitrary exploration intensities.

For a cost-constrained two-action analytic fixture, p=(.999,.001), q=(.9,.1), cost c=(0,1), Cmax=.05, kappa=.5. The optimum is b=(.95,.05) and the rational tangent lower bound equals its upper bound exactly. This is an explicit unit test.

## 3. Public finite-policy panel

Python/NumPy/SciPy CPU, three contexts, five actions, four nonidentity candidates and identity. Public seeds 9000-9011. Three fixture regimes: random rational policies, candidates moving toward different one-hot actions (disjoint), and a rare-action stress panel with fixed old probability .001 for one action and high cost for that action. Each q mixes p with a target by k/20, k=1,...,4. Floor kappa=.5 and two allowances Cmax-C(p) of .01 and .05, for 72 case records. In the rare regime the policy/cost/reward arrays are fixed across seeds, so its 12 repeats per allowance are identical mathematical problems. This is a diagnostic panel, not 72 independent random trials.

Compare old behavior, uniform mixture, and ATG-17 envelope mixture. The latter two choose the maximum eta<=.5 allowed by the same expected-cost cap. All baselines pass exact support/cost feasibility. The envelope comparison is against this specified mixture rule, not an independently optimized envelope-family eta. Report average maximum candidate variance proxy over each cell and the mean paired fractional decrease of the minimax witness relative to that envelope:

| Regime | Cost allowance | Old | Uniform | Envelope | Minimax | Mean paired decrease vs envelope |
|---|---:|---:|---:|---:|---:|---:|
|Random|.01|.012138|.006364|.006099|.004338|22.68%|
|Random|.05|.012138|.006028|.005081|.004261|15.69%|
|Disjoint|.01|.089959|.054934|.043454|.029366|29.61%|
|Disjoint|.05|.089959|.051661|.037431|.028756|22.78%|
|Rare|.01|3.350054|.326038|.249187|.242265|2.78%|
|Rare|.05|3.350054|.089844|.067379|.059878|11.13%|

Every minimax solve and inverse cost solve reported numerical success; every one of the 72 minimax feasible rational witnesses is strictly better than the envelope by exact rational comparison. The largest certified relative gap (upper-lower)/upper is 1.9673e-5, or 0.0019673%; mean paired variance-proxy reduction across the case records is 17.44%. The inverse cost problems all meet the envelope target in exact arithmetic, with maximum absolute gap 2.249e-7.

### Matched-variance cost

| Regime | Allowance | Envelope expected cost | Inverse optimal feasible cost |
|---|---:|---:|---:|
|Random|.01|.490827|.386799|
|Random|.05|.497910|.404264|
|Disjoint|.01|.457569|.333025|
|Disjoint|.05|.464123|.351273|
|Rare|.01|.011000|.010685|
|Rare|.05|.051000|.044153|

All 72 inverse cost witnesses have lower observed cost than the corresponding envelope, while satisfying its variance proxy target. Costs are arbitrary known normalized action costs, not device energy, measured monetary expenditure, or negative reward.

### Variance is not the whole confidence interval

For N=128*n independent stratified draws and delta=.05, the ATG-17 one-sided Bernstein margin per candidate is

    M_k(b)=sqrt(2 V_k(b) log(K/delta)/N)
            + 2 B_k(b) log(K/delta)/(3N),

with B_k=max_(s,a)|d_ksa|/b_sa. Minimizing max V does not minimize max M. The maximum margin improved in only 50/72 cases compared with the envelope, including 19/24 random, 19/24 disjoint and 12/24 rare. On rare allowance .01, the envelope margin is .175408 whereas minimax variance gives .183597, despite its lower variance. This is a negative result for using variance alone as a selection-confidence objective.

Expected reward of the behavior policy (computed by the evaluator from the fixed synthetic reward table, never supplied to the design solver) can also decrease. E.g. random/.01 means .521964 envelope, .513639 minimax, .480142 inverse; disjoint/.01 means .453110 envelope, .441241 minimax, .446214 inverse. In the rare regime reward equals the costly action indicator; less expected exploration cost at fixed variance also means less expected reward collected during exploration. No actual reward draws or accepted optimizer updates were run in ATG-18; these are analytical expected sampling rewards, not measured training outcomes.

A direct practical extension is to constrain B_k<=H uniformly. For a fixed H>0, this adds only linear floors b_sa>=max_k |d_ksa|/H, so the variance epigraph remains convex and the simplex tangent certificate extends by replacing kappa p with the new floor and 1-kappa with the remaining per-context mass. A bounded search over H gives feasible tradeoff candidates; a global guarantee for the full margin objective requires covering the possible H interval or a separate formulation. This is preferable to assuming the variance-optimal policy automatically gives the best lower confidence bound.

## 4. Verification and reproduction

From research/dg-atg-rl/atg13 with existing NumPy, SciPy and pytest:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q minimax18.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python minimax18.py

Actual local execution: two test functions passed in 0.94 s, including rational primal/dual and inverse cost checks on three fixture families, exact two-action optimum, baseline feasibility comparisons and rejection of a negative multiplier. The full 72-record panel executed successfully, parsed, and all reported bounds were ordered. py_compile passed. Source Git blob d04a630263064a4c273952cdc9bb78b60bb5a033 and SHA256 b814e8fcaa0737c2553026e4d2eccfd060208716ebdd6617fe4e7b52a2b6cfe6; remote readback at 8aedd548a9c2190555921ba4c24d626be0ee8d9c matched the tested blob. Full repository suite could not be retrieved: git ls-remote failed with Could not resolve host: github.com. python -m ruff check . failed with No module named ruff. No generated run files tracked. Fixtures, costs, support floor, cap, confidence sample size and solver tolerances are exploratory author choices.

## 5. Next gate

Keep raw-gradient learning and the separate Prime throughput qualification as incumbent tracks. Before another RL tournament, consider the range-constrained variance frontier above, with measured samples and a reward/cost-aware exploration study. The central original question remains ATG-19: robust optimizer coefficient synthesis over a continuous family of policy states. Finite rational behavior design is a convex real-algebraic problem and requires no Schanuel theorem. A quantified policy problem with true exponential logits, universally quantified continuous inputs, exact equality boundaries, and existential coefficient choices would identify more directly where real-exponential decidability adds capability. Use a bounded interval branch-and-bound reference with explicit unresolved boxes; distinguish strict feasible witness verification from general decision or equality resolution. No verified general exponential decision backend, Schanuel-dependent optimizer, or production learning advantage has been established.
