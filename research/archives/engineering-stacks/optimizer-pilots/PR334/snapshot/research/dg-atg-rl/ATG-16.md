# ATG-16: independent sampled-reward mixture selection

2026-12-14. Verdict: FINITE_PANEL_CONFIDENCE_BOUND_DERIVED; NO_ORACLE_SELECTION_CPU_PASS; MIXTURE_ADVANTAGE_UNQUALIFIED; KEEP_INCUMBENT.
Continuation of a1e43005c698ff6df6acc3395bec6926c1d7e4f0. AGENTS.md read. Standalone public synthetic CPU study. No model downloads, device allocation, training-lane changes, checkpoints, or production optimizer changes.

## 1. A reward estimator with a conditional simultaneous lower bound

ATG-15 selected coefficients using all categorical rewards, an oracle for ordinary RL. Here a proposal group of old-policy actions/rewards constructs the gradient and candidate directions. Freeze a finite panel of K candidate endpoints q_k before drawing a separate selection group. The candidate policy probabilities and old p are known; the reward table is not supplied to selection. Evaluation uses the teacher only after selection.

For n fixed contexts s, m independent old-policy samples per context, N=nm, assume positive p_s on the candidate support, and independent draws of action/reward conditional on this fixed batch, the old policy, and the proposal history. Reward Y lies in [0,1] and its conditional distribution given context and action is invariant across old and candidate policies. This is a contextual-bandit assumption, not a general trajectory-policy assumption. Define the immediate reward gain of q:

    G(q) = (1/n) sum_s sum_a (q_s(a)-p_s(a)) E[Y|s,a].

For likelihood ratio w=q_s(a)/p_s(a), X=(w-1)(Y-1/2) has expectation G after stratified averaging. Subtracting 1/2 is a control variate because E_p(w-1)=0 for each context. To reduce the effects of rare actions, for a fixed cap c>=1 (including infinity), set h_c=min(w,c)-1 and define

    X_c=h_c(Y-1/2)
    bias_c=(1/(2n)) sum_s E_p[(w-c)_+]
    V_c=(1/(4n)) sum_s E_p[h_c^2]
    B_c=max_(s,a) |h_c|.

All three quantities are computable from policies alone. The true gain obeys G >= E[X_c]-bias_c because |Y-1/2|<=1/2. Each sample variance is at most its second moment E[h_c^2]/4, so the sum of variances over N stratified draws is <=N V_c. Each centered sample is bounded in absolute value by B_c. Bernstein's inequality and a union bound over K candidates and L fixed caps give, for t=log(K L/delta), with conditional probability at least 1-delta,

    G(q_k) >= mean(X_(k,c)) - bias_(k,c)
                 - sqrt(2 V_(k,c) t/N) - 2 B_(k,c) t/(3N)

simultaneously for all candidates and caps. In particular the maximum lower bound across caps is valid for each candidate, and selecting the candidate with largest such bound (including the identity policy, whose gain and lower bound are exactly zero) gives nonnegative immediate gain on that fixed state batch on the simultaneous event. The proof uses a conservative inversion of the standard one-sided Bernstein tail. The number of repeated updates must be included in a separate overall failure budget; a 95% per-step bound is not a 95% training-run guarantee. Candidate generation and any cap choice other than taking the maximum across the fixed family must respect the conditioning. Reusing proposal samples to evaluate candidates invalidates this argument.

The implementation uses FP64 and a finite deterministic PRNG seed, not exact probability arithmetic or an interval implementation. The statistical statement assumes exact inputs and independent samples under the described data-generating process. It is not a guarantee under correlated rollouts, reward drift, different state visitation, or a finite-precision violation of policy support. KL constraints alone do not bound the likelihood ratio uniformly. A separate support or exploration constraint may be needed.

## 2. Candidate controller

Use the same 12-unit shared tanh core and frozen 5-action readout as the prior study, but 32 fixed training contexts and 32 disjoint held-out contexts per root. Synthetic teacher labels at depth 3 supply binary rewards through a draw function. Four actions per context generate the baseline-centered REINFORCE gradient. Raw and exact-SVD damped-polar directions are formed from that gradient; the latter uses epsilon=0.25 max(sigma_max,1e-12). Normalize each nonzero direction to operator norm 0.5. No production Prime kernel, AdamW state, persistent momentum, Tensor Trust or RB-Muon compression in this turn.

Build nine convex-mixture rays from the raw and damped direction pair, including both axes. For each ray use a feasible-endpoint nonlinear mean KL bisection, 12 iterations, then evaluate half and full proposed step. Check both depth-2 and depth-3 KL<=0.03*(1-1e-8) at every retained endpoint; depth 1 is independent of the matrix. The candidate set contains up to 19 points including zero. No reward table or selection samples in candidate construction. No global nonlinear ray monotonicity or maximum claim. These checks are FP64 numerical guards, not the rational endpoint checker from ATG-15.

All selection arms choose from this same finite panel, receiving the same rollout sample counts within each root and update. Raw and damped restrict to the corresponding axis plus zero. Axis selects either axis. Mix selects all candidates using independent unclipped centered importance estimates. LCB chooses the maximum of the four confidence bounds for caps {1.25,2,4,infinity}, using delta=0.05 per invocation. Penalty uses .75 empirical gain+.25 LCB (heuristic, no confidence guarantee). Two additional one-step diagnostic arms are reuse (score with the four proposal samples; invalid as a confidence procedure) and oracle (true immediate gain, evaluation-only). An independently drawn audit group estimates the selected gain again, but is not used by the controller.

## 3. One-step sampled selection panel

32 public roots 6000-6031 reused across four sample sizes. Each root and sample-size case uses four proposal actions per context, m in {4,16,64,256} selection actions per context, and a separate audit group of m actions per context. All 128 simultaneous lower-bound comparisons passed against the known synthetic reward table. These cases are dependent across sample sizes; this is a bounded diagnostic, not a measurement of the promised confidence tail. Table values are mean immediate reward gains and bias in percentage points.

| Selection samples/context | Empirical mixture gain | LCB mixture gain | LCB zero fraction | Empirical mixture estimate minus truth | Independent audit minus truth |
|---:|---:|---:|---:|---:|---:|
|4|6.2645|3.6603|31.25%|-0.1101|-0.0860|
|16|6.2654|6.2629|0%|-0.0737|+0.0978|
|64|6.2654|6.2654|0%|+0.0201|+0.0403|
|256|6.2654|6.2654|0%|+0.0329|-0.0158|

The oracle gain and selected-axis gain are both 6.2654 pp at every sample size, because the damped endpoint is best on these particular one-step fixtures. Raw axis obtains 4.6994 pp. Empirical mixture almost always chooses an axis, and independent selection offers no material directional advantage here. At matched selection sample size m=4, proposal reuse overestimates its selected gain by 2.0720 pp versus -0.1101 pp for independent mixture selection. Reuse does not change the selected direction in this panel. These numbers demonstrate an estimation bias issue, not a proved universal sign or size of the bias. The independent audit is conditionally unbiased for a fixed selected endpoint.

On unseen contexts the mean immediate gains at m=4 are 2.5408 pp (empirical mixture), 2.5403 pp (axis), and 1.4560 pp (LCB). Even in this very small problem, fixed-context gain does not equal transfer gain.

### Rare-action stress

Separate fixed-policy diagnostic, 256 public roots, one context, old policy (0.999,0.001), candidate rare-action masses 0.02 and 0.10, reward one only on that action, 128 independent old-policy draws. No KL filtering for this stress case. The true gain of the second candidate is 9.9 pp. 230/256 draws groups (89.84%) never observe the rewarded action. Mean uncapped estimate for the second candidate is 9.1805 pp; high variance makes individual estimates unreliable.

| Ratio cap | Mean LCB, second candidate (pp) |
|---|---:|
|1.25|-2.1436|
|2|-4.2824|
|4|-10.2914|
|Infinity|-319.2448|

Clipping substantially tightens the worst-case confidence penalty in this rare-action regime, but the bound still does not justify the beneficial update: LCB selects zero in 256/256 groups, all bounds below oracle truth. This is a useful negative result. Better exploration or more samples, rather than just optimizer geometry, is needed to resolve the reward. No lower bound on required samples is claimed.

## 4. Repeated training with sampled rewards

12 fresh public roots 6100-6111, 40 updates, 32 fixed contexts, four proposal and sixteen selection actions per context per update, 25,600 sampled actions per arm per root. Common rollout uniforms and initial weights across arms; actions can diverge when policies change. Each arm computes the same full candidate panel and confidence scores, even if selection is restricted to an axis. Hence equal sample and panel budgets, but wall times are not a comparison against an efficient single-axis implementation. No extra audit draws during training. No true reward-table information used to select steps. All 2,880 selected updates come from the numerically checked KL panel. Evaluate exact expected reward using the synthetic teacher on disjoint contexts at depths 2 through 6 (teacher labels fixed at depth 3).

| Arm | K=2 (%) | K=3 (%) | K=4 (%) | K=6 (%) | Zero-step fraction | Interior-mixture fraction |
|---|---:|---:|---:|---:|---:|---:|
|Raw|40.9100|41.9704|40.7220|37.6581|13.54%|0%|
|Damped|39.9823|40.7573|40.1882|37.3899|16.25%|0%|
|Best empirical axis|40.1511|40.7147|39.9470|37.3850|15.42%|0%|
|Empirical mixture|40.1069|40.9850|40.2586|37.4492|15.63%|26.67%|
|LCB mixture|39.0623|40.5224|39.9955|38.8225|73.13%|4.38%|
|Heuristic penalty|40.0498|40.7271|40.0296|37.4825|39.38%|17.29%|

Raw has the highest mean at training depth 3; LCB has the highest at depth 6, with +1.4375 pp versus empirical axis (7/12 paired wins, paired standard error 0.8664 pp) and +1.1644 pp versus raw. Empirical mixture versus axis is +0.2703 pp at depth 3 (8/12 wins, SE 0.1547 pp) and +0.0642 pp at depth 6 (7/12 wins, SE 0.3731 pp). LCB executes only 129/480 nonzero selections; axis executes 406/480. Mean max observed-depth KL is 0.003717 for LCB vs 0.007110 for axis and 0.006875 for empirical mixture. These differences motivate a matched-step-size or matched-number-of-nonzero-updates control before interpreting transfer as an effect of confidence or geometry. There is no established learning advantage, and 95% per-step confidence is not a trajectory-wide certificate.

Mean CPU seconds/root across arms ranged 0.401-0.458 on this host. Each arm computes the same expensive candidate panel; the difference is noisy and fixed-order. These are equal-budget selection diagnostics, not a production wall-time or reward-per-compute win. No actual Prime/AdamW/natural gradient baselines, device kernel, or independent confirmatory panel in this turn.

## 5. Verification and reproduction

Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. From research/dg-atg-rl/atg13, with dependencies installed:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q test_policy_cert.py test_mixture_cert.py controller15.py sampled16.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python sampled16.py

The combined experiment invocation hit the container timeout with no complete JSON. All components were rerun successfully as bounded separate commands, with 128 one-step records, 12 training-root records and 256 rare-action trials; no generated runs committed. To split the run:

    from sampled16 import panel_step, training, rare_panel
    panel = [panel_step(i,m) for m in (4,16,64,256) for i in range(6000,6032)]
    train = [training(i) for i in range(6100,6112)]
    rare = rare_panel()

Actual isolated test result: 11 passed in 3.28 s (nine prior ATG-13/14/15 plus two new). New tests enumerate the expected estimator on two small categorical states, check clipping-bias adjustment and unclipped unbiasedness, and exercise nonlinear candidate and short training replay. py_compile passed. Local Git blob sampled16.py 958b4a4a0f1c95a38d498fb41f8cb0dfba435887; SHA256 fa8dc929cbdde70ca6c09db76165813f87cebc412467f62010ae1f6e8738d943. Connector readback at 4773f61d6a795ddac5d5fa00c8fccf17ab4aa279 matched. Full repository pytest remains blocked: git ls-remote could not resolve github.com. python -m ruff check . failed: No module named ruff. No full lint/CI claim. All roots, candidate family, budgets, architecture, damping, confidence setting and test configurations are author-selected exploratory choices.

## 6. Next gate

ATG-17: compare candidate directions that are genuinely different (cold one-step Tensor Trust, raw/natural, actual Prime and damped/RB-Muon). Use independent proposal and selection samples as above; compare matched-step and matched-realized-KL controls and account for the cost of rejected updates and additional rollout groups. Use a prespecified small fresh-root panel to establish feasibility before a more expensive matched-wall-time tournament. For rare actions, design a behavior-policy mixture with a known support floor and importance weights that correctly target the old and new policies; include the cost and effect of exploration, and never reuse the proposal group as validation. A real model run requires the operator's resource cap and the GDK workflow for training-lane changes. No production optimizer promotion.

The present confidence method uses elementary concentration and finite policy sums, independent of Schanuel. Quantified real-exponential coefficient synthesis remains open.
