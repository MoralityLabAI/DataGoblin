# ATG-17: candidate-aware exploration and multi-direction optimizer tournament

2026-12-14 (Asia/Manila). Verdict: BEHAVIOR_ESTIMATOR_CPU_PASS; RARE_ACTION_EXPLORATION_POSITIVE; RECURRENT_MIXTURE_SUPERIORITY_UNQUALIFIED; KEEP_INCUMBENT.

Continuation of 4299dabd4751d2b3d38c3b06c87f08fdedded8e0. Read AGENTS.md. Standalone public synthetic CPU research. No checkpoint, model download, production activation, training-lane change, GPU/TPU allocation, or optimizer migration.

## 1. Candidate-aware behavior sampling

ATG-16 sampled both the proposal and independent selection groups from the old policy p. This can make a valuable rare action almost unobservable, even after clipping importance ratios. Instead, freeze a finite candidate family q_1,...,q_K before collecting selection rewards. For context s and action a write

    d_ksa = q_k(a|s)-p(a|s),
    e_sa = max_k |d_ksa|,
    T_s = sum_a e_sa.

Use behavior

    b(a|s) = (1-eta)p(a|s) + eta e_sa/T_s,  0<=eta<1,

and set b=p if T_s=0. This behavior is calculated from candidate probabilities alone. It does not require labels or an oracle reward table. The proposal group is still sampled from p. All candidates and b are fixed conditional on the proposal history before the independent selection group is drawn.

The envelope distribution e/T minimizes sum_a e_sa^2/b_sa over probability vectors on the active action support: Cauchy-Schwarz gives the lower bound T_s^2, with equality when b is proportional to e. Mixing with p preserves support. This is an envelope variance proxy, not a proof of minimax optimality over the original finite candidates. For eta>0, on every state with T_s>0,

    max_(k,a) |d_ksa|/b_sa <= T_s/eta,
    sum_a d_ksa^2/b_sa <= T_s^2/eta.

The second bound follows from |d_ksa|<=e_sa and b_sa>=eta e_sa/T_s on positive envelope entries. For eta<1, the same sum is also bounded by (1-eta)^(-1) sum_a d_ksa^2/p_sa. These bounds concern estimation of differences, not the reward of executing behavior b itself.

For Y in [0,1] with a policy-invariant conditional reward distribution given context and action, define

    X_k = (d_ksa/b_sa)(Y-1/2),  a sampled from b_s.

The expectation equals the immediate reward difference of q_k and p, because sum_a d_ksa=0. With n fixed contexts and m independent stratified samples per context, let N=nm, V_k=(1/(4n)) sum_(s,a) d_ksa^2/b_sa and B_k=max_(s,a)|d_ksa|/b_sa. The ATG-16 Bernstein proof applies directly:

    G(q_k) >= mean(X_k) - sqrt(2 V_k log(K/delta)/N)
                         - 2 B_k log(K/delta)/(3N)

simultaneously for all K candidates with conditional probability >=1-delta. The identity candidate has zero bound. This experiment uses no clipping; behavior-aware clipped bounds are a separate extension. The assumptions include finite fixed contexts, independent conditional samples and known positive behavior probabilities. The implementation uses FP64 and a PRNG, not interval-certified probability arithmetic. This statement does not cover changing trajectory-state distributions or correlated rollout groups. Per-update confidence delta=0.05 is not a training-run guarantee. Exploration can change reward collected during sampling; it is an evidence-collection policy distinct from the accepted target policy.

## 2. Rare-action diagnostic

Same fixed two-action stress problem as ATG-16: p=(0.999,0.001), candidates with rewarding-action mass 0.02 and 0.10, true gain of the latter 0.099. Here the envelope is exactly (0.5,0.5). 512 public roots 8000-8511, 128 behavior samples per root, four eta settings with shared uniforms. No KL gate in this stress problem. Reward one only on rare action. The old-policy arm uses an uncapped bound; ATG-16's separate clipped old-policy bound also abstained on its rare panel.

| eta | Rare action mass under behavior | No observed reward | Nonzero LCB selection | Mean LCB of larger candidate (pp) | Variance proxy of larger candidate |
|---:|---:|---:|---:|---:|---:|
|0|0.001|89.0625%|0/512|-241.2442|2.452703|
|0.25|0.12575|0%|512/512|4.4466|0.022288|
|0.5|0.2505|0%|512/512|6.1439|0.013051|
|0.75|0.37525|0%|512/512|6.7401|0.010452|

At eta=0.5 the known variance proxy is 187.94x smaller than the old-policy proxy. All 2048 simultaneous comparisons were below the synthetic oracle gains. This is a constructed diagnostic, not an empirical calibration of the confidence level or a real RL sample-efficiency result. No extra samples were used. In the stress case behavior itself is beneficial because the rare action is rewarding; other environments can make exploration costly. The reward label is used only by the sampled environment and the evaluator. No oracle reward access in the selection rule.

## 3. Actual multi-direction recurrent comparison

12 fresh public roots 8200-8211; 30 proposal/selection rounds per arm; 24 fixed training and 24 disjoint test contexts; 12 hidden units, 144 trainable shared weights, five actions, frozen readout. Random teacher labels at depth 3 define binary rewards. Train the policy at depth 3 and evaluate expected reward at depths 2/3/4/5/6 using the same teacher labels. Four old-policy proposal samples per context (two independent groups); 16 separate selection samples per context. Shared initial conditions and random uniforms within root; policies and sampled actions diverge. Total 3960 rounds and 1,900,800 sampled actions, counting all 11 arms. This remains a toy contextual bandit and is not a language-model experiment.

Six direction families are constructed each round:
- Raw sampled REINFORCE ascent with a fixed reward baseline 0.5.
- Adam first/second moments (0.9/0.999), bias correction, epsilon 1e-8; zero weight decay. This is an Adam direction control, not a tuned AdamW training schedule.
- Natural gradient using the average Fisher matrices at depths 2 and 3 and ridge max(0.1 trace(F)/144,1e-8).
- Prime v0.12 CPU BF16 mathematical kernel, copied coefficient table and torch.addmm operation order from the pinned DataGoblin muon_variants.py blob e3e18dccbb273228794bc8e58e57939715c70953 at 61744388869340bed6a7634d0e8a6b45fd537901. Use m_t=0.95 m_(t-1)+g_t and Nesterov input 0.95 m_t+g_t. FP64 host state in this reference, BF16 direction calculation. No native accelerator parity or full production trainer comparison.
- Full damped polar of the same Nesterov input, damping 0.25||M||F. This is the RB-Muon target; no compressed kernel trial. With 24 contexts and two active uses, the conservative span cap at width 12 rejects the factor row count.
- Cold one-step Tensor Trust using actual whitened depth-2/3 Jacobians and their difference, clipped spectral prox, lambda=0.25||M||F/||L||op, mu=max(0.5||M||op,1e-12), and epsilon=0.25||g_a-g_b||op (uncalibrated). One projected dual step with Lipschitz constant ||L||op^2/mu, retain the better primal point and report its numerical gap. Dense Jacobian/eigenvalue reference for small dimensions; not a production matrix-free kernel.

Each nonzero direction is normalized to operator norm 0.5. Add three equal-weight midpoint directions mixing Tensor Trust with raw, Prime and damped. For nine rays evaluate the feasible full and half steps plus zero, for 19 candidate endpoints. Guard actual mean KL at both depths 2 and 3 by a 0.03 budget with numerical slack and 14 bisection iterations as needed. Smaller endpoint checked independently. No assertion of global monotonicity in nonlinear weights, no exact rational KL check in this experiment. Optimizer moments advance once per proposal draw, even on abstention; this is an explicit experimental convention. All directions are calculated in every arm; they are not separate independently tuned full optimizers.

Behavior is eta=0.5 except the old-policy LCB arm (eta=0). Raw, Adam, natural, Prime, damped and Tensor Trust arms use empirical gain to choose zero/half/full on their own axis. Axis chooses among all six axes. Mix chooses among all 19 endpoints using empirical gain. LCB arms select the largest simultaneous bound over all 19. The matched arm is a retrospective control: replay the LCB-explore realized per-round maximum KL schedule, including zeros, on the empirical best axis, using its guarded full ray and shortening to the target. It cannot increase beyond that ray cap or force a nonzero direction if none was chosen. The schedule is derived from the paired trajectory and thus not a deployable controller or an independent confidence experiment. Compare realized aggregate intensities, not a claim of exact per-round matching.

## 4. Results

Mean held-out expected reward (%), abstentions and realized maximum of the two observed-depth mean KL values, across 12 roots:

| Arm | K=2 | K=3 | K=4 | K=6 | Zero fraction | Mean max KL |
|---|---:|---:|---:|---:|---:|---:|
| Raw |42.9283|42.8576|41.0246|37.6685|3.33%|0.007673|
| Adam |42.5133|40.7527|38.6631|36.2213|2.78%|0.004434|
| Natural |38.3383|41.4328|38.4938|36.6624|0.28%|0.001942|
| Prime-style BF16 |39.1906|39.6348|36.4033|33.8642|9.17%|0.006231|
| Full damped |41.0132|39.8548|37.5984|34.8028|4.72%|0.004877|
| Tensor Trust |41.4751|40.5131|38.5315|36.1879|1.11%|0.004024|
| Empirical axes |40.8908|41.7186|39.5673|35.8318|0%|0.005691|
| Empirical mixtures |40.9764|41.3347|38.6349|35.7049|0.28%|0.005553|
| LCB old policy |40.7902|42.0915|40.0972|36.5303|41.67%|0.004266|
| LCB exploration |40.8585|41.8367|39.9395|36.0525|26.67%|0.004482|
| Matched retrospective axis |40.4864|41.7303|39.2660|35.3629|26.67%|0.004388|

All selected actual endpoints passed the numerical KL check in the experiment. Raw wins the mean at every evaluated depth (including depth 5, 39.4860%). At K=6, explored LCB versus raw is -1.6160 pp, paired SE 1.3311 pp, 4/12 wins. Empirical mixture versus empirical axis is -0.3840 pp at K=3 and -0.1269 pp at K=6; no mixture superiority.

The explored LCB accepts 264/360 rounds, old-policy LCB 210/360. Its average maximum candidate variance proxy is 0.003462 versus 0.006203 for old LCB, an observed 44.2% reduction (different trajectories; not a paired same-state estimate). Despite less abstention, exploration LCB is -0.2547 pp at K=3 and -0.4778 pp at K=6 relative to old LCB; paired SEs 0.6538 and 0.9979 pp. The rare-action result does not transfer automatically to training.

The retrospective matched control achieves the same 26.67% zero fraction and mean realized KL 0.004388 versus 0.004482 (about 2.1% lower). Explored LCB is +0.1064 pp at K=3 (7/12 wins, paired SE 0.6339) and +0.6895 pp at K=6 (5/12 wins, SE 1.1614). This small public panel provides no reliable confidence-selection advantage after accounting for intensity. All arms compute the entire direction family and candidate panel, so CPU elapsed time (mean 0.426-0.539 s/root depending on arm) is not a fair efficient optimizer comparison. No matched-wall-time or accelerator gain is established. The root panel was specified in the experiment source, not independently preregistered; all thresholds and architecture are author choices.

## 5. Verification and reproducibility

Source: research/dg-atg-rl/atg13/tournament17.py. Python with NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu, pytest 9.0.2, one BLAS and Torch thread. From the atg13 directory:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tournament17.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tournament17.py

The full combined local invocation reached the container timeout before returning JSON. Recovered by running rare() and experiment(seed) in separate bounded commands; one command timed out after the final output but all its root files were present. Parsed 12 complete training records and all four 512-root rare panels. A deterministic replay of root 8200 reproduced all reward entries to 1e-14 absolute tolerance. No generated JSON or model state committed. Two new isolated test functions passed in 2.57 s on clean rerun: exact enumeration of behavior estimator expectation, identity bound, recurrent JVP finite differences, zero Prime direction and short nonlinear replay. py_compile passed. Full prior ATG suite was not available in this clean sandbox. Full repository pytest unavailable: git ls-remote failed with "Could not resolve host: github.com"; Ruff failed with "No module named ruff".

Local Git blob f524ddd23cc9c11302b1daf6585973a0c4cd75f1 and SHA256 31cc4f92711f1073b05e345a4a1dbb516023b7114dd012edf60d2d1ca328b3c5, connector readback at e86a8a025070a16b88924cc143e91f059bf04ac1 matches. No promotion. No model weights, hidden seeds, protected data or generated runs tracked.

## 6. Next gate

The repeated negative optimizer comparisons are useful evidence for narrowing the research. Keep the raw-gradient KL baseline, Prime throughput track and residual-whitening kernel separate. Before another model tournament, investigate the convex minimax behavior design (rather than the envelope proxy), with a cost constraint on exploratory behavior, and compare at matched candidate variance and actual collected reward. A subsequent finite-horizon trajectory extension must use correct trajectory or state-distribution importance weighting; the present fixed-context result cannot be carried over by replacing the action probability alone.

The original Schanuel-related question is still open. ATG-19/20 should prioritize a bounded quantified exponential-policy synthesis benchmark over a continuous input family, with strict-feasibility interval witnesses, explicit unresolved equality boundaries, and a formal specification in the real exponential field. Compare practical interval or convex methods and identify which question genuinely needs a real-exponential decision procedure. No such decision backend or Schanuel-dependent learning result has been obtained. Any real model run needs operator resource cap, independent evaluation and GDK workflow for lane changes.
