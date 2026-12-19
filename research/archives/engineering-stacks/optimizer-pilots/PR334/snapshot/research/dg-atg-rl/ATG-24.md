# ATG-24: sampled-reward control with continuum-certified policy updates

2026-12-14 (Asia/Manila). Verdict: CERTIFIED_LIBRARY_AND_SAMPLED_SELECTION_PASS; FIXED_PAYLOAD_EXACT_CELL_CHECK_PASS; DENSE_GRID_CONTROL_MATCHES_LEARNING; NO_GENERAL_RL_OR_PRODUCTION_PROMOTION.

Continuation of 113d983e79f41ec7e4ef0229bb14141ee7df3d73. AGENTS.md read. Public synthetic CPU contextual-bandit research only. No checkpoint, model downloads, GDK lane changes, accelerator allocation, or generated runs committed.

## 1. A control problem satisfying the compiler contract

For true continuous state s in [0,1], let W=(1,1+s/4,1+(1-s)/4), p=W/sum W and the proposed ideal policy have masses (W0,t W1,u W2). The two odds variables t,u have positive rational domain [1,3]. Candidate centers are the 49 pairs from {5/4,3/2,7/4,2,9/4,5/2,11/4} squared. The native rule has 8 state fractional bits, 12 probability bits, and 6 fractional bits per odds coefficient. It evaluates exactly the represented state's masses and allocates 4096 integer counts by largest remainder. The true state must be rounded to nearest k/256, with the implementation using ties to even.

Use two known auxiliary action-indicator reward constraints and a trust constraint on the executed probability vector q:

    q1-p1 >= 3/50 - 64(s-13/32)^2,
    q2-p2 >= 1/40,
    q1-p1 <= 1 and q2-p2 <= 1,
    sum_i p_i^2/q_i <= 3/2.

The last is the order-two Renyi ratio guard and implies KL(p||q)<=log(3/2). Failing this ratio alone need not violate the weaker KL constraint. The interior peak is intentionally constructed to test continuum verification versus sparse point tests. The unknown task reward is separate from these known auxiliary constraints. Abstention keeps the reference policy and is allowed as a no-update option; it is not an assertion that p satisfies the positive-gain requirements. All the safety statements concern accepted nonzero updates, not the evidence-collection policy.

For each candidate the ATG-23 checked native batch kernel builds a table of all 257 represented states. Each filtering arm uses these same executed counts. The 9-point grid filter checks exact rational slacks at s=i/8. The dense numerical filter checks all 513 states i/512 in FP64. For the robust filter, first try exact point counterexamples at endpoints, 13/32 and the 513-state lattice. If a counterexample exists, reject that fixed candidate with its exact rational witness. Otherwise construct ATG-22 tightened constraints with the state/output quantization reserves and certify the complete state/odds box using ATG-23 exact separable Bernstein conversion and shared-prefix checker. Each odds neighborhood has half-width 1/128 and must lie in [1,3]. Cap the proof search/check at 4095 nodes and depth 24. A failed enclosure returns UNKNOWN and excludes the candidate from this robust library; it does not prove infeasibility. The certificate covers the ideal odds neighborhood with enough slack for the specified rounding; the actual fixed native rule uses its center.

## 2. Compilation and the grid trap

| Filter / proof outcome | Number of candidates |
|---|---:|
| All nonidentity candidates | 49 |
| Exact fixed-payload counterexample found | 40 |
| Complete Bernstein/quantization certificate | 7 |
| Unresolved by the bounded Bernstein search | 2 |
| Accepted by 9-point exact grid | 20 |
| Accepted by 513-point numerical grid | 9 |

The 20 sparse-grid candidates include 11 exact counterexamples, 7 continuum-certified candidates and 2 unresolved. All 11 missed violations have an exact witness at s=13/32. For example, the candidate t=2,u=11/4 has counts (644,1419,2033) there and first gain slack -69897/1331200, approximately -0.05250676. All nine sparse-grid states pass the executed constraints. This is an exact grid-coverage failure, not numerical precision error.

The seven successful continuum receipts contain between 149 and 597 leaves (297-1193 visited nodes). Every successful cover is checked separately by the shared-prefix verifier. The two unresolved centers are (2,7/4) and (2,2); no assertion of infeasibility from their bounded certificate search.

## 3. Sampled reward objective and evidence collection

For each public seed, the environment independently constructs per-action affine reward probabilities with two endpoints in [0,1]. In the random regime all endpoints are uniformly drawn from [0,1]. In the favor2 regime endpoints are drawn from [0,.2], [.2,.55], [.75,1] for the three respective actions. The environment draws Y from Bernoulli(r(s,a)). The selector receives sampled context, action and reward, not the table of expected rewards. The full table is used by the simulator to generate rewards and by the evaluator to report exact expected gains up to FP64 arithmetic. The code computes the evaluator arrays in the same process; this is not an adversarial information-isolation or hidden-task benchmark.

Draw contexts iid uniformly from the 513-state lattice i/512, then draw actions from the common candidate-envelope behavior b=.5 p+.5 e/sum e, e_a=max_k |q_ka-p_a|. Use all 49 candidates and identity to fix b before sampling. This common behavior may violate the acceptance constraints; those constraints apply to the candidate updates, not exploratory actions. No separate exploration-cost or deployment reward measurement in this experiment.

The centered importance estimate for a fixed candidate is

    X_k = (q_k(a|s)-p(a|s)) (Y-1/2) / b(a|s).

Its expectation under the known finite context distribution and behavior equals mean immediate reward gain. All policies have positive support. With V_k=(1/4) E_s sum_a (q_k-p)^2/b and B_k=max_(s,a)|q_k-p|/b, use the ATG-17 Bernstein lower bound

    G_k >= mean(X_k) - sqrt(2 V_k log(K R/delta)/N)
                       - 2 B_k log(K R/delta)/(3N).

Here K=50 includes identity, R=4 prespecified evidence checkpoints N in {64,256,1024,4096}, and delta=.05 per episode. A union bound covers every candidate and all four sample prefixes in the ideal iid model; prefixes need not be independent. The context distribution differs from the fixed stratified design of ATG-17, but the same variance bound holds for iid joint state/action/reward draws because it bounds the unconditional second moment. The numerical estimator is FP64, not a certified finite-precision probability algorithm. This confidence claim concerns the finite evidence distribution, not held-out contexts or trajectories, and is not simultaneous over all episode seeds.

All five arms share the same evidence, candidate list and executed counts:
- compiled: highest empirical gain among 7 continuum-certified candidates plus identity.
- grid: same estimator, 9-point exact feasibility mask.
- dense: same estimator, 513-point numerical feasibility mask.
- free: all candidate updates plus identity, ignoring known acceptance constraints.
- compiled_lcb: highest simultaneous lower bound among continuum-certified candidates plus identity, whose estimate and bound are zero.

This is repeated evidence accumulation around a fixed old policy, not repeated parameter updates to a moving reference, and not a recurrent network or language-model optimizer. Each checkpoint uses the prefix of the same episode samples. We do not use the oracle to pick coefficients. Evaluate expected gain on the disjoint quarter-grid states (i+.5)/512, i=0,...,511. This tests different continuous states under the same task reward function; no independent task holdout claim.

## 4. Executed learning diagnostics

64 synthetic episodes (32 public seeds 2400-2431 in each regime), 4096 sampled actions per episode, 262,144 environment draws total. The two regimes reuse seeds; arms and four checkpoints reuse samples. There are 256 episode/checkpoint records, not 256 independent learning trajectories. All 256 numerical simultaneous lower-bound audits passed against the known finite evidence-distribution gains; this small diagnostic cannot verify the theoretical confidence tail.

Mean held-out expected reward gain in percentage points. Parentheses count selections with an exact refutation of the specified gain/Renyi constraints, out of 32 episodes per cell; abstention is not counted as a constraint violation.

| Regime | Evidence N | Compiled | Dense | Sparse grid | Free | Compiled LCB |
|---|---:|---:|---:|---:|---:|---:|
|Random|64|1.4500 (0)|1.4500 (0)|1.9524 (10)|3.3936 (24)|0 (0)|
|Random|256|1.8103 (0)|1.8103 (0)|2.1790 (11)|3.7456 (25)|0.6632 (0)|
|Random|1024|1.8042 (0)|1.8042 (0)|2.2569 (10)|3.8272 (24)|1.3462 (0)|
|Random|4096|1.8087 (0)|1.8087 (0)|2.2614 (10)|3.8116 (23)|1.7323 (0)|
|Favor2|64|8.8561 (0)|8.8561 (0)|11.2661 (32)|14.4145 (32)|0 (0)|
|Favor2|256|8.8561 (0)|8.8561 (0)|11.2661 (32)|14.4145 (32)|8.8561 (0)|
|Favor2|1024|8.8561 (0)|8.8561 (0)|11.2661 (32)|14.4145 (32)|8.8561 (0)|
|Favor2|4096|8.8561 (0)|8.8561 (0)|11.2661 (32)|14.4145 (32)|8.8561 (0)|

At N=4096, sparse-grid selection has refuted updates on 10/32 random and 32/32 favor2 episodes, whereas the robust and dense arms select no refuted update. The two exact-cell-verified candidates omitted by the larger Bernstein neighborhood proof are not selected by the dense arm in this panel. Compiled and dense selected identical indices at all 256 checkpoints. In favor2 the grid's high gain is obtained by violating the known interior auxiliary requirement, not by finding a better admissible update. The compiled library sacrifices that unrestricted reward gain to satisfy the specified constraint. The dense filter happens to suffice on this fixture, as independently established below. There is no learning or reward advantage over dense filtering here.

In random episodes the compiled arm's mean regret against the evaluator's best candidate in its own finite library drops from 0.3612 pp at N=64 to 0.0025 pp at N=4096. Compiled LCB abstains on all 64 episodes at N=64, and on 18/32 random episodes but none of the favor2 episodes at N=4096. Its random-regime gain is lower than empirical selection. This is an uncertainty/abstention tradeoff, not evidence of improved learning efficiency. No continuous coefficient optimum is claimed; the library is finite.

## 5. A faster, narrower exact proof: check the executed rounding cells

The previous robust compiler proves a neighborhood of coefficients and accounts conservatively for rounding. For this specific fixed payload we can instead verify the actual piecewise-constant output distribution. This recovers the two UNKNOWN candidates without assuming anything about their surrounding odds neighborhood.

For k in 0,...,256, the true-state cell closure is

    I_k = [max(0,(2k-1)/512), min(1,(2k+1)/512)].

The executed q is constant within each cell, and p0=4/13, p1=(4+s)/13, p2=(5-s)/13. On a fixed cell, the first lower gain slack is the convex quadratic

    q1-(4+s)/13-3/50+64(s-13/32)^2.

Its minimum is attained at the clipped vertex s*=13/32+1/1664. The three remaining gain slacks are affine and attain minima at endpoints. The Renyi slack 3/2-sum p_i(s)^2/q_i is concave (sum of squared affine functions divided by positive constants, with a minus sign), so its minimum is also at an endpoint. Check the five exact rational slacks at the two endpoints and the clipped vertex for every cell. Checking both closed cells suffices for any nearest-grid tie convention, including ties to even. If a negative closure point is assigned to a neighboring cell, strict negativity and continuity imply a nearby interior witness; the reference tries at most 64 rational refinements approaching the violating boundary and returns UNKNOWN if it cannot find an actual-state witness. The first development version moved away from a negative boundary and failed one test; the corrected version approaches it from the interior.

Results on the same 49 actual count tables: 9 verified over all true s, 40 refuted with explicit rational witnesses, no unknown. This resolves both prior unresolved cases at their fixed centers. Their exact minimum slacks over cell closures are 109/266240 (~0.0004094) for (2,7/4) and 133/83200 (~0.0015986) for (2,2). All seven original Bernstein successes remain verified. All 40 previous refutations remain refuted. The exact fixed-cell mask equals the dense numerical mask on this fixture; it is a proof of that mask, not a general license to replace interval methods with dense grid checks. The three-point cell argument uses the special affine old probabilities and quadratic/affine known constraints. General polynomial weights could instead use exact polynomial sign checks after clearing the positive denominators on each cell, but that extension has not been implemented.

This is a more useful fast path for finite-state controllers than requiring an odds-neighborhood certificate for every fixed executed table. It has a narrower guarantee: it proves the returned count vectors for the fixed payload and rounding contract, not robustness under changes to odds coefficients or a different runtime.

## 6. Cost measurements

One CPU host, Python 3.13.5, GCC/Clang-compatible C11 checked int64 backend from ATG-22/23, NumPy and SymPy. The completed final panel records these separate times (single execution, not a matched native end-to-end arm benchmark):

| Component | Elapsed |
|---|---:|
| Native shared-library build | 0.463 s |
| Build all 49 native plans and execute full-grid tables, including Python extraction | 0.0635 s |
| Sparse exact grid filter, all candidates | 0.0279 s |
| Dense FP64 grid filter, all candidates | 0.0317 s |
| Robust point-refutation prefilter, tightened symbolic constraints, proof search and check | 3.372 s |
| Fixed-cell exact proof scan, all candidates (separate run, tables already available) | 1.081 s |
| Mean complete online simulator episode, all five arms and evaluator | 17.68 ms |

Mean per-episode setup 8.93 ms, sample generation for all 4096 draws 0.736 ms, scoring/selection/reporting across all four checkpoints 4.25 ms; complete episode time also includes oracle evaluation and other overhead. All arms share arrays and samples, so the times cannot be interpreted as individual optimizer wall times. No extra rollout calls per arm. For a real environment, collection/deployment costs, repeated coefficient synthesis when reference changes, memory and dispatch need measurement. The direct fixed-cell proof is cheaper than the stronger neighborhood proof here, but both cost more than the dense numerical filter. No reward-per-wall-time, actual deployment, energy or accelerator win established.

## 7. Verification, limitations, and reproduction

From research/dg-atg-rl/atg13, with Python, NumPy, SymPy, mpmath, pytest and a C compiler available:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q bandit24.py cell24.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bandit24.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cell24.py
    python -m py_compile bandit24.py cell24.py

Actual clean targeted test run: 2 passed in 10.47 s. A combined earlier invocation including the 13 ATG-20/21/22/23 tests and bandit24.py printed 14 passed in 23.63 s, but the container command subsequently reached its timeout, so no successful full invocation exit is claimed. Both final experiment programs completed and parsed; py_compile passed. Tests include all 1799 represented-state count vectors of the seven Bernstein-certified rules against the independent Fraction oracle, 168 point count checks of the other rules, 3591 direct exact represented/half-grid safety checks of the seven rules, refutation witness checks, numerical expectation enumeration for the importance estimator, one sampled selection replay and complete fixed-cell classification. The actual universal certificate is the polynomial proof (or the exact cell extrema argument), not these sampled checks. No generated JSON or shared objects committed.

Tested local blobs:
- bandit24.py bde0051361f1c26c1e060700307c112e7e207746; SHA256 6b297ce3067f3a7a47f1d2967f1ae7679d98cb34947420d5bb2ecf63c463b204.
- cell24.py 1305de3d44b27b828688037b131e2e566913ca1a; SHA256 cf5752764e72ba0f819aabc466c95a09303251ec664832ca1923851cc3e8f3b7.

Prior local dependency blobs two_odds22.py b43432c0f79c257fefc6252ba561cad91ff5bc0c, scale23.py eb38a7f9c85d3c389e0cd9754407d6a9a74d1c1d, batch23.py accc21a0d8b460105fd9ff8138b6337ce8b981d6, batch23.c 5a22d966db56f664966017754b07285be11ba4cf match the prior pinned reports. Full repository checkout/testing blocked: git ls-remote could not resolve github.com. Ruff absent (No module named ruff). No Lean formalization, independent proof checker, adversarial parser or training-lane qualification. The auxiliary peak, finite coefficient family, reward distributions, confidence and proof budgets were author-selected, explicitly constructed to stress the methods.

## 8. Next gate

Generalize fixed-cell exact verification to arbitrary positive rational polynomial weights and polynomial reward limits via clearing denominators and univariate exact signs. Then compare the cost of direct cell verification, robust odds-neighborhood proofs and dense numerical guards across fresh randomly generated constraints, including cases where a dense grid misses subcell violations. Use a moving-reference policy only after specifying a new trust/constraint contract and charging repeated synthesis and sampling costs. The present study is a successful fixed-library contextual control feasibility demonstration, not a new learning optimizer for real recurrent models. All methods here are elementary rational algebra and concentration. ATG-20's conditional prime-log equality primitive remains the specific Schanuel connection; a general exponential-field decision backend and a measured Schanuel-dependent learning advantage are outstanding. Keep the production optimizer unchanged.
