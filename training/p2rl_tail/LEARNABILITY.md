# What a pretraining token can buy

## The empirical law and its domain

Shen et al. pretrained on human chess games, supervised on puzzle traces and optimized verifiable rewards. Their chess loss model has the form $L=E+aN^{-α}+bT^{-β}$, with fitted exponents 0.401 and 0.679. In the nonsaturated puzzle regime their local model is

```text
R(C) ≈ f(L) + B(N,T) log10(C / Cref)
Cref = 10^20 RL FLOPs
B ≈ −0.2083 + 0.0172 log10(T) + 0.0088 log10(N)
```

An offset exponential described the reference reward well. The joint slope fit on the intermediate chess benchmark explained 84% of observed slope variation, compared with 70% using log exposure alone. The 1B math study supports the direction of the trend under another training distribution. Ceiling effects, the SFT recipe, repeated checkpoints and a limited compute window constrain extrapolation. The intercept can absorb the choice of reference compute. At zero RL compute the logarithm is undefined. [Shen et al., §§3.3, 4 and Appendices E, G](https://arxiv.org/pdf/2607.16097v3)

For DataGoblin define the response before fitting. Here the response is an exact trace on Boolean motifs, an exhaustive transition count on a finite machine, a restricted menu decision, or an unmasked token measurement. These endpoints have different denominators. Schedule $K$ controls visits per token. Corpus $D$ specifies both which roots are admitted and how often they are repeated. Record forward and backward work, failed samples, verifier work, rejected proposals, startup and elapsed time in $C$. The native lineage identifies the joint change in exposure and corpus along one training history. A causal effect of $D$ at fixed $T$ requires paired continuations from the same ancestor.

## An equal-loss counterexample

Give two equally frequent states correct-action probabilities $(0.01,0.9)$ in policy A and $(0.9,0.01)$ in B. Both have validation loss $-\log(0.009)/2$. If only the first state earns the repair reward, 16 independent trials discover a success with probability $1-(1-p)^{16}$, or 14.85% for A and effectively 100% for B. Swapping the downstream task reverses the ranking. Even if downstream weights match validation weights, a common product of probabilities need not give a common arithmetic mean or discovery curve. For a trace with a unique correct path use the product of *prefix-conditional* probabilities. Shared rollout noise or branching accepted traces require a different calculation.

For independently proposed actions from $q$, verified-success replay samples according to $q(a|s)1[V(s,a)]/Z_s$. Pooling accepted examples also reweights states in proportion to $Z_s$. Training on accepted actions fits that conditional distribution. An unbiased policy-gradient estimate instead uses on-policy rewards or appropriate propensity weights and support. Uniform exploration of strength ε lower-bounds each action probability by ε divided by the menu size, at the cost of wasted queries on easier states.

## Valuing a candidate corpus

Let $g_d$ be the expected training-loss gradient from a candidate data source, $J$ a differentiable validation utility and $H$ the local preconditioner. One small update gives $ΔJ≈-η ∇J^T H g_d$. Its sign can change after the model acquires a skill. Measure utility with a paired replacement at fixed token count, followed by the same post-training procedure. Divide the paired downstream difference by the number of tokens replaced and quote generation plus verification cost separately. If an admission changes multiple lanes, the estimate applies to that mixture substitution. A dose series tests local linearity. SYNVAL's competence gates and its gradient experiments supply the appropriate controls. [SYNVAL gradient study](../synval/GRADIENT.md) · [Competence-conditioned token prices](../synval/COMPETENCE_PRICE.md)

## Repair without losing verified transitions

For retained state $i$ and competitor $a$, let $m_{ia}=z_{iy}-z_{ia}>0$. A first-order update $d$ is locally feasible if the failed target margin increases and every active retained constraint has nonnegative directional derivative. Opposing identical normals with opposite desired signs make strict improvement infeasible at a boundary. A positive starting margin provides slack. For curvature bounded by $L_i$, a sufficient finite-step guard is $m_i + η ∇m_i^T d - L_i η²‖d‖²/2>0$ for every retained competitor. The first-order cone alone says little about a large Adam step.

With frozen features and an additive readout update, margins are exactly affine, $m_i(η)=m_i+ηs_i$. Every falling retained margin gives an upper bound $η<m_i/(-s_i)$. Every failed target competitor starting at or below zero needs positive slope and $η>-m_i/s_i$. Check the initially positive target margins as well if any can fall. Along the chosen verified log-probability direction the true-class row rises relative to every competitor at its own state. Thus the maximum target lower bound and minimum retained upper bound decide feasibility on this ray. The implementation adds slack, caps the step at 8 and verifies every state after acceptance. Ties fail the strict-margin check.

For one ray the most restrictive retained inequality is a sufficient witness **once its extremality is established**. A new ray can have a different witness. The lazy verifier tries previously violated constraints first and stops on the first counterexample. Acceptance still requires every remaining obligation. A globally minimal retention set for arbitrary nonlinear updates cannot be inferred from a sample of successful repairs. Two policies that agree on an anchor and disagree at an uncovered state give an immediate counterexample.

Locally, token KL is approximately $d^T Fd/2$ in the model Fisher metric. Mean KL can be tiny while a rare state crosses a decision boundary. A per-state KL bound $KL(p_i‖q_i)≤κ_i$ bounds each event's probability change by $\sqrt{κ_i/2}$. A top-two probability gap larger than $2\sqrt{κ_i/2}$ therefore survives. Both Fisher and mean-margin penalties can guide proposal construction. Evaluate each committed candidate against an independent guard. Keep optimizer moments, scheduler and mutable buffers inside a transaction when those are trained. Here the readout proposals are stateless and rejected updates never mutate the accepted weights.

The Lean file proves trace agreement from pointwise agreement on an invariant closed under transition, preservation across a sequence of admitted updates, and the lower-envelope witness implication. These assumptions are explicit. A sampled verifier over natural language cannot certify the universal premises. [Kernel-checkable statements](Retention.lean)

## Paying for the decision

For remaining budget $b$, state $s$, action cost $c_a$ and verified utility $u$, the finite-horizon Bellman recursion is

```text
V(s,b) = max { u(s),  max over affordable a of E[V(s', b − c_a)] }
```

Available actions may buy more recurrence, another rollout, a measurement, a repair attempt or a verification. Charge the price even when the verifier rejects. For a one-step choice with exchange price λ, prefer the largest positive $E[Δu]-λc_a$. A ratio ranks divisible independent opportunities under a suitable budget model. It need not solve a discrete multi-step problem when a test changes the value of later actions. BF02's acquisition planner already implements posterior-dependent option value. The finite repair gym uses equal query batches and ranks feasible candidates by the probability of seeing at least one verified success, then abstains when no candidate on its menu is feasible. Report screening overhead separately. For recurrent inference, a K=1 probe followed by a fresh K=2 evaluation costs both passes unless the runtime demonstrably reuses the prefix.

A physical intervention changes a component and measures its downstream effect at the same state. Activation drift and entropy are observational scores. The finite experiment intervenes on a hidden coordinate at readout, with an equal-dose alternate coordinate and shuffled score control. Behavioral Parameter Decomposition additionally needs shared parameter factors, visit-specific effects, matched random/sham interventions and independent donor provenance. The observed coordinate result supplies no native BPD promotion. Follow the existing comparison contract and signed-Jacobian controls on fresh roots. [DataGoblin component contract](../../src/datagoblin/training_gym/rlt_gym/bpd_contract.py) · [BPD depth steering gym](https://github.com/MoralityLabAI/BPD/tree/master/mechinterp/bpd/experiments/depth_steering_gym) · [LDT gate-first study](../../docs/ldt_gate_first_replication_v14.md) · [TRM recurrent gym](../../src/datagoblin/training_gym/rlt_trm.py)
