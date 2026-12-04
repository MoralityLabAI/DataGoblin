# Finite-world theory for DOM-RLT-03

## Predictive information and the quotient

Let (X) denote public context, (H) the realized history, (A) a fixed-distribution query, and (Y) its finite outcome. The log-score risk uses extended-real conventions and Bayes predictors on positive-mass contexts. The optimal restricted risk is (H(Y\mid X,A)), and the optimal full risk is (H(Y\mid X,A,H)). Their difference is (I(Y;H\mid X,A)) in nats. This follows from the decomposition of expected log loss into conditional entropy and the corresponding conditional KL divergence. If the world is deterministic and full history determines (Y), the second entropy vanishes. A probe yields a lower bound only when its test distribution and baseline entropy match the stated information target.

For finite reachable histories in each public context, identify two histories when their conditional outcome distributions agree for **every** allowed query. A representation admits an exact decoder for that query family iff equal representations imply equal signatures. Necessity follows by evaluating the decoder. For sufficiency, choose one history from each reachable representation and define the decoder by its signature. The quotient is minimal in class count. Adding controlled queries can only split equivalence classes. A state collision under ordinary queries can therefore coexist with a controlled difference. Lean checks the decoder equivalence and a Boolean controlled collision in [FiniteWorld.lean](FiniteWorld.lean). This is the same distinction the BPD controlled recurrence makes with passive readouts and interventions. [BPD selective causal control theory](https://github.com/MoralityLabAI/BPD/blob/97c64952053682a7bf623e38aaaa1e3a3ab1f9cf/mechinterp/bpd/experiments/sccg01/THEORY.md)

With binary outcomes, ordinary scalar Brier loss and a two-branch posterior of weight (w\in[0,1]), let (p_0,p_1\in[0,1]) be the branch success probabilities. The full-to-restricted Bayes Brier gap is (w(1-w)(p_1-p_0)^2). Expand the expected squared loss using the restricted prediction ((1-w)p_0+wp_1). The rational identity and positive-cost ratio comparison are kernel-checked. [FiniteWorld.lean](FiniteWorld.lean)

## Developmental susceptibility and compute

For a finite mechanism set (M) with current probabilities (q), a candidate example (e) has finite observation law (p(o\mid m,e)). Its information value is

$$
J(e)=\mathbb{E}_{O\mid e,D}D_{\rm KL}(q(M\mid O,e,D)\Vert q(M\mid D)).
$$

By expanding the finite sums this equals (I(M;O\mid e,D)) and the expected reduction in optimal mechanism log loss after observing (O). For deterministic hypotheses (J(e)) reduces to entropy of the posterior mixture of their output signatures. With one observation, no future decisions, exact Bayesian updating, positive cost (c(e)) including acquisition and verification, and log-score as the capability, maximizing (J(e)/c(e)) maximizes expected gain per unit cost. Multi-step adaptive utility can depend on future action availability and costs. The implemented curriculum fits relative hypothesis weights to the student's predictions, and uses disagreement times a state-sensitivity proxy under common candidate and update budgets. Its gain ranking is an empirical hypothesis.

There is a separate finite Gibbs identity for developmental susceptibility. Given a finite parameter population, fixed support and positive prior weights, set (q_w(\theta)\propto q_0(\theta)e^{-\beta\sum_e w_e\ell_e(\theta)}). For finite fixed capability (C(\theta)) and training losses, differentiate its expectation:

$$
\partial_{w_e}\mathbb{E}_{q_w}C=-\beta\operatorname{Cov}_{q_w}(C,\ell_e).
$$

Subtracting the derivative of the normalizer gives the covariance. For arbitrary positive incremental compute (c_e), divide this expression by (c_e) to obtain the marginal Gibbs capability gain per cost unit. Differentiating free energy twice similarly gives the negative scaled loss covariance. This specializes the Timaeus developmental influence construction to a finite model. [Timaeus influence dynamics](https://timaeus.co/research/2025-10-05-influence-dynamics/)

For one actual optimizer update write (\theta'=\theta-\eta v_e), where (v_e) is the realized update direction including optimizer state. If the evaluation loss (L) has an (L_g)-Lipschitz gradient along the update segment,

$$
\left|(L(\theta)-L(\theta'))/c_e-\eta\langle\nabla L(\theta),v_e\rangle/c_e\right|
\le \frac{L_g\eta^2\|v_e\|^2}{2c_e}.
$$

Integrating the gradient along the segment proves the bound. A physical readout derivative can help select a state subspace, while parameter gradient alignment also depends on the backpropagated parameter Jacobian and the signed evaluation gradient. The BPD-inspired prognosis asks whether a label-free read sensitivity predicts **subsequent independently measured** virtual SGD gain. The main fits use AdamW. Agreement requires evidence in both ranking and sign.

## What singular learning coefficients constrain

Let (Z(n)=\int e^{-nK(\theta)}\phi(\theta)d\theta). Under SLT regularity assumptions for a fixed truth, model, prior, and risk, the (lambda\log n) term in local asymptotic free energy describes how the local near-optimal volume scales. A curriculum can change the effective data law and hence the local risk. Timaeus distinguishes the learning coefficient from finite stage-dependent data influence. [Timaeus learning-coefficient definition](https://timaeus.co/research/2024-10-04-differentiation-and-specialization/) [Timaeus influence dynamics](https://timaeus.co/research/2025-10-05-influence-dynamics/)

An exact finite-observation example separates the quantities. For (z\in\{-1,1\}) uniform under the truth and (p_\theta(z)=e^{z\theta^m}/(2\cosh(\theta^m))), choose integer (m\ge1) and a continuous prior density positive at (0). Then (K(\theta)=\log\cosh(\theta^m)\sim \theta^{2m}/2). The volume of (K<\epsilon) is asymptotic to (2\phi(0)(2\epsilon)^{1/(2m)}), so the isolated point has (lambda=1/(2m)) by the sublevel-volume definition. Every single-example score gradient vanishes at initialization (\theta=0) when (m\ge2). With plain gradient descent and no perturbation, training stays at zero even if another observation in the associated finite experiment is informative about the mechanism. For fixed (m) the candidate acquisition costs can also vary freely. Thus neither (J(e)) nor (lambda) determines a finite optimizer's capability gain per compute. Measuring head-free held-out capability at equal work is an additional empirical test. The asymptotic example and the Gibbs/first-order bounds above are paper proofs. Kernel-checked results are the named statements in [FiniteWorld.lean](FiniteWorld.lean).
