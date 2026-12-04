# Finite-world theory for DOM-RLT-03

## Predictive information and the quotient

Let $X$ denote public context, $H$ the realized history, $A$ a fixed-distribution query, and $Y$ its finite outcome. The log-score risk uses extended-real conventions and Bayes predictors on positive-mass contexts. The optimal restricted risk is $H(Y\mid X,A)$ and the optimal full risk is $H(Y\mid X,A,H)$. Their difference is $I(Y;H\mid X,A)$ in nats. Expected log loss decomposes into conditional entropy and conditional KL divergence, so the Bayes predictor attains the entropy. If the world is deterministic and full history determines $Y$, the second entropy vanishes. A probe yields a lower bound only when its test distribution and baseline entropy match the stated information target.

For finite reachable histories in each public context, identify two histories when their conditional outcome distributions agree for **every** allowed query. A representation admits an exact decoder for that query family iff equal representations imply equal signatures. Necessity follows by evaluating the decoder. For sufficiency, choose one history from each reachable representation and define the decoder by its signature. The quotient is minimal in class count. Adding controlled queries can only split equivalence classes. A state collision under ordinary queries can therefore coexist with a controlled difference. Lean checks the decoder equivalence and a Boolean controlled collision in [FiniteWorld.lean](FiniteWorld.lean). This is the same distinction the BPD controlled recurrence makes with passive readouts and interventions. [BPD selective causal control theory](https://github.com/MoralityLabAI/BPD/blob/97c64952053682a7bf623e38aaaa1e3a3ab1f9cf/mechinterp/bpd/experiments/sccg01/THEORY.md)

In the delayed-disclosure fixture, the current posterior has 13 count labels. Exact answers for every legal later correction require 4,096 encoder states for the same twelve-bit source. Revealing the schedule before encoding changes which histories can be compressed. DOM-RLT's query-conditioned quotient preserves future outcomes for the registered queries with the prefix node provided as diagnostic context. [Beyond Bayes BB-CQ-05 derivation](https://github.com/patrickdugan/beyond-bayes/blob/abc89f73d223f00305eb0416a34fe5aee602494d/research/bb_cq05_mathematics.md)

With ordinary scalar Brier loss, take a two-branch posterior with weight $w\in[0,1]$ and branch success probabilities $p_0,p_1\in[0,1]$. The restricted-to-full Bayes Brier improvement is $w(1-w)(p_1-p_0)^2$. Expand the expected squared loss using the restricted prediction $(1-w)p_0+wp_1$. The rational identity and positive-cost ratio comparison are kernel-checked. [FiniteWorld.lean](FiniteWorld.lean)

## Developmental susceptibility and compute

For finite mechanisms $M$ with current probabilities $q$, a candidate example $e$ has finite observation law $p(o\mid m,e)$. Its information value is

$$
J(e)=\mathbb{E}_{O\mid e,D}D_{\rm KL}(q(M\mid O,e,D)\Vert q(M\mid D)).
$$

Expanding the finite sums gives $I(M;O\mid e,D)$ and the expected reduction in optimal mechanism log loss after observing $O$. For deterministic hypotheses $J(e)$ reduces to entropy of the posterior mixture of their output signatures. With one observation, no future decisions, exact Bayesian updating, positive cost $c(e)$ including acquisition and verification, and mechanism log-score as the capability, maximizing $J(e)/c(e)$ maximizes expected gain per unit cost. Multi-step utility can depend on future action availability and costs. The implemented curriculum fits relative hypothesis weights to the student's predictions and uses disagreement times a state-sensitivity proxy under common work budgets. Its gain ranking is an empirical hypothesis.

Given a finite parameter population, fixed support and positive prior weights, set $q_w(\theta)\propto q_0(\theta)e^{-\beta\sum_e w_e\ell_e(\theta)}$. Differentiation for fixed finite capability $C(\theta)$ and training losses gives the finite Gibbs susceptibility identity.

$$
\partial_{w_e}\mathbb{E}_{q_w}C=-\beta\operatorname{Cov}_{q_w}(C,\ell_e).
$$

Subtracting the derivative of the normalizer gives the covariance. Dividing by positive incremental compute $c_e$ gives the marginal Gibbs capability gain per cost unit. Differentiating free energy twice similarly gives the negative scaled loss covariance. This specializes the Timaeus developmental influence construction to a finite model. [Timaeus influence dynamics](https://timaeus.co/research/2025-10-05-influence-dynamics/)

The information value equals an integrated susceptibility under exact Bayesian tempering. Assume a finite, strictly positive likelihood on the support of $q$. For a realized outcome $o$, define $\ell(m)=\log p(o\mid m,e)$, $A(t)=\log\sum_m q(m)e^{t\ell(m)}$, and $q_t(m)=q(m)e^{t\ell(m)-A(t)}$. The full posterior is $q_1$. Differentiation gives $A'(t)=\mathbb E_{q_t}\ell$ and $A''(t)=\operatorname{Var}_{q_t}\ell$. Now

$$
D_{\rm KL}(q_1\Vert q)=A'(1)-A(1)=\int_0^1 t\,\operatorname{Var}_{q_t}\ell\,dt.
$$

The last equality follows by integration by parts with $A(0)=0$. Averaging over $o$ and dividing by $c_e$ gives the same one-step information gain per compute as the mechanism log-score result. This identity concerns a finite posterior and a specified likelihood. The implemented neural selector multiplies disagreement by a physical derivative proxy and its ordering remains a testable hypothesis.

For one actual optimizer update write $\theta'=\theta-\eta v_e$, where $v_e$ is the realized update direction including optimizer state. Assume the evaluation loss $L$ has an $L_g$-Lipschitz gradient along the update segment.

$$
\left|(L(\theta)-L(\theta'))/c_e-\eta\langle\nabla L(\theta),v_e\rangle/c_e\right|
\le \frac{L_g\eta^2\|v_e\|^2}{2c_e}.
$$

Integrating the gradient along the segment proves the bound. A physical readout derivative can help select a state subspace, while parameter gradient alignment also depends on the backpropagated parameter Jacobian and the signed evaluation gradient. The BPD-inspired prognosis asks whether a label-free read sensitivity predicts **subsequent independently measured** virtual SGD gain. The main fits use AdamW. Agreement requires evidence in both ranking and sign.

## What singular learning coefficients constrain

Let $Z(n)=\int e^{-nK(\theta)}\phi(\theta)d\theta$. Under SLT regularity assumptions for a fixed truth, model, prior, and risk, the $\lambda\log n$ term in local asymptotic free energy describes how the local near-optimal volume scales. A curriculum can change the effective data law and hence the local risk. Timaeus distinguishes the learning coefficient from finite stage-dependent data influence. [Timaeus learning-coefficient definition](https://timaeus.co/research/2024-10-04-differentiation-and-specialization/) [Timaeus influence dynamics](https://timaeus.co/research/2025-10-05-influence-dynamics/)

For disjoint parameter regions with positive prior mass, coarse-grain the current posterior into mechanisms using their region masses. Suppose the regional population free energies have expansions $F_i(n)=nK_i+\lambda_i\log n+O(\log\log n)$. The log odds between mechanisms $i,j$ are then $-n(K_i-K_j)-(\lambda_i-\lambda_j)\log n+O(\log\log n)$. This follows by cancelling the common normalizer. If an example has a specified predictive likelihood conditional on each region, these mechanism weights enter the finite information and susceptibility identities above. The coefficients affect the prior odds for the next experiment under those assumptions. One still needs the observation laws, the full finite odds, and the acquisition cost to compute its value.

For an exact finite-observation example, take $z\in\{-1,1\}$ uniform under the truth and $p_\theta(z)=e^{z\theta^m}/(2\cosh(\theta^m))$, integer $m\ge1$, and a continuous prior density positive at zero. Then $K(\theta)=\log\cosh(\theta^m)\sim \theta^{2m}/2$. The volume of $K<\epsilon$ is asymptotic to $2\phi(0)(2\epsilon)^{1/(2m)}$, yielding $\lambda=1/(2m)$. Every single-example score gradient vanishes at $\theta=0$ when $m\ge2$. Plain gradient descent initialized there stays at zero. The same family permits arbitrary positive acquisition cost, and an independent mechanism-revealing signal can carry positive information without changing the score gradient of these training examples. Thus information gain and the learning coefficient alone cannot determine finite optimizer gain per compute. This example and the Gibbs/first-order bounds are paper proofs. The named statements in the Lean file were checked by the kernel. [FiniteWorld.lean](FiniteWorld.lean)
