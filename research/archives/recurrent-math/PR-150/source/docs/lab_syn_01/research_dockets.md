# LAB-SYN-01 research shortlist

These two finite investigations have the clearest next mathematical questions and independently reproducible witnesses. They are queued for local review. Selecting a provider request and authorizing its spend are separate decisions.

## 1. Predictive quotient under a schedule-dependent memory cut

EVALSA-09 gives a joint observation and memory bound for a fixed linear target over $\mathbb F_2$, together with exact finite checks and 54 small recurrent linear fits. Its memory cut has no decoder side information. The extension here gives the decoder the observation and lets that observation determine which target must be reproduced. The information available before memory is written is part of the theorem statement. [EVALSA-09 proof and experiment report](https://github.com/MoralityLabAI/EvalMath/blob/394b4c1f86b39012643b000dae3cf15310815312/research/evalsa09/README.md)

Let $x\in\mathbb F_2^n$, $y=Ox$, and let the required linear target on the fiber at $y$ be $T_yx$. For any reachable $y$, pick one $x_y$ with $Ox_y=y$. The fiber is $x_y+\ker O$, so its target image is the translate $T_yx_y+T_y(\ker O)$. Its cardinality is $2^{d_y}$ with
$$
d_y=\operatorname{rank}\begin{bmatrix}O\\T_y\end{bmatrix}-\operatorname{rank}O .
$$
A code chosen after $y$ is known needs at least $d_y$ bits by the pigeonhole principle. Indexing distinct outputs on that fiber achieves $d_y$. A fixed-width code with observation-dependent encoding and decoding therefore needs $\max_y d_y$ bits.

For a single linear encoder $Ex$ committed across all fibers, exact decoding requires $\ker O\cap\ker E\subseteq\ker T_y$ for every reachable $y$. Necessity follows by comparing $x_y$ with $x_y+v$ for each $v$ in the common kernel. Sufficiency follows because each key $(Ox,Ex)$ determines a unique requested output. The common encoder must span the images of every target row modulo the row space of $O$. Its minimal bit width is the rank gain from stacking $O$ and all reachable $T_y$.

For $O(x)=x_0$, take the targets $x_1$ when $x_0=0$ and $x_2$ when $x_0=1$. An observation-dependent encoder needs one bit. A common linear encoder needs two. The independent checker enumerated all 512 triples of single-bit observation and target rows on three-bit inputs and found 168 strict savings. It obtained the conditional width by direct fiber cardinalities and the fixed width by exhaustive encoder search, then checked both against the rank formulas.

**Lean target.** Prove the affine-fiber cardinality, common-kernel decoding equivalence, and minimum rank-gain statements for finite matrices over ZMod 2. Verify the three-bit witness as a separate decidable example. Lean compilation remains open.

**Prospective experiment.** Fix a decoder with access only to the declared observation and a hard message width. Cross selector visibility before or after the message, common linear versus conditional encoders, and held-out target-selection maps. Match the bit budget and count the cost of computing the code separately. Test whether the rank gaps predict failure when an otherwise identical recurrent schedule commits its memory before seeing the selector.

## 2. Decision monitors with information about which probe to buy

EVALSA-05 demonstrates complementarity for same-root parity probes and gives an adaptive, cost-aware Bayesian comparison. The next question isolates a different reason to buy a probe. Its answer may leave the terminal decision posterior unchanged while changing which further probe is worth paying for. [EVALSA-05 derivations and finite audit](https://github.com/MoralityLabAI/EvalMath/blob/3646d932a0606654322dec01fde3beaeaf790fcb/research/evalsa05/README.md)

Let independent fair bits $Z,X_0,X_1$ define target $X_Z$. A correct prediction earns one unit. It costs $1/10$ to reveal $Z$ and $1/5$ to reveal either $X_i$. The no-query success probability is $1/2$, and it stays $1/2$ after learning $Z$. Revealing a single $X_i$ gives success $3/4$, because it is exactly the target half the time and otherwise provides a fair guess. A one-step cost-adjusted rule thus buys an $X_i$, whose net value is $11/20$.

The adaptive strategy buys $Z$ and then buys $X_Z$. It earns $1-1/10-1/5=7/10$. If an $X_i$ is bought first, the optimal next move buys $Z$. It stops when $i$ is selected and buys the other bit otherwise. That route earns $1-1/5-1/10-(1/2)(1/5)=3/5$. Direct rational enumeration over all eight worlds and all fixed probe subsets confirms $7/10$ as the adaptive optimum and $11/20$ as the best fixed value. It also provides a submodularity counterexample for terminal success. The marginal gain of $Z$ is zero at the empty set and $1/4$ after both candidate bits have been revealed.

**Lean target.** Formalize the exact eight-world calculation over rational rewards. Prove backward induction optimality for the finite remaining-probe state and exhibit the submodularity failure. A general result should characterize which posterior changes affect continuation value when the current Bayes act and its value are constant.

**Prospective experiment.** Compare stop, one-step greedy, best fixed bundle and adaptive acquisition under a matched expected cost or a separately declared hard cap. Vary selector noise, shared-root dependence and probe fees, then test on root-disjoint worlds. Include controls where the selector changes no useful downstream readout. A gain that disappears in those controls would support the proposed continuation-value mechanism.

## Reproduction

Run `python scripts/lab_syn_candidate_checks.py` from the DataGoblin root. The checks are deterministic and use the standard library. They establish the finite witnesses and leave the larger native experiments, general proof review and Lean targets open.
