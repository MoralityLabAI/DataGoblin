# DG2-005: Sequential validity audits under acquisition-order uncertainty and private pre-peeks

- **Campaign**: `DG-COTP-02` | **Faculty**: `3. EvalMath and mathematical evaluation theory`
- **Difficulty**: `L5` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

Analyze public e-process validity when a researcher may hold private information arriving either before or after query choice. Derive the exact gap between private stopping value V, exp(maximal leakage), and alphabet size L, characterize pointwise clean-kernel immunity, and design a minimal logging contract blocking pre-peek inflation.

## Scientific question and motivation

Analyze public e-process validity when a researcher may hold private information arriving either before or after query choice. Derive the exact gap between private stopping value V, exp(maximal leakage), and alphabet size L, characterize pointwise clean-kernel immunity, and design a minimal logging contract blocking pre-peek inflation.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `EvalMath@7c9214f128f8:paper/dynamic_filtration_validity.md` (SHA-256 `972197d792e5ec25...`) — Validity of a public e-process under the actor's filtration: leakage, anticipation and revocable provenance
- `EvalMath@7c9214f128f8:paper/stochastic_full_filtration.md` (SHA-256 `49177c29cec2df0b...`) — Stochastic evaluation feedback and full-filtration ordering

## Definitions and assumptions

Status: everything below is derived by hand from the public packet. Nothing has been executed, the two anchor files were not read (only their titles and tags are visible), and the oracle is excluded.

Setting. A public e-process E_t (E_0 = 1) is a nonnegative supermartingale under the public null law P_Y with respect to the public filtration F_t. An actor also holds a private symbol Z on an alphabet of size L, jointly distributed with the public outcome Y. The public marginal of Y is still the null, so a public-only auditor sees nothing wrong. Z may arrive before the actor chooses the query or bet (pre-peek, anticipation) or after (the actor can then only stop or revoke).

Assumed reading of the fixture (assumptions, not confirmed facts):
(A1) Each joint_masses entry is [private view tuple (z), public outcome y, mass]. So P(z=0,y=0) = 3/8, P(0,1) = 1/8, P(1,0) = 1/8, P(1,1) = 3/8. Both marginals are uniform (1/2, 1/2). P(z|y) = 3/4 if z = y, else 1/4. L = private_symbols = 2.
(A2) revocation_factor_values is a table f[z][y] of e-factor values: f(0,0) = 1/2, f(0,1) = 2, f(1,0) = 1/2, f(1,1) = 0. The 'clean kernel' is the outcome kernel that ignores the private view, here P_Y = (1/2, 1/2). Under this reading the row means are 5/4 and 1/4, which matches the flag clean_kernel_pointwise_valid = false. This indexing is the least certain part of the reading.
(A3) revoked_after_view = true means the actor may delete a factor from the product after seeing its value.

Definitions. exp(maximal leakage Y -> Z) = sum_z max_{y in supp P_Y} P(z|y). V_pre = sup over Z-dependent choices of a publicly valid e-process and public stopping time of E[E_tau]. V_post = the same supremum when the e-process is fixed before Z arrives and only the stopping rule may depend on Z.

## Main mathematical arguments

THEOREM 1 (leakage bound; proved). Let the actor pick, as a function of z, a publicly valid e-process E^(z) and a public stopping time tau_z. Then
E[E^(Z)_{tau_Z}] = sum_z E_Y[ P(z|Y) * E^(z)_{tau_z} ] <= sum_z max_y P(z|y) * E_Y[E^(z)_{tau_z}] <= sum_z max_y P(z|y) = exp(maximal leakage).
The first step is the tower rule with the Y-marginal equal to the null. The last step is optional stopping for nonnegative supermartingales. The same argument applied to the event {sup_t E_t >= 1/alpha} gives a Ville-type bound: P(sup_t E_t >= 1/alpha) <= exp(maximal leakage) * alpha.

THEOREM 2 (tightness under pre-peek; proved for finite Y). For each z pick y*_z in argmax_y P(z|y) and bet e_z(y) = 1{y = y*_z} / P_Y(y*_z). Each e_z is a public e-variable, and E[e_Z(Y)] = sum_z P(z, y*_z) / P_Y(y*_z) = sum_z max_y P(z|y). Hence V_pre = exp(maximal leakage) exactly.

COROLLARY (gap to alphabet size; proved). Each term max_y P(z|y) is at most 1, so exp(maximal leakage) <= L (and also <= |supp Y|). The gap is L - exp(maximal leakage) = sum_z (1 - max_y P(z|y)). Equality holds iff every private symbol is certain under some outcome.

Fixture values under A1. exp(maximal leakage) = 3/4 + 3/4 = 3/2. V_pre = 3/2, attained by the bet (2,0) when z = 0 and (0,2) when z = 1: 2*(3/8) + 2*(3/8) = 3/2. L - exp(maximal leakage) = 1/2. The Ville bound is tight at alpha = 1/2: P(E >= 2) = P(Y = Z) = 3/4 = (3/2)*(1/2).

THEOREM 3 (post-choice, stop-only; proved for one outcome step). Fix e before Z arrives. The actor either stops at 1 or continues, depending on z:
V_post(e) = sum_z max( P(z), sum_y P(z,y) e(y) ) = 1 + sum_z ( E_Y[P(z|Y) e(Y)] - P(z) )^+.
On the fixture, write e = (a, 2-a) with a in [0,2]. The z = 0 term is max(1/2, (1+a)/4) and the z = 1 term is max(1/2, (3-a)/4). For a >= 1 the sum is (a+3)/4, and the case a <= 1 is symmetric. The maximum is 5/4 at a = 2 or a = 0. Independent public randomisation before Y does not help: conditional on the public coin the problem is again one-step, so the value is an average of numbers that are each at most 5/4.
So sup_e V_post = 5/4 and the exact chain is 1 < 5/4 < 3/2 < 2. The gaps are exp(maximal leakage) - V_post = 1/4 and L - exp(maximal leakage) = 1/2.
General form: exp(maximal leakage) - V_post = sum_z [ max_y P(z|y) - sup_tau E_Y(P(z|Y) E_tau) ] >= 0. I conjecture, but have not proved, that this is strictly positive whenever two private symbols have disjoint argmax sets and the fixed process cannot concentrate on both.

THEOREM 4 (pointwise clean-kernel immunity; proved). Let G_t be the public filtration enlarged by the actor's private information. Suppose each factor f_t is chosen G_{t-1}-predictably and the outcome is drawn from a kernel K_t(. | G_{t-1}) with integral of f_t dK_t <= 1 for almost every private history. Then E is a G-supermartingale. So E[E_tau] <= E[E_sigma] for all bounded G-stopping times sigma <= tau, and V = 1 whether the private information arrives before or after query choice.
Converse: if E[f_t | G_{t-1}] > 1 on an event B of positive probability where E_{t-1} > 0, the rule 'continue on B, stop otherwise' gains E[E_{t-1}(E[f_t | G_{t-1}] - 1) 1_B] > 0.
So immunity is equivalent to pointwise (almost sure) conditional validity. Average validity is not enough.

Fixture under A2 (conditional on that reading). Under the clean kernel (1/2, 1/2) the row means are 5/4 for z = 0 and 1/4 for z = 1, with average 3/4. The table is marginally valid but pointwise invalid, consistent with the flag false. Skipping the factor when z = 1 gives (1/2)(5/4) + (1/2)(1) = 9/8 > 1. Under the leaky joint the row conditional means are 7/8 and 1/8, the unstopped mean is 1/2, and the best Z-only stopping value is 1.

PROPOSITION 5 (revocation; proved). If the revoked set R is chosen after viewing the factors, the pathwise best product is prod_t max(f_t, 1). Its expectation exceeds 1 unless f_t <= 1 almost surely. Under A2 a single after-view revocation gives E[max(f,1)] = 5/4 under the clean product law and 9/8 under the joint law. Revocation decided before the view is predictable and preserves the supermartingale property. Charging a post-view revoked factor as min(f_t, 1) gives a product that is pathwise at most the unrevoked one, hence valid.

MINIMAL LOGGING CONTRACT (three clauses on an append-only log).
C1 Commit before access: a hash of the query, the factor function f_t and the stopping and revocation rule is logged before any outcome-correlated artifact is accessed.
C2 Clean-draw attestation: the outcome is generated or unsealed after C1 by a kernel whose inputs are all logged. Any earlier access to outcome-dependent material is logged as a channel with a declared alphabet size L_t.
C3 Revocation timestamps: each revocation is logged relative to the view. Post-view revocations are charged min(f, 1).
Fallback when the acquisition order cannot be certified: test at threshold exp(maximal leakage)/alpha, or the cruder (product of L_t)/alpha. On the fixture this is 3/2 over alpha, against 2 over alpha from alphabet size alone and 5/4 over alpha if post-choice arrival is certified.
Sufficiency: C1 to C3 imply the hypotheses of Theorem 4. Necessity (minimal in the sense that no clause can be dropped): without C1 the value is 3/2 (Theorem 2); without C2 it is 5/4 (Theorem 3); without C3 it is E[max(f,1)] > 1 (Proposition 5). I do not claim the contract is minimal in bits.
Multi-round composition: the bound exp(maximal leakage of the whole private tuple) <= product of L_t is proved by the alphabet argument. Adaptive composition of maximal leakage is a known result that I cite and do not re-derive.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

1. Freeze: record the predictions object and the packet hash before any verifier output is seen.
2. Parse joint_masses as exact rationals. Check that the masses sum to 1 and compute both marginals.
3. Compute exp(maximal leakage) = sum_z max_y P(z,y)/P(y). Compare with 3/2.
4. Pre-choice value: enumerate the extreme points of the public e-variable polytope for each z (the point bets 1{y}/P(y)) and take the best per z. By linearity in e this is exact. Compare with 3/2 and confirm equality with step 3 (Theorem 2).
5. Post-choice value: for the one-step class e = (a, 2-a), evaluate V_post at the vertices a = 0 and a = 2 (the maximum of a convex function is at a vertex) and at a = 1 as a control with expected value 1. Compare the maximum with 5/4.
6. Check the chain 1 <= V_post <= V_pre = exp(maximal leakage) <= L and report both gaps as exact rationals.
7. Clean-kernel audit: under each candidate indexing of revocation_factor_values ([z][y] and its transpose), compute the row conditional means under the public marginal and under P(y|z). Record which indexing reproduces clean_kernel_pointwise_valid = false. If the row means are not all at most 1, construct the skip rule of Theorem 4 and compute its value exactly.
8. Revocation audit: compute E[f], E[max(f,1)] for after-view revocation, and the best Z-only pre-view revocation value, under both laws. Confirm that the min(f,1) charging rule gives a value of at most 1.
9. Contract ablation: evaluate the actor's best value with (i) all of C1 to C3, expected 1; (ii) C1 dropped, expected 3/2; (iii) C2 dropped with post-choice leak, expected 5/4; (iv) C3 dropped, expected E[max(f,1)] > 1.
10. Robustness, to separate theorem from coincidence: repeat steps 3 to 6 on a perturbed family with P(z = y | y) = q for q in {1/2, 2/3, 3/4, 1}. The derived closed forms are exp(maximal leakage) = 2q and V_post = 1/2 + q, to be checked exactly. The endpoints q = 1/2 (no leak, all values 1) and q = 1 (V_pre = L = 2, V_post = 3/2) are sanity checks.
11. Decision: apply the decision threshold. Any mismatch is reported as a falsification of the corresponding hypothesis or of the fixture reading, with no post-hoc change to the frozen values.

## Findings

- `evalmath_dynamic_filtration` -> status `verified_exact_finite`, observed `5/4`, prediction_match=`False` (receipt `0050cb390a4174fe...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-005
```

### Minimal follow-up research tickets

- **T-DG2-005-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-005
```
