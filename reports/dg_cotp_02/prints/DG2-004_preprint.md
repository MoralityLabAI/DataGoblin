# Sharp triple-pipeline correlated proof fidelity: Boole-Frechet interval, attaining laws, and an adaptive certified-rejection audit

Campaign DG-COTP-02, root DG2-004. Status: fixture values independently verified (verified_exact_finite). General statements are hand-proved. Nothing is Lean-verified.

## Abstract

Three verification pipelines have declared false-acceptance marginals p1, p2, p3 and pairwise joint false-acceptance masses p12, p13, p23. We determine all possible values of the triple false-acceptance mass t. The eight atom masses are affine in t, so the feasible set is the interval

max(0, p12+p13-p1, p12+p23-p2, p13+p23-p3) <= t <= min(p12, p13, p23, 1-p1-p2-p3+p12+p13+p23),

and every point is attained by an explicit 8-atom law. This is the classical Boole-Frechet/Bonferroni bound for three events with fixed bivariate margins. For the fixture (1/5, 1/4, 3/10; 1/10, 1/10, 1/8) the interval is [0, 1/10]. An independent exact-rational verifier confirmed feasibility, minimum 0 and maximum 1/10, matching a prediction frozen in advance. We also formulate a budgeted adaptive certified-rejection audit as a finite dynamic program. On the fixture, with budget 2, the adaptive policy leaves residual false mass 1/50 against 3/100 for the best fixed plan (reduction 1/100), again matching the verifier. A candidate Lean 4 statement is supplied but has not been kernel-checked.

## Scientific question and motivation

CPF-01 studies how correlated failures of two proof-checking pipelines limit the assurance gained by running both. If the pipelines falsely accept the same false claims, redundancy buys little. The question here is the three-pipeline version. Given what is declared about each pipeline and each pair, how large or small can the mass of claims falsely accepted by all three be? The upper end is the worst case for a defender relying on unanimous acceptance. The lower end shows what the declarations alone guarantee.

A second question is operational. If audits can sometimes produce a certified rejection (sound evidence that a claim is false), how should a limited audit budget be spent, and how much does adaptivity help?

A third is formal. The root asks for a kernel-auditable statement free of non-standard axioms.

## Relationship to existing literature

- Frechet bounds give max(0, p1+p2+p3-2) <= t <= min(p1, p2, p3) from marginals alone. On the fixture this is [0, 1/5], which is strictly weaker than the pairwise-informed bound.
- Boole's problem and Hailperin's LP formulation: best-possible bounds on the probability of a Boolean function of events, under linear constraints on other such probabilities, are LP optima over the atom simplex. The present result is the n = 3 instance with all first- and second-order terms fixed, where the LP collapses to a one-parameter family.
- Bonferroni-type inequalities with pairwise information (Kounias, Hunter-Worsley and successors) are generally not sharp for n >= 4. The n = 3 sharpness comes from the one-dimensional fibre.
- Adaptive versus non-adaptive probing (the adaptivity-gap literature) is the general setting for the audit result. The fixture is a minimal instance of an identify-then-act gain.
- CPF-01 (EvalMath, pinned) is the two-pipeline source. I had access to its title and hash only, not its text, so alignment of definitions is assumed and not checked.

The triple bound is not new mathematics. The contribution is the CPF packaging, explicit attaining laws, the audit DP, a Lean candidate, and independent exact verification on a fixture.

## Definitions and assumptions

Atoms. For a, b, c in {0,1}, q_abc is the mass of the event in which pipeline i falsely accepts exactly when its bit is 1. Atom order: (q000, q100, q010, q001, q110, q101, q011, q111). Write t = q111.

A1 (equality reading). The declarations are equalities: P(A_i) = p_i and P(A_i and A_j) = p_ij.

A2 (pair order). The pairwise list is ordered (12, 13, 23). The fixture is p12 = 1/10, p13 = 1/10, p23 = 1/8.

A3 (audit semantics). Worlds W = {0,1,2,3} carry masses m = (1/100, 1/100, 1/100, 1/50), total 1/20. These are interpreted as false-claim mass. Audit a has outcome o(a,w) = audit_outcomes[a][w]. Outcome -1 is a certified rejection. It is sound, meaning it never fires on true claims. Audit 0, with outcomes (0,1,2,3), reveals the world. Audit a in {1,2,3} certifies world a-1 and returns 0 otherwise. A policy may use at most B audits.

Feasible(p; t): there exist non-negative atoms summing to 1 that satisfy the three marginal and three pairwise equalities, with q111 = t.

## Main mathematical arguments

Theorem 1 (sharp interval). Under A1, Feasible(p; t) holds if and only if

L := max(0, p12+p13-p1, p12+p23-p2, p13+p23-p3) <= t <= U := min(p12, p13, p23, 1-p1-p2-p3+p12+p13+p23).

Proof. The seven equalities (normalisation, three marginals, three pairs) are linearly independent in the eight atoms. Solving in terms of t gives

- q110 = p12 - t, q101 = p13 - t, q011 = p23 - t,
- q100 = p1 - p12 - p13 + t, q010 = p2 - p12 - p23 + t, q001 = p3 - p13 - p23 + t,
- q000 = 1 - p1 - p2 - p3 + p12 + p13 + p23 - t.

So the atoms are uniquely determined by t. Feasibility is non-negativity of all eight, which gives exactly the eight inequalities above. Conversely, any t in [L, U] makes this family a valid law. The bounds are therefore sharp, and the feasible set is non-empty if and only if L <= U. QED.

Corollary 2 (fixture). With p = (1/5, 1/4, 3/10; 1/10, 1/10, 1/8):

q(t) = (23/40 - t, t, 1/40 + t, 3/40 + t, 1/10 - t, 1/10 - t, 1/8 - t, t).

The constraints reduce to 0 <= t <= 1/10. Attaining laws:

- t = 0: (23, 0, 1, 3, 4, 4, 5, 0)/40.
- t = 1/10: (19, 4, 5, 7, 0, 0, 1, 4)/40.

Because p1 = p12 + p13, the atom q100 equals t, so the lower vertex is degenerate (q111 = q100 = 0). At the upper vertex q110 = q101 = 0: every claim falsely accepted by pipelines 1 and 2, or by 1 and 3, is accepted by all three.

Remark 3 (readings). If the declarations are upper bounds instead, the range of t is still [0, 1/10] on the fixture: t <= P(A1 and A2) <= 1/10 is attained, and 0 is trivially attained. If the pairwise list is permuted so that 1/8 sits on a pair containing pipeline 1, the equality reading gives [1/40, 1/10].

Audit DP. Let C_a = {w : o(a,w) = -1}. For a set S of worlds consistent with the history and a remaining budget b, define

V(0, S) = 0,
V(b, S) = max over a of [ m(S intersect C_a) + sum over outcomes y != -1 of V(b-1, S intersect o_a^{-1}(y)) ].

V(B, W) is the maximum certified false mass. The residual is R_ad(B) = m(W) - V(B, W). The best fixed plan has value F(B) = max over audit sets A' with |A'| <= B of m(union of C_a over a in A'), with residual R_fix(B) = m(W) - F(B). Clearly V >= F.

Proposition 4 (fixture audit, under A3). With B = 2:

- Fixed plan. Any two of audits 1-3 certify 2/100, and any pair containing audit 0 certifies at most 1/100. So F(2) = 1/50 and R_fix = 3/100.
- Adaptive plan. Audit 0 splits W into singletons. Then V(1, {w}) = m_w for w = 0, 1, 2 and V(1, {3}) = 0. So V(2, W) >= 3/100. World 3 has no certifying audit, so V <= 3/100. Hence V(2, W) = 3/100 and R_ad = 1/50.
- Reduction: 1/100.

Proposition 5 (budget profile, under A3, not independently verified). R_ad(B) for B = 0..4 is 1/20, 1/25, 1/50, 1/50, 1/50. R_fix(B) is 1/20, 1/25, 3/100, 1/50, 1/50. The adaptive gain exists only at B = 2. More generally, with one identifying audit and k singleton certifiers and 2 <= B < k, the reduction equals the sum of the k - B smallest certifiable masses.

Lean candidate. The atom-level statement CPF3.triple_iff (Feasible if and only if the eight inequalities) and the fixture corollaries CPF3.fixture_iff, fixture_upper and fixture_lower are given in the candidate file accompanying this note. They are stated over the rationals with explicit existential atoms and proved by linear arithmetic. The file has not been compiled. No claim of kernel verification is made.

## Experimental methods and controls

- Pre-registration. Before any observation, the primary prediction max q111 = 1/10 was frozen, with exact-equality threshold and stated confidence 0.9. Secondary values were also frozen: min 0, adaptive certified mass 3/100, non-adaptive 1/50.
- Independent verification. The exact-rational evalmath adapter (module correlated_proof_fidelity, verifier evalmath_cpf_polytope) was run in a local CPU-only isolated environment. The model's analysis is a non-authoritative candidate. The verifier is the authority for fixture values.
- Applicability checks reported by the verifier: conditional_null_event_positive_mass and sound_certified_rejection_on_true_claims, with no violations. Evidence level: algebraic_identity.
- Competing hypotheses served as controls: H2 (pair-order alternative, min 1/40), H3 (marginal-only bound, max 1/5), H5 (row 0 is a header, no adaptive gain).
- Not executed: the Lean compile and axiom audit, and the ordering-sensitivity run. Both carry over to Round 2.

## Findings

| Quantity | Frozen prediction | Verifier | Match |
|---|---|---|---|
| feasible | yes | true | yes |
| triple_max | 1/10 | 1/10 | exact |
| triple_min | 0 | 0 | exact |
| adaptive residual false mass | 1/20 - 3/100 = 1/50 | 1/50 | exact (after unit conversion) |
| fixed residual false mass | 1/20 - 1/50 = 3/100 | 3/100 | exact (after unit conversion) |
| adaptive reduction | 1/100 | 1/100 | exact |

- H1 is supported. H3 is refuted. H5 is refuted, because the reduction is non-zero.
- H2 is refuted under the equality reading only.
- The audit prediction was stated as certified mass. The verifier reports residual mass. The two are complementary with total 1/20.
- Verifier status: verified_exact_finite. Remaining novel claims: conjectural until independently proved.

## Counterexamples and limitations

- Marginal-only reasoning fails. The Frechet upper bound 1/5 is not attainable once p12 = 1/10 is declared.
- Order sensitivity. Moving 1/8 to pair (1,3) changes the sharp lower bound from 0 to 1/40. Results depend on which pair carries which value.
- Infeasible declarations exist. For example, p12 = p13 = 1/5 with p1 = 1/5 and p23 = 1/8 forces t >= 1/5 > 1/8. Declared constraints must be checked for L <= U.
- The primary match is weak evidence, because t <= p12 forces max <= 1/10 under every reading considered.
- The adaptive gain is not robust in budget. Under A3 it vanishes at B = 1 and B >= 3.
- World 3 (mass 1/50) is uncertifiable, so no policy reduces the residual below 1/50.
- Only one fixture is verified. Audit semantics are inferred from numerical agreement at one budget. There is no Lean receipt. The Lean statement is atom-level, not measure-theoretic. The CPF-01 text and Challenge.lean contents were not inspected.

## Open questions

1. Does the Lean candidate pass the kernel with only propext, Classical.choice and Quot.sound?
2. Which constraint reading does CPF-01 intend, and what is the correct worst-case object under upper-bound declarations?
3. For n >= 4 pipelines, can sharp bounds be certified by a compact dual LP certificate checkable in a kernel?
4. What is the worst-case adaptivity gain for certified-rejection audits as a function of budget and outcome-matrix structure?
5. Is there an intended coupling between polytope atoms and audit worlds, giving a minimax residual triple-acceptance problem?
6. Can the DP's information-state reduction be expressed through the AUTHQ-01 authorization-quotient framework?

## Reproducibility instructions

1. Polytope. With exact rationals, set up eight non-negative variables in the atom order above. Impose the sum = 1, the marginals (1/5, 1/4, 3/10) and the pairs (12, 13, 23) = (1/10, 1/10, 1/8) as equalities. Minimise and maximise q111. Expected: 0 and 1/10. Alternatively, substitute q(t) from Corollary 2 and check non-negativity at t = 0 and t = 1/10.
2. Endpoint laws. Check that (23,0,1,3,4,4,5,0)/40 and (19,4,5,7,0,0,1,4)/40 satisfy all seven equalities.
3. Audit. Implement the V recursion with the outcome matrix [[0,1,2,3],[-1,0,0,0],[0,-1,0,0],[0,0,-1,0]], masses (1/100, 1/100, 1/100, 1/50) and B = 2. Enumerate all fixed pairs for F. Expected residuals: 1/50 and 3/100.
4. Lean (pending). Place the CPF3 candidate in a Mathlib project and build. Run #print axioms CPF3.triple_iff, and likewise for the fixture theorems. Reject on sorryAx or Lean.ofReduceBool.
5. Provenance. Packet sha256 800306bd78ef5cf89e7cca22f42af2224948e7cabf2abaeeedbd35e602d2fe32. Observation sha256 04c0df2cca794b369b94d3aa06a0281c5cdebb214b23cf90198143796a840f55. Audit receipt sha256 bdc3f1a3ebb2b400439264afa22235e2131ab2d78bb25719e287842dc5c3b02c. Pinned sources: EvalMath@7c9214f128f8 and MathCan@e0347e33a9a1.
6. Round 2 frozen values (to be tested). Permuted pairs under equality: [1/40, 1/10]. Upper-bound reading: [0, 1/10]. Budget sweep residuals as in Proposition 5. Perturbed masses (1/100, 1/50, 3/100, 1/25) at B = 2: adaptive 1/25, fixed 1/20, reduction 1/100.
