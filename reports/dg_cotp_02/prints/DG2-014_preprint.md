# One cycle, one cut: shared judge error as the cycle coordinate of a K_{2,2} audit fibre (DG2-014)

## Abstract

Fixture DG2-014 pairs the bipartite category graph K_{2,2} with clean accuracy 4/5, judge marginal error 1/10 and judge error on wrong items 1/2 (50 items, 10 failures). An independent exact-rational verifier reports judged accuracy 9/10, equal to the noise ceiling and reached without memorization. It also reports judge error on correct items 0, an independent-judge baseline 37/50, shared-error excess 4/25, beta_1 = 1, and that separate audits do not equal the joint. Our frozen primary prediction named beta_1 = 1. The verifier confirms that value but scores the judged accuracy, so the primary is a recorded miss; 9/10 was our secondary prediction. We reconstruct all L4 values from one identity. We argue that the shared-error excess is twice the coordinate of the model-by-judge joint along the unique cycle of K_{2,2}, so one cell measurement is a minimal cycle-breaking verification cut. The fibre reading and the controller-mesh link are not independently verified. Nothing is Lean-verified.

## Scientific question and motivation

When do per-module audits agree while a global inconsistency survives, and what is the cheapest verification that removes it? The campaign asks for a link between forward/retrodiction discrepancies on a HybridTRMLDT controller mesh and EvalMath's cycle-space dimension beta_1. The practical stake is that a benchmark score can sit at the judge-noise ceiling for reasons invisible to any audit that looks only at marginals.

## Relationship to existing literature

The ingredients are classical:

- the cyclomatic number beta_1 = E - V + C of a graph;
- first cohomology of a graph with constant coefficients (holonomy around fundamental cycles of a spanning tree);
- the marginal problem and Frechet bounds for contingency tables with fixed margins;
- group testing with additive (count-valued) queries.

We rely on two pinned sources by title and packet metadata only: EvalMath `paper/leak_topology.md` and HybridTRMLDT `docs/controller_mesh_sheaf_forward.md`. We have not read their contents, and we do not attribute specific statements to them.

## Definitions and assumptions

- a: clean accuracy (4/5). e: judge marginal error (1/10). eps1: judge error on wrong items (1/2). eps0: judge error on correct items.
- Marginal feasibility: e = a*eps0 + (1-a)*eps1 with eps0, eps1 in [0,1].
- Observed accuracy: a(1-eps0) + (1-a)eps1. Noise ceiling: 1 - e. Independent judge: eps0 = eps1 = e.
- G: finite bipartite graph, here K_{2,2} with E = 4, V = 4, C = 1.
- Assumption A1 (interpretive, unconfirmed): r0, r1 = model correct, model wrong; c0, c1 = judge right, judge errs.
- Assumption A2 (modelling, unconfirmed): forward/retrodiction discrepancies form a 1-cochain with constant abelian coefficients, i.e. transport is invertible on the retained state.

## Main mathematical arguments

**Identity 1.** Substituting feasibility into the definition gives observed = a + e - 2a*eps0. The independent baseline is a + e - 2ae, so excess = 2a(e - eps0) = 2a(1-a)(eps1 - eps0).

**Fixture.** eps0 = (1/10 - 1/10)/(4/5) = 0; observed = 9/10; baseline = 37/50; excess = 4/25; ceiling = 9/10. With eps0 = 0, observed = a + e, which equals 1 - e iff a = 1 - 2e. This holds here.

**Graph cohomology (standard).** Fix a spanning forest. Any edge discrepancy d can be gauged to zero on forest edges by integrating along tree paths. The residue on each co-tree edge is the holonomy of its fundamental cycle. Hence d is globally reconcilable iff all beta_1 holonomies vanish. Each node's star is a tree, so every per-module audit passes regardless. For K_{2,2} over F2, 8 of the 16 assignments are locally consistent but globally inconsistent (enumerated by hand, not receipt-verified).

**Fibre argument (under A1).** Tables with margins (a, 1-a) and (1-e, e) are the independent table plus t*(+1,-1,-1,+1), the unique cycle direction, so the fibre has dimension beta_1 = 1.

| Cell | Independent table | Fixture table |
|---|---|---|
| (r0, c0) | 36/50 | 40/50 |
| (r0, c1) | 4/50 | 0 |
| (r1, c0) | 9/50 | 5/50 |
| (r1, c1) | 1/50 | 5/50 |

The fixture is the independent table shifted by t = 4/50. Observed accuracy is p(r0,c0) + p(r1,c1) = 37/50 + 2t. Nonnegativity gives t in [-1/50, 4/50], so the observed accuracy lies in [7/10, 9/10]. The fixture is the upper extreme point, and excess = 2t = 4/25.

**Minimal cut.** One cell measurement fixes t; here `judge_error_on_wrong` plays that role. In general, measuring the beta_1 co-tree cells pins the joint over fixed node marginals. Deleting an edge is the special case of measuring a structural zero.

## Experimental methods and controls

One independent run of the exact-rational `evalmath_leakage` adapter on local isolated CPU. Module checked: `feedback_channel_leakage`. Applicability conditions all passed: exact rational rates, judge marginal feasibility, finite bipartite category graph. Predictions were frozen before the observation. The Round 1 controls (one-edge cut for each edge, zero-edge cut, K_{2,3}) were proposed but not executed. `selection_risk_continuations` was not run.

## Findings

| Quantity | Frozen prediction | Receipt | Status |
|---|---|---|---|
| Scored primary | 1 (beta_1) | 9/10 (observed accuracy) | miss: wrong target |
| beta_1 | 1 | 1 | match (not scored) |
| Judged accuracy | 9/10 (secondary, 0.6) | 9/10 | match |
| Judge error on correct | 0 | 0 | match |
| Independent baseline | not predicted | 37/50 | reconstructed post hoc |
| Shared-error excess | not predicted (I gave 1/10 vs clean) | 4/25 | different baseline |
| Noise ceiling reached without memorization | not predicted | true | reconstructed post hoc |
| Separate = joint | implied false | false | consistent |
| L2 lower / upper bounds | not predicted | 10 / 61 | formulas guessed only |

The miss came from selecting the wrong target quantity at 0.9 confidence. No mathematical error was found.

## Counterexamples and limitations

- Reaching the noise ceiling is not proof of memorization. This fixture is the counterexample, with clean accuracy 4/5.
- 'Inflation' is baseline-dependent: +1/10 against clean accuracy, +4/25 against an independent judge. The independent judge itself deflates the score by 3/50.
- The fixture sits on the feasibility boundary (eps0 = 0) and on the line a = 1 - 2e, so its coincidences need not generalise.
- A1 and A2 are unconfirmed. If transport is lossy, the constant-coefficient argument fails and inconsistency can appear on trees.
- Single fixture point, one module, no cut or scaling controls. No Lean receipt.

## Open questions

1. Does the verifier's score follow 37/50 + 2t along the fibre?
2. Does a one-edge cut make separate equal joint and leave L4 unchanged?
3. What are the exact text of Prop 2c and the L2 formulas?
4. Is controller transport invertible on the sufficient state?
5. For beta_1 > 1, which co-tree cells give the cheapest cut for a given audit score?

## Reproducibility instructions

- Fixture: edges (r0,c0), (r0,c1), (r1,c0), (r1,c1); clean_accuracy 4/5; judge_error 1/10; judge_error_on_wrong 1/2; num_items 50; num_failures 10.
- Compute in exact rationals:
  - eps0 = (e - (1-a)*eps1)/a
  - observed = a(1-eps0) + (1-a)*eps1
  - baseline = a(1-e) + (1-a)e
  - excess = observed - baseline
  - ceiling = 1 - e
  - beta_1 = E - V + C
- Expected: 0, 9/10, 37/50, 4/25, 9/10, 1.
- Hashes: packet b1de18b02c20f9d7b6f86ca2de102a3f234fc23f8211ae3c254f1669500091ce; observation 0da2bf1c8d73dae3bd264318e0a5912c1d250922ef39566b03d69a8e75499e24; receipt 4a2c4a2dabe205faf4da814c83f43509011054d52b351dda7588210ae4f83234.
- Round 2 runs and frozen predictions are listed in `proposed_action_round2`.
