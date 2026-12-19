# HOL-05: Counterfactual game-design reasoning

Original extensions of Holleman's challenge/cadence/skill-theme analysis ([SMW](https://thegamedesignforum.com/features/RD_SMW_4.html), [Half-Life](https://thegamedesignforum.com/features/rd_hl_1.html)) and procedural progression analysis ([Diablo II](https://thegamedesignforum.com/features/RD_D2_6.html)). The models and examples below are new, not claims about the source games.

## Causal layout and skill assessment

A designer can move keys between rooms while preserving their multiset, the edge topology, and traversal costs. This can alter which paths are legal. A state including held keys preserves the necessary causal information; a room-only state can lose it. For transfer tests, separately replay the old optimal witness in the revised world and recompute the revised optimum. A feasible old witness can acquire regret, and a previously optimal route can become illegal. In the selected HOL-05 screened corpus, 243/1487 layout cases invalidate the old optimal route, and 431 change minimum cost.

For a goal budget B, unrestricted shortest-path value d and value d_R after restricting the assessed action class, the target skill is necessary precisely when d <= B < d_R, with infinity for unreachable goals. Deleting an alternative route may turn a challenge into a skill assessment without increasing any local costs. The repair must preserve unrestricted feasibility. A benchmark can use the same principle: make the desired operation necessary by intervening on alternative information channels and checking exact counterfactual success, rather than interpreting ordinary task accuracy as evidence of an internal mechanism.

## Conditional cadence

A sequence generator samples weighted challenge types, then applies constraints to adjacency and run length. Its accepted distribution is conditional on the entire validity predicate. Local edits can therefore change the distribution of global effort even with fixed proposal weights and costs.

Example: three types have weights [5,4,5], costs [3,3,7], and length-five sequences must include type 1. Forbid consecutive type 1. All other transitions are initially allowed. Admitted sequence weight is 302400; weighted effort is 6737600. Forbid transition 2 to 0. The corresponding counts become 165900 and 3646100. Conditional expected effort falls from 6737600/302400 to 3646100/165900. A DP over position, last type, run length, and target-type occurrence agrees with weighted sequence enumeration.

For training curricula the analogous distribution is measured after validation and deduplication, not at proposal time. Equal generated quotas can create unequal training exposure. Interventions on the admission rule should be evaluated under equal admitted budgets; a toy expected-effort calculation does not measure human psychological flow.

## Information-seeking as a skill

For weighted hypotheses M and budget b, a diagnosis policy can stop and predict the maximum-weight hypothesis or select a test that partitions M. The optimal correct-weight value is the maximum of the stop value and the sum of the two nonempty branch optima at reduced budget. This is a bounded adaptive decision tree and is checked by exhaustive recursion. The best fixed set of tests partitions hypotheses by complete outcome signatures; its score is the sum of maximum weights in each signature class.

In a generated case with five hypotheses of weights [5,7,3,2,2], test costs [3,3,1,3,4], budget 4, and test rows [[1,1,1,1,1],[0,1,1,1,1],[1,1,0,0,0],[1,1,0,1,0],[0,1,1,0,1]], adaptive testing earns weight 17 of 19 while fixed testing earns at most 15. Test 2 partitions the hypotheses into {0,1} and {2,3,4}. On the first branch, test 1 separates both candidates (weight 12); on the other, test 3 separates hypothesis 3, leaving a maximum of 3 in the remaining set (combined weight 5). Fixed tests [1,2] earn 15.

This gives an exact analogue of research taste: choosing the next experiment after observing the result of a previous one. Adaptation is optional and cannot reduce the optimum relative to fixed plans in this model. In the screened sample, adaptation strictly improves 134/904 cases and ties 770. These are selected generator frequencies, not empirical model benefits.

## Joint survival of successful words

Let S and T be the successful action words before and after an intervention. Matching cardinalities do not establish witness transport. The joint count |S intersection T| measures preservation of the old solution set.

A=[2,0,3,1], B=[2,0,3,0], start state 2, target 1, horizon 5. Intervene by changing A[0] to 3. Both worlds admit eight successful words of 32, yet only four survive in both. Word 01000 is lost and 00000 gained. Endpoint DP confirms each count and exhaustive word enumeration confirms the intersection and witnesses.

A model evaluation should retain paired root IDs when measuring transfer. Equal aggregate accuracies can conceal failure on old roots and compensation on new ones. In a policy-relative quotient, allowed intervention families determine which distinctions can safely be erased. A quotient preserving behavior under reward changes may fail when transitions change.

## Curriculum feedback

A module's value depends on its prerequisites and its effect on later availability. Use optional modules in fixed order, with cost, reward, competency threshold and signed competency update (floor at zero). Example costs [6,1,1,4,7], rewards [7,1,8,3,1], thresholds [4,1,9,3,7], competency updates [3,2,-1,0,1], initial competency 4, budget 13. The old optimum selects [0,1,2,3], obtaining reward 19 at cost 12. Raising threshold 0 to 8 blocks the enabling path. The revised optimum selects [1,3], reward 4, cost 5. The global loss is 15, larger than the blocked module's own reward 7. This demonstrates why independent module-value rankings miss prerequisite effects.

Compare ordinary data allocation, a policy using measured marginal gains, and a policy modeling prerequisite effects from matched Aleph checkpoints. Hold out entire intervention families and charge evaluation and training compute. Exact toy objectives are not measured learner gains.

## Production observations

The local materialization contains 12288 train roots and 768 disjoint dev/test roots with exact computational checks. A conservative 64-lexical-unit passage screen retains only 3211 rows from the verbose initial representation. The evidence-centered representation adds instance-specific traces, route comparisons, conditional masses and decision trees, retaining 8231 rows under the same proxy rule. Use one view per root. Keep generalized explanations as separate research text.

This is a local lexical screen and does not establish native tokenizer/custody admission, semantic uniqueness or transfer to actual models. The archive and its generators are delivered separately; the [receipt](local_materialization_receipt.json) binds their exact hashes. No Hugging Face upload or new scheduled positions claimed.
