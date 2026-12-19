# TF-10: weighted directed routing custody

Public synthetic development-only follow-up to TF-09. TF-09's dedicated hosted topology workflow passed at cf31c61c2f4e19362106ebd30492300badfe32b3; results recorded at 37e9900a3637b11c2cc17a9b6eeceeb3470f02cd. The old five-node graph_route generator varies edge costs on essentially the same directed chain/shortcut template.

## Protocol

Generate connected directed seven-vertex graphs using a random Hamiltonian cycle and five to ten extra directed edges. Independent integer weights range from 1 to 20. Fix the start and goal roles, randomly rename vertices and shuffle presentation order. Require at least two simple routes, unequal route costs and no optimal direct edge. The bounded rejection-sampled distribution is not uniform over graphs. Preserve rejection counts and any quota shortfall.

Exact canonicalization holds start and goal in slots zero and one, enumerates all 5! internal bijections, and minimizes the directed adjacency bit mask. A separately minimized weighted adjacency tuple provides an exact weight-preserving key. With positive weights, zero represents missing edges unambiguously. Two problems with identical unweighted terminal topology cannot coexist anywhere in this train/calibration pool, even if every weight differs. Exact weighted equivalence is a refinement of this coarser custody. Cross-release custody requires operator-supplied topology and problem digest exclusions in schema tf10.exclusions.v1. Existing sealed suites are never loaded. Relabeling tests cover all 24 permutations of a four-vertex example, changed weights, swapped terminal roles and duplicate edges.

An independent exhaustive enumeration of simple directed terminal paths establishes the minimum cost. Positive edge weights ensure some optimal path is simple; every native reference and candidate/control verdict is checked against the independently computed optimum and path predicate. Candidate pools include an actual legal but more expensive path. The fewest-hops control chooses the lexicographically first minimum-hop path, ignoring weights; report its exact successes, regret sum and the number of roots where all fewest-hop paths are suboptimal. These are task diagnostics, not neural model results.

## Matched curricula

Reuse TF-08's response-only tokenization and exact prompt/response-length matching, and TF-09's structural Hamming selector. Uniform and farthest-first novelty use identical numbers of slots in each length stratum, shared two-epoch permutations and a total four-presentation cap across both alternatives. Report overlap and unmatched singleton roots. Selection uses the terminal-directed unweighted canonical bit patterns. Measure both nearest Hamming coverage and L1 distance between separately canonicalized weighted tuples on the full eligible train pool. Neither distance is a minimum graph-edit distance. The weighted measure is a secondary diagnostic; improvements on the selection metric alone cannot establish downstream learning.

## Run

GDK research_loop offline recipes: tf10_routing_fixture and tf10_routing_stage. Equivalent commands:

    python -m datagoblin.training_gym.rlt_gym.tf10_routing --fixture --out runs/tf10/fixture
    python -m datagoblin.training_gym.rlt_gym.tf10_routing --tokenizer /path/to/tokenizer.json --tokenizer-sha256 SHA --eos-id ID --custody /path/to/custody.json --custody-sha256 SHA --out runs/tf10/local

Local custody JSON schema: {"schema":"tf10.exclusions.v1","topology_ids":[],"problem_digests":[]}. Illustrative empty lists are not a claim of complete custody. Use real operator exclusions. Actual local tokenizer, trainer parity, model checkpoint and protected-data custody are not attested by the public byte fixture. No model is loaded, no provider call is made, and no corpus is promoted. Generated output stays outside Git. The hosted workflow tests source and compares two complete byte-fixture runs.

The staging coverage gate requires both split quotas, at least eight matched slots, at least eight calibration rows and different roots between arms. Even a pass leaves checkpoint_training_authorized and training_ready false. The task family remains the same general algorithm; disjoint topology keys do not establish statistical independence or cross-family transfer. Future neural work needs a frozen measurement copy, actual tokenizer and trainer checks, independent fit seeds and development outcomes/shams for EvalMath preflight.
