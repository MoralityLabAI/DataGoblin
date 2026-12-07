# TF-09: Constraint topology custody

TF-08 found that the public development constraint generator reused a single pinned-chain topology. This follow-up isolates that family and uses connected seven-vertex graphs with a planted three-coloring, at least one triangle, and two fixed vertices. The sample is rejection-sampled and not uniform over graph classes.

Canonicalize the undirected inequality graph exactly by enumerating all permutations within degree classes after sorting by degree. Expand all-different constraints into pairwise edges. The grouping intentionally ignores color labels and pins, which prevents their use as aliases across splits. Each canonical topology occurs at most once in the entire fresh train/calibration pool. Optional operator-supplied exclusions cover both canonical topology IDs and exact problem digests; the completeness of the supplied custody manifest remains an operator responsibility. No historical sealed tasks or seeds are read.

For each accepted world, an independent exhaustive predicate checks all 3^7 assignments, verifies the native reference, and checks native candidate and negative-control verdicts. The number of valid assignments is an ambiguity diagnostic, not a task difficulty measurement. The training rows retain native verified targets, with TF-08's separate prefix/target tokenization, response-only labels, explicit EOS, exact matched length slots, shared two-epoch order and total cap of four presentations per root. Calibration public and verifier files remain separate.

Uniform samples half of each token-length stratum. Novelty selects by farthest-first Hamming distance between canonical adjacency bit patterns, with the same strata and budgets. This is a public structural proxy, not minimum graph edit distance or model performance. Report mean and maximum distance to the selected set for both arms, including unmatched roots; preserve both arms even if novelty is worse. Only the stated finite topology equivalence is controlled. This experiment neither establishes cross-family independence nor supplies a scientific confirmation panel.

## Execution

Use GDK research_loop recipes tf09_topology_fixture and tf09_topology_stage, or run from the repository root:

    python -m datagoblin.training_gym.rlt_gym.tf09_topology --fixture --out runs/tf09/fixture
    python -m datagoblin.training_gym.rlt_gym.tf09_topology --tokenizer /path/to/tokenizer.json --tokenizer-sha256 SHA --eos-id ID --custody /path/to/custody.json --custody-sha256 SHA --out runs/tf09/local

Local custody format: {"schema":"tf09.exclusions.v1","topology_ids":[],"problem_digests":[]}. Use actual operator-supplied exclusions, not the empty illustrative lists. The byte fixture is not an Aleph tokenizer. Local mode consumes a hash-pinned tokenizer JSON and custody manifest without downloading weights or running a checkpoint. The manifest records source and output hashes and quota failures. Never commit raw custody data or generated runs.

A staging pass requires the requested quota in both splits, at least eight matched slots, at least eight calibration rows and a nonzero difference between the arms. It does not authorize training or promotion. A real measurement copy still needs operator authorization, actual tokenizer and eager trainer parity, independent paired fit seeds, and EvalMath preflight using real learning outcomes. Active Aleph pretraining and existing sealed suites remain untouched.
