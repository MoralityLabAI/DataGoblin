# TF-11: compact, indexed routing representation

TF-10's eight hosted workflows passed at 83912448333d4f4bd0926a764272ee8670f5401a (repository-wide 801 passed, 41 skipped; Ruff clean). Its public byte-tokenizer fixture had 27 matched slots per arm, 39 singleton roots and five different roots per arm. Results: c54f4cbb2faef00865eb277a2410fbc3e9ed63d8.

## Representation experiment

Keep the identical TF-10 public synthetic development worlds, generation seed and rejection rules. Compare the original TF-08 JSON format against a fixed-width matrix. The new public text has a constant instruction, three-digit evidence epoch, and seven rows of seven two-digit costs. Zero means no edge; row is source and column is destination. The start and goal are indexed 0 and 1, respectively; remaining vertices retain their presentation order. The native name map stays in the verifier's private view. Matrix costs up to 99 and epoch up to 999 are supported by this format; TF-10's actual values are 1..20 and 100..999.

The decoded graph must match all original named vertices, edges, costs, terminals and epoch after restoring the name map; ordering of node and edge lists is immaterial. Exhaustively compare the two simple-path sets and costs, round-trip every path answer and compare native verification with the independent optimum. Every native reference must round-trip and pass. Accept only space-separated single-digit indices forming a simple terminal path; the native verifier still decides whether edges exist and cost is minimal. The model never needs the name map, candidates or gold labels during evaluation.

Apply the identical TF-09 uniform and farthest-first structural selector, exact (family, prompt-token count, response-token count) strata, common epoch permutations and response-only loss mask. Responses retain their actual path length; no artificial padding or supervised filler is introduced. Compare on the intersection of in-context roots; report both exclusion counts. Original and compact schedules are alternate representations of the same corpus, never cumulative presentations. Only compact candidate files are staged. Across the two compact alternatives, two epochs preserve the four-presentation cap per root.

The engineering gate, frozen before hosted execution, requires both full world quotas, all calibration rows in context, at least 90% of the theoretical half-pool slot ceiling, more slots than the original, at least eight different roots per arm, and lower total nonpadding count on the same eligible training pool. Record both nearest unweighted adjacency and weighted L1 coverage on the full eligible pool, as descriptive diagnostics only. Do not tune the selector or choose a representation on the basis of this exposed development audit.

## Run

GDK research_loop recipes tf11_compact_fixture and tf11_compact_stage. From the repository root:

    python -m datagoblin.training_gym.rlt_gym.tf11_compact --fixture --out runs/tf11/fixture
    python -m datagoblin.training_gym.rlt_gym.tf11_compact --tokenizer /path/to/tokenizer.json --tokenizer-sha256 SHA --eos-id ID --custody /path/to/custody.json --custody-sha256 SHA --out runs/tf11/local

The local mode uses the TF-10 topology and problem digest custody schema, and the TF-08 hash-pinned tokenizer reader. Actual token counts can differ from character counts. The byte fixture is not the Aleph tokenizer. This run audits public staging, not checkpoint training. Generated artifacts remain outside Git; only the public manifest is published by CI. The original and compact candidate views cannot both be used to train without a new shared exposure audit. Calibration verifier records contain native tasks and name maps and must stay private to the scorer.

A passed engineering gate still leaves training_ready and checkpoint_training_authorized false. Live training requires actual tokenizer/decoder and trainer parity, separate authorized checkpoint and resource lease, fresh independent development groups and a matched prospective learning protocol. No protected data or active training are accessed.
