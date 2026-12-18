# LSA 20M-token candidate release

V1 and V2 were replay-verified and measured with the frozen Aleph tokenizer in hosted CI:

- V1: [run 46272359789](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46272359789), 6,144 train records, 1,424,998 tokens.
- V2: [run 46273880769](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46273880769), 12,288 train records, 4,789,946 tokens.

The combined source measurement is 6,214,944 train tokens. The candidate release reconstructs both source bundles and requires their exact canonical manifest digests before proceeding. Source records are eligible for reuse only after the new equivalence and token checks. Original artifacts remain unchanged.

## Allocation

V1 receives 1M measured tokens per family, totaling 6M. V2 receives approximately 2.333M per family, totaling 14M. This is a registered policy choice to prioritize compositional work. The upper limit is 20M measured train tokens; evaluation tokens are excluded. Every accepted record is counted with the pinned Aleph tokenizer, without special tokens or packing. No padding or repetition is used to close residual quotas.

Each family receives at most 12,000 records. Extension seeds are fixed and distinct from the source generation seeds. Each lane stops at its quota, its row cap, its attempt cap, or 512 consecutive misses. Report any shortfall rather than weakening constraints.

## Known-equivalence exclusion

Reserve the original OOD and dev roots first, prioritizing OOD if an equivalent dev row occurs. Train candidates then undergo exact root, exact prompt and known-equivalence checks across all retained splits. Equivalence signatures cover module relabeling, proportional bin counts, optimizer trial translations preserving reference usability, sign-count equivalence, common seed and panel permutations, trace-row permutations, factorial seed order, forecast observation order and matched-design row order. These are explicit sufficient transformations, not a complete semantic deduplication oracle. Original evaluation artifacts are available separately.

The output contains separate public/gold JSONL files per split, SHA-256 and byte counts, records and tokens per family, maximum record lengths, token-length histograms, distinct answer counts, base/extension counts and rejection/stop reasons. Replay verification reconstructs each answer and rechecks the token totals and known-equivalence signatures. The manifest does not establish source rights, semantic novelty or fitness for model training.

## Run

    python -m pytest tests/test_lsa_candidate_release.py -q
    python -m datagoblin.training_gym.lsa_candidate_release --source-root runs/lsa_sources --out runs/lsa_candidate --tokenizer-path /path/to/tokenizer.json
    python -m datagoblin.training_gym.lsa_candidate_release --out runs/lsa_candidate --tokenizer-path /path/to/tokenizer.json --verify-only

The tokenizer must match the frozen SHA-256 and vocabulary from V1. Hosted CI resolves only the known public tokenizer candidate and rejects a hash mismatch. All generated content is synthetic exact work-problem data, pending independent admission review. The 20M target is a cap on candidate tokens, not a commitment that 20M tokens are useful or accepted for pretraining. Review representative samples, repeated template structure and any semantic overlap with the wider DataGoblin corpus before admission. No live training changes, teacher outputs, or paid model calls.
