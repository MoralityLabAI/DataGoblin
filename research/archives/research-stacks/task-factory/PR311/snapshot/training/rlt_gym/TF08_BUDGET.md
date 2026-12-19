# TF-08: Exact-token-budget curriculum staging

TF-07's native engineering results are archived in TF07_RESULTS.md. No checkpoint training is authorized by this study. No active Aleph run, checkpoint, pretraining data cursor or corpus release is modified.

## Design

Use a fresh public synthetic RLT development-only task pool (96 roots per family per split by default). Exclude the exact TF-07 public worlds and, in local-tokenizer mode, the operator's hash-pinned custody digest manifest. Only train and calibration are generated. Historical sealed tasks and seeds are never opened. The native verifier checks each reference target; this is environment-owned scoring, sharing the environment's mechanics with its reference. No teacher or model calls. The output is an experimental candidate-only artifact, not an admitted corpus.

For every root, explicitly serialize the public task in canonical JSON followed by newline ANSWER: newline. Encode prefix and canonical JSON target separately with no automatic special tokens, concatenate, append the explicitly declared EOS, and mask every prefix label to -100. The shifted causal response-loss convention counts the entire response including EOS. No truncation, padding, or token-length approximation is used. Reject over-context tasks. This framing is a proposed experiment-specific contract, not a claim of existing Aleph packer equivalence. An operator must demonstrate actual trainer parity (input IDs, masks, shifted targets, BOS/EOS and attention boundaries) before executing a checkpoint experiment.

Stratify by exact (family, prefix token count, response token count). Keep half the roots in each stratum for each arm; discard singleton strata from both arms and report them. Uniform samples the seeded shuffled order; novelty greedily maximizes minimum Jaccard distance between public task token sets within a family. Selection sees no response content, although both arms use verified answer lengths for matching. The same ordered slot shapes and the same epoch permutations ensure equal nonpadding and response counts in every corresponding batch under identical batching and accumulation. Two epochs; at most four presentations per root across both alternatives. Actual tokenized input IDs and response masks are written only to ignored run storage. Calibration inputs and verifier targets are separate files; no calibration targets enter training files.

The byte fixture is explicitly artificial. It checks code paths and the budget matcher with deterministic lengths, not actual Aleph token counts. Local mode requires a pinned tokenizer.json, explicit EOS ID, and a hash-pinned exclusions manifest; it disables tokenizer padding/truncation and never downloads a tokenizer or loads model weights. Example manifest: {"schema":"tf08.exclusions.v1","problem_digests":["<64 lowercase hex characters>"]}. The custodian must supply complete cross-release, train/evidence and near-duplicate exclusion coverage; the tool enforces exact digest exclusions only.

## Structural leakage diagnostic

Normalize native graph/constraint node labels, evidence document/subject aliases and relative epochs, and table group/record labels; preserve the stated finite mechanics. Other families retain exact input structure. Report distinct structural signatures and train/calibration overlap by family. This is an explicit diagnostic, not a complete semantic-equivalence or graph-isomorphism algorithm. The constraint_assignment development generator uses a fixed pinned chain coloring structure; renamed variables do not constitute new independent mechanisms. The current pool is instance-disjoint and development-exposed, not structurally held out. Do not present it as an independent-family confirmation panel.

The provisional staging coverage gate requires at least four matched roots per family, eight calibration roots per family and nonzero root differences between arms. A pass establishes only that matched candidate schedules can be constructed, not meaningful difficulty, downstream gain, statistical power, or training permission. New structural families and distinct evidence groups are required before a scientific cross-family comparison.

## Execute

In GDK research_loop use the allowlisted offline recipes tf08_budget_fixture or tf08_budget_stage. Outputs are diagnostic only. From the repository root:

    python -m datagoblin.training_gym.rlt_gym.tf08_budget --fixture --out runs/tf08/fixture
    python -m datagoblin.training_gym.rlt_gym.tf08_budget --tokenizer /path/to/tokenizer.json --tokenizer-sha256 SHA --eos-id ID --exclusions /path/to/exclusions.json --exclusions-sha256 SHA --out runs/tf08/local

For an Aleph measurement copy, compare against the actual approved checkpoint tokenizer manifest. The historical training/data/aleph_10b_mix.json pins SmolLM2 SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c. That historical manifest does not attest the current live checkpoint. Use tokenizers==0.22.2 for the local JSON path. No active corpus promotion, no uploads of raw custody digests, and no weights or generated runs committed to Git.

## Next checkpoint-facing gate

Use a separate authorized measurement copy; verify its checkpoint and tokenizer files with the existing operator-owned intake and hard process-tree resource-cap wrapper. Confirm the actual training adapter can consume the exact staged IDs/masks, with an eager loss/gradient and batching parity test. Freeze a single primary novelty-vs-uniform contrast before any fit; use multiple independent fit seeds and fresh structurally grouped development roots, same model/optimizer/steps/nonpadding tokens, and charge all verifier and selector work. If actual tokenizer coverage, structural custody, or loader parity fails, stop. Pinned EvalMath preflight on real paired development outcomes and shams is mandatory before confirmation; this staging tool has no learning outcomes and does not manufacture preflight observations. Existing seals remain intact.

The hosted job runs targeted tests and two byte-fixture staging replays, comparing all files byte for byte. A small locally generated tokenizer JSON tests the hash and EOS interface. Results are public synthetic engineering evidence only.
