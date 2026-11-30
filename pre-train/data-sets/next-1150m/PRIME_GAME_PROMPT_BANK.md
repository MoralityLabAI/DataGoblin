# Prime / game prompt bank

Prompt-only source pointers for distillation and RL, independent of the current 1.15B pretraining quota. Six train-split audits with a combined 18M position ceiling and bounded compressed downloads. Select the Prime SYNTHETIC-2 general reasoning subset rather than blindly importing its parent dataset and derivatives. Select logic from INTELLECT-3-RL, exclude recognizable evaluation task families and hold unknown logic task identities. Include SynLogic and Reasoning Core's Reasoning Gym data. Retain source task labels, prompt-only text hashes, row ordinal, source revision and member hashes. Never persist actual prompt text, completions, reward tests, hidden answers or verifier metadata. Count game families from explicit source labels. Prior OpenThoughts3/Fable manifest prompt hashes are checked where present, and workers are consolidated by exact and casefold/whitespace-normalized prompt hashes. Full semantic and private evaluation screening remains downstream. Dataset-level license labels are provisional; missing licenses remain in a separate rights-held reserve.

The wider Prime Intellect public GitHub search yielded 65 repositories. The plan preserves this discovery snapshot and pins eight particularly relevant environment/generator repos. A separate worker enumerates the public PrimeIntellect Hugging Face dataset organization. Never automatically execute the discovered environments or treat a benchmark registry as training data. The user's fork is not treated as another independent source.

## High-value interactive adapters
- Mastermind: candidate-consistent feedback, search-space reduction, and optimal guessing.
- Hanabi: partial observability, cooperative communication, memory and score.
- Eleusis: train-only rule bank, fresh seeded deals and behavioral verification. Keep hidden rule code on the evaluator side; 512 held-out rules are excluded. The 2,048 training rules are a source bank, not 2,048 ready-made prompt texts.
- Reasoning Gym / SynLogic: fresh procedural instances and exact verifiers, with benchmark-family exclusions.
- TextArena: fresh game episodes with environment actions, observed transitions and reward. Avoid counting a repeated system prompt as independent game content.
- AgentBoard BabyAI: separate GPL task annotation scope from Apache environment code.
- Prime residency pretrain-gym: research and curation task design, not new pretraining data.
- Prime general-agent and synthetic workspace: tool-use prompts, separate post-training task lane.
- Reasoning Core: use original task generators and fresh seeds; avoid copying its static variants more than once.

The pinned sources are upstream code references only. Before executing any adapter, review dependencies and licenses, isolate it on CPU without credentials or remote inference, use distinct train seed namespaces, retain only public observations for the prompt, and validate replay/reward. The present workflow does not run the adapters or generate fresh game episodes. No training changes.
