# Research Desk GDK v0.4

Research Methods is a loopback workspace for native gym discovery, public
observations, decision drafts, independent verification, deterministic replay,
and train-only remedial export. Existing DataGoblin GDK commands retain their
behavior. Use the Python entry point or the GDK's `research-desk` command.

## Run locally

From the DataGoblin repository root, install its regular dependencies. Check out
the native source branches into sibling directories at the registry revisions.
The source checks reject a changed revision or a dirty native `src` tree.

```sh
python -m pip install -e .
git fetch origin research/greedy-data-mining-20261203 research/creative-induction-ci13
git worktree add --detach ../desk-rta fd8c11288079dff7208f999518182736afd45825
git worktree add --detach ../desk-ci13 a3fc2b36296c507cce169cc359cf7446180690c4
python -m datagoblin.research_desk --rta ../desk-rta --creative ../desk-ci13 serve
```

Open `http://127.0.0.1:8764/`. Without the native checkouts the bundled
retrieval gym is available. A local decision draft persists in the browser.
The evaluator stores immutable episode branches under `runs/research-desk`.
Select a branch in Episode history to see its observed actions and first
verified mistake. A remediation export uses the same observation prefix for
the preferred and rejected decisions. The native evaluator must pass the
preferred action before the export is written.

```sh
python -m datagoblin.research_desk --state runs/desk-controls --rta ../desk-rta experiment
python -m datagoblin.research_desk --creative ../desk-ci13 reset ci13-frontier --split frontier --seed "$PRIVATE_SEED"
```

The first command is a CPU-only intervention control. It compares abstention
with the native optimal first action on four public RTA training roots. The
expected totals are 1/4 and 4/4. This is a scripted positive control. The
frontier command is evaluator-side. Keep private seeds, banks, source trees
and receipt directories out of the agent's workspace. CI-13 retains four
native confirmation cases per kind. The Desk uses four training and two
development cases per kind to bound interactive generation.

### Providers and tools

An operator may add `--inky-url http://127.0.0.1:18090/v1 --inky-model inkling-2-mini`
before `serve` to connect the existing local server. The Desk never redirects
or falls back to another provider. A model provides a proposed action and the
UI requires a separate verifier action. Provider identity and reported usage
are bound to proposals by the server.

For hosted Inky, install `pip install -e '.[research-desk]'` and start the
Desk with `--inky-tinker`. This enables the fixed Tinker free-tier Inkling 2
Mini model using `TINKER_API_KEY` from the environment. The hosted route
submits one request per proposal, capped at 4,096 completion tokens. The
`probe` command records the provider outcome and verifies any legal
returned action. A paired intervention runs both arms at the same episode
prefix and evaluates the next decision. Configure no provider for offline use.

```sh
python -m datagoblin.research_desk --rta ../desk-rta --inky-tinker \
  probe "$TRAIN_RECEIPT" --provider tinker --arm representation
```

The Interventions tab can inspect a train-side aid at the current prefix.
The oracle next-action aid is a positive control. Representation aids,
previously verified observations, and native candidate actions support
different controlled tests. Provider budgets, completions, and scoreable
actions stay distinct in receipts.

For standard Goose file and shell tools, supply an operator-built Docker image
with Goose and its chosen provider configured, plus `--goose-image`,
`--goose-provider`, and `--goose-model`. The runner presents a read-only
observation mount and an ephemeral write workspace. It uses the standard
`developer` extension and CLI turn limit. Default network access is disabled.
An operator may configure a named, egress-controlled Docker network with
`--goose-network` and add a preinstalled search or retrieval extension with
`--goose-extension`. Configure teacher credentials inside that operator
environment. Host credentials, the Docker socket and evaluator directories
are outside the mount. Network policy and any paid provider budget belong
to the operator. The Desk submits no paid requests in its default configuration.
[Goose CLI](https://block.github.io/goose/docs/guides/goose-cli-commands/)

### Transfer and custody

The application generates train-side SFT messages, a DPO-style pair with a
shared prompt, a state–action–outcome row, and a manifest with source rights,
revision, verifier and exact file hashes. It does not copy private historical
teacher traces into the training set. Registered frontier identities are
excluded before export. CI-13 supplies its native semantic fingerprints.
RLT evidence fingerprints coalesce document IDs and ordering. RTA-03
currently uses the canonical initial public packet. Freeze the frontier
inventory before exporting a campaign corpus.

Register the historical CI-13 direct and routing confirmation suites with
their corresponding freezes before exporting overlapping gym work. Only
fingerprints enter the evaluator-side denylist. The command validates the
canonical suite digest and confirmation count. Prior submissions and
equivalent task semantics are excluded from the training lane.

```sh
python -m datagoblin.research_desk register-frontier /private/sealed-suite.json /private/freeze.json
python -m datagoblin.research_desk curate --receipt "$FAILED_TRAIN_RECEIPT" \
  --out runs/research-desk/curated
```

The second command takes an already exported remediation from the same
Desk state. It independently replays the source, checks the current held-out
inventory and exact shard hash, then invokes DataGoblin's existing
`hillclimb.curate` gate. Its manifest leaves `training_ready` false until
a separate promotion decision. SFT, preference, and state-action records
carry a structural root, train split, source receipt and rights.

The transfer command takes a JSON array of operator-owned plans. Each plan
provides an `id`, training receipt IDs in `training`, baseline/candidate receipt
pairs in `pairs`, `training_tokens`, `compute_expenditure`, `difficulty`,
`failures`, and `intervention_delta`. It replays the matched frontier decisions,
rejects structural collisions, then ranks plans with a common held-out cohort and evidence class against random,
difficulty-only, failure-frequency, and intervention-informed choices.
Use `synthetic: true` for scripted controls. Model optimization remains in
DataGoblin's gated training infrastructure. Exporting from the Desk does
not authorize adapter training or promote a checkpoint.

## Historical evidence and location decision

DataGoblin is the existing GDK and corpus owner. The available GDK starter is
the Rust `gdk/` application, introduced at `410cf01424600a3c58359b31bbaf4459c7f2f119`.
A named Research Desk v0.3 and RTG-01 checkout could not be authenticated in
the inspected trees or artifacts. The registry keeps RTG-01 visible as missing
and uses RLT evidence retrieval as its introductory fallback. No prior
Research Desk editor was available for a behavioral regression comparison.
[DataGoblin GDK origin](https://github.com/MoralityLabAI/DataGoblin/commit/410cf01424600a3c58359b31bbaf4459c7f2f119)

- **RTA-03.** The pinned branch contains the exact integer grader,
  `rta03_export.py`, `configs/rta03/training.json`, and the hosted and corpus
  receipts under `papers/mining/`. The hosted receipt records 0/30 scoreable
  structured attempts, 29 capped responses, and one timeout. The 100M
  research-taste artifact recovered locally lists 65,181,379 accepted train
  positions and marks itself `staged_pending_admission_review` with
  `training_ready: false`. It was left in its existing custody.
  [Native branch and receipts](https://github.com/MoralityLabAI/DataGoblin/pull/278)
- **Creative induction.** CI-13's direct receipt records base Inky at 2/12 and
  its adapter at 0/12. The base capped on nine and the candidate finished all
  12, which separates a completion problem from typed-program failures.
  The routing receipt records 7/9 for both Inky variants and 8/9 for the typed
  comparator. The original CI-12 and CI-13 infrastructure stays in its source
  branches. [CI-13 branch and receipts](https://github.com/MoralityLabAI/DataGoblin/pull/279)
- **Luna and Terra.** The original workspace contained all eight CI-13
  submissions and the frozen suite artifacts. Replay recovered the same 192
  task verdicts. Luna xHigh scored 3/12 direct, 8/9 routing and 2/3 ConceptARC.
  Terra xHigh scored 11/12 direct. They are held-out final answers. No
  intermediate decision trajectories were present. A separate RTA-03 report
  records Luna **high** at 3/4 and Terra medium at 4/4 for optimal first
  decisions. Its raw agent submissions were unavailable. Historical Inky and
  subagent protocols differed in prompt packaging and budgets.
  [CI-13 sweep and receipt](https://github.com/MoralityLabAI/DataGoblin/blob/9205d72/research/creative_induction/inky_hill/REASONING_SWEEP.md) · [RTA-03 report](https://github.com/MoralityLabAI/DataGoblin/blob/fd8c112/papers/mining/RTA-03.md#isolated-luna-and-terra-probes)
- **Related series.** LoopedTransformers DISTILL-03 contains proof, recurrence,
  and memory exams at `f86175f6a31c4d64f86f773df8e5cd78b70e5684`. EvalMath's
  finite-sample gate distinguishes independent roots from correlated variants.
  The requested GEN-series identifiers were not established by the recovered
  source evidence. [DISTILL-03](https://github.com/MoralityLabAI/LoopedTransformers/commit/f86175f6a31c4d64f86f773df8e5cd78b70e5684) ·
  [EvalMath finite-sample inference](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md)

## Research note

See the [continuation measurements](research_desk_results.md) for the hosted probe and replay receipts.

A verifiable local decision can be learned independently of completing a
frontier task. The experimental claim of composition requires a frozen
held-out end-to-end verifier and matched controls at comparable budgets.
Completion caps, invalid programs, suboptimal evidence acquisition, and
unsuccessful downstream execution need separate score fields. The Desk marks
representation, hypothesis formation, prerequisites, search, interpretation,
revision, depth and invention as hypotheses until a matched controlled trial
supports a change. Its capability edges are prerequisites proposed for the
curriculum, with empirical difficulty evidence attached only where available.
The initial four-root synthetic control does not estimate model transfer.
