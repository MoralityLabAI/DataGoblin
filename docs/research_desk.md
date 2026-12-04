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

The transfer command takes a JSON array of operator-owned plans. Each plan
provides an `id`, training receipt IDs in `training`, baseline/candidate receipt
pairs in `pairs`, `training_tokens`, `compute_expenditure`, `difficulty`,
`failures`, and `intervention_delta`. It replays the matched frontier decisions,
rejects structural collisions, then ranks verified transfer against random,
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
- **Luna and Terra.** The historical chat report points to
  `runs/creative_induction/luna-terra-reasoning-01/scores.json` in its original
  workspace. It reports Luna xHigh at 3/12 direct, 8/9 routing, and 2/3
  ConceptARC, and Terra xHigh at 11/12 direct. Those raw trajectories were
  unavailable in the checked Git tree. The earlier Inky run used a different
  interface and budget. The Desk marks the sweep as report-only and admits
  no teacher labels from it.
- **Related series.** LoopedTransformers DISTILL-03 contains proof, recurrence,
  and memory exams at `f86175f6a31c4d64f86f773df8e5cd78b70e5684`. EvalMath's
  finite-sample gate distinguishes independent roots from correlated variants.
  The requested GEN-series identifiers were not established by the recovered
  source evidence. [DISTILL-03](https://github.com/MoralityLabAI/LoopedTransformers/commit/f86175f6a31c4d64f86f773df8e5cd78b70e5684) ·
  [EvalMath finite-sample inference](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md)

## Research note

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
