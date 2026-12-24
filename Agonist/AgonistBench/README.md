# AgonistBench v2: can a small model get more out of a bigger one?

This is the controller-side counterpart to [Agonist](../SKILL.md). Keep the worker weights and access fixed. Change
the controller. Compare independently verified work on the **same missions under the same ceilings**. A useful result
is DataGoblin finishing more accepted work or matching acceptance at lower total cost. Longer answers, more calls,
plausible explanations, and spending the whole allowance do not earn credit.

| Lane | Artifact | Independent acceptance |
|---|---|---|
| Exact evidence | Current record with source, turn and value | Reject stale or wrong-project evidence |
| Build an env | Declarative HOLD/DEPLOY counterfactual pair | One declared prerequisite changes, actions flip exactly; no worker code executes |
| Novel data | Up to four graph instances | Connected bipartite topology; reject blocked graphs and exact isomorphs |
| Budget allocation | A constrained schedule of synthetic jobs | Check budgets and prerequisites; utility divided by exact optimum |

Graph entropy means the empirical topology distribution after grouping isomorphs. It is not a measure of broad
intellectual novelty. Report run-wide unique coverage, entropy, duplication, and accepted artifacts separately.
The six-node starter graphs are a smoke lane, not evidence of difficult or general-purpose data generation.

## Catalyst intake

The starter missions are synthetic abstractions of Patrick's requests: recover the exact active turn after
compaction; build worlds with negative controls; find verified structural novelty; and bank checkpoints within
a budget. No raw chat, local paths, credentials, or client data are included or sent to the worker.

Public expansion references: [GSM8K](https://github.com/openai/grade-school-math) for checkable multi-step arithmetic;
[IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) for composable,
executable constraints. They are **references**, not bulk-imported datasets. Admit new local blueprints only after
rights review. Record source/revision, license or permission, lineage, task family, allowed inputs, independent
verifier and split. Keep attribution separate from prompts. Review outgoing payloads and provider terms before use.
Do not upload private histories or carry confirmation/regression instances into training.

## Run

Benchmark v2 uses the upstream [Taskset API](https://github.com/PrimeIntellect-ai/verifiers/blob/48744399ae55a38032c735d9c8ffdf0f606621f3/docs/tasksets.md)
exported as `verifiers.v1`. Version 2 is the benchmark version.

From this folder, run the offline tests with `PYTHONPATH=src python -m pytest -q tests` and `ruff check .`.
In an isolated Python 3.11+ Linux or WSL environment, install with `python -m pip install -e .`.
Use `vf-validate agonist-bench --runtime.type subprocess -n 1 --only-setup` for loader validation without a Prime login. The pinned SDK uses Unix-only fcntl. For model runs use the pinned SDK's
`vf-run` with an MCP-capable harness, serial tool calls, and explicit controller model, turn, context, output and
timeout ceilings. Start with one fixture episode. Mark fixture responses as wiring controls, never worker evidence.

- `--env.taskset.task.allow-worker false`: controller-solo, or direct worker if evaluated as the outer model.
- `--env.taskset.task.tools.fixed-ticket true`: fixed-ticket delegation control.
- `--env.taskset.task.tools.mode local`: separately configured live loopback worker. Default is offline fixture.

### Opt-in worker

Use an inference-only OpenAI-compatible worker on loopback. It must have no file, command, browser or network tools.
Only the operator sets `AGONIST_LOCAL_WORKER=approved`, `AGONIST_WORKER_PORT`, `AGONIST_WORKER_MODEL`,
`AGONIST_RUN_ID`, `AGONIST_LEDGER` (outside Git), `AGONIST_RUN_CALLS`, and `AGONIST_RUN_RESERVED_TOKENS`.
Set the worker's hard context limit to the reservation `context_tokens`, including serialized input and completion,
and enforce its deadline and GPU lease server-side. A client timeout does not guarantee model cancellation. No
paid fallbacks, retries, or extra accounts.

Reserve the full context against per-rollout and atomically enforced run-wide limits before each worker call.
Missing or inconsistent provider usage is an infrastructure failure, not zero tokens. Charge the reservation on
timeouts. This does not meter hardware GPU time; collect it from the lease/runner separately. Worker-only caps
do not apply to the evaluator's model; separately enforce and report total system resources.

## First scored campaign

Compare **DataGoblin + pinned worker vs fixed-ticket controller + the same worker**. Add direct worker and DataGoblin
solo. Pin model revisions, prompts, allowed tools, exact budgets, sampling and verifier. Run the same roots and match
combined resource ceilings at several budget levels. Report verified STOP, per-family acceptance, failures and
duplicates, actual controller and worker tokens, reservations, measured GPU time, and wall time. Don't collapse unlike
costs into a weighted score. The paired comparator in `agonist_bench.report.compare` reports project-clustered
differences and leaves unobserved costs null.

Start on dev to check floor and ceiling. Train/dev/confirmation use disjoint project IDs. The confirmation split
requires an operator-held `AGONIST_CONFIRM_SEED` and a sealed manifest before tuning. The families are shared,
so the starter split measures new projects, not transfer to unseen task families. To claim training value,
train on permission-cleared accepted examples and demonstrate lift on a separately frozen downstream panel.
