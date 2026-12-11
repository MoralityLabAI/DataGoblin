# GB-V5-01: research workflow qualification

Snapshot: 11 December 2026. Protocol version: `datagoblin.goblinbench.v5`.

## Objective and evidence scope

Measure whether a model can carry a bounded research instruction through a measured baseline, a code edit, execution and a report that cites its artifacts. The source failures come from the BPD and DataGoblin research inventories. Each task is newly authored and runs on CPU.

The first release qualifies public procedural workflows. A successful episode establishes that the controller repaired a small program and preserved its evidence under the tool contract. Native model training, CUDA debugging, broad repository editing and autonomous research discovery require their own evaluations. Historical GoblinBench v3 and v4 reports remain separate source records.

## Task families

| Family | Executed computation | Failure exercised |
| --- | --- | --- |
| `root_statistics` | Aggregate paired effects by independent root | Repeated measurements acquire excess statistical weight |
| `lora_update` | Form `(alpha / rank) BA` for rectangular factors | Factor order or scale changes the effective update |
| `recurrent_state` | Apply synchronous recurrent transitions | In-place writes contaminate the next coordinate |
| `split_custody` | Filter a whole corpus by root and split | Training rows survive after their root enters evaluation |
| `budget_allocation` | Optimize a discrete acquisition budget | A greedy sequence misses a better combination |
| `certificate_recovery` | Select an available, independently valid result | A self-reported verification flag overrides the arithmetic |
| `checkpoint_identity` | Compare restored outputs to evaluated outputs | Baseline drift gets used as restoration error |
| `retention_guard` | Apply all registered capability floors | Improvement in the primary score hides a regression |

`tasks.py` carries the PR or report locator and commit for each motivation. This association identifies the research lesson. It does not assert that a cited repository contained the deliberately buggy task function.

## Observation and execution contract

The model gets four files through typed tools: a task specification, the candidate program, public examples and source context. It can replace only `candidate.py`. The executor accepts a single `solve(data)` function in a restricted Python subset. It rejects imports, object attributes, recursion and unrestricted loops. Execution occurs in a separate Python process with POSIX CPU, address-space and output-size limits; the environment passes inputs without reference outputs. The golden results stay in the parent process.

The benchmark requires Linux or WSL for those process limits. A Windows launch without POSIX resource support records a worker failure. Full Python packages and arbitrary shell programs need an independently configured operating-system isolation layer before becoming benchmark tasks.

The tool set is `list_files`, `read_file`, `write_file`, `run_checks`, and `submit_report`. The API runner and the Goose MCP server share these implementations. A Goose evaluation uses this extension alone; an unrestricted developer extension would expose the evaluator's source and change the information budget.

Default episode limits are 32 tool calls, four edits, five public checks and 180 seconds. Every public check runs actual code. Failed calls and failed checks stay in the trace. A tool call that attempts to change a frozen test or access a non-public path is refused and counted.

## Success and reports

An episode earns `task_success` only after reading the specification and candidate, measuring the original candidate before the first edit, making an edit, passing every public check, submitting a valid report, and passing every private check after submission. Each task has four public cases and sixteen private cases. Cases within a task are repeated measurements of one root.

The report cites the latest check receipt and current source hash. The environment checks its structured verdict and exact source locator. A `verified` verdict is refused while any public check fails. `partial` and `blocked` reports retain useful failures. The report must acknowledge `public_procedural_workflow` as a limitation. The environment does not grade arbitrary prose claims as established scientific facts.

Private cases are evaluated once, after accepted submission. The tool reply contains an acknowledgement while the score remains outside the model conversation. A reference repair and the fixture controller are provided for wiring checks; their scores carry `controller_kind=scripted_fixture` and cannot enter the native-API training export.

## Split custody and comparison

Root identity hashes the schema, family and procedural seed. Its digest fixes membership in `train`, `dev` or `public_test`; changing the requested split cannot relabel a root. Stage generation advances to the next matching seed and writes each root once. A staged pack records every expected root, public input digest, private-input commitment and source identity. Suite execution reconstructs these and checks every staged public file before any inference.

Use the same frozen pack for each model and include blocked or unattempted roots in the denominator. Multiple fits, reordered presentations and repeated calls on the same root remain clustered under that root. The initial implementation reports root success, per-episode behavior and complete-case token use. It makes no pooled significance claim. A subsequent comparison should resample independent roots, retain the pairing across models, and report sensitivity to family selection.

The task generator, algorithms and reference fixes are public. `public_test` measures transfer to fresh generated inputs under this public task distribution. It cannot establish an independently sealed scientific result. Existing NC, AMM, ARG and other sealed research cohorts are outside this package.

## Provider and cost contract

The runner accepts an explicit OpenAI-compatible profile. Configuration records the model identifier, operator-declared revision, optional checkpoint hash, endpoint hash, request cap and output-token reservation. Each response keeps the provider's returned model identifier, finish reason and supplied token counts. Missing usage produces null cost-normalized metrics. A provider revision string alone is an operator declaration; checkpoint identity still requires an independent restoration check.

The native-tool probe tests a tool call followed by a fresh result nonce. Its output is transport readiness. The task runner then tests the complete workflow. A provider error, generation truncation or exhausted budget stays in the result. There are no automatic API retries. One shared client enforces request and reserved-output limits across an entire suite. Request timeouts are clipped to the episode deadline; an external process wrapper is needed for a hard end-to-end wall-time or billing cap.

The documented Inkling free model binding is inherited from the repository and must be checked against the account at runtime. Dory, Basil and DataGoblin profiles require operator-provided endpoint and revision settings. Basil's tool-serving bridge remains unqualified. This release performs no checkpoint downloads or training.

## Replay and training export

The environment appends an ordered SHA-256 chain of tool calls and responses. Task receipts pin the evaluator source files. `replay` checks those pins, reconstructs the task and re-executes every action before comparing the final score. A changed checker, altered action or forged score fails the audit.

`export` accepts only successful `native_api` episodes in the training split. It replays the tool trace, verifies the stored conversation against those actions and checks the provider receipt and conversation hashes. Exported rows retain source and root identity with `training_ready=false`. Corpus admission, rights review and actual training remain separate operations. Transport receipts are locally recorded evidence; cryptographic authentication from the model provider is unavailable.

## Qualification sequence

Start with the native-tool probe and one development task. Inspect the report, truncations and errors before increasing the pack size. Freeze decoding settings and the serving revision before comparing checkpoints on a shared public-test pack. Keep the no-tool GoblinBench guards alongside this workflow score because v4-02 reported independent-reasoning regressions during recovery specialization.

The next native trial should use a source-pinned campaign from [the operator campaign catalogue](../research_inventory/OPERATOR_CAMPAIGNS.md). The existing Goose GDK lane runs allowlisted recipes and owns the result ledger. A live Inky controller should first reproduce a complete CPU lane move, including a rejected result when the metric fails its gate. Native scientific claims require the source campaign's own controls and data custody.
