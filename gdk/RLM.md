# Recursive workspaces in Data Goblin

The experiment asks two separate questions. Does selective reading improve accuracy or reduce cost? Given selective reading, does letting the model delegate improve it further?

The new command runs the same Goose state machine for training data collection and evaluation. A separate Python process makes tasks and grades terminal actions. Existing hill-climb commands, ledger gates and adapter plans are unchanged.

## Resume the INTELLECT-4 experiment

**2026-12-20 · Three guarded live trials completed.** The last trial passed the complete protocol. Read [the post-training study](../papers/rlm/harness.md) and [the GDK post-trainer guide](#fit-a-routing-policy) for the evidence and its limits. The free model is separate from the paid default.

Both metadata endpoints returned HTTP 200 in the personal account context with no team selected. The key had `data.scope.inference.write=true`. Prime Agent 0.10.10 listed both IDs under `prime-inference`. The [serverless catalog](https://api.pinference.ai/api/v1/models) reported these USD rates per million tokens.

| Model ID | Input | Output | Cache read | Cache write |
|---|---:|---:|---:|---:|
| [PrimeIntellect/INTELLECT-4](https://app.primeintellect.ai/dashboard/inference/serverless/PrimeIntellect/INTELLECT-4) | 0.10 | 0.40 | 0.01 | 0.10 |
| [PrimeIntellect/INTELLECT-4-free](https://app.primeintellect.ai/dashboard/inference/serverless/PrimeIntellect/INTELLECT-4-free) | 0 | 0 | 0 | 0 |

Only the second ID had `is_free=true`. Prime labels it **non ZDR**, so use synthetic data only. The [account endpoint](https://api.primeintellect.ai/docs) reported sandbox and tunnel limits. Neither that response nor the model catalog established a remaining inference quota or a hard block on paid routes.

The operator chose a local free-only proxy that stops on quota exhaustion. The proxy checks the permission and all four rates before every attempt, forwards just one fixed model and refuses a paid override before sending it. Remaining quota is unknown. A refusal ends the experiment. Keep credentials out of logs, prompts and the checkout.

### Live results

All three runs used the same prescribed task and the Linux 0.10.10 build in a temporary, network-isolated environment. Each produced four parent turns, three parent cells and six verified HTTP response streams. All reported the free model ID. Every run printed the expected size, left subtotal, matching child selector, settled child answer 55 and computed sum 66. The strict terminal check requires a standalone JSON object.

| Trial | Prompt tokens | Completion tokens | Strict final | Root tool evidence |
|---|---:|---:|---|---|
| Initial | 69,280 | 752 | Failed | Expected outputs. The old checker flagged all three. Individual statuses were discarded. |
| Diagnostic | 68,722 | 477 | Passed | All three `python_repl` events reported `ok` and no error flag. |
| Corrected check | 69,039 | 646 | Passed | Three successful `python_repl` events. All checks passed. |

The old checker expected only the fixture name `ipython`. The [live runtime](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-core/src/tools/ipython.rs#L633-L706) names the tool `python_repl`. The corrected check accepts either spelling and still checks status, flags and observed values. The first trial remains a strict failure. In the last run, four requests contained the parent task and two did not. That split is consistent with child activity. It cannot attest the origin of each request. No private sessions or child logs were collected. None of these runs measured spontaneous delegation.

The branch includes the sources and tests. Use the [GDK workflow](../.github/workflows/datagoblin-gdk.yml) to rebuild dependencies in a fresh checkout. The exact Prime Agent revision is linked below.

## What we observed

The initial cloud run built [Prime Agent 0.10.10](https://github.com/PrimeIntellect-ai/prime-agent/tree/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28) from source and ran a synthetic task through its CLI and Python kernel with the [scripted provider](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-cli/src/print_runtime/faux.rs). Cloud could not reach Prime. The follow-up used the checksum-verified Windows release of the same version. It reproduced both scripted cases and exercised the real print-mode resolver against a credential-free loopback server.

The [routing tests](../tests/unit/test_prime_probe.py) inspected each HTTP request. With inheritance, all four parent requests and one child request carried the free ID. The three cells reported size 4, left sum 11, then the settled child answer 55 and total 66. With an explicit child override, all four parent requests still carried the free ID, but the child requested the paid ID. The local server rejected that request with HTTP 403. Collection failed and the scripted final answer still said 66. The probe correctly failed the trajectory. These are fixture results. They establish how the CLI routes requests, without testing provider billing or model quality.

| Observation | Implication for Goose |
|---|---|
| The first scripted run returned the expected final number despite three kernel failures from missing Python packages. | Check tool results and child completion separately from answer correctness. |
| After installing the kernel dependencies, the first cell stored four values. Another cell used them to spawn a child and computed 11 locally. A third collected the settled reply 55 and computed 66. Four root turns included three successful tool calls. | Persist full values outside the messages and bring selected results back by name. Reserve a synthesis turn for each waiting parent. |
| In both scripted runs the spawn handle reported `faux/faux-1`, matching the root. Prime's [print host](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-cli/src/print_rlm.rs#L744-L797) forces a scripted child onto that route. A real child [inherits the parent selector by default](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-daemon/src/rlm_child_model.rs#L65-L96) and can request another model. | Goose keeps one model across the tree. Check the child route separately when comparing systems. |
| In a second scripted Prime run, the child could not see the parent's `rows` variable. Its cell raised a deliberate exception. The child still returned 55 and the parent collected it as settled with status `done` and no error. The child's stored IPython result had `details.status=error` and `isError=false`. | A completed child can have failed actions. Check the individual tool records before labeling a trajectory as clean. |
| The Goose test on the same four numbers used seven model calls including the child, five cells and one child. It saved a slice, delegated it, retrieved the stored answer, read the other slice and returned 66. | Count calls across the whole tree. Comparing Prime root turns with Goose tree turns would be misleading. |
| On one two-record decision packet, the scripted full-context, workspace and recursive runs took 1, 2 and 5 calls. Each was given correct replies by the fixture. No training rows were exported. | This checks the experiment wiring. It provides no estimate of model uplift or inference cost. |
| The matching Goose fault test made a child read an unknown variable, then supply a correct answer. Both terminal actions were correct and both conversations finished. The verifier found one failed child cell, assigned zero clean-trajectory reward and excluded the row. | Report raw answer accuracy separately from the stricter training filter. A recovered failure may be useful for a later repair experiment. |

A child result is evidence to inspect. The parent can be correct even when a child is wrong. Only the external verifier sees the answer key. The experiment makes no claim about the private training mixture or checkpoint quality of INTELLECT-4.

## Source map

| Public implementation | Transfer |
|---|---|
| [Prime Agent REPL protocol](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/prime-agent-runtime/src/rlm/repl.md) and [spawn and collect](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/prime-agent-runtime/src/rlm/__init__.py) | One persistent namespace per node. Prime returns a handle at admission. The [Goose tool](src/rlm.rs) waits for a child and returns only its bounded answer. |
| [Continual harness planner](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-core/src/refinement/planner.rs) | Preserve base instructions. Keep small additions traceable and reversible. Here a prior training run can select fixed checklist items. |
| [Verifiers RLM harness](https://github.com/PrimeIntellect-ai/verifiers/blob/938983daaeb21aa97fba48a74edc80b2c28c95bf/verifiers/v1/harnesses/rlm/harness.py) pins [nano-rlm](https://github.com/PrimeIntellect-ai/nano-rlm/tree/b0e934c3262c84682667293c31f4978d7bc4d51e). Its [context design](https://github.com/PrimeIntellect-ai/nano-rlm/blob/b0e934c3262c84682667293c31f4978d7bc4d51e/docs/context.md) separates live observations, kernel state and recorded history. | Bound tool previews and tree work. Keep parent and child transcripts separate and join them by call ID. |
| [PRIME-RL INTELLECT-4 recipe](https://github.com/PrimeIntellect-ai/prime-rl/blob/ae84c92d64c4e56d08e7e2f25525583bda1df2ce/recipes/intellect-4/rl.toml) and [representative SWE overlay](https://github.com/PrimeIntellect-ai/prime-rl/blob/ae84c92d64c4e56d08e7e2f25525583bda1df2ce/recipes/data/rl/swe.toml) | The example uses a 262,144-token configuration, a model-specific renderer and a separate task overlay. The SWE overlay uses grouped rollouts, a bash harness and held-out evaluation. It does not establish that Prime Agent itself trained the released weights. |

The transfer is deliberately narrow. Goose uses a typed text tool and synchronous calls. It has no arbitrary Python, shell, MCP writes, background agents, automatic context summaries or global memory. The saved variables survive model turns within the run. A long conversation can still exceed the model window.

## Reproduce the Prime probe

From the repository root, run [prime_probe.py](prime_probe.py) with an installed Prime Agent. The default is a scripted run in a temporary home. Supply a kernel interpreter with Prime Agent's runtime and default packages already installed. The optional routing tests use the same interpreter and require no API key.

```bash
python gdk/prime_probe.py --binary prime-agent --kernel-python "$HOME/.prime/agent/kernel-venv/bin/python"
python gdk/prime_probe.py --binary prime-agent --kernel-python "$HOME/.prime/agent/kernel-venv/bin/python" --child-fault
PRIME_TEST_BINARY="$(command -v prime-agent)" PRIME_TEST_KERNEL="$HOME/.prime/agent/kernel-venv/bin/python" \
    python -m pytest tests/unit/test_prime_probe.py
```

The offline `--child-fault` test inspects a synthetic child's tool results in a temporary session directory and discards that directory afterward. In this mode `passed` means the probe reproduced the failed cell and the successful parent result. `tool_errors` counts the parent's observed failures. The separate `child_cell_failed` and `child_error_flag` fields let you compare the child's execution details with the outer flag. Live runs use `--no-session` and do not inspect child logs.

[Prime Agent's changelog](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/CHANGELOG.md#01010---2026-12-19) identifies the new default. The [bundled model entry](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-ai/src/models_generated.rs#L866-L883) has nonzero rates. Model visibility alone cannot verify free coverage.

For the read-only check, securely provide `PRIME_API_KEY` and, only for a team, `PRIME_TEAM_ID`. The probe uses a fresh profile and checks [inference permission](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-core/src/auth/prime_inference.rs#L268-L345), the exact free ID, all four rates, and the CLI listing. Exit code 0 means those checks passed. The report keeps `price_verified=false` because these checks cannot verify whole-tree coverage.

```bash
python gdk/prime_probe.py --binary prime-agent --check
```

The [print host](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-cli/src/print_rlm.rs#L775-L807) uses [unchecked child resolution](https://github.com/PrimeIntellect-ai/prime-agent/blob/f3a3acfa5daaf4018204d20a1c4bcd9b75e00e28/crates/pa-daemon/src/rlm_child_model.rs#L60-L96). The daemon's `allowedModels` setting does not constrain print sessions. A mismatched or missing spawn selector fails the protocol check only after spawn, too late to prevent charges.

Live mode uses [prime_guard.py](prime_guard.py) and [prime_sandbox.sh](prime_sandbox.sh). It requires a Linux x86-64 host with Python 3.12, enabled unprivileged user namespaces, util-linux, iproute2, coreutils and socat. Provide two dedicated clean directories containing only the unpacked Prime Agent release and its Python kernel virtual environment. Their contents are visible to model code. Use a disposable machine with no sensitive system files. The launcher requires a fresh PID, mount, user and network namespace, a temporary root and dropped capabilities. It fails if isolation cannot start. The only model connection is a private loopback bridge to a Unix socket. The real key stays in the host proxy. The agent sees a dummy key.

```bash
python gdk/prime_probe.py --binary "$PA/prime-agent" --kernel-python "$KERNEL/bin/python" --live --free-only
```

The proxy serializes both roles, constructs a new upstream request and never follows redirects. It allows at most ten calls, low reasoning effort and 4,096 completion tokens per call. It validates each stream before releasing it. A malformed request, non-free model, price drift, redirect, HTTP error including 429, or invalid stream closes the gate for the rest of the run. The guard also stops on retry instructions, explicit fallback signals and exhausted quota headers even with HTTP 200. No automatic retry reaches Prime. A response check detects server deviations after sending. The proxy controls client routing and relies on Prime to honor its advertised rate. It cannot audit provider internals or the account invoice.

## Fit a routing policy

Install the repository package and use `gdk-posttrain` or `python -m datagoblin.hillclimb.posttrain`. This CPU app updates the policy that chooses a harness before reading a packet. The language model stays frozen. It makes no model calls. The demo uses a bounded arithmetic simulator, independently of the Prime traces.

```bash
gdk-posttrain demo --out runs/router-demo
gdk-posttrain route --policy runs/router-demo/policy.json --width 16
gdk-posttrain fit --train runs/rlm/train --dev runs/rlm/dev --out runs/router
gdk-posttrain route --policy runs/router/policy.json --width 4
```

Open [posttrain.html](posttrain.html) locally and choose the output directory's `evaluation.json`. The built-in demo shows the frozen policy trained with an eight-record window. Change the window to four or sixteen to see how well it transfers. The penalty slider rescores the same decisions without retraining. The viewer sends no files or requests to a server.

Use fresh output directories. The real fit reads seeded [paired runs](#collect-and-evaluate) with the same model and collection settings. Pass multiple directories per split to cover different widths. Use distinct seeds across widths to avoid repeated views. It verifies rollout digests, regenerates tasks and answers, rejects fixture, incomplete and overlapping inputs, and regrades receipts. A failure with a recorded call count remains in the paired data. Missing call accounting invalidates the input. The producer and any source rights still need independent review.

The router uses packet width alone. Each action earns the clean fraction correct minus `--penalty` times whole-tree calls (default 0.04). It averages repeated samples for the same packet, then fits a categorical policy per width using 200 exact expected-utility gradient steps. It freezes the policy before scoring the greedy choice on dev. `route` prints the matching `rlm` flags and refuses unseen widths. Keep the mode, model, tool contract and context capacity fixed. The simulation policy is for demonstration only. Neither output changes the hill-climb ledger.

## Run Goose

From the repository root with DataGoblin installed in the active Python environment, build and run the offline test.

```bash
cargo build --release --locked --manifest-path gdk/Cargo.toml
python gdk/rlm_smoke.py gdk/target/release/data-goblin
```

For a real run, set the model ID to one served by an existing OpenAI-compatible loopback server. Use `--tool-mode text` for a text-only endpoint.

```bash
export DATAGOBLIN_MODEL=inkling-2-mini
export DATAGOBLIN_BASE_URL=http://127.0.0.1:18090/v1
gdk/target/release/data-goblin rlm --context-file gdk/README.md \
    --prompt 'Which lane evaluates the driver, and what metric does it use?' \
    --max-turns 12 --max-depth 1 --max-children 2 --timeout-secs 180
```

The initial prompt has the task and record count. The model can call `cell` with these arguments in sequence.

| Example arguments | Effect |
|---|---|
| `{"contains":"self_adapter","save":"matches"}` | Store all matching lines and preview the first page. |
| `{"source":"matches","start":0,"count":1,"question":"Identify the metric","save":"candidate"}` | Open a fresh Goose conversation with only the question and the selected data available. Save the full reply. |
| `{"source":"candidate"}` | Retrieve the reply. A later call can use a character offset to read the next page. |

Input is nonempty UTF-8 up to 4 MiB. Each node has 16 additional names and 8 MiB total variable storage. Names are write-once. Previews contain at most 1,600 characters. The defaults allow one level of delegation and four children across the tree. `--max-turns` includes children, `--max-tokens` bounds each model response and `--timeout-secs` covers the tree. Cell attempts are limited to four times the turn budget. The app prints a JSON receipt. Only an explicit `--receipts FILE` appends it to disk. Treat receipts as private because they contain selected input and model responses.

## Collect and evaluate

The [paired runner](../src/datagoblin/hillclimb/rlm_bench.py) uses [DataGoblin's decision tasks](../src/datagoblin/hillclimb/bench.py). Each generated view belongs to one split by digest. One packet combines several JSON lines. The task rules, record order and model stay fixed across three arms. The first arm rotates to spread warm-up cost.

| Arm | Context | Delegation |
|---|---|---|
| Direct | All records in one prompt | None, one call |
| Workspace | Records in a variable with the cell tool | Disabled |
| Recursive | Same workspace | Up to one level, chosen by the model |

```bash
python -m datagoblin.hillclimb.rlm_bench --binary gdk/target/release/data-goblin \
    --model "$DATAGOBLIN_MODEL" --base-url "$DATAGOBLIN_BASE_URL" \
    --split train --groups 8 --width 4 --samples 3 --temperature 0.6 --out runs/rlm/train

python -m datagoblin.hillclimb.rlm_bench --binary gdk/target/release/data-goblin \
    --model "$DATAGOBLIN_MODEL" --base-url "$DATAGOBLIN_BASE_URL" \
    --split dev --groups 8 --width 4 --temperature 0.6 --out runs/rlm/dev
```

Use fresh output directories. For an optional checklist comparison, repeat the dev command with `--lessons-from runs/rlm/train` and a new `--out runs/rlm/dev-checklist`. The runner requires a non-fixture train summary for the same model and registry and checks the rollout digest. A repeated failure on two distinct training packets can select a predefined reminder. All arms receive the same checklist. Omit the flag to roll back. Keep the test split for a final evaluation after freezing choices.

- `summary.json` reports raw answer accuracy, mean reward, clean and delegated runs, calls, provider-reported tokens, time, errors and paired wins. Compare workspace against direct, then recursive against workspace. Check how often delegation actually happened. Higher scores with more calls need a cost comparison. Missing token accounting can appear as zero.
- `rollouts.jsonl` retains successes and failures. The verifier checks exact keys, booleans, verdicts, first failures and all eligible lanes. A malformed packet, failed tool or incomplete tree earns zero. Otherwise reward is the fraction of correct records. For repeated samples, centered reward subtracts the mean for that same packet and arm. It is a diagnostic. No policy gradients or model updates run here.
- `candidates.jsonl` appears only for clean, fully correct, delegated train runs. Each candidate contains the root's normalized tool transcript. Its terminal answer passed verification. Intermediate statements and individual child replies have no independent correctness label. The rows require rights review and remain `training_ready: false`. Mark scripted endpoints with `--fixture`. The runner cannot independently authenticate an endpoint's identity.

If candidates exist, the existing curation step can apply duplicate and root limits.

```bash
python -m datagoblin.hillclimb.curate --inputs runs/rlm/train/candidates.jsonl \
    --max-per-root 1 --out runs/rlm/curated
```

Use a trainer that understands the recorded tool format and loss masks. A normalized transcript is insufficient for on-policy RL, which also needs the sampling policy, tokens and log probabilities. To establish post-training uplift, train a reviewed adapter separately and repeat the frozen held-out comparison with that adapter. Keep the base tools, thresholds and budgets fixed. The paired experiment cannot promote a hill-climb ledger move.
