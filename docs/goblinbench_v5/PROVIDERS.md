# GoblinBench v5 model connections and Goose

The first deployment target is a restored Data Ogre adapter on Inkling-2-Mini
through Tinker's message API. Each later model enters through the same native
tool-call check and workflow tasks. An adapter's hash identifies the model
artifact; the environment's receipt establishes whether it completed the work.

## Status of this contribution

The transport, configuration renderer and readiness probe have local HTTP tests.
Those fixtures contain scripted responses. They establish transport behavior and
produce no model benchmark score. No live model inference, checkpoint download or
post-training was run for this contribution. Goose itself was not available in
the execution environment, so its recipe still requires `goose recipe validate`
on the operator's installed build.

The existing `gdk/` app pins `goose-agent 0.1.0-alpha.14` and accepts loopback
driver endpoints. Its permission tiers and hill-climb ledger remain intact.
Use upstream Goose's custom provider for the remote Inkling route. The v5 tools
can also be reached through the existing hill-climb recipe registry.

## Provider matrix

| Profile | Established connection path | Work remaining before a scored run |
|---|---|---|
| `inkymini` | Repository configuration already names Tinker's `/oai/api/v1` endpoint and `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The official message API supports native tool calls. | Check current account/model eligibility, restore the chosen adapter if required, record its hash and sampler URI, then run the probe. |
| `dory` | NVIDIA's model card documents OpenAI-compatible vLLM and llama.cpp serving, with a tool-call parser. | Bind the operator's running server and exact checkpoint/build. Measure native tools with the selected loop count and KV mode. The local experiment name `Dory-3.8B` alone does not identify an upstream checkpoint. |
| `basil` | Rhine's model card documents `basil-infer`, which uses its diffusion runtime. | Build or supply a compatible serving bridge and establish tool-call behavior. The inspected card contains no hosted inference deployment. |
| `datagoblin` | The repository GDK app can drive local OpenAI-compatible servers. | Choose a post-trained checkpoint, pin its serving revision and tokenizer, then pass the same transport and workflow gates. |

`configs/goblinbench_v5/providers.example.json` contains public templates. Dory,
Basil and DataGoblin require environment variables for their endpoint, model and
revision. Loading an unbound template fails before a network request. Each
template's context allowance must be checked against the actual serving build.

### Inkling and archived Data Ogre adapters

Tinker's evaluation API accepts a sampler checkpoint URI as its `model`:

```text
Base URL: https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1
Model:    tinker://<run_id>/sampler_weights/<name>
Key:      TINKER_API_KEY
```

This route can evaluate a saved sampler while its training session remains
active. A deleted temporary checkpoint has to be restored from the verified
archive before use. Set `GOBLINBENCH_INKY_MODEL` to the resulting sampler URI and
set `GOBLINBENCH_INKY_CHECKPOINT_SHA256` to the evaluated archive's adapter hash.
Use `GOBLINBENCH_INKY_REVISION` for the archive revision and base identity. Keep
restoration evidence separate from the subsequent performance receipt.

Tinker also documents a production serving endpoint with different eligibility
and billing requirements. Its model string combines a supported serving model
ID with a sampler URI. The examples here retain the repository's evaluation
endpoint. Serving availability for any particular Mini checkpoint must be
checked against the current account and model list.

The message API handles Inkling rendering. It joins model reasoning into
`reasoning_content`, while the answer resides in `content`. The client preserves
the returned assistant message for the next turn. It leaves `tool_choice` and
`parallel_tool_calls` at their defaults; Tinker may reject a reply that fails
an explicitly requested setting. `response_format` is unsupported there, so
the environment validates submitted reports itself.

Sources: [Tinker checkpoint testing][tinker-test], [Chat Completions][tinker-chat],
[serving setup][tinker-serving], [checkpoint eligibility][tinker-eligibility].

### Dory and Basil inference settings

Dory's official card documents `qwen3_coder` for native tools and `nemotron_v3`
for reasoning in vLLM. It also recommends `force_nonempty_content` for coding
agents, which the direct API profile sends through `chat_template_kwargs`.
Freeze the loop count and KV-cache mode with the quantization and serving
revision. The card's generic deployment widget is weaker evidence than its
model-specific instructions about the required serving implementation.

Basil's card describes diffusion modes, looped depth and batch-dependent random
initialization. Its FP8 mode requires SM90 or newer according to that source.
Record decoding mode, seed and batch layout when comparing runs. A text answer
containing a tool-shaped string does not pass the native tool probe. A separate
text-tool adapter can be evaluated as its own arm after its parser is fixed.

Sources: [Dory model card][dory], [Basil model card][basil], [Basil code][basil-code].

## Direct API readiness check

The public interface is:

```python
from datagoblin.goblinbench_v5.providers import (
    OpenAICompatibleClient,
    ProviderConfig,
    goose_custom_provider,
    probe_native_tools,
)

config = ProviderConfig.load("configs/goblinbench_v5/providers.example.json", "inkymini")
client = OpenAICompatibleClient(config)

# A live call: run only with the operator's configured endpoint and resource cap.
report = probe_native_tools(client)
```

The probe asks for a native `gb_echo` function call. After validating its name
and arguments, it supplies a fresh result nonce and checks the next reply.
It executes no model-provided code. A successful response yields
`evidence_kind=transport_readiness` and `benchmark_score=null`.

`client.complete(messages, tools=None, max_tokens=None)` returns `message`,
`usage`, `receipt` and `finish_reason`. The client rejects remote plaintext URLs
and credentials embedded in URLs. HTTP redirects are refused. Authentication
is read from the named environment variable only when a request is sent.

Requests reserve their entire output allowance before dispatch, including those
that fail. The client applies a request limit, a total reserved output limit,
input/response byte caps and a socket timeout with no automatic retry. It records
missing provider usage as missing. `context_preflight=input_bytes_only` makes
the remaining tokenizer-dependent context check visible. A hard process wrapper
must enforce wall time and RAM for a live run; remote billing and input-token
cost also require an account/provider limit.

Receipts contain the configured model identity, endpoint digest, request and
response hashes, status, usage and elapsed time. The identity label is
`operator_declared`: these fields cannot prove that an arbitrary server loaded
the claimed weights. Raw errors and credentials are excluded from receipts.

## Use the same workflow tools in Goose

Generate a custom-provider configuration locally:

```python
import json
from pathlib import Path
from datagoblin.goblinbench_v5.providers import ProviderConfig, goose_custom_provider

config = ProviderConfig.load("configs/goblinbench_v5/providers.example.json", "inkymini")
provider = goose_custom_provider(config)
Path("custom_gb_inkymini.json").write_text(json.dumps(provider, indent=2) + "\n")
```

Install that file in the custom-provider directory documented by your Goose
build. On Linux/macOS the documented directory is
`~/.config/goose/custom_providers/`. Windows uses
`%APPDATA%\\Block\\goose\\config\\custom_providers\\`.

The generated `base_url` ends in `/chat/completions`, as required by the custom
provider example in the pinned Goose documentation. It contains the environment
variable's name and never its value. It uses non-streaming requests initially.
The configuration does not carry every optional request field from the direct
API client. In particular, verify reasoning effort and Dory template overrides
through the installed Goose provider before claiming matched settings across
the two execution paths.

Install DataGoblin in the Python environment that will start the extension,
then validate and run the companion recipe from a fresh agent workspace:

Set `--model` to the exact `models[0].name` in the generated custom-provider
JSON. The command below uses the shipped profile's environment override and
default. This keeps a stored Goose model setting from selecting another
checkpoint. The [pinned model resolver][goose-session-builder] checks the
explicit CLI choice first.

```bash
goose recipe validate /path/to/DataGoblin/configs/goblinbench_v5/research_workflow.recipe.json
GOOSE_MAX_TOKENS=4096 GOOSE_DISABLE_SESSION_NAMING=true goose run \
  --provider custom_gb_inkymini \
  --model "${GOBLINBENCH_INKY_MODEL:-thinkingmachines/Inkling-2-Mini:peft:65536:free}" \
  --recipe /path/to/DataGoblin/configs/goblinbench_v5/research_workflow.recipe.json \
  --params episode_dir=/path/to/fresh/gbv5-episode \
  --max-turns 24 --max-tool-repetitions 3 --output-format stream-json
```

The recipe exposes only the v5 MCP environment. Its tool server is:

```bash
python -m datagoblin.goblinbench_v5 serve \
  --family root_statistics --seed 0 --split dev --out /path/to/fresh/gbv5-episode
```

In the pinned upstream build, an explicit recipe extension list replaces the
configured extension defaults. A fresh recipe session also skips plugin MCP
autoload; the platform registry activates only the selected extensions. Keep
this a fresh session and supply no additional extension or builtin flags. Check
the actual tool inventory on the installed build before recording a Goose
result. Sources: [extension resolution][goose-extension-resolution],
[session construction][goose-session-builder],
[platform selection][goose-platform-selection].

The agent receives public files through `list_files` and `read_file`; it changes
its candidate through `write_file`, checks it with `run_checks`, and finishes
through `submit_report`. Evaluator data remains outside the agent's exposed
filesystem. The benchmark recipe omits a general shell/file extension because
the evaluator shares its host. Real repository work can use Goose's Developer
extension in a separately isolated workspace once workflow capability has been
measured. A fresh task pack and an evaluator outside that workspace are required
for a scored repository experiment.

Goose's `--max-turns` and `GOOSE_MAX_TOKENS` bound different parts of execution.
Subagents, compaction and provider requests need their own accounting. The
recipe does not enable a subagent extension. Keep the process budget and API
spending limit outside the model's control.

Sources: [provider schema][goose-providers], [recipe reference][goose-recipes],
[CLI flags][goose-cli], [environment controls][goose-env].

## Trace ingestion and comparison

The pinned CLI's `stream-json` format emits events with `type` equal to
`message`, `notification`, `error` or `complete`. A message event contains a
`message` object. The final completion can include nullable token totals and
`cost_usd`. The JSON output mode instead returns `messages` with a `metadata`
object whose status is `completed` or `error`. These formats were inspected in
[the upstream CLI source][goose-stream]; future builds need an explicit schema
compatibility check.

Keep the raw stream private until it has been scrubbed. Public receipts should
link its digest to the environment's hash-chained action log, submitted artifacts
and verifier outcome. A Goose completion event establishes that the CLI ended;
task success is read from the environment verdict. Missing or incomplete streams
must remain distinguishable from a failed task.

For a model comparison freeze the task roots, public observations, tool schemas,
allowed actions and evaluator version. Record the provider identity and inference
settings with the Goose build. Begin with the API path, repeat in Goose, and keep
those results separate until the settings and task interfaces match.

## Source pin

Official Goose documentation and source were checked at commit
`1e8021b9d08d997240476e260dbf1ffa71e63626` on 2026-12-11. The deployed GDK app
has its own older dependency pin. Tinker and model-card links are moving sources;
record their retrieved version or content hash in a live campaign manifest.

[tinker-test]: https://tinker-docs.thinkingmachines.ai/tinker/howto/test_checkpoints/
[tinker-chat]: https://tinker-docs.thinkingmachines.ai/tinker/reference/openai/chat-completions/
[tinker-serving]: https://tinker-docs.thinkingmachines.ai/tinker/serving/quickstart/
[tinker-eligibility]: https://tinker-docs.thinkingmachines.ai/tinker/serving/core-concepts/checkpoint-eligibility/
[dory]: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
[basil]: https://huggingface.co/Rhine-AI/basil-1b
[basil-code]: https://github.com/Rhine-AI-Lab/basil
[goose-providers]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/documentation/docs/getting-started/providers.md
[goose-recipes]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/documentation/docs/guides/recipes/recipe-reference.md
[goose-cli]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/documentation/docs/guides/goose-cli-commands.md
[goose-env]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/documentation/docs/guides/environment-variables.md
[goose-stream]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/crates/goose-cli/src/session/mod.rs
[goose-extension-resolution]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/crates/goose/src/config/extensions.rs
[goose-session-builder]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/crates/goose-cli/src/session/builder.rs
[goose-platform-selection]: https://github.com/aaif-goose/goose/blob/1e8021b9d08d997240476e260dbf1ffa71e63626/crates/goose/src/agents/platform_extensions/registry.rs
