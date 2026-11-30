# LDT Goblin: semantic-contract investigation in Goose GDK

LDT Goblin is an isolated profile of the existing `data-goblin` Goose GDK binary. It reuses the pinned
Goose agent, local OpenAI-compatible provider, tool approval, slash commands, turn limit and transcript
receipts. The MCP subprocess is `datagoblin.ldt.server` rather than the hill-climb server. The profile
is source-only, CPU/offline at the verifier and loopback-only at the model provider. It exposes no shell,
file inspection, arbitrary recipes, GPU actions, training or hill-climb promotion tools.

The backend extends the existing LDT35 worker in `training/rlt_gym/ldt35/gym.py`. It implements the
finite semantic contract from BPD LDT32–35: stationary correct binary membership replies from an
operator-owned complete deterministic Moore machine with a valid reachable-state bound. This cannot
establish that an arbitrary language model has such a bound. No native neural causal result is claimed.

## Build and run

Use the DataGoblin checkout root and a Python interpreter that can import DataGoblin. The GDK is still
pinned to the existing `0.1.0-alpha.14` release; no new Cargo dependencies.

```sh
cd gdk
cargo build --release --locked
./target/release/data-goblin tools --root .. --ldt-config /private/task.json --approve ledger
./target/release/data-goblin ldt --root .. --ldt-config /private/task.json \
  --base-url http://127.0.0.1:18090/v1 --model inkling-2-mini --approve ledger \
  --state-dir /private/ldt-state --max-turns 64 --context 12000
```

`ldt` is an alias for `run --ldt-config ... --skill ldt-investigate`. You can use the ordinary `run`
command with this flag and an explicit skill or prompt. Do not include teacher paths or contents in
prompts. `--approve read-only` exposes status and existing evidence only; the GDK may still write its
operator-local conversation receipt. `local` and `all` are refused in this profile. The default state
location is `runs/ldt`, separate from `runs/hillclimb`; use a private operator-owned directory. The
configuration path and private teacher are never added to model tools or prompt text. The operator
must keep configuration, database and logs inaccessible to untrusted agents with shell access. A
separate process with typed MCP tools is not an OS sandbox against other same-user processes.

For Goose installations that load ordinary stdio MCP extensions, the same backend can be launched
with `python -m datagoblin.ldt.server --config /private/task.json --state-dir /private/ldt-state`, from
the DataGoblin checkout with `src` and the checkout root on `PYTHONPATH`. Enable only this extension
in an isolated Goose session and load `gdk/ldt-skills/ldt-investigate/SKILL.md`. Do not expose shell
or filesystem tools to that session. The dedicated GDK profile is the tested interface design.

## Operator input

One task per process, no agent-controlled reset. This is a public parity smoke example, not a hidden
assessment fixture. Create your actual config outside the checkout. The optional `proposal` is a
model-visible candidate machine supplied by the operator; omit it for cold discovery. Do not put
private answers in that field.

```json
{
  "task_id": "public-demo", "version": "1", "split": "dev",
  "state_bound": 2, "alphabet": 2,
  "query_budget": 128, "symbol_budget": 4096,
  "max_word_length": 64, "tool_budget": 128,
  "teacher": {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0}
}
```

Accepted splits are train and dev; test is refused. Query budget 1–4096 unique words, symbol budget
1–524288, maximum word length 1–128, alphabet/state bound 1–8, at most 4096 write/planning/execution
tool calls and at most 32 words per batch. The backend bounds frame size, proof suffix count and
stored packet size. Duplicate membership words replay without new logical membership cost. Every
batch is validated before the first new query. Session budgets are per process, not a global host
quota. Operators must supply CPU/memory and model endpoint limits separately; the backend has no
model-server launch or native inference code. Never use a teacher or model that does not satisfy the
contract as a deterministic oracle. No noisy or approximate certification in this profile.

## Tools

| Tool | Function |
|---|---|
| `ldt_status` | public contract, proposal, budget and outcome |
| `ldt_evidence` | page through observed membership replies |
| `ldt_query` | budgeted membership batch |
| `ldt_plan` | missing conformance words or observed counterexample |
| `ldt_learn_plan` | bounded observation-table proposal from observed evidence; no membership or promotion |
| `ldt_cover_plan` | missing signatures or discriminating successor probes |
| `ldt_certify_partial` | certify state identities and all compatible successors |
| `ldt_submit_cover` | finish an exhaustive state-cover proof |
| `ldt_submit_conformance` | finish a bounded-state conformance proof |
| `ldt_execute` | checked full or partial execution; unresolved outputs are null |
| `ldt_reuse` | privately replay a saved skill on the identical contract |
| `ldt_abstain` | terminal abstention |

A full proof is accepted only through the existing environment-owned ledger checker and an independent
product-state equivalence audit. A partial cover must exhaust the state bound; its compatible successor
sets are audited over the reachable reference-state/belief-state product. Every emitted partial result
is unanimous; unresolved branches remain unresolved. A rejected full submission does not promote it.
The model cannot submit a fabricated membership ledger, or ask the worker to open another teacher file.

Verified full proofs are stored as immutable packets in SQLite, keyed by task identity/version and
private semantic binding including split and teacher. There is a maximum of 64 stored packets and
4 MiB per packet; no automatic eviction, overwrite or approximate transfer. On reuse, replay the stored
membership evidence in a fresh trusted worker and recheck the proof and independent equivalence. This
reuses the investigation, not necessarily the verification work. Replay queries and time are separate
from new membership queries; query budgets on the current contract also bound replay. Changed version,
changed contents under the same version, split drift and corrupt packets cannot authorize reuse.
The database is local trusted storage, not authenticated remote storage. Failed proofs remain in GDK
receipts; successful proof packets retain their ledger for later audit. A verified outcome is terminal
for new membership queries but can still be executed within the tool budget.

GDK receipts carry `profile=ldt` and a final server-owned `ldtOutcome`, independent of model prose.
A writable invocation that exits with an open/fault session returns a nonzero status. Read-only runs
can end open. No rollout is automatically admitted to pretraining. Train/dev custody remains the
operator's responsibility. The existing GDK hill-climb skill and recipes are unchanged except for
an offline `ldt_fixture` wiring recipe in `research_loop` (no promotion metric).

## Tests and roadmap

```sh
python -m pytest tests/unit/test_ldt_service.py training/rlt_gym/ldt35/test_gym.py
ruff check src/datagoblin/ldt tests/unit/test_ldt_service.py training/rlt_gym/ldt35 gdk/ldt_smoke.py
python -m datagoblin.ldt.fixture --out /tmp/ldt-fixture
python gdk/ldt_smoke.py gdk/target/release/data-goblin --python python
```

The scripted provider fixture exercises the Rust harness, cold observation-table planning, partial certificate, completed proof,
separate-process skill replay and read-only discovery. It uses a scripted loopback endpoint, not real
model inference. The standalone Python fixture is explicitly ineligible for promotion. Future
curriculum generation, adaptive compiler selection, LDT29–30 native cache integration and actual
model rollouts remain separate work. No existing sealed test or mechanistic confirmation is opened.

## Cold observation-table planner

`ldt_learn_plan(limit=16)` reconstructs a closed, consistent observation table from the public ledger. It does not
read the teacher or make membership calls. It adds access prefixes and distinguishing suffixes when warranted
by observed disagreements, constructs a minimal candidate and returns affordable query batches. With exactly
the declared number of distinct rows, it proposes an exhaustive state-cover proof. With fewer rows, it checks
the bounded conformance suite for missing words. A `ready` result is a proposal; only independent submission
promotes it. The planner is stateless between calls (apart from recorded evidence), bounded by 512 access
rows, 32 suffixes and 512 refinements per invocation, and respects word, query and symbol budgets. Planning
counts as a tool call; measured `planner_ns` and `planner_calls` appear in status. No solver is promised to
complete within arbitrary budgets.

Run the exposed development benchmark with the existing non-promoting `ldt_planner_bench` research-loop
recipe, or directly for operator-local testing:

    python -m datagoblin.ldt.planner_bench --count 96 --out /tmp/ldt-planner-dev

This compares active observation-table query selection with passive breadth-first membership, using the same
planner for candidate construction and the same trusted submission gate in both arms. Query limits 64, 256,
512; 2–5 states, alphabet 2/4/8, occasionally loose bounds. Seeds are public development fixtures; equivalent
behaviors may occur, and the same roots are reused across conditions. The benchmark writes raw rows and
summary outside the source tree by default only when the operator chooses an external output path. Do not
commit generated results or train on these development cases. No native model, held-out confirmation, or
claim of superiority over state-of-the-art automata learners.
