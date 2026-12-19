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
reuses the investigation, not necessarily the verification work. Replay queries and time are reported separately from new membership queries. Both consume the same
remaining query and symbol budgets, including attempts that fail. Replay is allowed at most once per session. Changed version,
changed contents under the same version, split drift and corrupt packets cannot authorize reuse.
The database is local trusted storage, not authenticated remote storage. Failed proofs remain in GDK
receipts; successful proof packets retain their ledger for later audit. A verified outcome is terminal
for new membership queries but can still be executed within the tool budget.

GDK receipts carry `profile=ldt` and a final server-owned `ldtOutcome`, independent of model prose.
A writable invocation that exits with an open/fault session returns a nonzero status. Read-only runs
can end open. No rollout is automatically admitted to pretraining. Train/dev custody remains the
operator's responsibility. The existing GDK hill-climb skill and recipes are unchanged except for
offline `ldt_fixture`, `ldt_planner_bench` and `ldt_portfolio_bench` recipes in `research_loop` (no promotion metric).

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

## Proposal-repair portfolio

`ldt_portfolio_plan(strategy="auto", limit=16)` proposes a next query batch or a proof from the
public ledger and operator-supplied proposal. `cold` ignores proposals; `proposal` minimizes the
candidate, checks all observed answers and checks whether its entire bounded conformance suite
fits the warm-query allowance. `repair` uses a minimized proposal's access words and distinguishing
suffixes when its state count equals the declared bound. If observed signatures exhaust that bound,
choose discriminating successor probes, using only recorded replies; the final submitted cover may
repair multiple transitions. Indistinct signatures, oversized cover, insufficient budget, or an
ineligible smaller conjecture route to conformance or cold learning. The warm allowance is at most
64 queries and one-third of the original budget before the exhaustive cover is established. This
is a heuristic, not an optimal query scheduler. No candidate or plan bypasses the verifier.

The operator can set `query_price_us` (integer 0–1,000,000, default 10) in the private config.
`auto` selects proposal conformance below 10 and repair otherwise, subject to the same fallback
rules; the threshold is an explicit engineering default, not a calibrated optimum. Memory replay
remains a separate explicit tool action. Failed private replay calls are charged immediately;
prevalidate all stored rows and aggregate costs before consulting the oracle. The replay attempt
is consumed even on failure. `remaining_queries` and `remaining_symbols` now include replay cost.

Run the exposed development portfolio through the non-promoting `ldt_portfolio_bench` recipe or:

    python -m datagoblin.ldt.portfolio_bench --count 96 --out /tmp/ldt-portfolio-dev

96 new generated roots, three proposal conditions (correct, one changed cell, unrelated), three
budgets and three strategies; proposal condition varies separately from alphabet selection. The
one-cell change need not change observable behavior. 864 matched development investigations.
Each mode uses the same proof and budget interface; randomize arm order. This is a synthetic
controller comparison, not a native model rollout or sealed evaluation. The generator knows the
teacher to construct controlled proposals. Only the proposal and public evidence enter planning.

| Budget | Cold verified | Proposal verified | Repair verified |
|---:|---:|---:|---:|
| 64 | 55/96 | 56/96 | 66/96 |
| 256 | 84/96 | 84/96 | 87/96 |
| 512 | 90/96 | 90/96 | 90/96 |

At 256 queries mean new membership counts were 80.3229/76.3854/63.1979 and mean queried symbols
255.25/240.5833/190.3646 (all runs, including unresolved). Mean local elapsed ms were
2.8124/3.1459/2.7492 on the execution host, single timing per arm/root, excluding session
construction, fixture generation and teardown. Timing includes planning, actual local membership,
submission, independent audit and persistence on success. Descriptive only, no general latency
or economic superiority claim. The repair arm's completion advantage and smaller query count in
this panel do not justify universal use. The auto threshold itself is not independently tuned or
evaluated in this benchmark. Generated raw rows remain operator-local. The earlier synthetic
campaign's confirmation partitions remain sealed; no new native-model causal intervention.


## Optional one-edit hypothesis search

`ldt_portfolio_plan(strategy="local_edit", limit=16)` first attempts affordable proof planning
for a consistent minimized proposal. After observed contradictions, it searches transition,
output-label, and start-state one-edit neighbors of the original proposal. It deduplicates
behaviorally equivalent candidates by canonical minimization, and chooses an affordable
distinguishing membership word. The candidate family is only a search hint: even a singleton
must pass independent cover or conformance submission. Failed/over-budget repair routes
to cold learning. Per-call filtering is capped at 1,000,000 word-symbol work units;
proof enumeration at 8192 distinct words. The session records a monotone
`local_probe_recommendations` counter capped at 32, even for ignored recommendations.
Membership, replay, symbol, tool-call and word-length budgets remain unchanged.

Opt-in `strategy="adaptive"` uses cold below 10 modeled microseconds/query, the existing
cover repair from 10 to 999, and local edit from 1000. The old `auto` default is unchanged.
The thresholds are engineering choices based on exposed development, not guaranteed optimal.

Reproduce the matched comparison using the offline non-promoting `ldt_dispatch_bench` recipe or:

    python -m datagoblin.ldt.joint_bench --panel final --count 96 --out /tmp/ldt-dispatch-dev

The final 96-root panel uses seeds 43601–43696, three budgets, eleven arms, randomized arm order,
and 3168 investigations. The environment verifies every submitted proof, including 2676
successful independently equivalence-audited completions. These are exposed generated tasks
with potentially equivalent behaviors, not a sealed or native-model assessment. Three earlier
panels influenced the redesign. The benchmark measures local planning, direct membership
and proof checking in the Session interface; it excludes SQLite persistence, actual model
inference and remote oracle latency. The live MCP adapter has separate focused tests.

| Query limit | Cold | Cover repair | Local edit |
|---:|---:|---:|---:|
| 64 | 56/96 | 69/96 | 72/96 |
| 256 | 84/96 | 87/96 | 87/96 |
| 512 | 91/96 | 91/96 | 91/96 |

At 256 queries, mean query counts were 79.70 / 60.91 / 57.83 and mean local elapsed
milliseconds 1.218 / 1.157 / 1.622. All runs, including unresolved, contribute to means.
The local-edit versus cover-repair modeled break-even on this panel is about 151 us
of additional cost per query. On the unrelated-proposal family local edit uses more calls.
Short-cover and shared-probe scheduling are offline research controls; they incur more
planning overhead without a material improvement, and are not exposed as live strategies.
Raw generated receipts stay operator-local. Full checkout and GDK smoke CI qualify
the integration; prior CI's unrelated research/agent_authority lint failures are not
changes to this app. No new scientific confirmation or training claim.


## Verified rollout capture (operator-only)

The LDT receipt auditor converts completed Goose investigations into **unadmitted SFT candidates**.
It does not run as an agent tool. Prepare a private, frozen inventory covering all train, dev,
calibration and test identities before collecting rollouts. The inventory's completeness is an
operator attestation; the auditor cannot establish that omitted held-out tasks do not exist.

Example manifest structure (replace digest placeholders with actual SHA-256 values):

```json
{
  "schema": "ldt.rollout-custody.v1",
  "split_inventory_complete": true,
  "tasks": [
    {
      "task_id": "train-task",
      "version": "1",
      "split": "train",
      "lineage_id": "generator-root-1",
      "config": "train-task.json",
      "config_sha256": "<SHA-256 of config bytes>",
      "semantic_sha256": "<canonical behavioral digest>"
    },
    {
      "task_id": "heldout-task",
      "version": "1",
      "split": "test",
      "lineage_id": "heldout-root",
      "semantic_sha256": "<previously frozen behavioral digest>"
    }
  ]
}
```

For a train config, compute its digests offline at the custody boundary:

```python
import hashlib
import json
from pathlib import Path
from datagoblin.ldt.rollout_audit import semantic_fingerprint

raw = Path("train-task.json").read_bytes()
print(hashlib.sha256(raw).hexdigest())
print(semantic_fingerprint(json.loads(raw)))
```

The semantic fingerprint is the minimized reachable Moore machine with canonical BFS state numbering
and fixed alphabet order. It ignores state relabeling, but does not automatically canonicalize
alphabet permutations or prove relationships across generators. Use the same lineage ID for related
variants, including relocated coordinates. Reuse the frozen complete inventory for all exports.
Behavioral equality and shared lineage form connected components; a component spanning different
splits is excluded. All train configs are hash- and semantic-checked before replay; evaluation
configs are never opened by the exporter.

From the checkout root, with private operator-local files:

```sh
python -m datagoblin.ldt.rollout_audit \
  --custody /private/ldt-custody/custody.json \
  --receipts /private/ldt-state/receipts.jsonl \
  --out /private/ldt-candidates
```

Every eligible receipt is replayed in a fresh temporary worker against its trusted train config.
Recorded tool arguments must have the expected public shapes; all public replies, proof decisions,
budget counts and terminal status must agree. Only timing and storage-insertion status are ignored
in equality comparisons. Rebuild messages from checked tool calls and independently replayed replies,
with a fixed system prompt and synthesized terminal summary. Do not copy original assistant prose,
prompts, transcripts, paths, provider strings or skill contents. Unresolved partial outputs remain
null. A full verified outcome is mandatory. Failed calls, rejected proof submissions, truncated
results, and successful memory-only reuse without the original evidence packet are excluded from
this clean corpus. Abstention trajectories remain excluded. The opt-in repair-only export described below isolates corrective targets from failed actions.

The result is `sft.jsonl` and an aggregate `manifest.json` with rejection counts and content hashes.
Rows have the existing curation-compatible root/split/messages fields and `training_ready: false`.
The auditor never promotes a move or launches training. Review and curate under the existing GDK
custody process before training; keep output and teacher configs out of Git. A valid replay
establishes that the action sequence can be independently verified, not that a particular historical
model produced it. The operator must establish receipt provenance and control access to the oracle.
This is not a cryptographic receipt attestation or evidence of a native model mechanism.

The source bounds input lines, call counts, argument bytes, exported rows and output bytes. The
replay incurs fresh oracle work in an isolated temporary session. It checks the current receipt
schema and verifier implementation, so older/incompatible receipt versions can be refused.
Run focused tests:

```sh
python -m pytest tests/unit/test_ldt_rollout_audit.py
```

Development qualification: 48 public scripted investigations at a 256-query budget, 42 verified
completions; 37 distinct candidate traces spanning 34 behavioral roots after five duplicate traces
and six unresolved receipts were excluded. These were temporary synthetic fixtures, not actual
local-model training data. Fourteen new audit tests and five prior dispatch tests passed locally
against source-matched worker modules; new GDK CI includes an actual scripted Rust receipt export
test. Generated rows and targets were deleted after the fixture run.


### Failure-aware distillation (opt-in)

The clean exporter remains unchanged by default. Add `--include-repairs` to produce a separate
`repair_candidates.jsonl` alongside `sft.jsonl`. A repair candidate must have at least one replayed
semantic proof rejection (a successful tool transport with `verified=false`) before an independently
accepted full cover or conformance proof. All calls, observations, resource charges and the final
worker status must replay. Transport failures, truncation, unverified terminal sessions, corrupted
observations, stale/split-conflicting contracts and successful memory-only reuse remain excluded.

The repair row is a three-message example. The system defines a one-action task; the user message
contains the initial public contract and the ordered, sanitized history strictly preceding the
accepted proof call; the assistant message contains exactly the accepted tool name and arguments as
JSON. No earlier assistant turns or rejected calls are supervised. No acceptance observation,
post-proof execution or later status enters that repair input. `repair_kind` distinguishes an exact
retry of the last rejected submission from a changed submission; it does not infer the cause of
failure or claim query optimality. This format targets a single corrective proof submission, not
the complete repair strategy or a preference ranking of actions. A trainer must supervise assistant
completion tokens only; there is no trainer-specific mask field. Do not concatenate the user-side
history into unmasked completion targets.

Both files remain candidates with training_ready=false. They share export row/byte caps, the
complete split inventory and canonical behavioral/lineage grouping. The manifest includes the
repair file digest, counts and combined unique roots. Curate using the existing GDK curation lane
and the same root presentation caps; review data rights and operator provenance before training.
No historical model attestation, live model rollout, causal effect or student uplift is claimed.

Disposable qualification:

    python -m datagoblin.ldt.repair_bench --count 96 --out /tmp/ldt-repair-qualification

The `ldt_repair_bench` offline recipe in research_loop runs the same fixture, with no promotion
metric. Generated configs, tool receipts and candidate rows are confined to a temporary directory
and deleted; only an operator-local aggregate is emitted. The fixture uses exposed generator
seeds and a deliberately premature constant-output proof before acquisition in the repair arm.
96 generated cases, paired clean and repair trajectories at a 256-query budget: 192 total
investigations, 86 full verifications in each arm. Strict export retains 85 clean rows and rejects
86 repaired verified receipts. Opt-in export retains the same 85 clean rows byte-for-byte, plus
85 repair rows (60 changed submissions, 25 same-submission retries), 66 combined behavioral/lineage
roots, 2 duplicate traces and 20 unresolved receipts excluded. Nine additional repair-specific
tests pass; all 28 isolated rollout/dispatch tests pass. The Goose checkout smoke is extended to
exercise the rejection and accepted correction through actual Rust/MCP receipts. No generated
training rows, private tables, or weights are committed.


### Acquisition-aware distillation (opt-in)

Run the operator-side auditor with `--include-acquisition` (and optionally `--include-repairs`).
The clean and repair export bytes remain unchanged. New files are
`acquisition_audit.json` (per-trace fixed-proof ablation labels) and
`acquisition_candidates.jsonl` (three-message, single-action query examples).
The manifest records their digests, aggregate work and candidate counts.
These outputs are candidates, not promotion evidence.

For a fixed verified cover, every representative/suffix observation is mandatory. Holding
those signatures fixed, each wrong successor for each transition cell must be excluded
by at least one observed distinguishing word. The retained word set supports the fixed
certificate iff it contains all mandatory observations and intersects every such witness
set. For conformance, the verifier's complete suite is mandatory. The support predicate
is monotone under adding observations from the original correct ledger. This is exact
within the fixed accepted proof and recorded evidence, not a counterfactual claim about
what a learner would discover if an earlier observation were absent.

A whole membership-call deletion removes only words that occur in no other retained
call. All singleton and batch deletions are labeled. Replaying all batches, sampled
singletons by essential/nonessential class, and original/greedy/reduced sets in the
independent worker checks the predicate; every accepted subset is also audited for
machine equivalence. Greedy witness cover plus reverse deletion gives inclusion-minimal
evidence; bounded enumeration certifies minimum cardinality with a queried-symbol
tie-break only when the search completes. The exact optimizer is limited to 18 optional
words and 4096 subset checks; otherwise minimum cardinality is unproved. Individually
redundant observations may not be jointly removable.

Query-action examples are a separate, prospective verification task: supply the final
proof syntax explicitly as a new, unverified proposal and start an empty membership
ledger. Ask signature queries, then select discriminating probes from the current
observations and public proposal alone. Conformance requests its missing suite words.
The rule ranks guaranteed competitor elimination, avoids probes covering only
already-covered cells in a batch and respects query/symbol/word limits. It acquires
fresh replies in a private worker and independently checks the eventual full proof.
A budget failure yields no training rows. The example contains only the supplied
proposal, public limits, prefix ledger and the next query call. A completed proposal
may have been discovered using future evidence in the original trajectory; the new
example explicitly conditions on that proposal and is not an original discovery
decision or a proof of exploration-policy optimality. Assistant completion tokens
alone should be supervised. No future query replies enter their own targets.

The audit caps traces at 512 observed words and 128 batches; its additional total
membership work is capped at one million calls and twenty million queried symbols,
with conservative reservations before replay. The prospective teacher also has a
512-query cap and at most 128 tool rounds (reserve the final proof call).
It retains at most three prefix examples per trace (first, second and last when
available). The separate candidate row cap is `--max-acquisition-rows` (default 256,
max 1024); separate 64 MiB output/report bounds apply. All existing split, root,
deduplication, and verification gates still apply. No model prose, hidden configs,
unverified terminal claims or unbacked memory-only reuse become training inputs.

    python -m datagoblin.ldt.rollout_audit --custody /private/custody.json \
      --receipts /private/receipts.jsonl --out /private/ldt-candidates \
      --include-repairs --include-acquisition

    python -m datagoblin.ldt.acquisition_bench --count 96 --out /tmp/ldt-acquisition-check

The non-promoting `ldt_acquisition_bench` recipe runs the disposable exposed development
qualification: 96 generated cases, each with an ordinary, premature-proof and padded
acquisition stream at 256 queries. All three verify 87 cases, yielding 261 audited
traces (132 conformance, 129 cover); 27 unresolved traces are excluded. The padded arm
adds public-alphabet random long words before normal planning, an intentional
overacquisition control. Ordinary and premature arms each have 3701 observed queries,
3062 reduced certificate words and 3280 prospective query-teacher words. Padded:
5403/3034/3266. Across all traces, 3684 individual and 137 whole-batch deletions preserve
the fixed proof; 259/261 minima proved, remaining two inclusion-minimal only. The new
teacher completes all 261, uses more queries on eight and fewer on 127. The separate
audit performed 3894 direct verifier checks, with 217280 replayed membership calls,
plus 9826 prospective calls. Its total 227106 membership calls and 832405 queried
symbols are **additional offline work**, not cost savings of the original learner.
The exporter retains 194 deduplicated prospective query-action examples across 71
behavioral/lineage groups; 412 repeated candidates are excluded. The clean and repair
files are byte-identical to export without acquisition. Repeated execution reproduces
the aggregate exactly. The generated rows and private fixture files are discarded.
37 focused acquisition/rollout/dispatch tests passed locally against source-matched
worker modules, including exhaustive subsets on a small fixture and a collective
redundancy counterexample. Checkout CI qualifies the actual Rust receipt smoke.
No native model rollout, training, causal mechanism, or sealed evaluation result.
