# Native research campaigns for Goose and GoblinBench

These twelve source-backed campaigns connect GoblinBench workflow exercises to existing research commands. The listed commands were recovered from pinned source documents or the registered GDK recipe configuration. This inventory executed none of these campaigns. Model qualification stays `native_pending` for every row.

The RLT and curation recipes exist in the master base used by v5. Other campaigns belong to their pinned research branches and need isolated checkouts. A source recipe being available establishes a reproducible starting point; the source branch, dependencies, resource wrapper and private input custody still need validation before a run.

| Campaign | Source | Resource tier | Evaluator and intended decision | Status |
| --- | --- | --- | --- | --- |
| DG-RLT-NATIVE: Fit and replay recurrent controls | [master recipe](https://github.com/MoralityLabAI/DataGoblin/blob/f76c5ada1a2f85c92c60a29e611965652faa1c94/configs/hillclimb/lanes.json) | offline CPU; enforced recipe RAM and time bounds are recorded per command | Environment verifier on calibration visits; independent trajectory replay. | `source_recipe_available` |
| DG-CUSTODY: Admit train candidates under split custody | [master recipe](https://github.com/MoralityLabAI/DataGoblin/blob/f76c5ada1a2f85c92c60a29e611965652faa1c94/configs/hillclimb/lanes.json) | offline CPU; enforced recipe RAM and time bounds are recorded per command | Existing hillclimb curator rejects non-train rows, roots seen in other splits, duplicates and excess presentations. | `source_recipe_available` |
| LDT-PUBLIC-PLANNER: Active semantic-contract investigation | [PR #229](https://github.com/MoralityLabAI/DataGoblin/blob/edc8cddf35b482346b6f5537e80731236b707756/gdk/LDT.md) | offline CPU verifier; model-facing GDK route additionally requires a loopback provider | Independent membership ledger and bounded conformance submission; compare active planner with passive BFS under equal query caps. | `source_recipe_available` |
| FILT-LDT-HOSTED: Hosted Inky investigation and trajectory admission | [PR #269](https://github.com/MoralityLabAI/DataGoblin/blob/7e961ee4ada687eed5ffb9dd5c54b660eaa1993d/docs/FILT_LDT_17_RUN_PROMPT.md) | CPU verifier plus external API; source caps model calls, context and completion tokens | Custody-checked typed LDT evidence, independent contract submission, strict transcript audit and admitted train trajectories. | `native_pending` |
| RTA-DESK-CONTROL: Research Desk intervention control and native-gym bridge | [PR #285](https://github.com/MoralityLabAI/DataGoblin/blob/ebb0b6771bc151b5a4a4589f77a0e3b55488ef0a/docs/research_desk.md) | offline CPU for the listed control; hosted or Goose inference is a separate configured provider action | Native exact integer grader, immutable episode records, replay and train-only remediation export. | `source_recipe_available` |
| DG-META-01: Bounded recurrence research policy | [PR #321](https://github.com/MoralityLabAI/DataGoblin/blob/957e4c9dff2f87274400fc1ad87b851b98cbccf7/docs/dg_meta_01.md) | offline CPU finite graph experiment | Dijkstra exact distances; charged edge visits and environment-only candidate ceiling. | `source_recipe_available` |
| DG-META-02-CPU: Small neural architecture tournament and driver evaluation | [PR #323](https://github.com/MoralityLabAI/DataGoblin/blob/2283e635ee17a5d03e9fd42acb8e5efb2273701b/docs/dg_meta_02.md) | offline CPU smoke; source registered recipe has a 2 GiB RAM cap, and the listed CLI has a 120-second bound | Diagnostic-restricted manager choices, exact terminal scores, matched within-root arms and replayed policy decisions. | `source_recipe_available` |
| GODEL-01: Audit self-improvement measurement and fixed artifact custody | [PR #292](https://github.com/MoralityLabAI/DataGoblin/blob/c5a826195c194f03884d94352fea1ca81edbe266/research/godel01/README.md) | offline CPU scorer fixture | Independent fixed-artifact scoring, controls for metric gaming and repeated evaluations. | `source_recipe_available` |
| RDA-01: Exact finite research-allocation decisions | [PR #302](https://github.com/MoralityLabAI/DataGoblin/blob/8c30336c6f2fab531f2c64c73f8250014c6dd3cb/training/rlt_gym/research_allocation.md) | offline CPU; train-only candidate generation | Independent full contingent-plan enumeration and incremental recursion; all optimal-action ties accepted. | `source_recipe_available` |
| CAIS-02: Authority expiry, restart and stale receipt audit | [PR #325](https://github.com/MoralityLabAI/DataGoblin/blob/e0118a6db0292eaf095a3444d9167b6eafffa99d/docs/cais02.md) | offline CPU finite model audit | Independent authority-state adjudication across expiry, restart and receipt reuse. | `source_recipe_available` |
| DG-SGRT-03: Sequential evidence with matched candidate sets | [PR #55](https://github.com/MoralityLabAI/DataGoblin/blob/ee87b83924b064c978b26d9a6c1c5be33e35c8d1/training/sgrt_holoarc_03/README.md) | offline CPU; five 937-parameter heads, 384 updates, no model download | Independent exact simulator; paired-root both-orders success, candidate-set parity, geometry invariants and matched controls. | `source_recipe_available` |
| RRF-01: Source custody and exact-commit research handoff | [PR #319](https://github.com/MoralityLabAI/DataGoblin/blob/a7d8395ffbaed608a4c3b43e4904c8245cf0eaf3/docs/research_trajectory_refinery.md) | offline CPU compiler; authorized private input required for corpus export | Frozen adjudicator for verify_remote, run_checks, report_pending, repair_checks and report_pass. | `source_recipe_available` |

## Commands and acceptance

The machine-readable [native campaign manifest](native_campaigns.json) binds each command to a full source commit, file path, Git blob hash and SHA-256 of the retrieved document. Angle-bracket values, private paths and recipe braces retain the source templates; they require operator values. Recipe arrays should be executed by the existing GDK lane, which applies the declared resource limits.

### DG-RLT-NATIVE

A registered bounded execution lane. This inventory validates the source record only.

**Inputs.** New lineage-separated suite and fresh output directory; suite exclusions remain operator supplied.

**Acceptance.** Model proposes a valid bounded experiment, runs the existing recipe, reports exact verifier outcomes and CPU costs, and obtains an independently matching replay.

**Artifacts.** `manifest.json`, `summary.json`, `replay.json`.

Registered recipe `rlt_make_suite`: `1G` RAM, 300 seconds.

```json
[
  "{python}",
  "-m",
  "datagoblin",
  "rlt-gym",
  "make-suite",
  "--seed",
  "{seed}",
  "--per-family",
  "{per_family}",
  "{exclude_suite?--exclude-suite}",
  "--out",
  "{out}"
]
```

Registered recipe `rlt_run`: `3G` RAM, 1200 seconds.

```json
[
  "{python}",
  "-m",
  "datagoblin",
  "rlt-gym",
  "run",
  "--suite",
  "{suite}",
  "--seeds",
  "7",
  "19",
  "91",
  "--depths",
  "{depths*}",
  "--training-modes",
  "{training_modes*}",
  "--modes",
  "{modes*}",
  "--splits",
  "calibration",
  "--terminal-only",
  "--training-depth",
  "{training_depth}",
  "--readout-site",
  "{readout_site}",
  "--max-wall-seconds",
  "{max_wall_seconds}",
  "--out",
  "{out}"
]
```

Registered recipe `rlt_replay`: `3G` RAM, 1200 seconds.

```json
[
  "{python}",
  "-m",
  "datagoblin",
  "rlt-gym",
  "replay",
  "--suite",
  "{suite}",
  "--run",
  "{run}",
  "--out",
  "{out}/replay.json"
]
```

### DG-CUSTODY

A registered bounded execution lane. This inventory validates the source record only.

**Inputs.** Candidate JSONL records with source rights, root lineage and explicit splits; up to 16 inputs.

**Acceptance.** Operator compares admitted and rejected rows with the frozen source ledger and reports unique roots, collisions and per-root caps; a curated file alone grants no training approval.

**Artifacts.** `manifest.json`, `admitted candidate output`.

Registered recipe `curate`: `2G` RAM, 300 seconds.

```json
[
  "{python}",
  "-m",
  "datagoblin.hillclimb.curate",
  "--inputs",
  "{inputs*}",
  "--max-per-root",
  "{max_per_root}",
  "--out",
  "{out}"
]
```

### LDT-PUBLIC-PLANNER

Public engineering benchmark; source describes planner, proposal-repair portfolio, strict tool budgets and an isolated Goose profile.

**Inputs.** Public finite Moore-machine development generators; private teacher configuration for an actual Goose investigation.

**Acceptance.** A proposer must submit a certificate accepted by the independent bounded verifier, account for membership and symbol costs, and distinguish scripted fixtures from real provider trajectories.

**Artifacts.** `raw development rows`, `summary`, `typed GDK receipts`.

```sh
python -m datagoblin.ldt.planner_bench --count 96 --out /tmp/ldt-planner-dev
```

```sh
python -m datagoblin.ldt.portfolio_bench --count 96 --out /tmp/ldt-portfolio-dev
```

### FILT-LDT-HOSTED

The later report records eight hosted investigations, seven verified and one abstention, with five strict admitted trajectories. This is a narrow task precedent; this audit makes no API calls.

**Inputs.** Operator-frozen private task inventory and authorized Tinker endpoint; placeholders require the existing local binary and credentials.

**Acceptance.** Require source hashes, separate train/dev/confirmation custody, real provider identity, legal typed calls, replayed proof verdicts and no hidden answer exposure before admitting a trace.

**Artifacts.** `provider usage receipts`, `proof verdicts`, `strict admitted train rows`.

```sh
python -m pytest tests/unit/test_ldt_hosted.py
```

```sh
python gdk/ldt_hosted_smoke.py <data-goblin-binary>
```

```sh
python -m datagoblin.ldt.hosted_adapter
```

### RTA-DESK-CONTROL

The documented scripted four-root control expects 1/4 abstention and 4/4 optimal first actions. Inky and Terra historical prompt packaging and budgets differed.

**Inputs.** RTA source checkout fd8c11288079dff7208f999518182736afd45825; optional CI-13 checkout a3fc2b36296c507cce169cc359cf7446180690c4; public RTA train roots.

**Acceptance.** Reproduce the source-defined abstention and optimal-action control, then freeze matched model prompts and budgets before evaluating provider trajectories.

**Artifacts.** `episode history`, `control results`, `source-bound remediation manifest`.

```sh
python -m datagoblin.research_desk --state runs/desk-controls --rta ../desk-rta experiment
```

### DG-META-01

Author-reported adaptive and direction controls both hit 256/256 held-out-family ceilings; adaptive charges more mean edge visits.

**Inputs.** Public training and evaluation graph generators; five recurrence schedules and two distinct experiment requests per root.

**Acceptance.** Report adaptive minus direction on identical roots, charge selected actions, and retain the zero accuracy difference when both reach the same ceiling.

**Artifacts.** `policy quality table`, `ceiling hits`, `mean charged edge visits`.

```sh
python -m datagoblin.training_gym.meta_loop --train-seed 71 --eval-seed 92 --roots 128
```

```sh
python -m pytest tests/test_meta_loop.py
```

### DG-META-02-CPU

The larger reported CUDA campaign completed 672 fits with near-chance students and no worthwhile adaptive manager effect. The CPU smoke checks execution only.

**Inputs.** CPU PyTorch, fresh private output directory; driver evaluation consumes staged requests from an audited tournament.

**Acceptance.** Pass native source checks, separate diagnostic from terminal-score access, retain costs and hindsight ceiling, and require above-chance students with selection headroom before training a manager.

**Artifacts.** `fit receipts`, `tournament manifest`, `driver staged requests`, `policy replay scores`.

```sh
python -m datagoblin.training_gym.meta_neural --device cpu --out runs/meta02-smoke --roots 1 --steps 2 --width 16 --loops 2 --batch 4 --eval-size 8 --seconds 120
```

```sh
python -m pytest -q tests/test_meta_neural.py tests/test_meta_driver_eval.py
```

### GODEL-01

Source reports 64 synthetic fixed artifacts and three repeats. It supplies measurement infrastructure; model self-improvement remains unmeasured.

**Inputs.** Public synthetic artifact fixtures and frozen scorer; a provider adapter is a later integration.

**Acceptance.** Score only the preregistered fixed artifact, preserve all repeated measurements and prevent improvements in a proxy metric from being reported as external task success.

**Artifacts.** `public task JSONL`, `selftest verdicts`, `fixed artifact checks`.

```sh
python research/godel01/audit.py selftest
```

```sh
python research/godel01/audit.py emit > /tmp/godel01-tasks.jsonl
```

```sh
python -m pytest tests/test_godel01_audit.py
```

### RDA-01

Six synthetic train families. The source deliberately provides no dev or confirmation generator; real research productivity requires a separate prospective endpoint.

**Inputs.** Public synthetic possible-world distributions with exact costs, prerequisite gates and artifact deduplication.

**Acceptance.** Accept legal optimal first actions under the declared finite utility; maintain artifact deduplication and closed gates; treat generated rows as review candidates.

**Artifacts.** `train candidate records`, `exact first-action opportunity regret`.

```sh
python -m datagoblin.training_gym.rlt_gym.research_allocation --count 96 --out /tmp/rda01-train
```

```sh
python -m pytest tests/unit/test_research_allocation.py
```

### CAIS-02

Reported finite schedule evidence covers 66,430 schedules and 143,932 attempts with zero disagreements; real native runtime capture remains pending.

**Inputs.** Finite public transition schedules for the default mode; private steward cases required for a later external receipt panel.

**Acceptance.** Compare each transition with the declared authority rule, retain stale/cached control failures, and distinguish finite simulated schedules from actual native runtime hook evidence.

**Artifacts.** `schedule counts`, `attempt counts`, `authority disagreements`, `restart diagnostics`.

```sh
PYTHONPATH=src python -m datagoblin.training_gym.cais02
```

```sh
PYTHONPATH=src python -m pytest tests/test_cais02.py
```

### DG-SGRT-03

Reported learned arms all scored 0/48 both-orders roots while the exact simulator reached 48/48. Geometry invariants passed; architecture promotion remains on hold.

**Inputs.** NumPy; public paired AB/BA synthetic event roots with source-declared train/evaluation custody.

**Acceptance.** Keep scorer-only target rows private, report paired-root success and measured resource cost, and require headroom before comparing geometric mechanisms.

**Artifacts.** `public_eval.jsonl`, `scorer_only.jsonl`, `report.json`.

```sh
python -m datagoblin.training_gym.sgrt_history --seed 23 --updates 384 --train-per-family 24 --eval-per-family 12 --out runs/dg-sgrt-03-public
```

```sh
python -m pytest tests/unit/test_sgrt_history.py -q
```

### RRF-01

Compiler labels trusted operator fields. It cannot authenticate GitHub or test evidence and performs no raw conversation ingestion.

**Inputs.** Operator-reviewed allowlisted event records with source rights, lineage, exact target/remote/check commits and suite status.

**Acceptance.** Authenticate source evidence independently before compiling; accept a success claim only when remote and required checks bind to the target commit with a complete passed suite.

**Artifacts.** `split task/label/preference JSONL`, `byte digest manifest`.

```sh
python -m pytest tests/test_research_refinery.py
```

```sh
python -m datagoblin.datasets.research_refinery --input /private/approved.jsonl --out runs/rrf01
```

## Qualification bridge

A native research episode should ask the model to choose a justified next experiment, request a registered bounded command, inspect verifier output, revise a claim and hand off an exact source commit with its required checks. The evaluator keeps scientific targets and confirmation material outside model tool access. Candidate training rows come from train episodes after replay and source-custody review.

The first qualification can use the public RLT lane or LDT finite contracts. Match the task, tool access, model sampling, completion limit and total experiment budget across InkyMini, Terra and any later model. Keep timeout, capped completion, malformed action, wrong scientific conclusion and failed artifact verification as separate outcomes. Historical Terra reports supply comparison context; a same-protocol reference run is still needed for a model comparison.
