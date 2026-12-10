# GoblinBench v5 research operator

This package adds executable research workflow tasks to GoblinBench and connects them to the recent BPD/DataGoblin audit. Read [SPEC.md](SPEC.md) for scoring and [PROVIDERS.md](PROVIDERS.md) for Inkling, Dory, Basil and DataGoblin configuration.

The [PR inventory](../research_inventory/DATAGOBLIN_PRS.md) covers merged and open work. Its [stage index](../research_inventory/DATAGOBLIN_STAGES.md) enumerates experiment labels with source locators. The papers section records source references and internal research reports. The historical [v4-02 report](https://github.com/MoralityLabAI/DataGoblin/blob/791eeb425ca4911f9eead2ee4f325b3166f2729f/reports/goblinbench_v4_02/REPORT.md) supplies the current Data Ogre baseline.

The [cross-repository research map](RESEARCH_MAP.md) connects the BPD audit to this package. Read the [release report](../../reports/goblinbench_v5/REPORT.md) for the executed checks, model readiness and publication bundle.

The [native campaign launch prompt](RUN_PROMPT.md) pins the tested implementation and gives the Inky-to-Goose qualification sequence.

## Install and check the environment

Use Linux or WSL with Python 3.10 or later. From this repository:

```bash
python -m pip install -e '.[dev,rlt-pilot]'
python -m datagoblin.goblinbench_v5 selfcheck --roots-per-family 4 --out runs/gb5-selfcheck
python -m datagoblin.goblinbench_v5 replay --episode runs/gb5-selfcheck/checkpoint_identity-0
```

The self-check runs 32 scripted workflows. Its score checks wiring and evaluator behavior. The model call count is zero. Each command creates a fresh output directory and refuses replacement.

## First Inkling API episode

Set `TINKER_API_KEY` in the local shell through your usual secret mechanism. The examples never write it to configuration or receipts. The base profile uses the model binding already present in DataGoblin. To evaluate a restored Data Ogre adapter, set `GOBLINBENCH_INKY_MODEL` to the current sampler URI and supply its archived revision and checkpoint hash through the variables described in the provider guide.

```bash
python -m datagoblin.goblinbench_v5 probe \
  --config configs/goblinbench_v5/providers.example.json --profile inkymini \
  --out runs/gb5-inky-probe.json

python -m datagoblin.goblinbench_v5 run \
  --config configs/goblinbench_v5/providers.example.json --profile inkymini \
  --family checkpoint_identity --seed 0 --split dev \
  --max-turns 24 --wall-seconds 180 --out runs/gb5-inky-first
```

The episode writes its task pin, executed tool trace, report score, provider receipts and conversation. Read `run.json` for truncations and usage. `score.json` records task success; it can remain false after a well-formed report when private checks reveal an incomplete fix.

## Freeze a shared pack

```bash
python -m datagoblin.goblinbench_v5 stage --split dev --seed0 0 \
  --roots-per-family 4 --out runs/gb5-dev-pack

python -m datagoblin.goblinbench_v5 run-suite --suite runs/gb5-dev-pack \
  --config configs/goblinbench_v5/providers.example.json --profile inkymini \
  --out runs/gb5-inky-dev
```

The example profile's 24 requests apply across the suite. Increase the explicit request and reserved-output budgets in an operator-owned copy after inspecting the first episode. Unattempted roots remain in the suite denominator when that cap is reached. Reuse this pack with every candidate profile; choose settings on development roots before staging a fresh `public_test` pack.

## Goose and the existing GDK

The provider guide includes a custom-provider configuration and a recipe for upstream Goose. Its MCP extension runs the same task environment used by the API loop. The sample recipe exposes the benchmark tools. Keep the evaluator outside unrestricted file/shell tool access during a scored run.

DataGoblin's existing GDK gains four allowlisted recipes in the `research_loop` lane:

| Recipe | Operation |
| --- | --- |
| `gb5_stage` | Stage a frozen public pack |
| `gb5_selfcheck` | Run scripted workflow checks |
| `gb5_replay` | Re-execute one recorded episode |
| `gb5_export` | Produce replay-checked train candidates |

These recipes produce no promotion metric. Native controller quality comes from model-driven episodes. The existing `rlt_make_suite` and `rlt_run` recipes provide the next step into real CPU fits through the established GDK. See [OPERATOR_CAMPAIGNS.md](../research_inventory/OPERATOR_CAMPAIGNS.md) for branch-pinned native campaigns and their remaining dependencies.

## Export training candidates

```bash
python -m datagoblin.goblinbench_v5 export \
  --episodes runs/gb5-native-train-root-a runs/gb5-native-train-root-b \
  --out runs/gb5-train-candidates
```

The exporter rejects development, public-test and scripted-fixture episodes. Successful native training episodes must replay against the exact evaluator pin. Each candidate retains its source and root identity with admission pending. This creates material for an Inky continuation or later Dory, Basil and DataGoblin training run; this release launches no training job.
