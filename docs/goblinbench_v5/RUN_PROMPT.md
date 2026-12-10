# GB-V5-02: qualify Inky as a Goose research operator

Use this prompt in the environment that has the configured Inky account and Goose installation.

## Pinned starting points

- DataGoblin implementation: [`c50d8ea54fc1ecc3c2f5faf4c86ee7db1325573e`](https://github.com/MoralityLabAI/DataGoblin/tree/c50d8ea54fc1ecc3c2f5faf4c86ee7db1325573e). Its complete tree is `ea9fc0b35cc8d1b9f3c99a5e24cb2c3e8c3082ae`.
- [GB5 specification and source map](https://github.com/MoralityLabAI/DataGoblin/tree/c50d8ea54fc1ecc3c2f5faf4c86ee7db1325573e/docs/goblinbench_v5).
- [DataGoblin PR inventory and native campaigns](https://github.com/MoralityLabAI/DataGoblin/tree/c50d8ea54fc1ecc3c2f5faf4c86ee7db1325573e/docs/research_inventory).
- BPD audit: [`2c43f053e69e463390e7868f48528c4a3ba0fb48`](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory).
- Current observed Data Ogre campaign: [v4-02 at `791eeb425ca4911f9eead2ee4f325b3166f2729f`](https://github.com/MoralityLabAI/DataGoblin/blob/791eeb425ca4911f9eead2ee4f325b3166f2729f/reports/goblinbench_v4_02/REPORT.md).
- Upstream Goose source used for integration: [`1e8021b9d08d997240476e260dbf1ffa71e63626`](https://github.com/aaif-goose/goose/tree/1e8021b9d08d997240476e260dbf1ffa71e63626). Record the installed binary's actual version and commit.

Starting validation: **858 pytest tests passed, 20 skipped; 55 new GB5 tests passed; whole-repository Ruff passed; 32/32 scripted workflows and 32/32 independent replays passed.** The [release report](https://github.com/MoralityLabAI/DataGoblin/blob/c50d8ea54fc1ecc3c2f5faf4c86ee7db1325573e/reports/goblinbench_v5/REPORT.md) records the optional-dependency skips. This baseline contains zero live model calls and zero training jobs. Goose CLI execution remains pending.

## Goal

Measure whether Inkling Mini, followed by a restored Data Ogre checkpoint when available, can execute the research workflow currently handled by Terra High: inspect a source task, run a baseline, make a justified change, check its result and produce an exact-commit handoff. Use a matching Terra reference arm if its endpoint is available. Prepare the same protocol for Dory, Basil 1B and a later post-trained DataGoblin checkpoint.

Read `AGENTS.md`, `docs/goblinbench_v5/SPEC.md`, `PROVIDERS.md`, `RESEARCH_MAP.md`, and `gdk/skills/datagoblin-hillclimb/SKILL.md`. Work in an isolated checkout on a new research branch. Preserve open work in other branches. Keep the evaluator and any protected test material outside the model's writable workspace.

## First live episode

Verify the current Tinker endpoint and account's allowed model binding using the existing credential mechanism. Record the served model, base revision and decoding settings. Credentials stay in environment variables. For Data Ogre, inspect the pinned report's archive manifest, restore the selected adapter through the repository's documented path, and compare restored outputs against the evaluated checkpoint's anchors. Keep baseline drift in its own field. A deleted temporary sampler URI requires a fresh restore.

Run the native-tool probe and one development workflow:

```bash
python -m datagoblin.goblinbench_v5 probe \
  --config configs/goblinbench_v5/providers.example.json --profile inkymini \
  --out runs/gb5-live-probe.json

python -m datagoblin.goblinbench_v5 run \
  --config configs/goblinbench_v5/providers.example.json --profile inkymini \
  --family checkpoint_identity --seed 0 --split dev \
  --max-turns 24 --wall-seconds 180 --out runs/gb5-live-first
```

Use fresh output directories. Inspect every tool call, cap event, failed check and final report. Preserve native reasoning fields in the conversation. A failed probe or missing checkpoint should yield a receipt with the exact blocker and a source-pinned restart command.

## Matched workflow campaign

Stage four development roots per family, giving 32 roots. The example provider permits 24 requests across the whole suite. After reviewing the pilot, set an explicit run-wide request and output allowance in an operator-owned copy, within the configured account and process limits. Keep that allowance fixed for each comparison arm.

```bash
python -m datagoblin.goblinbench_v5 stage --split dev --seed0 0 \
  --roots-per-family 4 --out runs/gb5-matched-dev

python -m datagoblin.goblinbench_v5 run-suite --suite runs/gb5-matched-dev \
  --config /path/to/local/provider-profile.json --profile inkymini \
  --out runs/gb5-inky-matched-dev
```

The suite checks task pins and public bytes before inference. Its denominator includes unattempted roots after budget exhaustion. Freeze the development-selected settings, then stage fresh `public_test` roots for the comparison. This is a public procedural test distribution. A separately authored campaign is needed for broader research claims.

Report success by root and family, with workflow completion, private correctness, truncations, failed calls, retained failures, elapsed time and token use where available. Repeated fits and task presentations remain clustered under their root. Compare Inky base, the restored adapter and any available teacher using the same pack. Preserve the historical no-tool GoblinBench guards in an isolated checkout at their source pin.

## Goose execution and a native research job

Render the custom provider through `goose-config`, validate the supplied recipe with the installed Goose build, and explicitly bind both provider and model. Use a fresh session with only the GB5 extension. Record the exposed tool inventory. The tool server provides the environment trace; capture the Goose event stream separately with its provider identity and cost metadata. Compare settings with the direct API run, including reasoning effort and token limits.

After the workflow stage, select an existing CPU job from `docs/research_inventory/native_campaigns.json`. Begin with the existing master RLT suite/run/replay recipes in the `research_loop` lane. Use the GDK's typed recipe arguments, resource wrapper and ledger. The research agent must run the baseline, inspect its measured result, choose an allowed follow-up and deliver the scientific gate's verdict. Retain a rejection when the gate fails.

For another campaign, create its own worktree at the manifest's exact commit. Read its local instructions and acceptance conditions before executing. Keep sealed NC, AMM, ARG and other protected cohorts closed. Full repository editing requires an isolated model workspace with an evaluator outside it. Register any new native recipe through the existing GDK path.

## Later models and training candidates

Dory enters only with a bound server, checkpoint revision, tool parser and fixed loop/cache/quantization settings. Basil first needs a serving bridge that passes the native-tool round trip. Record its diffusion decoding and batch layout. A later DataGoblin student uses its own exact checkpoint profile. Missing endpoints remain explicit pending rows while the available Inky campaign proceeds.

Generate additional training roots separately from development and public-test packs. Export only successful native-API episodes that pass independent replay and transcript checks. Keep failed checks in successful recovery trajectories. The current exporter leaves `training_ready=false`; retain that status through source and contamination review. A Goose trace needs a schema-checked ingestion path before admission. Post-training should be a separately budgeted run with a matched base comparison and capability-retention gates.

## Handoff

Commit and push the source changes, scrubbed receipts and report to the research branch. Verify the remote commit and all bundle hashes. Open or update a draft PR. Include the exact test status and commit-pinned GitHub URLs in the report and continuation prompt. For each model, distinguish completed native work, local transport fixtures and missing runtime dependencies. Report the native scientific job's acceptance result even when it rejects the proposed change.
