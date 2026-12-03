# Creative induction research program

This is DataGoblin’s registry and CPU-first gym for research actions, executable abstraction induction, and verified distillation. The Python package lives in [`src/datagoblin/creative_induction`](../../src/datagoblin/creative_induction) under the repository’s normal installation path. The pinned [CI-12+ tail gym](../creative_induction_tail) retains its original path.

## Run and resume

Install `pip install -e ".[creative-induction,rlt-pilot]"` for local tokenization and the optional recurrent experiment. This one command runs the recovered CI-12+ replays, audited train-only intake, CI-13, the offline recurrence analysis, and the CI-14 probe.

```bash
python research/creative_induction/runners/full_pipeline.py \
  --out runs/creative_induction/full-public --tokenizer /path/to/cl100k_base.tiktoken
```

Run a single CI-13 stage as follows.

```bash
python -m datagoblin.creative_induction.run \
  --campaign ci13 --profile smoke --device cpu --verify \
  --emit-distillation --out runs/creative_induction/smoke
```

The runner freezes code, protocol, cohort, prices, seed, and limits before execution. It writes atomic per-world/per-regime checkpoints, then independently replays every executable result. Repeating the same command validates and reuses checkpoints. Change the output directory when changing a frozen argument or code revision. Every run writes its resource receipt and artifact hashes to `manifest.json`. Use `--arm-seconds`, `--max-rss-mib`, `--teacher-token-cap`, and `--seed` to configure a new run. The CPU runner uses Linux process address-space limits and reports actual peak RSS.

Use `--campaign all` to register historical availability and replay the recovered CI-12 campaigns before CI-13. `--campaign ci01` through `ci11` return recovery status without running substitutes. `--campaign ci12` replays both public tail campaigns. Recurrence and transfer probes use the resulting CI-13 artifacts.

```bash
OPENBLAS_NUM_THREADS=1 python research/creative_induction/runners/recurrence.py \
  --run runs/creative_induction/smoke --out runs/creative_induction/recurrence.json
python research/creative_induction/runners/transfer.py \
  --source runs/creative_induction/smoke --out runs/creative_induction/transfer.json
```

| Profile | Cohort | Default scale |
| --- | --- | --- |
| `smoke` | Public wiring and comparison | 12 calibration worlds, 6 development worlds, 35 evaluation variants, 1 observation seed |
| `development` | Public robustness | 36 calibration and 24 development draws, 175 evaluation variants, 5 observation seeds |
| `confirmation` | Private qualification | 120 calibration and 240 development draws, plus 480 steward-provided worlds |
| `production` | Private batch processing | Same calibration and development defaults, with a steward-provided batch |

For the last two profiles pass `--confirmation /private/path/suite.json --confirmation-sha256 DIGEST`. The digest must be frozen prospectively. It binds a document with schema `ci13-confirmation-v1` and a `worlds` list. Each world has `domain`, typed primitive `target` AST, integer `seed` and `control`. The runner rejects targets semantically equivalent to calibration or development programs. Schema and seed checks are custody tools. Use separate evaluator credentials and process or machine isolation for untrusted policies. Keep all confirmation inputs, labels and checkpoints private. The current runner uses in-process trusted symbolic policies.

Production can process independent sealed epochs in distinct output directories. An operator-controlled scheduler can invoke and resume each epoch with its identical frozen command. Git contains research protocols and compact reports. Generated runs stay in ignored run directories.

## Teacher and distillation

`--teacher inky` selects the hosted Inkling 2 Mini free tier when `TINKER_API_KEY` is configured. Install the `creative-induction` extra to use the OpenAI SDK against Tinker’s hosted API. The default Tinker smoke permits one completion of up to 4,096 tokens.

```bash
python -m datagoblin.creative_induction.run \
  --campaign ci13 --profile smoke --teacher inky --verify --emit-distillation \
  --tokenizer /path/to/cl100k_base.tiktoken --out runs/creative_induction/inky-api
```

For another compatible route, set `INKY_BASE_URL`, `INKY_MODEL`, and the endpoint’s `INKY_API_KEY`. `INKY_CONTEXT_LENGTH`, `INKY_MAX_CONCURRENT`, `INKY_MAX_TOKENS`, and `--teacher-token-cap` set bounds. The route, model and public limits are frozen with the run. Credentials stay in the environment and the Tinker key stays scoped to its hosted endpoint. Provider receipts preserve failed replies and report missing token usage explicitly. The runner independently checks executable proposals and persists the parsed action and response digest. The preflight context check uses a conservative request-size bound, and provider usage supplies the actual turn counts. [Hosted smoke and verification receipt](results/CI13_INKY_TINKER.md)

Pass a local tokenizer with `--tokenizer /path/to/tokenizer.json` for counts over canonical serialized JSONL, including the newline. A pinned `cl100k_base.tiktoken` file is also supported with the optional `tiktoken` package. Without a tokenizer the manifest gives byte counts and leaves token counts unknown. Use the tokenizer of the intended student before setting an intake target. The `train-only` directory is the export boundary. DataGoblin’s loader validates each shard’s hash, train split, response-only loss boundary and evidence fields. [Distillation notes](distillation/README.md)

## Training hosted Inkling on creativity evals

The two capped studies compare verifier-supervised program generation and learned research-action routing. They include a ConceptARC transfer probe, frozen development and held-out splits, and a typed router control. [Benchmark guide and training commands](inky_hill/README.md) · [Measured results](inky_hill/RESULTS.md)

## Evidence

- [Campaign and partition registry](manifest.json)
- [Historical recovery audit](results/RECOVERY_SEARCH.md)
- [Claims ledger](CLAIMS_LEDGER.md)
- [CI-12+ replay](results/CI12_REPLAY.md)
- [CI-13 smoke and public development](results/CI13.md)
- [Research program and release gates](RESEARCH_PROGRAM.md)
- [Literature and reference implementations](literature/REFERENCES.md)
