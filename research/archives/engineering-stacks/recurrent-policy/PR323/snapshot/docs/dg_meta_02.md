# DG-META-02: neural architecture research manager (3050 overnight)

Development-only pilot. A weight-shared tiny causal attention network learns exact state-composition labels. For each root the steward fits six matched-initialization, matched-batch, matched-update arms: residual, damped, input skip, historical-prefix KV, shuffled historical-prefix KV, and auxiliary supervision. The KV arms attend to a freshly embedded current stream and a prior-loop hidden-state memory under a strict historical-prefix mask; this is a MoLT-inspired probe, not a reproduction or an optimized KV cache. Auxiliary supervision adds intermediate state targets. KV arms have additional attention work, so equal block-token visits are not equal FLOPs. Report wall time and peak reserved CUDA memory.

Train families: add, xor, affine; development also includes a held-out permutation-composition family. Each student trains on its own task table; family transfer concerns the research policy, not zero-shot student transfer. Sequence lengths are 7, 11, or 15, with length+4 extrapolation. Separate seeded diagnostic, scoring, and long-length batches are used. A research policy sees residual diagnostics and at most two further arm receipts, then chooses by observed diagnostic accuracy. The private score averages exact short and long terminal accuracy. Exhaustive fits provide offline counterfactual receipts and a hindsight ceiling, so replay cost is not an actual realized savings. The six policy baselines are random, fixed training-average, heuristic, length-static, diagnostic-static, and adaptive nearest-neighbor. The first-line hypothesis is that adaptive selection beats diagnostic-static on fresh roots at the same action budget; preserve nulls, censoring and cost. The training export provides six oracle diagnostic-choice rows per complete TRAIN root. These labels are hindsight supervision, not independent proof or a promotion decision.

## Local execution

Read AGENTS.md and gdk/skills/datagoblin-hillclimb/SKILL.md. The offline GDK research_loop recipe is dg_meta02_smoke. Use it or run the CPU smoke below with an existing PyTorch environment and PYTHONPATH=src. Do not download model weights automatically.

```bash
export PYTHONPATH=src
python -m pytest -q tests/test_meta_neural.py tests/test_meta_driver_eval.py
python -m datagoblin.training_gym.meta_neural --device cpu --out runs/meta02-smoke --roots 1 --steps 2 --width 16 --loops 2 --batch 4 --eval-size 8 --seconds 120
```

Only with operator-approved exclusive GPU lease and host resource limits, run the following initial CUDA pilot. The environment flag records approval; it does not obtain or enforce a lease. The code checks for 2 GiB free, limits PyTorch's allocator to 55% of total VRAM, and refuses CUDA otherwise. This is not a hard whole-device memory cap. Monitor temperature, memory, and external processes independently. Use fresh output paths, preserve preexisting jobs, and do not kill unrelated processes.

```bash
DG_META_GPU_APPROVED=1 python -m datagoblin.training_gym.meta_neural --device cuda --out runs/meta02-cuda-pilot --roots 2 --steps 32 --width 32 --loops 4 --batch 16 --eval-size 64 --seconds 600
```

Plan the overnight job from observed fit timing, not an assumed RTX 3050 speed. The initial reference configuration is 16 roots per family/split (48 train and 64 dev roots; 672 fits), width 64, 4 loops, batch 32, 256 updates, 256 scoring samples per length. Reduce roots or width before launch if the measured projection exceeds the available budget; record the choice and freeze the recipe before viewing development scores. Allocate at most seven hours to the main run and keep the remaining hour for preflight, scoring and handoff. Use a separate fresh directory.

```bash
DG_META_GPU_APPROVED=1 python -m datagoblin.training_gym.meta_neural --device cuda --out runs/meta02-night --roots 16 --steps 256 --width 64 --loops 4 --batch 32 --eval-size 256 --seconds 25200
```

The software deadline is checked at training-step boundaries. Add an operator-owned outer wall-clock watchdog. Each finished fit is atomically recorded; a stop can leave incomplete roots. Replay excludes incomplete roots. There is no in-place resume; do not silently pool changed configurations. The defaults are public development seeds; independent confirmation must use fresh steward-held roots. Do not tune using held-out permutation scores. If CUDA is unavailable, finish the CPU smoke and report the blocker; don't impersonate a GPU run.

```bash
python -m datagoblin.training_gym.meta_neural --out runs/meta02-night --replay
```

## Optional actual driver evaluation

The core gym trains small students and fits a nearest-neighbor research policy on train receipts. It does not train the DataGoblin checkpoint. To measure an existing local driver, the steward creates first-turn requests, forwards only messages to an isolated model endpoint, collects JSON outputs of the form {"try":"prefix_kv"}, attaches the task_id in a predictions JSONL file, and releases only the selected receipt for the second turn. The model must not have filesystem access to private dev receipts. Missing/invalid actions count as failures; duplicate/unknown task IDs are refused.

```bash
mkdir -p runs/meta02-driver
python -m datagoblin.training_gym.meta_driver_eval stage --run runs/meta02-night --out runs/meta02-driver/first_requests.jsonl
# Run local model on first requests; save first_predictions.jsonl.
python -m datagoblin.training_gym.meta_driver_eval advance --run runs/meta02-night --first runs/meta02-driver/first_predictions.jsonl --out runs/meta02-driver/second_requests.jsonl
# Run local model on second requests; save second_predictions.jsonl.
python -m datagoblin.training_gym.meta_driver_eval score --run runs/meta02-night --first runs/meta02-driver/first_predictions.jsonl --second runs/meta02-driver/second_predictions.jsonl --out runs/meta02-driver/score.json
```

`scripts/dg_meta02_relay.py` can forward staged requests to an already-running, operator-verified
isolated loopback endpoint. It reads no root receipts, sends only the staged messages, records each
response or failure locally, and writes invalid actions for malformed or missing responses. For
example, after `stage`, use a fresh predictions file and audit file for each turn:

```bash
python scripts/dg_meta02_relay.py --requests runs/meta02-driver/first_requests.jsonl \
  --predictions runs/meta02-driver/first_predictions.jsonl --audit runs/meta02-driver/first_audit.jsonl \
  --base-url http://127.0.0.1:PORT/v1 --model MODEL_ID --deadline DEADLINE_UNIX
# Run advance above, then relay second_requests.jsonl into fresh second_predictions.jsonl and audit.
```

The relay is not a model sandbox, resource cap, lease, or outer watchdog. Before using it, verify
that the model process has no access to private development receipts, that its endpoint is the
intended driver, and that the operator-owned process-tree limits and deadline are in force. Keep
requests, audits and predictions outside Git. A synthetic loopback fixture checks the two-turn
wiring; fixture actions are not model evidence.

Train-only SFT rows can feed a separate GDK self_adapter pilot if a compatible checkpoint and verified resource-cap wrapper already exist. Compare base vs adapter on the same untouched evaluation roots under the same two-query budget. Keep driver adaptation optional; don't run a larger checkpoint simultaneously with the student campaign on the 4 GB card. A few hundred SFT rows are a pilot, not a general research curriculum.

## Report and custody

Report complete roots by split/family, fit counts, time, peak VRAM, parameter counts, train tokens, block-token visits, short/long accuracy, six-policy paired scores and regret, and per-root differences with root-level uncertainty (bootstrap if sample size permits). Identify ceiling headroom and the fraction of score available above the strongest fixed/nonadaptive comparator. Compare prefix_kv to shuffled_kv before claiming useful memory; shuffling is a cross-example sham, not an independent model with isolated examples. Compare auxiliary supervision separately. The only pass gate for this exploratory campaign is valid completed evidence with intact custody, never a model or recipe promotion. A proposed worthwhile development effect is +0.05 absolute held-out policy accuracy vs diagnostic-static with no major cost increase; insufficient headroom, low n, or near-chance students means redesign rather than post-training escalation.

Keep private root receipts, generated runs, local weights, secrets, and hidden seeds outside git. Commit a sanitized aggregate report and code changes to the research branch (no raw dev receipts), push, verify the commit and the PR checks, and report blockers. Local reference tests: 3 focused tests passed; 42 fits completed in the 2-update CPU smoke; an external two-turn fixed-action fixture scored 4/4 valid dev roots. CUDA and full repository tests were not run in this environment; Ruff is unavailable. No scientific efficacy claim yet.
