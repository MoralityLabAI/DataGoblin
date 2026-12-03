# Creativity evals and hosted Inkling hill climb

This experiment evaluates creative induction as the ability to infer an executable rule, revise a rule after a counterexample, and invent a reusable abstraction under a compression constraint. The evaluation objective is independently checked behavior.

## Benchmark selection

| Benchmark or precedent | What it measures | Use in this campaign |
| --- | --- | --- |
| SyGuS programming by examples | Synthesis within a grammar from input/output constraints | The gym instantiates fresh typed finite problems. The independent interpreter checks every possible input. [SyGuS benchmarks](https://github.com/SyGuS-Org/benchmarks) |
| CEGIS | Refinement of a hypothesis after a concrete semantic failure | The repair track exposes a typed draft and a witnessed failure. A replacement must recover the whole finite rule. [Program Synthesis by Sketching](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-176.html) |
| DreamCoder and Stitch | Discovery of reusable executable abstractions | The model defines a macro and rewrites four programs. Every rewrite must use it, preserve exact behavior, and collectively reduce AST size after charging the definition. [DreamCoder](https://doi.org/10.1145/3453483.3454080) · [Stitch](https://arxiv.org/abs/2211.16605) |
| ConceptARC | Generalization of abstract grid transformations across concept groups | External transfer probe. Select the smallest task by serialized size from each of the first three sorted concept groups at a pinned checkout. Score all test grids by exact equality. [Paper](https://arxiv.org/abs/2305.07141) · [MIT-licensed source](https://github.com/victorvikram/ConceptARC) |
| ARC-AGI-2 | Acquisition of novel grid transformation skills | Candidate for larger follow-up. Official evaluation custody and sample sizing are separate from the three-task ConceptARC probe. [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) |
| LitBench | Preference judgments for open-ended creative writing | A reference for a separate writing evaluation. Human judgments measure a different outcome from executable semantic recovery. [LitBench](https://aclanthology.org/2026.eacl-long.362/) |

## Frozen study

The runner generates 48 verified training roots, nine development tasks, and 12 held-out gym tasks. It reserves evaluation semantics before generating training examples and excludes the transducer domain from training and development. Train and held-out candidates have separate complete finite meanings. An active observation selector presents samples that distinguish the target from a generated typed hypothesis bank. Exact scoring also covers functions outside that bank, so partial observations may still admit alternative rules. The three ConceptARC puzzles are public transfer probes and supply no training or model-selection examples.

The first rank-8 LoRA checkpoint trains on 36 verifier-certified demonstrations at learning rate 0.0005. The second continues from its optimizer state with eight fresh training roots, weighted toward the first checkpoint’s weakest development task category. Exact development success chooses the candidate adapter, with fewer sampled tokens as the tiebreak. Only a strict development gain replaces the base incumbent. The base and the selected candidate adapter then take the same held-out tasks and ConceptARC puzzles with identical rendering, sampling seed, and token caps. A development tie can select a candidate for comparison while retaining the base incumbent.

Train loss uses only rendered assistant tokens. Matched evaluation counts exact task wins, paired changes, verifier work, generated tokens, and length stops. Macro success additionally requires positive compression after charging the definition. Three external tasks give a transfer diagnostic with wide uncertainty. The study reports a single random split and a single fixed adaptation policy.

## Reproduction

From the repository root with Python 3.11 or later, install CPU PyTorch and the hosted training extra. Use the environment-provided `TINKER_API_KEY`. The runner pins the Tinker free model ID and records the exact renderer and SDK versions used.

```bash
python -m pip install 'torch>=2.11,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[inky-hill]'
git clone https://github.com/victorvikram/ConceptARC /tmp/conceptarc
git -C /tmp/conceptarc checkout 0e67da6af879e4bad3d7cd3c196e8d551b445725

python -m datagoblin.creative_induction.hill_train prepare \
  --out runs/creative_induction/inky-hill --conceptarc /tmp/conceptarc
python -m datagoblin.creative_induction.hill_train run --live \
  --out runs/creative_induction/inky-hill
```

The run directory contains the sealed generated suite, checked train certificates, provider journal, and report. Keep it outside the published corpus. Completed provider batches are replayed from the journal. A pending entry requires checking its provider outcome before reissuing the same operation.

## Follow-up on learned research actions

Both direct-answer adapters lost their development comparison while producing shorter replies. The follow-up freezes a fresh suite and trains the model to choose an executable research action. Its available actions are flat typed search, semantic quotient search, counterexample-guided repair, macro induction, and stopping. Each choice is run with the same visible examples and 400- or 1,000-expansion cap before the independent verifier evaluates the outcome.

The train label maximizes verified exact success first and then minimizes counted solver work across the counterfactual choices. Verifier failures and unresolved examples stay outside the positive SFT set. The base model and adapter receive the same five-action interface and 1,024 output-token cap. A deterministic typed router provides a separate, matched solver-budget comparator. This study measures tool orchestration and budgeted program recovery through the gym. The direct-answer and ConceptARC scores remain separate.

```bash
python -m datagoblin.creative_induction.route_hill prepare \
  --out runs/creative_induction/inky-route
python -m datagoblin.creative_induction.route_hill run --live \
  --out runs/creative_induction/inky-route
```

If training and evaluation batches all completed before a finalization error, rebuild the original study report from the matched, completed provider receipts with the `hill_train recover` subcommand.
