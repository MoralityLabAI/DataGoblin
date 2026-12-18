# DG-CODESIGN-01: schedule-only smoke and preregistration

Status: PUBLIC_SYNTHETIC_SMOKE_PASS; NO_POSITIVE_PILOT_SIGNAL; transformer qualification pending.

Motivation: Ali Hatamizadeh's co-designed training proposal, as quoted in the project discussion on 2026-12-15. Test the schedule separately from new losses, architecture changes and optimizer interventions. This is a research diagnostic, not a GDK hillclimb driver or a claim of LLM improvement.

## Executed smoke

Run `node research/dg_codesign_01/pilot.mjs`. The dependency-free JS source was executed in a V8 isolate before upload, with 18 checks passing. It uses a 776-parameter contextual softmax model, fixed-step batch SGD, synthetic text/copy instructions, six public roots and four held-out ordered operand pairs per task. The explicit type-conditioned features are hand-designed; the model is not a transformer. No weights, generated runs, private seeds or external data are committed.

Each arm sees the same 96 homogeneous batches, 768 sequences, 3,072 next-token positions and 2,304 supervised positions. Plain rows supervise all four tokens; instruction rows supervise only the final token. All gradients use the same denominator of 32 processed positions per batch, including masked positions. This deliberately avoids introducing batch-dependent rescaling from a supervised-token denominator. Forward work is matched by position count; no measured wall-time/FLOP claim. Initialization and within-domain batch order are paired. The last eight instruction batches are identical across arms.

A: sequential 64 plain, 32 instruction.
B: 40 plain, interleaved remaining plain and 24 instruction, then common suffix.
C: interleaved 64 plain and 24 instruction from the beginning, then common suffix.

Means across six roots (accuracy in percent, cross entropy in nats):

| Arm | Instruction accuracy before suffix | Final instruction accuracy | Final instruction CE | Final plain CE |
|---|---:|---:|---:|---:|
| A | 70.83 | 75.00 | 1.401292 | 1.062103 |
| B | 72.92 | 72.92 | 1.406071 | 1.062382 |
| C | 72.92 | 72.92 | 1.408881 | 1.064640 |

All arms reach 100% final plain-answer accuracy. B and C have the same final answer counts per root. Each ties A on five roots and loses by one of eight instruction questions on the sixth root (71). Both have worse final instruction CE than A on all six roots. The small public evaluation supports no generalization claim or statistical promotion; roots repeat the same eight instruction evaluation questions. The result illustrates why measuring intermediate checkpoints alone can select the wrong curriculum. The schedule experiment is qualified only as a smoke.

Checks cover batch permutation, exact common suffix, token budgets, exclusion of held-out pairs, finite gradient, zero prompt-only gradient, uniform zero-logit prediction, masked finite-difference gradient and exact same-runtime deterministic replay. Full repository pytest and ruff were not run: the execution container cannot resolve github.com for checkout and ruff is unavailable. Remote source is delivered through the GitHub connector.

## Next registered gate: DG-CODESIGN-01B

Use a 5–20M causal transformer in an operator-capped local run, with actual autoregressive token sequences for harmless synthetic state tracking, deterministic arithmetic and sandboxed inventory workflows. Freeze data, train/dev/transfer split manifests and evaluator before training. Keep held-out evaluation roots under environment custody. No external calls or real credentials. Match tokenizer, initialization, total processed positions, supervised positions by role, sequence packing, context lengths, update count, LR curve, optimizer, dropout and final common SFT batches. Report measured FLOPs estimate, elapsed time and peak memory separately. Use a fixed per-batch denominator as the primary experiment; repeat with per-supervised-token normalization as an explicit ablation. Compare homogeneous batch schedules first, then mixed batches as a separate treatment. Keep all checkpoints and results local; commit only permitted aggregate reports and reproducibility code.

A/B/C as above at 12 paired roots. Primary endpoint: strict final transfer workflow success, macroaveraged over predeclared task families; score exact terminal state and valid action sequence. Secondary: dev workflow success, plain held-out CE, response CE, token/compute efficiency, and per-family scores. Score both before and after common SFT. Register a +3 percentage-point paired mean transfer improvement with a paired root bootstrap 95% lower bound above zero and no >0.02 nat plain CE increase as a provisional promotion gate; confirm on an independently held evaluation set. Freeze the winning schedule before scaling to SmolLM2-135M. Report failures and uncertainty. No positive claim from intermediate accuracy or selection on transfer.

Subsequent work: D token-weight schedule at matched integrated role mass; E evaluator-adaptive mixture with fixed control-evaluation budget and no held-out access; F causal measurement-informed policy vs shuffled-measurement and evaluation-only controls; G loop budget scheduling vs fixed-loop compute-matched control. Keep architecture and optimizer changes separate until the schedule baseline qualifies. For any GDK hillclimb integration, read gdk/skills/datagoblin-hillclimb/SKILL.md and use the existing recipe/ledger, not a new driver. No GPU runs or paid resources were launched here.
