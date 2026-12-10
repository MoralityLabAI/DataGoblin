# SYNVAL-00: Public CPU state-supervision proxy

A small controlled development experiment. It uses a GRUCell, shared across sequential operations, rather than a latent-depth transformer or Baby Goblin. It tests availability of verified intermediate labels, not natural-language chain-of-thought compression. All data are generated locally; no external model, GPU or paid API calls.

Run from repository root with optional neural dependency PyTorch:
    
    python training/synval/proxy.py --batches 120 --seeds 3

The program writes JSON to stdout; keep generated runs and evaluation seeds for real held-out families outside git. Four operations (add 1, add 2, multiply 2, multiply 3) on residues mod 7; independent affine-composition oracle checks every prefix. Public split by operation skeleton: 192 training, 64 held out, each with all seven starting values; length-6 shift extends held-out skeletons with every possible two-operation suffix. These are correlated public dev examples, not a private benchmark.

A shared 32-state recurrent cell predicts all prefix states. Endpoint supervises final; compact supervises second and final; full supervises every state; sham rotates intermediate labels across the batch and preserves endpoint. Training uses batch size 64, AdamW, learning rate 0.003; same seeds, initialization and sample stream prefix. Same-context arms receive 120 batches. Same-label regime gives endpoint 480, compact 240, full/sham 120 batches. It therefore changes input exposure and optimizer steps. No hyperparameter tuning or inference-time search.

## Local run, 29 November 2026

PyTorch 2.10.0 CPU, 3 seeds, 120 base batches. Mean final-state accuracy (%), rounded. Equal labels is 30,720 classification targets per arm per seed. Input symbols are the start value and four operations, not LLM tokenizer tokens.

| Arm | Context-matched input symbols | Context-matched labels | Held-out final, same context | Length-6 final, same context | Label-matched input symbols | Held-out final, same labels | Length-6 final, same labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 38,400 | 7,680 | 15.10 | 13.68 | 153,600 | 43.82 | 8.68 |
| Compact | 38,400 | 15,360 | 19.35 | 14.46 | 76,800 | 63.47 | 34.24 |
| Full | 38,400 | 30,720 | 51.04 | 31.80 | 38,400 | 51.04 | 31.80 |
| Sham | 38,400 | 30,720 | 13.69 | 14.23 | 38,400 | 13.69 | 14.23 |

All-state accuracy for same context (held-out length 4 / length 6): endpoint 13.86 / 14.07; compact 29.69 / 24.55; full 77.75 / 63.81; sham 13.13 / 13.56. Same labels: endpoint 19.36 / 16.19; compact 46.50 / 38.35; full 77.75 / 63.81; sham 13.13 / 13.56.

Interpretation: correct intermediate labels helped in this model, at this budget. Compact supervision had the highest observed final-state accuracy when equalizing supervised labels, but received twice the input/recurrent compute of full supervision. Endpoint received four times the input/recurrent compute. Full supervision led under equal input exposure and in all-state accuracy. Shuffled intermediates failed to reproduce the benefit. The chance accuracy reference is 1/7; individual family labels need not be balanced.

Limitations: public development split, small model, three seeds, fixed hyperparameters, no confidence intervals or paired bootstrap yet, same operation alphabet in both tests, no claim of transfer to language or research. Equal labels does not equal equal compute. This aggregate summary is original research documentation, not a saved generated run. Next: hidden rule-family custody, alternate encodings, label-mask/length controls, budget sweeps, then approved Aleph branch trials.

[Research protocol](../../papers/synthData/SYNVAL.md)

## Continuation experiments

- [SYNVAL-01/02](SELECTION.md): 288 trials of trace length, intermediate-label selection and warmup dependence. Includes all aggregate final accuracy cells, paired diagnostics, reproduction commands and budget audit.

- [SYNVAL-02b](REPAIR.md): exact-budget trace timing, state repair, eight-operation composition and replication on new seeds.

- [SYNVAL-02c](ENTRENCHMENT.md): repair scaling, recurrent-cell/head/full reset controls, loss-normalization control and censored recovery debt.

- [SYNVAL-02d](LOCALIZATION.md): count-matched GRU gate interventions and a second, nonlinear task family; explicit counterexample to universal endpoint-training debt.

- [SYNVAL-03](FAMILY_SCREEN.md): 16 procedural families, matched-budget trace allocation, calibration/assessment splits, uniform and oracle controls.

- [SYNVAL-04](JOINT.md): joint-family balanced supervision and gap routing, two causal architectures, fourfold GRU budget sensitivity.

- [SYNVAL-05](TRANSFER.md): budget-neutral 16×16 directional transfer matrix, fresh-seed soft allocation, stability and calibration cost.

- [SYNVAL-06](GRADIENT.md): gradient alignment vs finite directional transfer, calibration cost, fresh-seed soft routing and derivative check.

- [SYNVAL-07](HORIZON.md): optimizer-aware one-step projection, predictive horizons, disjoint test samples and retrospective displacement diagnostics.

- [SYNVAL-08](DYNAMIC.md): frozen versus refreshed selectors, matched training and scoring-symbol budgets, timing and ranking churn.

- [SYNVAL-09/09b](AUTOREGRESSIVE.md): true next-token LM, free-running traces, matched token budgets, length control and frequency competence gate.

- [SYNVAL-10](COMPETENCE.md): competence gate, capacity and token-budget sweep, endpoint-qualified continuations, fresh-seed reversal and shortcut control.

- [SYNVAL-11](PREFIX.md): format-neutral linked/independent prefix queries, new D5 task, seed replication and inference-time composition/primitive retention.

- [SYNVAL-12](DECOMPOSITION.md): calibrated chunk segmentation, fixed and selective query budgets, new D7 instance and explicit routing/calibration overhead.

- [SYNVAL-13](MACHINES.md): primitive-enriched curriculum, four non-group machines, fixed-budget decomposition and class-imbalance diagnostics.

- [SYNVAL-14](STRATEGY.md): verified branching resource games, five strategic-decision curricula, closed-loop reward and receding-horizon controls.

- [SYNVAL-15](MISTAKES.md): actual student-error collection, matched-format replay, regret, counterfactual pairs and concentration diagnostics.

- [SYNVAL-16](DIVERSITY.md): error-replay dose, exact selected-presentation controls, verified novel errors and retention.

- [SYNVAL-17](RETENTION.md): learning rate, carried/fresh AdamW, replay dose, no-update comparator, development-selected retention and full search costs.

- [SYNVAL-18](SEQUENTIAL.md): budgeted two-policy probes, development-based acceptance, rollback, charged scoring and no-update/cost-matched controls.

- [SYNVAL-19](CROSS_DOMAIN.md): shared four-domain learner, fixed and adaptive token allocation, dedicated competence controls and utility/cost ledger.

- [SYNVAL-20](COMPETENCE_PRICE.md): conditional reallocation prices, prerequisite competence gates and matched-capacity atomic inverse-operation encoding control.

- [SYNVAL-21](BRIDGE.md): raw-notation primitive bridges, long-word composition, exact affine quotient and expanded-operation coverage.

- [SYNVAL-22](CANONICAL.md): learned whole-word maps, binary composition primitives, all-state verification and amortized inference costs.
