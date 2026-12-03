# RTA-03 — Research taste through reasoning compression and model adequacy

The exact pair kernel preserved shallow decisions and reduced measured policy time on held-out finite worlds. Learned allocation and mined stopping rules fell short of their exact baselines. The matched-budget byte proxy measured zero corpus interaction. These results support retaining the mathematical kernel and withholding larger model training.

## Recovery and frozen confirmation

The [baseline replay](rta03-baselines.json) uses original branch head `790814fd29f68b4219b3f825b52f1c179f4bd333`. The GDM-01 and GDM-02 self-tests, RTA-01 pilot and independent replay, and both RTA-02 scripts completed under Python 3.12.14 and Node 24.22.3. The two RTA-02 compact reports matched exactly, including 504 paired comparisons with zero difference and transfer factorial J = +0.00004706. The RTA-01 transfer advantages for expected over outcome and realized supervision reproduced at +0.031192 and +0.010945. GDM-02 selected the original 0.35 gate. Four Ruff exceptions are scoped to the original Python scripts to preserve the published source blobs.

The implementation used for confirmation is `e31395df20fdcfcd8cd17c1143e8007e9451b011`. The 96 controller roots and 32 byte-proxy roots use separately generated private namespaces. The aggregate receipts contain namespace hashes. The generator fixes a different set of structural families for train, development and confirmation. Batch drift, the replication trap, gated parity and the matched null appear only in confirmation. Policies see the public likelihood model, costs, current integer belief weights and past evidence. Hidden realizations and future observations stay with the evaluator. The test menu and prompt vocabulary remain synthetic and limited.

## Finite model and certificates

The CPU gym uses binary observations with integer likelihoods, finite latent hypotheses, budgets of three to five acquisition units and wrong-claim penalties from 1.2 to 2.1. Each acquisition unit costs 0.06 utility. The observable action menu includes purchases, replication, model diagnostics, search that unlocks a follow-up, a bounded claim about a binary scientific proposition, and abstention. Operator selection is a separate metareasoning step. Under shared measurement errors, inference keeps the nuisance or adequacy state until marginalization is sound. The drift family changes subsequent likelihoods. The held-out batch scenario includes a nominal and a shifted model with an imperfect diagnostic and a separate stress prior. The oracle knows the same public probability table as the policy. Reported regret uses that public model. The stress-prior receipt separately evaluates the public policy under a different latent mixture.

The integer Bellman recursion and the trajectory verifier computed the same prospective action labels. Smaller fixtures independently recomputed values as rational path sums. The signature stopping bound grants free access to the complete vector of remaining likelihoods and deducts the cheapest first acquisition. For action ranking, sufficient statistics retain claim label and all remaining conditional likelihoods in every applicable round. The pair kernel uses first and second moments conditional on the augmented latent state. The correlated replication fixture yields a positive posterior of 12/29 under the exact model and 48/65 under naive multiplication of marginal assay likelihoods. With wrong-claim penalty 1.5, the first policy abstains and the second publishes. The known round must also be part of a drift-aware likelihood representation.

Lean 4.22.0 verified [ten declarations](lean/RTA03.lean) with trust level 0. The [axiom receipt](rta03-lean-axioms.txt) lists `propext`, `Quot.sound` and `Classical.choice` where used. The numeric correlated-error theorems use no axioms. The proofs cover the conditional joint-cell and terminal-pay identities, equality under Bellman branch maximization, the stopping inequality given the perfect-signature information bound, arithmetic claim reversal, parity and matched null prefix counts, and action ranking with exact affine or bounded-error compressions. The Lean proofs certify those finite identities. Python integration is checked by executable replay and fixtures. The pilot checked 1,797 action scores with zero integer difference, 44 certified-stop states and 72 independent fractional comparisons.

## Held-out decision results

[96-root receipt](rta03-confirm.json) and [48-root development receipt](rta03-dev.json). Higher net utility is better. Regret compares acquisition-adjusted utility with the belief oracle before inference charges. We subtract fixed declared per-invocation operator charges including checks and an added charge for controller features. The clocks measure policy work including feature construction and verification separately from oracle work. Timing is branch-probability-weighted wall time per episode on this CPU, with zero LLM inference tokens. This is a synthetic utility tariff and a hardware-specific measurement.

| Policy | Net utility | Belief-oracle regret | Invalid certificates | False claims among claims | Mean acquisition units | Policy ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | .18042 | .17707 | 0% | 16.20% | .833 | .194 |
| Guarded shortlist | .29184 | .05941 | 0% | 9.14% | 1.207 | .414 |
| Recursive depth two | .32453 | .02430 | 0% | 7.68% | 1.066 | 1.335 |
| Exact pair kernel | .32864 | .02430 | 0% | 7.68% | 1.066 | .469 |
| Sufficient-statistic compression | .32453 | .02430 | 0% | 7.68% | 1.066 | 1.235 |
| Learned outcome | .32481 | .02462 | .71% | 7.72% | 1.064 | .475 |
| Learned realized return | .32493 | .02462 | 1.22% | 7.72% | 1.064 | .469 |
| Learned prospective value | .32388 | .02531 | .63% | 7.70% | 1.063 | .502 |
| Mined predicates with runtime validation | .33442 | 0 | 0% | 10.07% | 1.570 | 5.251 |
| Full bounded search | .33684 | 0 | 0% | 10.07% | 1.570 | 5.319 |

Pair minus shortlist net utility was +.03680, with a 95% descriptive root bootstrap interval [.01465, .06192]. The pair kernel matched recursive search utility and was 2.85× faster on this fixture. It abstained on 50.14% of episodes and had Brier score .06788 among issued claims. The direct claim-factorization certificate was rejected at every held-out attempt and fell back to greedy. The learned candidates fell back to exact pair search when a proposed stopping certificate failed. The supervised heads used the same states and ridge fit, with three paired initial sample namespaces. The compact readout jointly predicts validity, deeper search gain, evidence gain, claim risk and whether exact row compression halves the state. The deployable pilot uses the stopping-validity readout and operator values for choice. The prospective controller did not reproduce RTA-01's advantage on this different objective and family mixture. The full run took 12.37 seconds and 32,492 KiB peak RSS, including 0.66 seconds of evaluation oracle work.

A [fixed stopping-control follow-up](rta03-stopping-control.json) used 96 fresh roots. Checking the exact bound before full search preserved utility on every root, increased tariff-adjusted net utility by .00192 [.00097, .00286] and reduced policy time from 6.87 to 4.95 ms. Mined screening reduced net utility by .00304 relative to plain full search. The follow-up peaked at 30,816 KiB RSS.

## Predicate mining and history

The miner searches connected decision-rooted typed subgraphs. It supports width-one greedy expansion, bounded beam, support surprise against independent edge frequencies, a dictionary MDL gain, crossover and mutation, and a second round that references a promoted predicate. The promotion record includes condition terms, verified state hashes and failure hashes. Only decision-time facts can trigger use. The two promoted rules screen for when to try the same stopping certificate. The first matched 69 valid and 30 invalid training states. The second reused the first as a premise and provided no independent decision gain. Confirmation preserved oracle utility with runtime validation, at lower net utility than plain full search after charging the feature computation. This is structural transfer of a known certificate, with no discovery of a new executable reasoning algorithm or demonstrated real-domain transfer.

The [source audit](rta03-corpus-sources.json) reuses the DataGoblin corpus ledger, the research-taste catalog and upstream inventory. It documents all requested project names, duplicate risks and rights status. The two [source-pinned research episodes](rta03-research-episodes.jsonl) are original inferred annotations of BPD and EvalMath, with decision-time and subsequent fields, artifact roles and source blob hashes. Both are excluded from training. The pinned EvalMath fixture passed 17 tests and regenerated its capacity-leak receipt with all 13 verifier checks and identical bytes. BPD's aggregate receipt-integrity failure is retained beside the competent-subset result. The 15,166,011 scheduled positions in the existing research-taste lane are a prior manifest count. Those bytes were not available in this workspace. Marin Logbooks supplied an inspected provenance format. Raw logbook training eligibility and ML-RT dataset identity remain unresolved. Zero raw external tokens were admitted.

## Matched-token pretraining and distillation

The [byte-proxy confirmation](rta03-byte-confirm.json) and [development receipt](rta03-byte-dev.json) cover P0–P5 plus fixed half-budget CC/AC/CB/AB, with 1,000,000 UTF-8 byte tokens per arm per seed and three paired seeds. Thirty million positions were materialized across the ten arms and three seeds. Confirmation reused the same train inventories. The proxy has identical unigram priors, a seven-byte context and one count update per token. P3 and P5 share document inventories and the final fragment. P3 orders pairs by mined support and public signatures, and P5 randomizes partners. P0–P4 are synthetic renderings of independently verified states, with prose, chronology, reductions and counterexamples supplied by templates. The next-byte evaluation uses the P0 render family, favoring P0 on language loss. Observation log loss is against the declared experiment probability. The mathematical probe predicts claim information in the exact future signature.

On held-out roots J = 0 with root-cluster percentile interval [0, 0]. P3 and P5 both achieved .21101 downstream net and 45.83% operator identification. P0 achieved .24603 and 64.58%. P4's mathematical probe scored 77.08% versus 75.00% for P0, with no increase in research utility. P3's net change per scheduled million tokens versus P0 was -.03502. These counts are byte-proxy positions. The local LLM and adapter used zero training tokens. Short-context counts cannot test the value of long cross-document derivations, and the measured result supplies no reason to scale this proxy to neural training.

The train export contains exactly 100,000 distinct decision states from 1,618 roots and 612,632 independently verified action values. Each state includes SFT, prospective labels, observations and belief-updates where available, same-state preferences, and repair examples when a claim-only reduction fails. Realized-return and outcome labels use common latent examples and experiment coins across candidate actions. The streams store observed context and subsequent targets separately, including stop, continue and deepen targets in SFT. The final export took 191.89 seconds and 43,704 KiB peak RSS. The [distillation receipt](rta03-distillation-receipt.json) gives exact row counts, compressed checksums and serialized UTF-8 byte counts. The [training manifest](../../configs/rta03/training.json) records matched training controls and the local Inkling capture configuration. The current checkout's public RLT CLI dispatches the gym export. Its legacy Aleph corpus verifier handles a different set of task contracts, so the RTA-03 exact verifier and its own streams are the integration boundary in this run.

No CUDA device was exposed. The documented local Inkling endpoints on ports 8000 and 18090 refused connections. A later authenticated Tinker pilot used the hosted free Inkling 2 Mini model on the synthetic train split. See the hosted rollout follow-up below. The final Cloud dataset is at `/workspace/scratch/rta03-distillation-final/`. Its six gzip streams contain 992,169,296 serialized byte positions, including 194,313,736 in SFT. The two byte-proxy directories are `/workspace/scratch/rta03-byte-dev-v2/` and `/workspace/scratch/rta03-byte-confirm/`. Their train contents are identical by checksum. Git contains the executable sources, receipts and manifests.

## Reproduction

From the repository root with the development dependencies installed:

```sh
python -m datagoblin.training_gym.rlt_gym.rta03_pilot verify
python -m datagoblin.training_gym.rlt_gym.rta03_pilot pilot --roots 48 --fit-roots 40
python -m datagoblin rlt-gym rta03-export --states 100000 --out runs/rta03/distillation
python -m datagoblin.training_gym.rlt_gym.rta03_pretrain \
  --dataset runs/rta03/distillation/sft.jsonl.gz --out runs/rta03/byte-dev --tokens 1000000
lean -t 0 papers/mining/lean/RTA03.lean
ruff check .
python -m pytest
```

For independent confirmation use `--split confirm` and `--namespace-file` pointing to a freshly held key for each pilot. Use `--roots 96 --fit-roots 40` for the controller. Freeze policy decisions and budget before opening confirmation.

## Hosted Inkling rollout follow-up

The existing `TINKER_API_KEY` authenticated the documented OpenAI-compatible endpoint. The runner sends train-only decision packets and checks each returned action and both certificate flags against the CPU verifier. The endpoint and free model are fixed for authenticated requests. Only aggregate receipts enter Git. The local rollout files retain scored replies and protocol failures.

The first eight distinct synthetic training roots were reused across three 768-token runs. All 24 calls returned HTTP 200 and reached the completion cap without a scoreable candidate. The low and none presets recorded 19,136 input and 12,288 output tokens across their 16 requests. The initial default-effort receipt records finish reasons for all eight requests and lacks provider token totals. These are sample capture results for the declared cap. The train-only prompts cannot establish transfer or a training benefit. [Tinker API documentation](https://tinker-docs.thinkingmachines.ai/inference/openai/chat-completions/)

Four of those roots were also tried at high effort with a 4,096-token cap. Three replies reached the cap and the fourth exceeded the 45-second request limit. Two structured prompts using the smaller correlated-replication terminal fixture also truncated. Across the five structured runs, 29 of 30 requests returned HTTP 200 and zero produced a candidate the exact verifier could score. The 21 metered responses used 23,581 prompt and 26,112 completion tokens. In a separate two-question terminal-action probe using short plain-language prompts, Inkling returned the correct `claim_1` decision for posterior 48/65. The 12/29 abstention case reached its 256-token limit. These results test authenticated inference. Adapter and pretraining requests remained at zero. [Hosted inference receipt](rta03-tinker-receipt.json)

```sh
python -m datagoblin.training_gym.rlt_gym.rta03_inkling \
  --provider tinker --root-only --reasoning-effort low \
  --dataset runs/rta03/distillation/sft.jsonl.gz --out runs/rta03/tinker \
  --max-requests 8 --max-tokens 768 --max-wall-seconds 240
```

## Isolated Luna and Terra probes

One fresh subagent per configuration received the same four independent train-only roots, without conversation history. The task prompt gave each agent the public rows, objective and certificate definitions. It excluded verifier labels and asked for answers without tool use. The roots match the four higher-cap hosted Inkling cases by public-state digest. This run used compact table formatting and batched all four cases in one prompt. Hosted Inkling received separate JSON prompts with explicit generation caps.

| Model | Reasoning effort | Optimal first action | Correct factor flag | Correct stop flag | All three correct | Mean first-action regret |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6 Luna | Low | 0/4 | 4/4 | 3/4 | 0/4 | .0971325 |
| GPT-6 Luna | Medium | 2/4 | 4/4 | 3/4 | 2/4 | .0612625 |
| GPT-6 Luna | High | 3/4 | 4/4 | 4/4 | 3/4 | .0397500 |
| GPT-6.1 Terra | Low | 3/4 | 4/4 | 4/4 | 3/4 | .0150000 |
| GPT-6.1 Terra | Medium | 4/4 | 4/4 | 4/4 | 4/4 | .0000000 |

The independent integer verifier accepted every tied optimum. First-action regret uses the verified value of the proposed first move followed by optimal continuation. Case B separated Terra medium from the other configurations. Its search action unlocked a follow-up and was worth .77. Luna high chose calibrate, worth .611. Luna low, Luna medium and Terra low chose screen, worth .71. Luna high was a follow-up using the same four-case prompt after the low and medium results were available. All four roots reject claim-only factorization, so the probe exercised only the negative factor label. Four roots and one run per setting give a feasibility check with limited coverage.
