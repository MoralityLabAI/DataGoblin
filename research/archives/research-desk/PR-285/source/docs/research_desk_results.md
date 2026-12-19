# Research Desk v0.4 continuation measurements

## Historical recovery

DataGoblin remains the owner of the GDK and research corpus. This update builds on the v0.4 workbench at `1aee94086c34607a7c809a0860196d10546745ee`. The native evaluator pins are RTA-03 `fd8c11288079dff7208f999518182736afd45825` and CI-13 `a3fc2b36296c507cce169cc359cf7446180690c4`.

The CI-13 Luna–Terra sweep replayed all 192 submitted task verdicts. The run checked the original direct and routing freeze commitments, the prompt-bundle digest, and each solver submission. Luna xHigh scored 3/12 direct, 8/9 routing and 2/3 ConceptARC. Terra xHigh scored 11/12 direct. The operator registered the 12 direct and nine routing confirmation cases through their archive freezes. These are held-out final answers with no recorded intermediate decisions. Any distillation from those task families needs fresh, structurally disjoint train roots. [Sweep and aggregate receipt](https://github.com/MoralityLabAI/DataGoblin/blob/9205d72/research/creative_induction/inky_hill/REASONING_SWEEP.md)

The RTA-03 hosted receipt records 30 structured Inky probes with 29 capped generations, one timeout and zero scoreable attempts. The native report records Luna high at 3/4 and Terra medium at 4/4 on four first-decision roots. The report's agents received a compact four-task bundle, while Inky received individually capped JSON prompts. Their comparison measures different execution conditions. [RTA-03 report](https://github.com/MoralityLabAI/DataGoblin/blob/fd8c112/papers/mining/RTA-03.md) · [Hosted receipt](https://github.com/MoralityLabAI/DataGoblin/blob/fd8c112/papers/mining/rta03-tinker-receipt.json)

The checked DataGoblin research-taste catalog lists 15,166,011 positions at release revision `a3c60045148375be9bc386f1a61e5a823bef5f1b` and records `pending_authenticated_materialization`. The separate 100M intake remains a staging artifact pending admission. The previously inspected EvalMath and LoopedTransformers sources are documented in the main Desk guide. A source checkout for RTG-01 and a named v0.3 editor remains unverified. The L1 fallback uses the existing RLT retrieval environment. The recovered DISTILL-03 reference is pinned in the guide. Exact GEN-series identifiers remain unresolved. [Research-taste catalog](../pre-train/data-sets/research-taste/catalog.json) · [Research Desk guide](research_desk.md)

## Paired experiments

The synthetic positive control replayed four RTA training roots using the native integer checker. Abstention was optimal on 1/4 and supplying the native next action passed 4/4. This control establishes that the action verifier and the assistance channel work.

A live exploratory probe then used one RTA training root, index 0 in the Desk's default train namespace. All arms used Tinker's hosted Inkling 2 Mini free tier and the same 4,096-completion-token cap. The oracle arm was added after the first two capped attempts. It supplied the exact native next action. The episode stayed at the same prefix across all three requests.

| Arm | Prompt tokens | Completion tokens | Returned action | Optimal first decision |
| --- | ---: | ---: | --- | --- |
| Control | 1,037 | 4,096 | Completion cap | Unscored |
| Structured representation | 1,151 | 4,096 | Completion cap | Unscored |
| Oracle next action | 1,084 | 4,096 | Completion cap | Unscored |

The provider reported 15,560 tokens. Since no action reached the verifier, this trial identifies a completion bottleneck at the stated cap. It supplies no evidence about hypothesis quality, evidence selection, belief revision, or whether a successful intermediate decision would improve full episodes. The verified-observation aid needs a common prefix with at least one observed purchase. The candidate-action aid presents the legal alternatives. These controls can be run independently under the same one-arm-plus-control API bound.

## Transfer and training boundary

The Desk localizes the first observed verification error, constructs the native remedial action from that same prefix, and replays it before producing SFT, preferences, and state-action rows. The curation command checks the current frontier exclusion inventory again and produces a normal DataGoblin curator manifest. Training remains a separate gated step. No adapter trained from these Desk exports was evaluated here.

The research proposition is that a compact recurrent policy can learn individual verified decisions and combine them into longer successful trajectories. Confirming that proposition needs observable, matched-budget gains from the composed policy on unseen mechanisms. Token savings, verified local decisions, and end-to-end success provide separate measurements. Retain failed completions when comparing search strategies, and keep first-decision evidence separate from complete episode recovery.
