# Hosted Inkling creativity hill climb

Model `thinkingmachines/Inkling-2-Mini:peft:65536:free`. All training used authenticated Tinker LoRA updates and the native Inkling 2 renderer. The public reports link to code and aggregate receipts. Sampler paths and frozen private suites remain in the local run directories.

## Direct program generation

Frozen implementation `e9de814af60c6b0e805a3946ffd43788ad2ff58d`. The suite contained 48 training roots, nine development tasks, 12 held-out gym tasks and three public ConceptARC transfer tasks. The training labels replayed across 2,480 finite checker cases. The first checkpoint trained on 36 distinct roots in six updates. Its successor took two additional updates on eight fresh roots, with extra synthesis examples selected from the first checkpoint’s weakest development category. The two stages processed 28,125 and 5,389 shifted input tokens.

| Model | Development exact /9 | Development completion tokens | Held-out exact /12 | Held-out completion tokens | ConceptARC exact /3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Inkling | 1 | 17,448 | 2 | 22,889 | 0 |
| First adapter | 0 | 3,336 | | | |
| Targeted second adapter | 0 | 1,382 | 0 | 1,918 | 0 |
| Symbolic gym comparator | 8 | | 11 | | |

The candidate comparison used the more token-efficient adapter among the two development ties. The base remained incumbent. On the held-out gym set there were two losses, zero wins and ten ties. The adapter finished every held-out response within the 2,048-token cap. Base Inkling reached the cap on nine. The adapter’s finished programs still failed typing, semantics, or the macro contract on all 12 cases. This is a compute reduction with an accuracy loss.

The three ConceptARC tasks cover the AboveBelow, Center, and CleanUp groups. Both models scored zero exact tasks. Base Inkling reached the token limit on all three. These public tasks supply a narrow transfer diagnostic. The symbolic comparator uses bounded enumeration of observational classes for synthesis and repair, and anti-unification for macro compression. It has access to the gym’s grammar and uses a larger solver cap than the routing probe.

Across all 57 direct evaluation calls, provider token receipts total 34,797 prompt tokens and 54,047 sampled tokens. The successful remote computations were preserved in the immutable journal. The final report was reconstructed from those completed receipts after a session-closing method required an explicit status. The recovery issued no extra model calls and checked that the stored evaluation IDs matched the frozen tasks.

## Tool-routing follow-up

The follow-up sampled a fresh suite and trained a separate rank-8 adapter from the base model. Its 23 admitted training roots used exact verifier outcomes to choose among matched research actions. Four updates processed 13,354 shifted input tokens. Each model evaluation had a 1,024-completion-token cap and the chosen solver used the same 400- or 1,000-expansion budget.

| Router | Development exact /6 | Held-out exact /9 | Held-out completion tokens | Held-out solver work |
| --- | ---: | ---: | ---: | ---: |
| Base Inkling | 5 | 7 | 2,349 | 4,331 |
| Trained Inkling | 4 | 7 | 1,128 | 3,248 |
| Deterministic typed router | | 8 | 0 | 3,889 |

There was one paired win, one paired loss, and seven ties on the held-out tasks. The adapter cut completion tokens by 52.0%, all model tokens by 18.7%, and counted downstream solver work by 25.0% at equal aggregate held-out recovery. It gained one abstraction task and lost one synthesis task. Development recovery fell by one and development completion tokens rose, so the selection gate retained the base. The fixed typed router solved one more held-out task and incurred zero model tokens.

The follow-up used 14,288 prompt tokens and 6,751 sampled tokens across 30 model calls. The published free-tier model ID was used in both studies. These sample counts describe the recorded requests and the training totals count shifted input positions.

The direct-answer and routing results answer different questions. Direct answer training reduced time spent generating output while losing exact program recovery. Routing offered an efficiency gain on this held-out draw while the original incumbent remained stronger on development. The smaller model-token bill is a pilot observation. Confirming it requires additional fresh suites and matched policies.

## Luna and Terra reasoning sweep

Eight subagents evaluated the same held-out tasks at four reasoning levels. Terra xhigh tied the symbolic direct comparator at 11/12. All eight conditions matched the fixed typed router at 8/9. [Report](REASONING_SWEEP.md) · [Aggregate score receipt](REASONING_SWEEP_RECEIPT.json)
