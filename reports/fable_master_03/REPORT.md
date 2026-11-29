# FABLE-MASTER-03 campaign results

Anthropic returned 119 archived responses. Independent verification ran for 33 valid proposals, including 12 dependent proposals.
The campaign settled at $13.1869 of the $25 ceiling. The master ledger held $0.0000 in unsettled reservations.
The campaign covered all 64 discovery configurations in the two families that yielded valid proposals. Each of the four other families had ten fresh attempts without a valid proposal.

## Provider and validator outcomes

| Turn | Requests | End turn | Refusal | Other | Verified proposals |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 104 | 31 | 73 | 0 | 21 |
| 2 | 15 | 12 | 3 | 0 | 12 |

| Mechanism family | Requests | Refusal |
| --- | ---: | ---: |
| BPD × HG-EPD | 10 | 9 |
| LSA × ProofCompactBench | 36 | 25 |
| EvalMath × Floodgates | 10 | 10 |
| Compactification × GoblinBench | 10 | 10 |
| HORN-GATE × RLT | 43 | 12 |
| SelfModels × TRM | 10 | 10 |

The first 24 ranked discovery configurations used medium effort and an output allowance of 24,576 tokens. Seventeen requests stopped with a refusal marker. Eight had no content blocks, four had no visible answer, and five stopped mid-JSON. No visible answer gave a reason. The seven complete responses used supervision indices that failed the validator. The next prompt revision spelled out the indices relative to the full visit list. The original prompts and responses retain their archive identities.

## Independent interventions

The baseline action was optimal in 33 of 33 cases and the selected intervention action in 33. Exact utility fell in 16 interventions. There were 0 strict reversals of the forecast direction.

| Discovery root | Family | Turn | Intervention | Exact utility change | Action regret | Direction reversed |
| --- | --- | ---: | --- | ---: | ---: | --- |
| d81a95ecad717c1a | HORN-GATE × RLT | 2 | label_channel 0 → 1 | -45/128 | 0 | No |
| c5f9d7232438811c | HORN-GATE × RLT | 1 | label_channel 1 → 2 | -3481/24000 | 0 | No |
| f5db9ba18c5808a2 | LSA × ProofCompactBench | 1 | switch_cost 2 → 3 | -3/200 | 0 | No |
| c5f9d7232438811c | HORN-GATE × RLT | 2 | supervision_budget 3 → 0 | -8761/216000 | 0 | No |
| f5db9ba18c5808a2 | LSA × ProofCompactBench | 2 | memory_cap 3 → 0 | -2 | 0 | No |
| 4094acc641217fdf | LSA × ProofCompactBench | 1 | switch_cost 0 → 1 | -1/1000 | 0 | No |
| 0a8846febf10f02d | HORN-GATE × RLT | 2 | depth_span 2 → 3 | -23/270 | 0 | No |
| 4094acc641217fdf | LSA × ProofCompactBench | 2 | weight_regime 1 → 2 | -11/1000 | 0 | No |
| 2b1164ad7557da85 | LSA × ProofCompactBench | 1 | switch_cost 0 → 1 | -1/500 | 0 | No |
| 32f134fee36bfe7a | HORN-GATE × RLT | 1 | label_channel 1 → 2 | -677/4800 | 0 | No |
| 65d2b814e35376cf | HORN-GATE × RLT | 1 | supervision_budget 3 → 0 | -498043/2048000 | 0 | No |
| eb19669548364415 | HORN-GATE × RLT | 1 | label_channel 1 → 2 | -7/48 | 0 | No |

## CPU architecture and curriculum factorials

27 selected proposals produced 216 optimizer-cell records across their registered seeds. AA uses the proposed architecture and recipe. AB changes the recipe to uniform. BA changes the architecture to the matched cyclic control. BB uses both controls. Accuracy below is the mean across the development families and seeds for one proposal.

| Discovery root | Turn | AA | AB | BA | BB | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5138206a48f09438 | 1 | 0.364 | 0.414 | 0.442 | 0.447 | -0.044 |
| d81a95ecad717c1a | 1 | 0.400 | 0.400 | 0.431 | 0.447 | +0.017 |
| d81a95ecad717c1a | 2 | 0.400 | 0.400 | 0.431 | 0.447 | +0.017 |
| c448018adb496775 | 1 | 0.494 | 0.400 | 0.467 | 0.447 | +0.075 |
| c5f9d7232438811c | 1 | 0.483 | 0.428 | 0.497 | 0.461 | +0.019 |
| f5db9ba18c5808a2 | 1 | 0.414 | 0.414 | 0.447 | 0.447 | +0.000 |
| c5f9d7232438811c | 2 | 0.500 | 0.428 | 0.483 | 0.478 | +0.067 |
| f5db9ba18c5808a2 | 2 | 0.414 | 0.414 | 0.447 | 0.447 | +0.000 |
| 0a8846febf10f02d | 1 | 0.350 | 0.414 | 0.467 | 0.447 | -0.083 |
| 0d78e626fc327129 | 1 | 0.397 | 0.414 | 0.467 | 0.447 | -0.036 |
| 3837840ecab3bfd6 | 1 | 0.414 | 0.414 | 0.444 | 0.461 | +0.017 |
| 4094acc641217fdf | 1 | 0.364 | 0.414 | 0.442 | 0.447 | -0.044 |
| 0a8846febf10f02d | 2 | 0.350 | 0.414 | 0.467 | 0.447 | -0.083 |
| 0d78e626fc327129 | 2 | 0.428 | 0.414 | 0.447 | 0.447 | +0.014 |
| 3837840ecab3bfd6 | 2 | 0.414 | 0.414 | 0.444 | 0.461 | +0.017 |
| 4094acc641217fdf | 2 | 0.364 | 0.414 | 0.442 | 0.447 | -0.044 |
| 11731ddfb5835a27 | 1 | 0.400 | 0.400 | 0.431 | 0.447 | +0.017 |
| 2b1164ad7557da85 | 1 | 0.364 | 0.414 | 0.442 | 0.447 | -0.044 |
| 32f134fee36bfe7a | 1 | 0.400 | 0.400 | 0.447 | 0.447 | +0.000 |
| 65d2b814e35376cf | 1 | 0.400 | 0.400 | 0.447 | 0.447 | +0.000 |
| eb19669548364415 | 1 | 0.397 | 0.383 | 0.431 | 0.447 | +0.031 |
| f5775e2b768eb0eb | 1 | 0.364 | 0.364 | 0.447 | 0.447 | +0.000 |
| 11731ddfb5835a27 | 2 | 0.400 | 0.400 | 0.431 | 0.447 | +0.017 |
| 2b1164ad7557da85 | 2 | 0.364 | 0.414 | 0.442 | 0.447 | -0.044 |
| 32f134fee36bfe7a | 2 | 0.400 | 0.400 | 0.447 | 0.447 | +0.000 |
| eb19669548364415 | 2 | 0.400 | 0.400 | 0.414 | 0.447 | +0.033 |
| f5775e2b768eb0eb | 2 | 0.414 | 0.414 | 0.447 | 0.447 | +0.000 |

For the largest AA–BB gain, the proposed recipe changed accuracy by +9.44 percentage points with the proposed architecture and +1.94 points with the cyclic control.
Across 12 paired revision fits, AA improved in 4, tied in 8, and declined in 0.

These short CPU pilots match allocated parameters and example visits. Generalization and scaling remain untested by these development results.

## Corpus and custody

The two exact solvers agreed on all 256 qualification cases. The discovery export contains 192 independently solved examples. Development and structural holdout assets stayed outside the discovery export and provider request archive. Any dependent request includes measured discovery results and, when available, aggregate development scores. Provider material remains in research custody.

- discovery.public.json SHA-256 f6c4a777e57bec4f9655785f4b8f4bb732a90c92c7a80127484d120e7ca1c192
- discovery.gold.json SHA-256 7c795b0803266a517ab59fa35dbf28dfae638961062b48916dc69c4141ea8eaf
