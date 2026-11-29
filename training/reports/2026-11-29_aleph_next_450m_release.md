# Aleph next-450M Release Receipt (PR #155 Execution)

- **Status:** `GO` (`9` immutable CPU-verified shards)
- **Private HF Dataset:** [`AlephFunk/aleph-next-450m-v1`](https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b) (pinned revision `a3c60045148375be9bc386f1a61e5a823bef5f1b`)
- **Total packed non-padding positions:** `450,625,536` (`9 x 50,069,504` across `1,719` update groups of `262,144`)
- **Total supervised labels:** `449,899,494` | **Packs:** `220,073` | **Padding:** `83,968` | **Bytes:** `4,970,030,969`
- **Frozen tokenizer SHA-256:** `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`
- **Qualified packer SHA-256:** `6fae20996642ce1bf94a455ad366b7b1db3893761bdb803ed356d5d64795c465`

## Immutable Shards

| Shard | Positions | Labels | Index SHA-256 | Members SHA-256 | URI |
| ---: | ---: | ---: | --- | --- | --- |
| `shard_01` | 50,069,504 | 49,986,236 | `1e4d69aafb4c66f5...` | `224aa8ee437f963e...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_01 |
| `shard_02` | 50,069,504 | 49,985,033 | `6467da54deed12d6...` | `ca363fd297b2431e...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_02 |
| `shard_03` | 50,069,504 | 49,988,131 | `a2f2608544f137ec...` | `a732e4db8be4650e...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_03 |
| `shard_04` | 50,069,504 | 49,985,773 | `73753c7d00c4aa4d...` | `64e15e02493c9e00...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_04 |
| `shard_05` | 50,069,504 | 49,985,400 | `f0ff7fc6f218f2e4...` | `e0ce3695d659cccc...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_05 |
| `shard_06` | 50,069,504 | 49,999,952 | `75f34cfbe4205530...` | `096bafb325319195...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_06 |
| `shard_07` | 50,069,504 | 49,982,639 | `0a660d1993819720...` | `917807e21beaa7f3...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_07 |
| `shard_08` | 50,069,504 | 49,991,139 | `4b956c64058d4f60...` | `bc651a4e2d37ef8a...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_08 |
| `shard_09` | 50,069,504 | 49,995,191 | `8bf7d107de35349b...` | `79b0c5d7e1c795e3...` | https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b/shard_09 |

## Yield by Lane

| Lane | Positions |
| --- | ---: |
| `frontier_reasoning` | 154,962,263 |
| `general_edu` | 104,186,557 |
| `general_math` | 14,884,019 |
| `general_sci` | 29,330,803 |
| `native_research` | 1,930,915 |
| `owned_formal_lean` | 86,223,518 |
| `owned_games` | 22,661,707 |
| `research_taste` | 15,166,011 |
| `titrated_synthetic` | 21,279,743 |

## Yield by Parent Lane

| Parent Lane | Stored Positions |
| --- | ---: |
| `educational_reference` | 104,199,610 |
| `formal_lean` | 86,223,518 |
| `frontier_reasoning` | 97,219,349 |
| `games_procedural` | 22,661,707 |
| `informal_math` | 14,884,019 |
| `open_reasoning` | 79,022,657 |
| `research_mechinterp` | 1,930,915 |
| `scientific_papers` | 44,496,814 |

## Checkpoint Continuation
- Last observed durable checkpoint in `AlephFunk/aleph-10b-stage-100m-checkpoints`: `runs/stage_400m_gold_tpu_v5e1/group_1179_d7eb335d4097` (step `1179`, `308,666,624` positions).
- Preserve native BF16/FP32 master weights, AdamW moments, RNG, and absolute LR clock (`2.5e-4` stable through 16B). Complete or snapshot `stage_400m_gold` (target step `1528`, `400,000,000` positions), then issue a `HANDOFF_RECEIPT.json` binding the terminal checkpoint manifest SHA-256 to `shard_01/index.json` (`1e4d69aafb4c66f5a3231942d81fd20c5bcd7bd018a57cad8d6fdc3609c43cd8`), advancing sequentially through `shard_09`.
