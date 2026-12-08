# TF-12: historical tokenizer and native eager qualification results

Tested implementation: `827b99be86fb1932c1b07e65c3f411ec20d82f6a`, draft PR #316. Hosted workflow: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47953186161

- Token/packer receipt artifact: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47953186161/artifacts/16120166146
- Tiny eager receipt artifact: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47953186161/artifacts/16117819865

Both historical jobs passed targeted tests and lint. The token job regenerated its manifest byte for byte. The eager job's non-eager fields exactly equal the token job's. Repository-wide check status at report publication: success. The local execution container could not resolve GitHub or Hugging Face and lacks tokenizers; the actual historical integration ran on hosted CI.

## Historical real-tokenizer staging

Public SmolLM2-135M tokenizer revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, tokenizers 0.22.2, vocab 49152, explicit EOS/pad ID 0 distinguished by masks. Exact tokenizer SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`. Historical loader Unicode and control-token checks passed. Source checkout `63e79f3b877ec9368db0b312f17ea38a92cfe34e`, historical packer SHA-256 pinned in protocol. All 192 original TF-10 routing worlds survived tokenization and compact semantic decoding, with no context exclusions or changed surfaces. Same exposed development fixture as TF-11; no new statistical sample.

| Measure | Original JSON | Compact matrix |
|---|---:|---:|
| Eligible training roots | 96 | 96 |
| Calibration roots | 96 | 96 |
| Full training pool nonpadding positions | 73548 | 21910 |
| Full training pool supervised positions | 5643 | 694 |
| Prompt length strata | 62 | 1 |
| Response length strata | 14 | 4 |
| Combined length strata | 82 | 4 |
| Singleton roots | 69 | 0 |
| Matched slots per arm | 13 | 47 |
| Shared / different roots per arm | 9 / 4 | 29 / 18 |
| Nonpadding positions per arm (two epochs) | 20440 | 21446 |
| Supervised positions per arm (two epochs) | 1510 | 672 |
| Selector comparisons | 156 | 27126 |

HISTORICAL_TOKEN_STAGING_PASSED. The compact representation retains 47/48 = 97.92% of the half-pool slot ceiling, 47/13 = 3.615 times as many matched slots as original JSON, and lowers the full-pool token count by 70.21%. The selected schedule contains more roots and 4.92% more nonpadding positions per arm, with fewer supervised targets across formats. Only within-format uniform/novelty comparisons match token budgets. Compact topology coverage remains 245/48 versus 233/48 mean nearest Hamming distance; worst weighted coverage is 178 versus 189. There is no learning result.

## Historical packing

The native PackedStream operates on a temporary synthetic store, not an admitted corpus or production training stream. For each arm, 94 records, 21446 nonpadding positions and 672 supervised targets; maximum total presentations across both alternative arms is four. Independent whole-record construction matched every native input ID, query label, segment ID and reset position. Paired pack shapes and label masks matched exactly.

| Packing | Packs | Padding | Record cuts | Actual targets | Lost targets |
|---|---:|---:|---:|---:|---:|
| Ordinary | 11 | 1082 | 10 | 672 | 0 |
| Whole-record stops | 12 | 3130 | 0 | 672 | 0 |

Ordinary packing cuts ten records but happens to lose no supervised target on this schedule. The two-record forced-boundary control retains 7/8 targets with ordinary packing and 8/8 with whole-record packing. The latter preserves each prompt and answer in its own segment, at a cost of 2048 extra padding positions and one extra pack in the real fixture. Ordinary and whole-record pack-shape hashes are `9b45a5d40c5d77cabc400adbb4f9410f9daa7de4f5e96edb540924b62c9f7012` and `f63a8321bce6d54ac34dbd0558ae8f21d4f1f05fe0dcd82f186570ee649fca34`.

## Tiny historical native eager FP32 parity

Fresh random width-16 Aleph, 841744 parameters, full vocabulary 49152, 2.9.1+cpu, context 458; 2 packs, 24 supervised targets across three selected records. The historical packed logits and loss_sum were compared with per-segment reference_logits and token_loss_sum under the same global label denominator.

| Metric | Observed | Registered limit |
|---|---:|---:|
| Reference mean loss | 11.650041580200195 | |
| Native mean loss | 11.650041262308756 | |
| Mean loss absolute error | 3.17891439e-7 | 0.0002 |
| Maximum supervised logit absolute error | 2.35438347e-6 | 2e-4 atol / 2e-4 rtol |
| Gradient relative L2 | 3.51805043e-7 | 0.0001 |

HISTORICAL_TINY_EAGER_PARITY_PASSED. Exact independently constructed segment attention mask. Zero optimizer steps; no checkpoint or saved model weights. This establishes CPU FP32 historical small-width math and target alignment only. No BF16, GPU, actual 2048-context eager run, 1B checkpoint, current trainer, optimizer-state or restart parity was tested.

## Reproduce

Use the protocol in TF12_NATIVE.md and the pinned historical clean code checkout. The hosted workflow downloads only the exact public tokenizer file, never pretrained weights. GDK research_loop recipes: tf12_native_tokens and tf12_native_eager. The current audit source SHA-256 is `a48859ac63c7908f2cdc699a10fef7785f5ed904d232454241e0353cda763d99`; suite SHA-256 `aba3867efcf1b2077f45cf31b10d140d56effa57b4c0261a092d0cb701f5cdca`. Historical source blobs:

- `training/aleph_next/candidate01/colab10m.py`: `724728ccf7ed4d745fc61720aeadda392d518f3d`
- `training/aleph_next/candidate01/colab10m_xla.py`: `613665a0642e1f82b009fad8cbdc927457f73db2`
- `training/aleph_next/candidate01/production.py`: `3da6d379d0db4a50b47dafa4a6131f894f7baf4e`
- `training/aleph_next/candidate01/restart.py`: `43d4840b389b6589819c0ba4a53e3f1100e0ed42`
- `training/aleph_rlt_placement/gym.py`: `3553cfc77a86ab6957816aaac82565c5da68275e`
- `training/aleph_rlt_placement/packing.py`: `cd7b016d1899910a4ca50a16ed7e95cdae43e909`

## Next gate: TF-13

Build a prospective whole-record packing schedule for a fresh public development routing cohort with source-group custody and equal per-update labels and nonpadding positions. Freeze arm selection, fit seeds, tokenizer, loader/optimizer contract and total selector/verifier/training budget before scoring. The existing shared corpus is an exposed engineering fixture and cannot become confirmation data. If the operator supplies an authorized, immutable measurement copy of the actual current checkpoint and its trainer source, verify manifest/hash, tokenizer and loss-mask parity under the existing resource-cap wrapper. Start with a single bounded matched update and restart/gradient verification before fitting. No live optimizer or data cursor changes, no protected data and no pretrained weights loaded by TF-12. training_ready and checkpoint_training_authorized remain false.
