# CI-12+ public replay

Recovered all five files from DataGoblin branch `research/creative-induction-tail-gym-20261203` at commit `25da094e20cb42c20e172c4f0727034005194aef`. The downloaded Git blobs matched the five remote blob hashes. The original requested CI-12 full and train-only ZIPs and their historical receipts were unavailable. The executable source includes its own published aggregate results. [Pinned source and results](https://github.com/MoralityLabAI/DataGoblin/tree/25da094e20cb42c20e172c4f0727034005194aef/research/creative_induction_tail)

## Reproduction

```bash
python -m unittest discover -s research/creative_induction_tail -p 'test_*.py' -v
python -m datagoblin.creative_induction.run --campaign ci12 --out runs/creative_induction/ci12
python research/creative_induction_tail/export_train.py \
  runs/creative_induction/ci12/ci12-followup/train.jsonl \
  runs/creative_induction/ci12/train-only
```

All five recovered tests passed. Two independent invocations per campaign produced identical per-arm summary CSVs.

| Campaign | Calibration | Public evaluation | Verified observations | Calibration credits | Wall seconds, measured replay | Peak child RSS KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 72 | 168 | 564,418 | 311,395 | 20.55 | 92,416 |
| Follow-up | 108 | 168 | 843,056 | 645,642 | 32.91 | 137,856 |

- Initial hybrid recovered 104/168. ANF recovered 70/168. All seven arms scored 0/24 on the reserved fifth-order family.
- Follow-up ANF recovered 74/168. Sparse residual and source residual each recovered 124/168, with 16/24 and 14/24 on the reserved family. Factor residual led total exact recovery at 126/168 with 9/24 reserved. The learned router recovered 115/168.
- Follow-up train-only regeneration produced 108 policy records, 972 candidate action-value labels and 9,761 operator demonstrations.
- Initial summary SHA-256 `5ae7c85930a2b152aa0e4cfe01d8e831b4a96cc38af1bc0fc5a66266f861d6dd`. Follow-up summary SHA-256 `a1594bfaac03f37f4ef6fbfc786a8e477866c31e9338299e2873ac9ea7384e90`.

The evaluator knows the exact sparse ANF target. Witnesses and subcube coefficients undergo independent checks in the recovered implementation. Episode replay uses the original policy implementation. Query costs are modeled. The public suites are historical development evidence and the follow-up was designed after the initial failure.

## Audited training intake

The intake audit checked all 108 training roots for canonical ANF overlap with both public evaluation suites and removed 4,438 repeated operator state-target pairs. The resulting export contains 5,323 operator demonstrations and 108 policy records. It has **7,093,322 serialized cl100k_base tokens**, including 7,056,069 operator tokens and 37,253 policy tokens. Whole-record prefixes stop at 9,663, 99,866 and 999,095 tokens for the three intake budgets. These counts cover the regenerated historical lane, with no production student claim. [Train-only manifest](CI12_TRAIN_MANIFEST.json)
