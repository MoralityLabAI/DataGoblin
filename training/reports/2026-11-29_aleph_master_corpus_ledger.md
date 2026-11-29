# Aleph master corpus ledger — 2026-11-29

Source of truth: immutable next-450M release receipt at `e8d395f3051eabd4a340ad1d54d39e08856310bd`; [machine-readable consolidated ledger](../data/aleph_master_corpus_ledger_20261129.json). The ledger is a metadata audit; it does not re-download the private HF members or alter the training stream.

## Capacity and accounting

| Quantity | Positions |
|---|---:|
| Admitted candidate pool | 465,174,043 |
| Selected whole-document store | 450,638,589 |
| Scheduled non-padding | 450,625,536 |
| Supervised labels | 449,899,494 |
| Unconsumed stored tail | 13,053 |
| Unselected candidate pool | 14,535,454 |
| Padding | 83,968 |

All nine shard totals, context capacity and update groups reconcile. The selected store exceeds the scheduled stream by 13,053 FineWeb-EDU positions: the whole-root adjuster selection overshoots the exact packing quota. The ledger preserves original stored counts and derives scheduled counts by removing this tail from the FineWeb source, educational-reference parent, ODC-BY rights, and unverified bucket. This follows the source code and receipt; per-record replay of the private release was not repeated. An earlier 484.74M pool estimate remains unreconciled with the final 465,174,043-position admission stats.

## Curriculum (scheduled positions)

| Lane | Positions | Share |
|---|---:|---:|
| frontier_reasoning | 154,962,263 | 34.39% |
| general_edu | 104,186,557 | 23.12% |
| owned_formal_lean | 86,223,518 | 19.13% |
| general_sci | 29,330,803 | 6.51% |
| owned_games | 22,661,707 | 5.03% |
| titrated_synthetic | 21,279,743 | 4.72% |
| research_taste | 15,166,011 | 3.37% |
| general_math | 14,884,019 | 3.30% |
| native_research | 1,930,915 | 0.43% |

## Lean inventory and overlap

The historical DG-LEAN-01 structured train partition has 336,848 rows and 134,523,425 serialized Aleph tokens. The next-450M release includes 85,148,152 positions from 148,033 admitted formatted tactic-state documents (bundled by lineage) plus 1,075,366 raw source positions from 291 admitted local documents. These are different representations; subtraction cannot establish the unused structured-token remainder.

Keep DG-LEAN-02's 2,563,176 reported raw-source tokens and private module inventory as candidate-only. Include the entire next-450M release in the dedup index for later intake. Compare source revision and content hash, theorem lineage, elaborated statement and dependencies, and held-out ancestry. Review research-only raw source explicitly: the local Lean collector's path/size exclusions alone do not establish provenance. Preserve original holdouts; BPD-LG-02 already belongs to the Foundry family. No new Lean tokens credited here.

## Handoff

Last observed durable checkpoint: step 1179, 308,666,624 positions. Nominal stage-400M target: 400,000,000 positions at step 1528. Completing that target and the nine released shards gives 850,625,536 cumulative positions, leaving 149,374,464 nominal positions to one billion. The release's 1,719 update groups are additional to the actual terminal checkpoint. Do not add the earlier 100M stage a second time.

Step multiplied by 262,144 does not match the observed checkpoint position or nominal terminal position. Use actual terminal manifest and stream cursor in the handoff receipt, preserve weights, master parameters, optimizer, RNG and absolute LR clock, and reconcile nominal shard starts against the actual counter before training. If the counter differs, use the qualified handoff/re-index procedure with fresh hash/replay evidence. Never silently skip or repeat a shard.

## Evidence

- [Pinned HF release](https://huggingface.co/datasets/AlephFunk/aleph-next-450m-v1/tree/a3c60045148375be9bc386f1a61e5a823bef5f1b)
- [Original release receipt](https://github.com/MoralityLabAI/DataGoblin/blob/e8d395f3051eabd4a340ad1d54d39e08856310bd/training/data/aleph_next_450m_release_receipt.json)
- [Lean admission audit](https://github.com/MoralityLabAI/DataGoblin/blob/57d8c9901f917be469cb49073b37e3336936634b/reports/dg_lean_foundry_01/DG_LEAN_02_ADMISSION_AUDIT.md)

Status: release receipt GO; aggregate accounting passes; no independent HF byte replay or terminal checkpoint verification in this audit. New Lean admission remains on hold. No changes to the immutable release or live run.
