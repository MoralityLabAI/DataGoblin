# DG-LEAN-02 — admission gate status, 2026-11-29

## Evidence recovered
- Frozen tokenizer artifact: run 46267968367 / artifact 15313471026; artifact SHA-256 7fa748bb7caa735574666dddafe5a4fccc437049239e60a064645c11a05115a0. Tokenizer SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c. Loaded locally from hash-matched wheel, vocabulary 49,152.
- Public source snapshot: [DG-LEAN-01 intake](https://github.com/MoralityLabAI/DataGoblin/blob/6efe0c9d2639095eac48dff87b9d95f8dbb83bbc/training/reports/2026-11-29_DG_LEAN_01_public_intake.md).
- Structured Foundry manifest and report: pinned at d0176dee1a453d15b34229e286ea4c432ad66fe4. Historical train partition: 336,848 rows, 134,523,425 serialized Aleph tokens. Total all partitions: 396,896 examples, 170,057,694 tokens, 70,857 roots. Original splits preserved. These are historical inventory quantities; incremental admission and loss-bearing token accounting remain separate.

## BPD-LG-02 independent receipt join
Source artifact [EvalMath run 43705790859](https://github.com/MoralityLabAI/EvalMath/actions/runs/43705790859), artifact 14157703091, SHA-256 80655c9110952dad3b95c738a205eac84fcbcafcda992f8b619b73fe52734e77.
All 12 original manifest file hashes and all six kernel receipt source hashes matched locally. Original kernel receipt: Lean 4.19.0, 384 axiom-free declarations. No fresh local kernel execution.

| Split | Rows | Structural roots | Raw Lean file tokens | Public JSONL stream tokens |
|---|---:|---:|---:|---:|
| train | 256 | 64 | 210072 | 197127 |
| dev | 64 | 16 | 49693 | 46792 |
| test | 64 | 16 | 56404 | 52631 |

Zero intersections between splits for root group, alpha hash, or case ID. Raw files and public JSONL are alternative representations; do not sum. Exclude all 128 held-out rows. The BPD-LG-02 family is already represented in the structured corpus; keep a single admitted representation unless deliberately weighted. The train-only candidate is not incremental token credit.

## Rights review
Pinned root LICENSE was retrieved for EvalMath (Apache-2.0, blob b09cd7856d58590578ee1a4f3ad45d1310a97f87) and BPD (MIT, blob 033651d50129ac10555cc752fd7f1a197ed35393). The root LICENSE lookups for MathCan, LoopedTransformers, Compactification-Theory, OntologicalProofs returned 404; alternate and nested licenses and ownership review required. License text is candidate evidence; review embedded third-party source and provenance before admitting records.

## Hosted audit
[Workflow commit 7193adf6](https://github.com/MoralityLabAI/DataGoblin/commit/7193adf6edbc5e5ee2ee83c20be372eebb5acc12) adds pinned public source retrieval, exact per-file tokenizer counting and global blob deduplication, license inventory, and independent default Lake build pilots for MathCan and OntologicalProofs. Workflow result not yet verified. A successful default build covers only the selected default targets, and is not an axiom/declaration audit. Only public-source hashes, aggregate receipts and build logs are exported by this workflow. No private source or restricted rows are included here.

## Admission gate
Keep historical evaluation splits, teacher/Fable research-only custody, giant certificates and unresolved raw sources quarantined. Require exact source and receipt identity; compare elaborated type/axiom and dependency evidence; group by lineage and normalized statement before deciding train/eval; audit against actual consumed-batch per-record hashes/lineages/normalized statements for every prior Aleph batch through step 1179. A planned source manifest, weights checkpoint, or package digest alone cannot establish non-overlap. Prior consumed-batch fingerprints were not available in this session. Semantic deduplication and rights review remain incomplete. Incremental training-ready token count: unknown; newly admitted tokens: 0. No paid inference, GPU or TPU used.
