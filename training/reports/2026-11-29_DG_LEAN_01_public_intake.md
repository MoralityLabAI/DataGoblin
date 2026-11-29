# DG-LEAN-01 — public intake, 2026-11-29

Scope: pinned public-source snapshot, 19 repositories. The restricted corpus is managed separately. This report contains public-source aggregate statistics only.

- 1,262 tracked Lean paths (17,139,932 bytes).
- 1,072 selected Lean paths materialized and checked against Git blob identities (7,233,278 bytes); 1,069 distinct blobs.
- 190 excluded transport paths.
- 6,777 lexical theorem/lemma candidates; 6,620 lexical statement roots; 6,410 lexical dependency edges. These are lexical, not elaborated semantic identities.
- Public-source transport: https://github.com/MoralityLabAI/DataGoblin/actions/runs/46267609536 (successful, zero transfer errors).

| Repository | Selected Lean files | Lexical declarations |
|---|---:|---:|
| MathCan | 221 | 1549 |
| EvalMath | 32 | 1060 |
| LoopedTransformers | 29 | 265 |
| BPD | 20 | 116 |
| HybridTRMLDT | 11 | 33 |
| Compactification-Theory | 12 | 36 |
| tensor-lab | 7 | 53 |
| OntologicalProofs | 403 | 1809 |
| neoplatonic-lean | 21 | 146 |
| leanp2p | 185 | 706 |
| btc-verified | 63 | 232 |
| TradeLayer-Rust | 17 | 337 |
| bitcoin-rs | 16 | 76 |
| beyond-bayes | 10 | 59 |
| bitcoin-liquidity-formal | 7 | 24 |
| UTXO-Ref | 7 | 221 |
| BitAgent | 7 | 16 |
| SystemicRiskBench | 3 | 31 |
| cryptanalytic-discovery-lab | 1 | 8 |

## Evidence and split boundaries

BPD-LG-02 original audited artifact: https://github.com/MoralityLabAI/EvalMath/actions/runs/43705790859 ; 384 individually audited cases. Train pilot: 256 cases (128 positive proofs, 128 closed refutations), 64 train structural roots. Exclude 128 dev/test cases and their 32 roots. Current BPD-LG-01-v2 directory is a different lineage; do not transfer the old receipt.

LoopedTransformers LR01: https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46113734260 ; 1,280 traces independently replayed in Python; 768 train cases retained as review candidates, 512 reserved cases excluded. No new Lean replay.

192 ontology declarations matched prior exact-commit receipts, subject to corpus admission review.

## Admission

Lexical extraction is not a kernel audit. Fresh Lean replay, elaborated dependency and statement normalization, rights review, cross-corpus leakage audit and exact frozen-tokenizer accounting remain outstanding. The tokenizer is SmolLM2 with required SHA256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c. Tokenizer retrieval run: https://github.com/MoralityLabAI/DataGoblin/actions/runs/46267968367. No 20M token or final training-readiness claim.

No private source or derived private corpus rows are committed here. CPU intake only.
