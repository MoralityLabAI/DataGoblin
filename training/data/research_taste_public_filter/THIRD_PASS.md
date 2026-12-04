# ResearchTaste public corpus curation: third executed pass

Date 2026-11-29. Candidate section priority annotations only; zero new admitted training tokens.

## Distill extension

Fetched and scanned six additional full static article bodies from pinned GitHub source blobs. 
- 99 sections; 464 substantive static prose blocks; 29,522 whitespace-counted words.
- S: 28 sections / 10,737 words; A: 47 / 14,759; B: 17 / 3,509; C: 7 / 517.
- S/A queue: 25,496 words. No exact normalized paragraph duplicates within these six files.
- Combined with the previous seven-article pass: 13 articles, 175 sections, 847 prose blocks, 55,964 words; 47,493 S/A words (before cross-pass dedup and admission).

Priority assignments reflect inspection of section headings, representative first/last paragraphs and content scans, not calibrated expert labels. Important examples include simple negative controls for visualization claims, distinct mechanisms for generation artifacts, empirical design decisions about graph representation, generalization of conditioning mechanisms, circuits and superposition, and controlled tests of judge reliability. All source claims remain attributed and may be speculative.

The v2 scanner excludes markup bodies for scripts, styles, SVG, iframe, figures, footnotes and preformatted code. A heading/paragraph boundary is terminated at the next recognized block start or matching closing tag; this prevents long accidentally swallowed heading bodies in malformed HTML. The extraction omits some mathematical, visual and embedded narrative material. The corpus retains a source span for each extracted block so future review can consult full original context.

## Artifacts
- distill_section_annotations_v2.json: source repository, commit, blob, article URL, source offsets, section priority/reason and counts for each block.
- extract_distill_v2.cjs: local offline materializer, requires explicit map from source repository name to local Git checkout. Verifies pinned raw Git blob SHA, section headings, paragraph spans, word counts and exact normalized dedup flags before writing candidate JSONL. It creates no training split or permission.

Usage from the repository:
```sh
node training/data/research_taste_public_filter/extract_distill_v2.cjs \
  training/data/research_taste_public_filter/distill_section_annotations_v2.json \
  /local/checkouts.json /local/distill_candidate_v2.jsonl
```
The checkout map is a JSON object keyed by exact source repo, with local Git checkout path values. Fetch source commits separately if they are not present.

Verification: the v2 scanner was executed on all six actual pinned source texts using the GitHub connector. Manifest arithmetic, monotonic nonoverlapping spans, paragraph counts and article-repository disjointness from v1 were checked after publication. The local Git-based CLI was authored but has not been executed in the container; it cannot retrieve source bytes from this sandbox. No tokenization, cross-corpus/semantic dedup, final component rights, attribution or evaluation custody clearance. Never treat word counts as unique Aleph tokens. All S/A and B/C blocks remain review candidates. No raw article payload committed.

Hugging Face bulk DNS remains blocked (rechecked). No paid inference, GPU, Colab or model training used.
