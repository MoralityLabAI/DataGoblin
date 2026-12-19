# ResearchTaste public corpus curation: second executed pass (2026-11-29)

Status: discovery and review-priority metadata; training_ready=false; new admitted tokens=0.

## Distill
Seven complete static article bodies retrieved from pinned Git blobs, two externally loaded bodies excluded.
76 sections, 383 substantive paragraphs, 26,442 words. S 27 sections/10,008 words; A 32/11,989; B 13/4,186; C 4/259. Section labels reflect inspection of headings and representative text, not independent calibration. Exact source character spans in distill_section_annotations.json. Retain context and citation information; check component rights separately.

## FLoRA
Read the complete public repository working snapshot at f5a9e366994fa90aa1c73eff48f0813ecf4eb7c0, blob 2c08087605de40c08809c31ac468e7662c9d38da. This is the 29 November working snapshot, not the older Zenodo release.
3,022 publication pairs (2,793 replication, 229 reproduction); 2,247 publication/text-linked components; largest component 428. Scored 8,691 populated evidence fields; 3,526 exact duplicate fields removed. Row grades 309 S, 730 A, 1,042 B, 941 C. Initial priority queue 909 unique fields, 170,203 words. Postscreen quarantine removes 26 priority fields (5,359 words) with explicit rights notices or coding-note/rating flags; 883 fields, 164,844 words across 801 pairs remain prioritized for review. All lower-ranked records remain available for review. No admission granted. The 12-field qualitative audit found valuable missed methods in B/C tiers; no hard pruning by lexical score. Outcomes are attributed retrospective evidence, not independent truth or prospective inputs. Publication-level and field-level rights are distinct.

Files:
- distill_section_annotations.json
- flora_snapshot_annotations.json
- flora_postscreen_audit.json
- curate_flora.cjs (same screening function executed against real source data; synthetic CSV fixture checked quoted multiline fields, DOI linkage, exact duplication and high-priority evidence retention).

Hugging Face bulk payloads remain inaccessible from this execution environment. No Aleph tokenizer count, consumed-corpus comparison, new accepted-token release or training. No Colab, paid inference, or training operations.
