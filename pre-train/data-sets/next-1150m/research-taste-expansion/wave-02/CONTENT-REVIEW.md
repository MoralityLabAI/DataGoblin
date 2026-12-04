# Wave 02 content review

The full-byte [census](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46476958211) passed ten dedicated tests and scanned 86 documents from four MIT-root repositories. Artifact 15404932903 and its member hashes were independently verified. Frozen Aleph tokenizer: 482,055 raw and 317,730 scrubbed tokens, 79 survivors, no normalized-exact matches against the original v4 public population, 19 within-wave semantic review edges. Cross-wave semantic similarity and historical training/eval overlap are still unmeasured.

A second routing pass found 34 translated documents with 224,090 scrubbed tokens. Preserve these as shared document-family hints, not independent ideas; translation equivalence requires review. Prompt contracts, e2e material, packaging, setup and generated claims remain separately held. Seven general method candidates contain 21,404 tokens and six domain skill candidates contain 3,624 tokens. These are review queues, not approved payload.

Reproduce the checksum-verified eight-shard metadata archive using:
```sh
python wave02_review.py --artifact /private/github-actions-artifact-15404932903.zip --out /private/dg-taste-wave02-review.zip
```
The builder was executed against the downloaded artifact, checked unique identities and token conservation, and read back the output. The result has no original source text. See content-review-receipt.json and full-document-review.jsonl. Three full-document reviews supply source-specific methodological notes. Root licenses are evidence only; no new admission is claimed.
