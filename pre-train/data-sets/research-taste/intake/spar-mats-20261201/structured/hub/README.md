# Codenames candidate-only harvest

Hub source: https://huggingface.co/datasets/mariiakoroliuk/codenames-AI/tree/982b61c249bbbb963c944acabcbf63c05bde4622/game_logs

The local operator must review dataset and upstream rights before obtaining a training copy. The README's prose declares Apache-2.0 but the metadata header was removed in the pinned revision. Nothing here approves training.

After permission review, download **the pinned source** into a materialized local directory using the Hugging Face client:
```bash
hf download mariiakoroliuk/codenames-AI --repo-type dataset --revision 982b61c249bbbb963c944acabcbf63c05bde4622 --include 'game_logs/*.txt' --local-dir /data/dg-codenames-pinned
node structured/hub/harvest_hub.mjs /data/dg-codenames-pinned /data/dg-codenames-candidates 982b61c249bbbb963c944acabcbf63c05bde4622
python count_candidates.py > /data/dg-spar-mats-pilot-count.json
```

Run from the spar-mats-20261201 intake directory. The Python counter covers committed pilot shards, not the separate Hub output. For exact tokenization of Hub candidates, use the same pinned tokenizer and count only each record's text, without special tokens; keep counts by provisional split. Before any admission, check actual rights, root-level global holdouts and existing corpus overlap. The JS runner requires Node 18+, reads one local file at a time, validates game logs, rejects duplicate initial boards against the committed GitHub baseline, and records a file SHA-256 ledger. Its provisional split uses sorted board words across color variants; global split is still pending. Neither runner claims admission.

The Hub runner has been implemented but not run against the Hub corpus in the connected runtime. The imported replay parser was tested against all 70 GitHub text-log games (69 complete validated, 1 incomplete hold).
