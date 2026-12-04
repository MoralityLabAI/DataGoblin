# Board-game candidate harvest

Read source-family-audit.json first. The largest source is original Lichess game transcripts. Avoid adding packed blocks or 365-character probe examples to the original corpus counts. The 100 MB individual-game release is reserved as a source probe holdout. All copies are candidate-only.

## Chess operator

After reviewing rights and verifying SHA256 pins, install python-chess, pyarrow and the existing frozen tokenizer dependencies. Run from this directory. Scan the whole probe set first, then the original archives with one shared SQLite ledger. Example:

```sh
python harvest_chess.py --source individual_100mb --input /data/lichess_100mb.parquet --ledger /data/chess.sqlite --output /data/chess-probe-holdout
python harvest_chess.py --source lichess_6gb --input /data/lichess_6gb.zip --ledger /data/chess.sqlite --output /data/chess-pilot --max-rows 100000 --max-tokens 2000000
```

The runner refuses a missing probe coverage flag. Keep separate output paths, review parse errors, and do not claim exact corpus-wide yield from first-N pilots. Local parser and exact tokenizer still require execution. A failed probe scan may need a parser repair and new ledger; don't bypass it.

## Othello operator

Verify train/test Parquet hashes in source-family-audit.json. Materialize only the tokens column into JSONL with one {"tokens":[...]} object per row, preserving row order; write a source attestation JSON containing dataset, revision, train_sha256, test_sha256. The JS runner takes the test JSONL first and requires full legal test coverage before writing candidates. It validates placement and forced pass rules, keeps test opening families out of train, strips other fields and reports exact duplicates. The input hashes are an operator attestation; verify conversion custody separately. Use Node 18+. The 60 source moves are not DG tokens.

No code here admits training positions. Verify source and upstream rights and global holdout/novelty before any admission. The synthetic and viewer-prefix Othello fixtures do not establish full-corpus validity.
