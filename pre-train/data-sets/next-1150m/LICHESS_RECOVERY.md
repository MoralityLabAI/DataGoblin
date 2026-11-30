# Lichess schema recovery

The original pinned Parquet worker failed on a missing GameId column. Read the actual Parquet schema, allow supported game-ID or game-URL aliases, require a canonical eight-character Lichess game ID, and hold invalid or conflicting identities. All puzzle selection, legality and forced mate checks remain. Byte-exact splitting preserves the compressed index digest when necessary. Replay reassembles parts and verifies the original digest. The successful HOL payload is untouched. No failed scan tokens are counted.
