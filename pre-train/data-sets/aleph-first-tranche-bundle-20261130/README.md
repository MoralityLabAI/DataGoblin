# Aleph first-tranche source bundle

This folder preserves the exact verified GitHub Actions archive (artifact 15349204417, run 46359998732) as eight regular Git blobs, each at most 20 MiB. It contains the twelve immutable public-source indexes, their qualification receipts, and the original 4.997M-token generated procedural payload. It indexes 888,518,277 candidate tokens. External dataset text and repository source bytes are retrieved from the original pinned sources during replay.

No GitHub Actions artifact download, Git LFS, or HF token is required to reconstruct this archive from the repository.

From the repository root:

```sh
python pre-train/data-sets/aleph-first-tranche-bundle-20261130/restore_bundle.py --out aleph-first-tranche.zip --extract aleph-source-indexes
```

The script verifies every shard's SHA-256, then the exact original ZIP SHA-256 before extraction. Both output paths must be new. See `SHARDS.json` for ordered part checksums and `source-pin.json` for the upstream archive pin.

After extraction, follow `pre-train/data-sets/next-1150m/FIRST_TRANCHE_HANDOFF.md` (the indexes directory is already present; skip the fetch step). Source approval and the private historical-corpus dedup gate remain mandatory. No new positions have been admitted. This folder contains source manifests and generated candidate data, not production packed shards.
