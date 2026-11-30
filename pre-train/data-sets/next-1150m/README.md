# Aleph next 1.15B: Taiwan campaign

Status: implementation and metadata; no new corpus payload admitted. No live training change, paid teacher calls, or public corpus upload.

## First three shards

The first 150,208,512 scheduled positions are split into three identical 50,069,504-position shards, each 191 full update groups. Per-shard targets: 15M code, 20,069,504 general anchors, 6M frontier reasoning, 0.5M MeTTa, 4M research taste, 3M formal math, 1M games/synthetic, 0.5M native research. Remaining shards use the revised campaign totals, with the first three kept byte-for-byte identical in their schedule entries. These are admission targets, not measured source yields.

All 49 specialized repository tree pins are now present (RecurrentGemma resolved from the current HEAD tree); all 28 MeTTa discovery commit pins are present, with a separate OOD reservation. MeTTa's 693 MB deduplicated discovery inventory includes 649 MB bulk/generated material; the 14.24 MB small, permissively licensed metadata subset still needs file-level review. The revised 20M target is conditional; no bulk or unknown-license rows may silently fill it. Historical/current-run MeTTa exposure must be confirmed from actual terminal and stream receipts.

## Rebalanced continuation

The 90M reclaimed MeTTa positions are allocated to 40M additional frontier reasoning (checked-source target), 30M additional verified game/procedural traces and 20M learning-theory research material. These source-composition targets remain conditional until source review and verified yields are available. OpenThoughts3 traces are unverified unless independent correctness evidence exists. The first three shards, all update groups, and nominal terminal position remain unchanged. See `curriculum-rebalance-receipt.json` for per-shard changes and the prior-custody boundary.

## Code and receipts

- campaign.json: exact 23-shard targets and schedule; no release-ready flag.
- custody-pins.json: historical 100M/400M train and dev digests, all nine 450M member/index/admission/replay digests, pilot hash.
- code-repos-20261129.json and metta-pinned-sources.json: source discovery registries, not admitted data.
- verify_custody.py: authenticate on the corpus host, find historical HF revisions matching pinned digests, download and verify all row shards, and bind sealed eval panels.
- build_custody_index.py: rebuild full SHA-256, root, exact-key and sampled-window indices from actual verified train/eval bytes.
- collect_candidates.py: deterministic, checksum-sealed Git and HF candidate parts from explicit source review manifests. No downloaded code execution. Task-specific adapters for Fable, Lean, MeTTa graph data, games and verified synthetic data must preserve source roots and verification receipts.
- intake.py: disk-backed SQLite admission, cross-lane/root/duplicate checks, per-repository code cap, deterministic whole-root selection, exact quota packing through the pinned primitives, local full replay and atomic shard promotion. Fail closed on shortfall.
- publish_shard.py: optional private-only immutable HF publishing and readback verification; does not start training.
- run_first3.py: resumable local orchestration for verified custody, admission and first three shard builds.
- tests/unit/test_next1150m_intake.py: synthetic control-plane tests; real-data replay requires host access.

## Run on authenticated corpus host

Use Python 3.10+ with numpy, tokenizers==0.22.2, pyarrow, huggingface_hub and datasets. Use the existing HF cached authentication or environment token. Do not copy credentials into Git.

Use a separate work directory. Obtain the historical full runner checkout at commit 63e79f3b877ec9368db0b312f17ea38a92cfe34e: its packing.py and stream.py SHA-256 digests were independently checked against the 450M freeze. The release-only branch does not contain the full runner. Keep the exact SmolLM2 tokenizer.json (digest in campaign.json).

The work directory expects reviewed candidate parts at candidates/<lane>/<slug>/part-NNNN.jsonl plus a .jsonl.done receipt containing sha256. Candidate records must identify doc_id, canonical root, family, lane, parent_lane, verification, source_uri, source_revision, source_path, source_sha256, rights, rights_status=cleared, review_receipt_sha256, custody=train, text. Rights review and semantic lineage/benchmark screening must be performed before creating these records. The generic collector supports only approved path/blob pairs for Git, or reviewed source-wide train text streams for general/research lanes; it cannot automatically verify legal rights or proofs. Keep source review receipts local. Do not reuse historical 450M collectors unchanged (their paths and lane lists are hard-coded).

Use a sealed-eval manifest with schema aleph.next1150m.sealed-eval.v1 and nonempty panels array. Each panel includes panel_id, split (dev/test/ood), relative path to local tokenized JSONL, and SHA-256. Rows must contain token_ids and preserve root/lineage. The full historical dev panels are already separately included by the verifier. Keep sealed panels private.

Run (replace local paths):
```sh
python run_first3.py --work /data/aleph-next1150m \
  --pilot /data/Aleph-10M-replacement-v2.zip \
  --sealed-eval-manifest /data/sealed-panels/manifest.json \
  --primitives /data/dg-pinned-runner --tokenizer /data/tokenizer.json
```

Run collect_candidates.py --help for explicit review-manifest input. For custom adapters, write reviewed candidate parts using the PartWriter class. The orchestrator runs admission against ready parts and stops with a lane-specific HOLD if any shard lacks admitted positions. Additional completed parts can be added and the same command rerun. The admission DB is bound to the exact campaign and prior index, preventing silent quota changes. For more than three shards, explicitly set --through.

Once a local shard has a successful full replay, publish explicitly:
```sh
python publish_shard.py --work /data/aleph-next1150m --repo AlephFunk/aleph-next-1150m-v1 --shard 1
```
A successful readback yields a data-ready receipt. It still requires an actual terminal checkpoint manifest and cursor (model weights, FP32 master weights, AdamW state, RNG, absolute LR, stream counters); do not resume from stale step 1179, reset AdamW/LR, or modify the live job. Nominal stage starts are bookkeeping. Re-index only through qualified procedure if the actual terminal cursor differs. Keep durable checkpoints and evaluation receipts at each shard boundary.

## Qualification boundary

The registry recovery, source-pinned primitives, schedule arithmetic and implementation are committed. The private HF corpus and local pilot/eval/tokenizer bytes were unavailable in the authoring environment, so the collector, index, admission, full replay and publisher have not been executed on real data. Full Python/CI qualification and throughput measurement remain required. No new admitted positions or GO receipt is claimed. The campaign has a conditional 20M MeTTa target under curriculum-rebalance-receipt.json. The revised campaign digest requires a fresh admission work directory; never modify an old DB binding or live checkpoint. No paid teacher calls. Estimated historical training time for the full campaign is 63.3 active hours, excluding acquisition and interruptions.
