# STORYWORLD-4WAY-01 Reproducibility Bundle

Frozen-model, zero-quantization BF16 4-way evaluation of **DataGoblin / Aleph-A-1B** (`shard_31`, step `15,112`), **Basil-1B** (base), **Dory1.0-4B-BF16** (`codex-dory-bf16-ee517dd38`), and **Nanbeige4.3-3B** (base) on pinned `MoralityLabAI/GPTStoryworld@5cd0b480e9a01d07418cdf8cb3bedbc9d38ef906`.

See [REPORT.md](REPORT.md) for the complete scrubbed results, exact weight/tokenizer hashes, pairwise tables, equal-world macro scores, Native Play results, separate HG-02 synthetic simulator results, library eligibility audit, and `vramorama` compute leases.

## Files in This Directory

- `REPORT.md` — Full scrubbed evaluation report.
- `manifest.json` — Scrubbed experiment manifest (pins, hashes, hardware, session leases, completion counts).
- `frozen_grid_manifest.json` — Scrubbed frozen grid (encounter IDs, seeds, prompt/target hashes, control verdicts, 279-world library audit).
- `results_summary.json` — Scrubbed machine-readable aggregate metrics per lane, world, split, and pair.
- `authored_repair_table.csv` — Scrubbed per-encounter authored-repair outcomes (`240` runs across `20` equal-set worlds).
- `pairwise_table.csv` — Same-encounter pairwise win/loss/tie counts on strict exact semantic repair and structural validity.
- `native_play_table.csv` — Separate SweepWeave runtime interactive play outcomes (`16` runs across `4` registry worlds).
- `hg02_table.csv` — Separate HG-02 synthetic simulator outcomes (`24` episodes across `3` complete hidden-bit twin pairs).
- `SHA256SUMS.json` — SHA-256 digests of every committed file in this bundle.
- `storyworld_native_pin.py` — Pinned `GPTStoryworld@5cd0b480` connector, distinct-encounter generator, HG-02 twin-pair generator, and native scorer.
- `native_play.py` — Authored SweepWeave interactive play runtime (`SweepWeaveSession`).
- `freeze_grid.py` — Deterministic grid freezer, native control verifier, and 279-world library auditor.
- `model_backends.py` — Fail-closed SHA-256 verified sequential BF16 model backends (`datagoblin_aleph`, `basil`, `dory`, `nanbeige`) with thermal/RAM/deadline guards.
- `run_eval.py` — Sequential single-model leased evaluation runner with append-only resume (preserving failures/timeouts).
- `score_and_report.py` — Independent offline regrader, custody scrubber, and report generator.
- `test_storyworld_4way_01.py` — Offline deterministic test suite (no network, GPU, or private weights required).

## Offline Verification (No GPU / Network / Weights Needed)

```bash
python -m pytest research/storyworld/4way-01/test_storyworld_4way_01.py -v
ruff check research/storyworld/4way-01
```

## Full Replay (Requires Local Pinned Checkpoints & `GPTStoryworld@5cd0b480`)

1. Freeze the deterministic encounter grid & verify all native controls:
   ```bash
   python research/storyworld/4way-01/freeze_grid.py --gptstoryworld /path/to/GPTStoryworld
   ```
2. Run each model sequentially inside an approved `vramorama` lease (`--lane` in `smoke`, `registry`, `native_play`, `hg02`, `expansion_wave1`, `expansion_wave2`):
   ```bash
   vramorama run --vram 3000M --owner storyworld-4way-01 -- \
     python research/storyworld/4way-01/run_eval.py --model <model_id> --lane <lane> --resume
   ```
3. Independently regrade and regenerate all scrubbed artifacts:
   ```bash
   python research/storyworld/4way-01/score_and_report.py --gptsw-root /path/to/GPTStoryworld
   ```

## Custody Boundary

Private weights, raw prompts, raw model output traces, gold target plaintext, API/HF tokens, and local user paths are kept strictly outside Git.
