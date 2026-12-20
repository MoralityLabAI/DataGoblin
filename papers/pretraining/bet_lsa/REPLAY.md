# Replaying the Bet comparison

Run from the DataGoblin root in a fresh Python environment. The CPU replay used CPython 3.12.16, tokenizers 0.22.2 and NumPy 2.3.5. The latter reproduces the original summary and audit here. The upstream timing study used NumPy 2.5.4. The two vocabulary files are public. No checkpoint or evaluation split is required.

## Obtain pinned inputs

Keep the temporary checkout and tokenizer files outside the worktree. The script checks the external source and input digests before loading the proposer. Use a clean checkout of the specified commit.

```bash
set -eu
python -m pip install 'tokenizers==0.22.2' 'numpy==2.3.5'
work=$(mktemp -d)
git init -q "$work/tgr"
git -C "$work/tgr" fetch --depth 1 https://github.com/patrickdugan/TranscendgramReals.git c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab
git -C "$work/tgr" checkout -q --detach FETCH_HEAD
source_dir="$work/tgr/research/certified_token_readout/readout05"
curl -fsSL https://huggingface.co/Qwen/Qwen3-1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer.json -o "$work/qwen.json"
curl -fsSL https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/tokenizer.json -o "$work/smol.json"
```

## Run offline

```bash
(
  cd "$source_dir"
  sha256sum -c receipts/SHA256SUMS
  python summarize.py
  python audit.py
)
python papers/pretraining/bet_lsa/replay.py --readout05 "$source_dir" \
  --qwen "$work/qwen.json" --smol "$work/smol.json" > "$work/replay.json"
echo "e59295fef8b7ed3ab9828888b77652cb1226dae72896180d24a6438d37041f9a  $work/replay.json" | sha256sum -c -
python - "$work/replay.json" <<'PY'
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d["paired_rows_checked"], d["order_witness"])
for name, v in d["totals"].items():
    print(name, v["tokens"], v["calls"], v["positions"])
PY
```

Linux with LF line endings gives the digest above. The output includes all 704 prompt, tokenizer and policy combinations across the observed and canonical strings. The ideal strings reuse the same 12 source tables. The proposal policy sees the output budget and committed prefix. It receives no future text. The target sequences are fixed externally. The upstream scorer checks the recorded BF16 digests. Recomputing the logits would require inference.

The `transfer` policy uses the original short suffix fallback. `gate` uses transfer on detected tables and first-match lookup elsewhere. `hybrid1` through `hybrid7` retain up to seven template guesses and use first-match lookup capped at the specified number of tokens when the plan is empty. `positions` counts output vectors including the first prefill decision, with no charge for other input tokens. The `order_witness` responses are synthetic.

## Recalculate the November seed comparison

```bash
git fetch --depth 1 https://github.com/MoralityLabAI/DataGoblin.git 6c7d16bfbdee53329197319ff4cf9ee7d6222665
git show 6c7d16bfbdee53329197319ff4cf9ee7d6222665:training/aleph_next/CONFIRM14_DECISION.json > "$work/decision.json"
python - "$work/decision.json" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))["observed"]
for key, task in data["checked_gain_by_seed"].items():
    gain = data["relative_text_gain_by_seed"][key]
    print(key, round(100 * gain, 3), round(100 * task, 3))
    assert gain * task < 0
PY
```

## Local validation

With the repository development and RLT pilot dependencies, run `python -m pytest` and `ruff check .`. On the tested checkout, 1,037 tests passed, 36 skipped, and 47 subtests passed. Pytest emitted one AnyIO deprecation warning. Ruff passed. The four new tests exercise rejection, progress and the separation of draft limits, along with input validation. The full replay also confirmed all 200 paired receipt rows. No hosted execution, model training or speed test is required for these checks.
