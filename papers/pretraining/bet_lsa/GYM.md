# Bet 10M tournament

Use [tournament.json](tournament.json) as a template in a private working directory. Two packages × four schedules × two seeds means 16 independent fits or 160M input positions. The three benches produce 48 comparisons. To screen data cheaply, start with just `direct` and keep both seeds. Use a new output directory when expanding the bracket.

## Run from the repository root

Use Python 3.12 with the repo installed editable. The CPU check used torch 2.9.1 and tokenizers 0.22.2. Supply a compatible torch build for your accelerator. The gym starts with random weights and works offline.

```bash
export PYTHONPATH="$PWD/src"
python -m datagoblin.bet_gym demo --out /tmp/bet-smoke
cat /tmp/bet-smoke/matrix.csv
```

The demo uses 96 bytes per package and width 16. It tests execution only. GDK's research_loop recipe `bet_10m_fixture` runs just the fixture preflight without torch. For the real run, set WORK to the directory with the edited template and data. The example uses the 5080 operator wrapper.

```bash
WORK=/private/bet
unzip -p "$WORK/Aleph-10M-replacement-v2.zip" general/tokenizer.json > "$WORK/tokenizer.json"
python -m datagoblin.bet_gym check --config "$WORK/tournament.json" --device cuda --out "$WORK/run"
cat "$WORK/run/plan.json"
vramorama run --vram 14500M --owner bet10m -- python -m datagoblin.bet_gym train \
  --config "$WORK/tournament.json" --device cuda --out "$WORK/run"
```

Check local authorization for each dataset before training. The [v2 evidence archive](https://github.com/MoralityLabAI/DataGoblin/tree/c303cae49c0509909da3278b94cae8188ba7b576/assets/evidence) carries a research-only admission record. Its preflight matched 10,000,000 positions and 4,825,552 targets for SHA256 `0aed683e73ad8b6f9039e4a787ed0e8a1628a2a8564886544d893cd22f0dcc96`. The importer takes each lane's first_checkpoint prefix, splits rows at 2048 pack boundaries, masks the first position there and checks per-lane replay totals. It shuffles isolated fragments for the proxy. Original production update order differs.

## Prepare packages and held-out panels

Paths resolve relative to the config. ZIP packages use the v2 layout. JSONL supports a common local SmolLM2 tokenizer pinned by hash, or UTF-8 bytes if you omit tokenizer for an all-JSONL run. Each package must hit 10,000,000 positions exactly, including prompt positions. The gym rejects a short or long stream. To measure a JSONL row, add the two lengths returned by applying the encoder from `encode_for` separately to prompt and answer. No separator or EOS is added. Include any desired delimiter explicitly. Only answer tokens receive supervision. Both fields must be nonempty and their combined length at most 2048.

```jsonl
{"root":"src-014","split":"train","prompt":"2+3=","answer":"5"}
```

Each named benchmark uses the same JSONL fields with optional pair IDs. For example, these two lines form one order probe.

```jsonl
{"root":"held-072","split":"eval","pair":"a","prompt":"L=A R=B. Return LR:","answer":"AB"}
{"root":"held-072","split":"eval","pair":"a","prompt":"L=A R=B. Return RL:","answer":"BA"}
```

Use the same source ID across all variants and packages. Checks catch shared train/eval roots and identical complete token sequences. Run semantic and substring decontamination upstream. Give each pair exactly two different prompts with different answers. For edit, change one value while keeping the instruction fixed. In general, use unpaired held-out continuations. Keep the panels fixed. Supply your own private panels for real comparisons.

## Executable Loop Schedule Algebra

In the [LSA convention](README.md), A = (S, Φ, w, ρ, g, σ, π). S holds the residual stream and optionally P's output. Φ owns 14 distinct blocks with widths in the word denoting block counts. Each repeated letter shares its parameters. All paths backpropagate through every visit, σ scores terminal masked CE with a tied embedding head, and π isolates documents with causal attention. The read rule ρ normally passes the current state unchanged.

| Design | Word w | Visits | Test |
|---|---|---:|---|
| direct | P₁(A₅B₅)²Y₂D₁ | 24 | Aleph ordering control |
| grouped | P₁A₅²B₅²Y₂D₁ | 24 | Does alternating the two banks help at equal visits? |
| reread | P₁(A₅B₅)²Y₂D₁ | 24 | Before the second A, mix 7/8 current state with 1/8 prelude output |
| coda | P₁(A₅B₅)²Y₂²D₁ | 26 | Is a second answer pass worth two extra visits? |

The SmolLM2 proxy has 56,669,312 parameters, width 448, seven heads, learned absolute positions, pre-LN and GELU. AdamW uses a fixed 0.0003 rate and clips at 1. CUDA uses BF16 autocast during training. Whole fragments fill updates to at least 8192 positions with a short tail merged back. Microbatches hold at most 2048 padded positions. CE averages over active labels per update. Fragments without labels count toward the input budget and contribute zero gradient. Compare target counts and wall time before attributing gains to the data. This pilot leaves production Muon, READOUT-05 proposal speed and matched-FLOP claims for separate experiments.

## Read the matrix

The first package and first design define the joint reference for each seed and bench. Deltas subtract the reference. Package deltas hold design fixed, while design deltas hold package fixed. Prefer lower answer nats per UTF-8 byte. Inspect exact accuracy and both-members-correct paired accuracy separately. A blank paired cell means no pairs. Exact requires the greedy answer through the supplied length. It does not test stopping. Flag lower loss with worse paired accuracy for inspection. Compare the design effect across packages to spot interactions and check its sign across seeds.

Each cell receipt includes training seconds, peak training allocation, maximum pre-clip gradient norm and scores. Run one writer per directory. Repeat the same command after interruption to reuse finished cells and restart the incomplete fit. Changed plans fail closed. Keep receipts private and trusted locally. No checkpoint or automatic promotion is produced.
