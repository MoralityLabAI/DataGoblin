# DG-EVAL-01 · Paired post-training selection

[Results](RESULTS.md) · [Analysis plan](PROTOCOL.md) · [Intervention](INTERVENTION.md) ·
[Historical receipts](evidence/archive.json) · [Token accounting](evidence/decomp.json) ·
[Matched report, crosses and confirmation](evidence/study.json)

**GRADER_REVIEW_REQUIRED** for the overnight comparison. No production writes.
This release separates the original TPU receipt, a new CUDA replay on the dev
prefix, a previously completed alternative-reader replay and a prospective dev
suffix. Only the study-specific replay needs a checkpoint.

## Run a paired audit

From the repository root with Python 3.10+ and NumPy installed, set
`PYTHONPATH=src`. The offline GDK recipe `dg_paired_eval` accepts two
file parameters, `contract` and `observations`. Use `research_loop` and
pass local file paths or earlier run references. It has no lane metric.
The equivalent read-only command is

```sh
python -m datagoblin.hillclimb.paired --plan PLAN.json --records RECORDS.json --out NEW_REPORT
```

The command writes `paired.json` exclusively. The report contains aggregate
rates, token-weighted losses, paired transition tables, cluster intervals,
cost and Pareto membership. It contains no example IDs or text. Keep the
inputs private. See the executable [fixture and tests](../../../../tests/unit/test_paired_eval.py).

* Plan v1 requires integer `version` 1, `split` (dev, historical or
  confirmation), `incumbent`, and `checkpoints` mapping opaque arm aliases to
  distinct SHA-256 pins. Identify an adapter together with the locked base.
  Pin `dataset`, `tokenizer`, `mask`, `retrieval`, `decoding`, `grader`,
  `reader` and `retention` with lowercase 64-digit hashes. Include versioned
  prompts, limits, evaluation seed commitments and preprocessing in those
  pins. The `questions` and `controls` arrays contain one object with
  `id` and `cluster` strings per trial. Use distinct trial IDs and a shared
  source cluster for related questions or repeats. Fix repetition counts
  in advance. The two rosters and their source families must be disjoint.
* Records are keyed by the exact arm aliases. Each value contains `checkpoint`,
  `grader`, `plan` (canonical plan digest), `review` (boolean unresolved
  adjudication or review requirement), `questions` and `controls`. Every row
  contains `id` and boolean `pass`. Cover every ID once. Keep abstentions,
  timeouts and tool failures in the denominator.
* Question rows also need nonnegative `cost` in one declared unit, integer
  `generated`, booleans `hit` and `sufficient`, and a nonempty `loss` map.
  Each scored span maps to [token count, summed natural-log loss]. Omit
  unscored spans. Valid names are query, evidence, reasoning, format, answer,
  termination and other. Counts must agree per example. Optional `confidence`
  in [0,1] and `margin` in [−1,1] require complete coverage per reported arm.
  Use confidence available at generation time. Keep gold-based margins out
  of the confidence computation.
* `sha` in [paired.py](../../../../src/datagoblin/hillclimb/paired.py)
  hashes UTF-8 Python JSON with sorted keys, ASCII escaping, no whitespace
  and no nonfinite values. Array order matters for the commitment. Scoring
  aligns trials by ID. Duplicate keys, incomplete grids, changed masks and
  wrong contracts fail closed.

### Decision authority

The custodian freezes the plan before evaluation and independently validates
the environment-owned scores. Only a separate operator invocation can pass
`--verified-pins LOCK.json`, containing the custodian's original `plan`
digest and the verified `observations` digest. Keep this file outside
proposer control. A self-produced lock carries no authority. Hashes check
identity and do not authenticate the custodian. The GDK recipe exposes no
lock parameter. Even an operator report never changes a ledger or deploys.

1. A different grader or an outstanding review yields
   **GRADER_REVIEW_REQUIRED**. Preserve the first receipt. A new grader
   starts a separately labeled series with both arms rescored.
2. A verified, preselected two-arm confirmation requires ≥20 clusters on each
   endpoint. A gain of ≥5 pp, positive lower bound, ≥5 discordant task clusters
   and retention lower bound ≥−2 pp yields **PROMOTE**.
3. On that same eligible comparison a task upper bound below zero or retention
   upper bound below −2 pp yields **RETAIN_INCUMBENT**.
4. Other comparisons yield **INCONCLUSIVE**. No promotion follows from
   calibration, loss or frontier membership alone. The frontier maximizes
   task success and unrelated retention and minimizes mean inference cost.
   Equal points survive. These thresholds are study choices, fixed in code.

The ratio bootstrap draws whole sources with replacement 10,000 times.
Each draw divides total paired change by total trials or scored tokens.
A span uses sources where it was scored. Intervals use 2.5 and 97.5 percentiles
and are undefined with one cluster. They omit training-seed and selection
uncertainty. Small-cluster and zero-flip intervals require particular caution.

## Reproduce the accounting

```sh
python training/posttraining/gyms/dg_eval01/verify.py
python -m pytest tests/unit/test_paired_eval.py
```

The [bundle](evidence/dg-eval-01.tar.gz) carries a SHA-256 manifest and
[source archive digest](evidence/dg-eval-01.tar.gz.sha256). Use the extracted
root as the working directory. The standard-library verifier checks the
published arithmetic. The fixture tests exercise the actual selection command.
Recomputing the observations requires the private, pinned artifacts. No sealed
prompts, IDs, seeds, response text, adapters or model weights are distributed.

### Operator replay

The original DG-DR-01 URL had an unresolved ref containing `cdba6eb`.
The verified [base](https://github.com/MoralityLabAI/DataGoblin/tree/d0878d554b01d17cdba8eb3886e6697a8365254b)
contains `cdba8eb`. All 12 DG-DR-01 cells and six source files verified.
[GODEL-01](https://github.com/MoralityLabAI/DataGoblin/tree/c5a826195c194f03884d94352fea1ca81edbe266/research/godel01)
matches the base directory and passed its 64-target self-test. Both are
methodological references. Neither generated the overnight data.

The [archive](evidence/archive.json) pins the HF base revision, locally
assembled BF16 file, three adapters, four dataset revisions, tokenizer,
grader source, retrieval builder, split files and private ID commitments.
The local mid-adapter digest includes a final digit omitted in the handoff.
The original job tar's dev splits, tokenizer and evaluation source matched.
The TPU receipt did not record a digest of the assembled base bytes.
Step 14, 32 and 58 used the same base, AdamW at 0.00015, special embedding
rate ×4, gradient accumulation 8, sequence length 2,048. The historical TPU
used torch 2.14.1 with torch_tpu 0.2.0. The replay used torch 2.11.0+cu128,
Transformers 4.46.3, tokenizers 0.20.3 and safetensors 0.8.0.

* Rank pages by BM25 (k1 1.2, b .75, title repeated six times plus first
  1,000 content characters), take three, choose the section maximizing
  question overlap with log term frequency on the first 2,000 characters,
  then take up to 360 characters around its best sentence. Train only
  substitutes a gold passage on misses. Dev uses fixed logged prompts.
* ChatML headers, system/user/tool text, padding and trailing newlines are
  masked. Score assistant bodies and their end tokens, shift by one. Wiki
  labels are cited notes. SmolData labels include serialized bash commands.
  The span classifier uses token offsets, command payloads, literal reference
  matches, punctuation and template markers. The prose category is a proxy.
  A literal match may be incidental. SmolData answer coverage is 33/40.
* Greedy writer and reader use 1,024/512 buckets, keep the last 864/480
  prompt tokens, generate at most 160/32, stop on 0 or 2, batch up to 12.
  The grader lowercases and collapses whitespace then checks containment.
  A citation matches any exact gold section ID with the answer in the gold
  passage. This cannot establish that the generated claim is supported.
* The archived Dory-1.0-4B NPU replay capped notes at 1,400 characters,
  used temperature zero and 32 tokens, stripped reasoning and kept the
  first line. It allowed reverse containment of three or more characters.
  The Dory model binary was not pinned in the receipt. Use completed
  observations only. The gold-excerpt control is an oracle, never selectable.

On a machine with the reviewed operator files set `G` to this gym directory,
`R` to the overnight root, `B` to the native BF16 file and `T` to its
sibling npu_tokenizer_chatml/tokenizer.json. Put all scratch directories
under a private ignored `runs/` path. The CLI uses local files only.
Run real inference inside the installed vramorama lease plus a hard RAM cap.
The two inference commands below are the inner commands for that wrapper.
Use a new output directory per protocol and resume only your own verified
partial run. The second invocation assumes the sibling frozen ARC panel.

```sh
python "$G/archive.py" "$R" archive.json
python "$G/redecode.py" "$R" "$B" dev
python "$G/loss.py" "$R" dev "$T" decomp.json
python "$G/audit.py" "$R" dev blind
python "$G/redecode.py" "$R" "$B" suffix --repair dev
python "$G/study.py" "$R" "$T" dev blind paired archive.json decomp.json study.json --suffix suffix
```

Before the last step the blinded reviewer records one two-character vote per
card in `blind/votes.json` (1 pass, 0 fail, ? unresolved). Apply the written
rubric independently to each side without linkage. For the supplementary
strict support screen, judge the shuffled support cards, then have the
custodian join booleans to the filenames in `support_key.json` and save the
map as `support.json`. Reject a match limited to metadata or unsupported
by the note. The generic receipt uses literal survival in `sufficient` for
this study. The separate `strict_support` count measures the reviewed subset.
No votes, private records or observations are needed to run the public checks.

### Execution record

The offline research_loop move m0001, r0001 produced the same matched report
under a 1 GiB cap and closed as explored. No lane incumbent changed. Historical
replay and suffix evaluation ran separately under the existing local GPU queue
with 6 GiB VRAM and 7 GiB RAM caps. The first CPU attempt was stopped for
speed. A serial decode was replaced by batched decoding. A parity check caught
an extra causal mask in the first cached batch before it was accepted.
The corrected replay passed the prefix checks. In a serial comparison three
of four sampled notes matched in full and one diverged, consistent with
sensitivity to numerical execution. Treat all CUDA results as independent
replication. No paid calls, cloud training or sealed-split inference were used.

On code commit `d5122b78f60fb4afcb9418a7ac94003f0b229a14`, Linux
`python -m pytest` passed 1,048 tests with 36 skips and 47 passing subtests.
`ruff check .` passed. Windows passed all 15 focused tests. Full Windows
collection requires Unix-only resource and fcntl modules in other suites.
