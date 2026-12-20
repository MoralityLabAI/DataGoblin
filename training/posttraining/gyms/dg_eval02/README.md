# DG-EVAL-02 · WikiSearch reader and grader

[Registration](PROTOCOL.md) · [Findings](RESULTS.md) ·
[Aggregate receipt](evidence/qualification.json) · [Implementation](../../../../src/datagoblin/hillclimb/reader.py)

The question is whether this reader can distinguish answerable notes from
missing evidence and whether its grade is reliable enough to compare writers.
All results are diagnostic. Keep this panel out of training and future confirmation.
See the [earlier study](../dg_eval01/RESULTS.md) for the overnight diagnosis.

## Public checks

From a checkout with the repository test dependencies and NumPy, run

```sh
export PYTHONPATH=src
python training/posttraining/gyms/dg_eval02/verify.py
python -m pytest tests/unit/test_reader_qualification.py
ruff check .
```

The verifier checks counts, paired margins, effect directions, Wilson intervals,
confusion matrices and gate decisions. Rebuilding the sampled confidence
intervals and checking the truth of a private support label require operator
access. The public unit tests use synthetic records. The archive manifest
commits to the exact Git source revision used to make the bundle.

## Custodian replay

The offline GDK `research_loop` recipe `dg_reader_qualify` takes two private file
paths, `panel` and `trial`, under ignored workspace storage. Pass a fresh output
directory to the equivalent analysis command. No network or model is needed.

```sh
python -m datagoblin.hillclimb.reader --panel "$PRIVATE/panel.json" \
  --trial "$PRIVATE/trial.json" --out "$NEW_REPORT"
```

Compare parsed JSON with the published receipt, including the trial digest.
The launcher is a metricless diagnostic. Use `decide` to record exploration.
Respect any hold regardless of the score on another condition.

## Provenance and procedure

* Set `PYTHONHASHSEED=0` for the operator BM25 replay and
  `HF_HUB_OFFLINE=1`. The pinned operator module is external. Use only the
  two named public parquets under `DATA` and that exact local `SCRIPT`.
  Run `recheck.py DATA SCRIPT PANEL` to re-derive exclusions, verify unique
  normalized questions and page bodies, and replay the top three and their
  passage text. Compare page bodies after the revision header by casefolded,
  whitespace-normalized hash. This check cannot detect paraphrases or
  pretraining exposure.
* `sources.py DATA SCRIPT PRIVATE` creates an unseeded private shuffle once.
  Restore the original private shuffle for a replay. Each line of
  `questions.txt` has seven pipe-separated fields in order, candidate offset,
  question, semicolon-separated approved answers (canonical first), source
  witness, support template, near-miss template and alternate value. Each
  template uses one @ placeholder. Witness checks confirm the source span.
  Author review establishes the relation, including paraphrases.
* `panel.py DATA SCRIPT PRIVATE TOKENIZER` produces prepared.json. Record
  one boolean per row in support.json before decoding, then repeat with
  `--freeze`. Pin before executing model code. Versions here used Python
  3.12.10, PyArrow 26.0.1, pandas 3.1.1 and tokenizers 0.23.3.
  All seven conditions stay within
  160 Aleph tokens. The two chat templates use their respective tokenizers.
* Model steps require explicit operator GPU admission and a hard RAM cap.
  Do not launch a checkpoint from the public verifier. Inside that wrapper
  use `infer.py PRIVATE SNAPSHOT` (Transformers 5.17, no thinking) or
  `infer.py PRIVATE BASE --native OVERNIGHT TOKENIZER` (Transformers 4.46,
  both frozen Aleph prompts via DG-EVAL-01). Both used CUDA BF16, Torch
  2.11, 12 examples per batch, greedy decoding and the tokenizer's visible
  text with special tokens skipped. Qwen stops on its end-of-turn token.
  Aleph retains the [earlier stop policy](../dg_eval01/redecode.py).
  The inference process reads the locked panel and sends only notes,
  question and system instruction to each model. It records token IDs,
  text, stop status and prompt length in private files. No optimizer.
* `mask.py PRIVATE schedule` draws a one-time private presentation key before
  inspection. Recover that key to replay the registered audit. Run
  `mask.py PRIVATE present` to lock responses and emit two blinded lists.
  Review each side against the displayed acceptable short forms, accounting
  for case, whitespace and final punctuation. Save one two-character vote
  per pair in votes0.txt and votes1.txt. Use 1 for accept, 0 for reject and
  ? for unresolved. No arm IDs, scores, condition names or answer keys
  linking the rounds are shown to the reviewer. `mask.py PRIVATE seal`
  checks the presentations and binds the votes to the decoded records.
  The grader audit tests answer matching given a predetermined target.
  New writer outputs would need independent evidence adjudication.

Retain all private artifacts under operator control. A new panel requires
a new registration, digest, audit schedule and prospective thresholds. Never
reinterpret the historic substring scores with v2.
