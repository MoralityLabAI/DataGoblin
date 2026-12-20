# DG-EVAL-03 · Evidence sufficiency and abstention

[Design](PROTOCOL.md) · [Findings](RESULTS.md) · [Aggregate results](evidence/sufficiency.json)
· [Source partition](evidence/sources.json) · [Training receipt](evidence/training.json)

This is a one-shot diagnostic on short structured Wikipedia facts.
It keeps the DG-EVAL-02 reader and strict answer grader frozen. The
[router](../../../../src/datagoblin/hillclimb/evidence.py) decides whether
to answer and which evidence unit to read. It sees question and note text
or the three BM25 page texts. It has no reference answer, question ID,
gold page, condition name or adjudication input.

## What changed

Split notes at passage citations, fields, lines and some sentence boundaries.
Score each unit with a small logistic regression. Features include a match
between the question and evidence predicates, overlap on likely subject tokens,
title anchoring, negation, indirect attribution and field structure. A simple
case-sensitive heuristic restricts subject words to likely names when present.
The predicate lexicon covers the 12 registered attributes. This is an English
heuristic with known risks for ambiguous names, sentence boundaries and
unseen paraphrases.

Generate analogues from the training infoboxes. Retain raw fields and render
short statements. Contrast alternative fields, subjects, partial names,
indirect statements, denials and unrelated facts. Split the training pool by
source again, reserving every fifth sorted ID for calibration. The model fits
a summed binary log loss with unit L2 penalty on all coefficients, 60 Newton
updates and coefficients rounded to eight decimals. Across cutoffs .05 to
.95 by .05, maximize recall minus twice the false positive rate, breaking ties
toward .50 and then the larger cutoff. Scores are used for ranking and
thresholding. They are not calibrated factual probabilities.

The highest-scoring nonempty unit above or equal to threshold wins. Ties
retain input order. If none qualifies, emit UNKNOWN without calling Qwen.
On the scan arm first try the top three articles' structured fields in rank
order. Fall back to the same filtered excerpts if none qualifies. Display
selected fields as a title, readable label and value. No answer key is used to
choose a field. Only these passages change between arms. There is no writer.

## Public verification

From a DataGoblin checkout with NumPy and test dependencies, run

```sh
export PYTHONPATH=src
python training/posttraining/gyms/dg_eval03/verify.py
python -m pytest tests/unit/test_evidence_gate.py
ruff check .
python training/posttraining/gyms/dg_eval03/bundle.py
```

The verifier checks counts, Wilson intervals, denominators, transition margins,
interval bounds, caps and gates. Full bootstrap replication requires private
pairings. The bundle checker compares every allowlisted member with its
manifest digest and Git object in the release checkout. Run the first three
commands in the extracted archive for standalone checks.

## Custodian replay

Keep all inputs in private ignored storage. The execution order is significant.
Use offline mode, one CPU math thread, Python 3.12, PYTHONHASHSEED=0 for
historical BM25 and the pinned external files in the
[previous protocol](../dg_eval02/PROTOCOL.md). The pinned external script is
operator-supplied. No loaders download assets.

1. Restore the private allocation, train and confirm files. Run
   `split.py DATA SCRIPT PREVIOUS_PANEL PRIVATE --verify`. DATA contains
   the two public parquet files. Only filenames and queries enter the exclusion
   pass. PREVIOUS_PANEL contributes only spent source and retrieval IDs.
   Without --verify the script creates a new randomized allocation. A new
   allocation requires its own study and cannot reproduce these locks.
2. `learn.py TRAIN_JSON NEW_FOLDER` verifies the training digest before
   generating analogues. Compare model.json by canonical digest with
   training.json. Do not track model weights or run folders.
3. `prepare.py DATA SCRIPT PRIVATE MODEL_JSON TOKENIZER --verify`
   reconstructs the confirmation index, all notes and the registered caps.
   TOKENIZER is the Aleph tokenizer.json. Restore authored.txt in the private
   directory. Fields are separated by pipes and contain the page offset,
   semicolon-separated reference forms, alternate value, question, fact,
   distractor and alternative subject. @ denotes a subject and % a value.
   These stimuli are private evaluation inputs. They never enter fitting.
4. `seal.py PRIVATE` binds notes.json to the pre-generation support.json,
   an ordered list of three booleans per source keyed by plain, filtered and
   scan. A citation can ground an infobox field. Incidental string matches,
   truncated field names and a similar location without the requested
   relation are insufficient. Review was by the study author.
5. Inference already ran once. Only the custodian under an operator-provided
   GPU lease plus hard process RAM cap can use
   `decode.py PANEL_JSON SNAPSHOT NEW_ANSWERS_JSON` with local Qwen3.5-0.8B.
   Snapshot, tokenizer, template and decoding are pinned through
   [DG-EVAL-02](../dg_eval02/infer.py). One call per identical note and
   question, batch size 12. An empty baseline is actually decoded. Gated
   empty inputs abstain without inference. Receipts report literal unique
   cost and separate per-arm cost assuming no cross-arm reuse.
6. Run offline GDK recipe `dg_evidence_gate` on the `research_loop` lane
   with private `panel` and `answers` paths. Close via `decide`. The equivalent
   standalone analysis is

```sh
python -m datagoblin.hillclimb.sufficiency --panel "$PRIVATE/panel.json" \
  --answers "$PRIVATE/answers.json" --out "$FRESH_REPORT"
```

Compare parsed sufficiency.json with the public receipt. The command rejects
a changed panel or decode set. The private scorer uses the original support
denominator for the filtered arm, even when the filter drops the fact.
A lexical match counts as a task success only when the reader received
sufficient evidence. The controlled probes use v2 answer matching, with a
separate count requiring the entire supplied fact to survive routing.

The entire panel is now spent. Any revised rule requires fresh sources
and a new registration. Keep sealed data outside this workflow.
