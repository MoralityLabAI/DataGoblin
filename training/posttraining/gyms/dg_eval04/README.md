# DG-EVAL-04 · When should the WikiSearch reader abstain?

[Protocol](PROTOCOL.md) · [Results](RESULTS.md) · [Paired scores](evidence/abstention.json)
· [Error analysis](evidence/errors.json) · [Partition](evidence/sources.json) · [Fit](evidence/fit.json)

**HOLD_WRITER.** The verifier made plain BM25 answers considerably safer on
missing facts. It also suppressed 13 of 31 correct supported answers.
Keep both plain BM25 and the previous top-three scan as controls.

## Intervention

The [verifier](../../../../src/datagoblin/hillclimb/abstention.py) receives
only the question, the actual note and the frozen reader output. It keeps
the answer verbatim or returns UNKNOWN. It cannot invent a new answer,
repair retrieval or consult the answer key. Empty routed notes carry forward
the previous refusal without a call. An abstention is the exact DG-EVAL-02
normalized form of UNKNOWN. Empty generations and commentary count as
attempts, and an ungrounded match never earns credit.

The verifier finds whole answer spans in visible content, excluding citation
metadata. It checks answer type and estimates whether a local span answers
the question. Its 12 features cover the intercept, subject match and overlap,
relation cue and local binding, field structure, position, denial, indirect
attribution, full content match, distracting context and citation presence.
The highest scoring span wins. The logit is a decision score.

We generated training examples from the 813 pages in the previous training
partition. [fit.py](fit.py) pairs values with real fields and prose, then
constructs wrong spans, other subjects, missing fields, denials, indirect
relations and near matches. These are heuristic labels. Calibration uses
every fifth sorted training page, disjoint from fitting. We refined the
analogues on this development split, including harder negatives with an
answer of the right type next to a real fact. No fresh confirmation pages
entered development. There was no reader or writer update.

Fit summed logistic loss with unit L2 penalty, 40 Newton steps and eight
decimal coefficient rounding. Search logit cutoffs from −8 through 8 by
0.25, prioritizing valid recall of at least 98%, then recall minus twice
invalid acceptance, then proximity to zero, then the larger cutoff. Keep
scores at or above the chosen threshold of zero. The private model digest
and the public fit receipt were committed before drawing examples.

## Public verification

From the checkout or extracted source archive, with NumPy, pytest and Ruff
available, run

```sh
export PYTHONPATH=src
gym=training/posttraining/gyms/dg_eval04
python "$gym/verify.py"
python -m pytest tests/unit/test_abstention.py
ruff check .
```

In a checkout of the release, `python "$gym/bundle.py"` additionally verifies
the archive allowlist, checksums and equality to Git blobs. The public
audit checks commitments, denominators, Wilson intervals, paired margins,
subgroup totals, cost bounds and gate logic. Reconstructing the actual
bootstrap draws, judgments and model decisions requires the private inputs.
Synthetic tests exercise both review and hold outcomes.

## Custodian replay

Use local, read-only input copies and new output paths. Run from the repository
root with `PYTHONPATH=src`. Keep raw notes, question IDs, source order, keys,
decoder traces and model parameters outside version control.

1. Use [the previous split](../dg_eval03/split.py) with its original private
   allocation and `--verify`. It reads pinned public Wikipedia data, public
   historical questions for exclusion and the spent DG-EVAL-02 panel.
   `reserve.py PREVIOUS PRIVATE --verify` checks the new reserve against
   the previous study and private order. All three retrieval hits for each
   new question must be inside the reserve.
2. Run `fit.py PREVIOUS/train.json NEW_FIT_DIR` with single-thread BLAS.
   Compare the fitted digest with the public fit receipt. For the scan and
   prior filter retain the separate DG-EVAL-03 model.
3. `collect.py DATA SCRIPT PRIVATE TOKENIZER --verify` rebuilds the 485-page
   BM25 index and candidate list with PyArrow, pandas, the pinned historical
   implementation and Aleph tokenizer. The private selection contains pool
   offsets by cell and reviewed alias forms. The private foil file holds
   one nonempty authored distractor per question with @ for the title.
   Use `panel04.py PRIVATE PREVIOUS_MODEL TOKENIZER --seal` on the existing
   artifacts to check all notes and pre-decoding support judgments. The
   support file contains one dictionary per row with a Boolean per arm.
4. Inference already ran once. [decode.py](decode.py) records the offline
   GPU procedure and refuses to overwrite an existing trace. It uses the
   [frozen reader and snapshot checks](../dg_eval02/infer.py). No decoding
   is needed to replay the study.
5. In GDK use the offline `research_loop` recipe `dg_abstention` with the
   private `panel`, `answers` and `model` paths. The equivalent locked replay
   and the separate exploratory diagnostic are

```sh
python -m datagoblin.hillclimb.confirm --panel "$PRIVATE/panel.json" \
  --answers "$PRIVATE/answers.json" --model "$MODEL" --out "$NEW_REPORT"
python "$gym/diagnose.py" "$PRIVATE/panel.json" "$PRIVATE/answers.json" \
  "$MODEL" "$NEW_REPORT/errors.json"
```

Compare both parsed JSON files with the released aggregates. Every input is
digest-locked. The primary scorer never reads the post hoc diagnosis. The
entire new pool has now been used for selection. A new intervention requires
a new registration and fresh sources. Keep sealed evaluations out of this loop.
