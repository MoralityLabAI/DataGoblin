# DG-EVAL-06 · Subject and name resolution

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Scores](evidence/names.json)
· [Sources](evidence/sources.json) · [Wording](evidence/wording.json)
· [Fit](evidence/fit.json) · [Diagnostics](evidence/errors.json)

**HOLD_WRITER.** On a matched name swap, a system must keep the correct
answer and refuse the same answer on the other note. The new verifier
passed 58/80 pairs, up from 25/80 for DG-EVAL-05. Retrieval policy
totals stayed flat and wrong-relation errors increased.

## Intervention

[resolution.py](../../../../src/datagoblin/hillclimb/resolution.py)
uses the visible question, note and proposed answer. It can only preserve
the original string or return UNKNOWN. It cannot consult the answer key,
retrieval rank, private source field, stratum or evidence judgment.
Both verifiers see the same conversion from a quoted topic plus lexical
task cues to the DG-EVAL-05 question format. The unmodified question goes
to BM25, the scan and Qwen. The adapter also accepts the old literal
forms. Ambiguous multiple quoted topics fail closed.

The verifier searches for whole spans near a birth, film date or directing
predicate. It preserves punctuation and case for detecting adjacent
names. It tests direct date and credit syntax, indirect attribution, denial,
position and the intervening text. It can align middle names, use limited
first-name prefix matches, and consult a matching article citation to
help resolve parenthetical birth details. A film pronoun can inherit a
topic from an immediately preceding film introduction. A cited article
cannot by itself supply a missing answer. These English patterns are
heuristics. Shared surnames, intervening nouns, abbreviations and
long-distance attachments remain difficult.

[fit06.py](fit06.py) makes weakly labeled training analogues, including
matched assignments, neighboring subjects, added middle names, wrong
relations, related works and negations. It reuses only the DG-EVAL-03
training partition. Every fifth sorted page is reserved for development
calibration. The synthetic contrast frames differ between partitions.
The original lead generators can yield noisy positive labels. Optimize
summed logistic loss on candidate spans with unit L2 penalty, 40 Newton
steps and eight-decimal rounding. Use the highest span logit. Search
cutoffs from −8 through 8.75 in 0.25 steps, maximizing valid recall minus
twice invalid acceptance. Break ties by larger recall, smaller absolute
cutoff, then larger cutoff. Keep spans scoring at least −1.5.

## Verification from the public checkout or source ZIP

With NumPy, pytest and Ruff installed, run from the root

```sh
export PYTHONPATH=src
gym=training/posttraining/gyms/dg_eval06
python "$gym/verify.py"
python -m pytest tests/unit/test_resolution.py
ruff check .
```

From a checkout of the release commit also run
`python "$gym/bundle.py"` to check the archive scope, manifest and Git
contents. Public checks cover pinned inputs, aggregate arithmetic,
Wilson intervals, paired margins, subgroup totals, budgets and gates.
The unit tests use invented examples and dummy coefficients. Replaying
the actual predictions, wording groups and resamples requires the
private inputs.

## Custodian replay

Use an offline environment with single-thread BLAS and fresh destinations.
Keep model files, source order, slot templates, labels and reader outputs
in private storage. The original decoder run is complete.

1. Run `fit06.py TRAIN NEW_FIT` with the original DG-EVAL-03 train JSON.
   Compare model and wording digests with the fit receipt.
2. Use the pinned public
   [WikiText-103 raw v1 first training shard](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)
   by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher,
   with text from Wikipedia contributors. The
   [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
   lists CC BY-SA 3.0 and GFDL. The public bundle contains no article text.
   Restore the shard as train.parquet and original order.json under a
   sibling directory named wiki05. No other shard or split is needed.
3. Run `retrieve.py ORIGINAL PRIVATE SCRIPT SCAN TOKENIZER --verify`.
   This checks the original rare-wiki parquet, previous exclusion boundary,
   frozen WikiText index, BM25 implementation, DG-EVAL-03 scan artifact
   and Aleph tokenizer. It requires PyArrow, pandas, tokenizers and the
   prior retrieval dependencies. It calls [reserve06.py](reserve06.py)
   and [stimuli.py](stimuli.py) in verification mode.
4. Keep the original private selected.json with pool offsets, question,
   pair and role frames and alternate names. Slots @, ~ and % represent
   the subject, competitor and value. The legacy.json file holds
   delexicalized DG-EVAL-05 prompts and control forms. Support labels
   are one Boolean per condition per article. Run
   `seal.py PRIVATE --verify` to check the immutable panel. The
   [decoder](decode.py) documents the prior leased inference.
5. In GDK use the offline `research_loop` recipe `dg_name_resolution` with
   private `panel`, `answers`, `prior` (DG-EVAL-05) and `model` inputs.
   Equivalent standalone scoring and the separate exploratory audit use

```sh
python -m datagoblin.hillclimb.name_eval --panel "$PRIVATE/panel.json" \
  --answers "$PRIVATE/answers.json" --prior "$DG05" --model "$DG06" --out "$NEW"
python "$gym/diagnose.py" "$PRIVATE/panel.json" "$DG05" "$DG06" "$NEW/errors.json"
```

Compare both parsed JSON files with the released receipts. The scorer
rejects changes to any locked input. No diagnostic output influences
selection. Retire this whole confirmation index and these forms. Keep
the sealed evaluation boundary intact.
