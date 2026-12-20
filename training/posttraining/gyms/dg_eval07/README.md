# DG-EVAL-07 · Film dates and directing credits

[Decision and results](RESULTS.md) · [Precommitment](PROTOCOL.md) ·
[Scores](evidence/work.json) · [Fit](evidence/fit.json) ·
[Source exclusions](evidence/sources.json) · [Wording audit](evidence/wording.json)

**HOLD_WRITER.** Keep DG-EVAL-06 as the comparator. The challenger
improves work attribution on matched controls but fails reader qualification.

## Method

[The verifier](../../../../src/datagoblin/hillclimb/work_credit.py)
preserves a proposed answer or abstains. It uses the visible question,
note and proposed answer only. The shared DG-EVAL-06 adapter maps the
quoted topic and cue words back to a known question form. The actual
questions go unchanged to the reader and retrieval. After normalization,
match whole title and answer spans, then identify a local date or
directing construction, including active and passive credits. Walk
back from the governing noun over prepositional complements. Reject
explicit competing objects regardless of score. Use a local introduction
for pronouns. The remaining features describe attachment, local syntax,
title, citation and construction. This is a limited English grammar.
Other capabilities including birth-year handling were outside this study.
The candidate is scoped to the two film relations.

[fit07.py](fit07.py) uses the DG-EVAL-03 train digest. Every fifth
sorted page goes to calibration, with separate normalized frames. Weak
lead labels and authored combinations of events, works, credits,
negation and date modifiers feed a logistic scorer. Sum binary loss
over spans with unit L2 regularization and run 40 Newton updates.
Round to eight decimals. Pick the largest score over eligible spans.
Search thresholds −8 to 8.75 by 0.25 maximizing recall minus twice the
false acceptance rate, then recall, proximity to zero and larger cutoff.
All revisions precede the fresh panel. No reader weights changed.

## Public checks

From the checkout or extracted public ZIP with NumPy, pytest and Ruff

```sh
export PYTHONPATH=src
g=training/posttraining/gyms/dg_eval07
python "$g/verify.py"
python -m pytest tests/unit/test_work_credit.py
ruff check .
```

At the release revision also run `python "$g/bundle.py"` to compare the
allowlist, manifest and archive to Git. These checks validate aggregate
arithmetic, Wilson intervals, transitions, thresholds, locks and costs.
Individual judgments and bootstrap draws require private replay.

## Private replay for the custodian

Use single-thread BLAS and the locked original inputs. Keep the panel,
forms, source order, aliases, reader outputs and parameters private.

1. Run `fit07.py TRAIN NEW_FIT` and compare the model and wording digests.
2. Restore the two [WikiText-103 raw v1 train shards](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)
   as train.parquet in sibling wiki05 and wiki07 directories respectively.
   The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
   credits Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher.
   The text comes from Wikipedia contributors under the listed CC BY-SA
   3.0 and GFDL licenses. No article text is bundled.
3. Run `retrieve.py ORIGINAL PRIVATE SCRIPT SCAN TOKENIZER --verify`
   with the pinned rare-wiki parquet, original wiki07 directory, BM25
   source, DG-EVAL-03 scan and Aleph tokenizer. This rechecks source
   order, pool, private legacy forms and selected slots, then both
   routes. It needs PyArrow, pandas, tokenizers and the prior retrieval
   dependencies. Run `seal.py PRIVATE --verify` for the panel lock.
4. Use the GDK research_loop recipe `dg_work_credit` with the private
   panel, answers, prior (DG-EVAL-06) and model (DG-EVAL-07) files.
   The standalone equivalent is

```sh
python -m datagoblin.hillclimb.work_eval --panel "$PRIVATE/panel.json" \
  --answers "$PRIVATE/answers.json" --prior "$DG06" --model "$DG07" --out "$NEW"
```

Compare work.json with the released scores. The scorer pins each input.
In the receipt, subject means the work swap, relation the separate
wrong-role note, legacy_joint the natural witness and both negatives,
and joint all four. The decoder documents a completed run. No additional
inference, tuning or reuse of the retired index is authorized by this release.
