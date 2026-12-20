# DG-EVAL-05 · Subject and relation attribution on prose

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Paired scores](evidence/prose.json)
· [Error analysis](evidence/errors.json) · [Partition](evidence/sources.json) · [Fit](evidence/fit.json)

**HOLD_WRITER.** The new verifier improved attribution on controlled
prose and lost correct answers on both retrieval routes. Keep plain BM25
and the DG-EVAL-03 scan. Do not deploy this verifier as the default.

## What changed

The [new verifier](../../../../src/datagoblin/hillclimb/attribution.py)
can preserve a reader answer verbatim or return UNKNOWN. For the three
registered English question templates it extracts a subject and predicate.
It looks for complete candidate spans within the displayed text, excludes
citation metadata as answers, and links each span to a predicate and a
potential subject in the local sentence. It uses literal names, limited
biographical name alignment, and a surname heuristic when a citation
matches. It cannot use the answer key, support, root ID, arm or stratum as
features. Citations embedded in the note are visible to everyone.

The features encode subject, title and predicate agreement, date or credit
syntax, competing actors, qualifications, denial, indirect attribution,
gap length, local position and a combined attachment indicator. The
best-scoring span decides. An unsupported question template or absence
of spans leads to refusal. This is a limited English heuristic, with no
general entity resolution or discourse parser.

[Training](fit.py) uses only the original DG-EVAL-03 training partition.
Keep every fifth sorted page for development. Generate analogues on each
side from direct facts, alternate actors, swapped credits, indirect works,
relatives, competing clauses and negation. Include cited and uncited forms.
These weak labels can be noisy. After early training-side checks revealed
failures on coordinated subjects, we added examples and refined competing
clause detection. Development rates reflect these iterations.

Fit logistic regression with unit L2 penalty on summed log loss, 40 Newton
steps and eight-decimal weights. Search logit cutoffs −8 to 8.75 by 0.25,
prioritizing at least 98% valid recall, then recall minus twice the invalid
acceptance rate, then proximity to zero and the larger cutoff. The selected
cutoff is −2. The previous verifier uses its original training artifact
and cutoff throughout. Neither verifier performs reader inference.

## Public checks

From the release checkout or extracted ZIP with NumPy, pytest and Ruff, run

```sh
export PYTHONPATH=src
gym=training/posttraining/gyms/dg_eval05
python "$gym/verify.py"
python -m pytest tests/unit/test_attribution.py
ruff check .
```

In the release checkout, `python "$gym/bundle.py"` also checks the ZIP
against the manifest, allowlist and committed files. The public verifier
checks pins, arithmetic, Wilson intervals, transition counts and decisions.
It cannot reconstruct original judgments, weights or bootstrap samples.
The tests use invented examples and dummy coefficients.

## Private replay

Use original read-only inputs and fresh destinations. Keep the prior scan
model, both verifier files, stimuli and traces in ignored private storage.
Use single-thread BLAS. The one-shot decoding step is already complete.

1. Run `fit.py TRAIN_JSON NEW_DIR`. Check the fit receipt and model digest.
   TRAIN_JSON is the DG-EVAL-03 training split. No confirmation source is
   used for fitting or calibration.
2. [reserve.py](reserve.py) reads the first 7,000 complete articles from
   [WikiText-103 raw v1 training shard 0](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1).
   Credit to Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher
   and Wikipedia contributors. The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
   lists CC BY-SA 3.0 and GFDL. The release contains no corpus excerpts.
   Keep the pinned shard as train.parquet in PRIVATE with the original
   order, candidate list, sources and selection. The latter contains private
   pool offsets in director, film year and birth year order.
3. Run `retrieve.py ORIGINAL PRIVATE SCRIPT SCAN TOKENIZER --verify`.
   This calls reserve in verify mode, checks the original rare-wiki
   parquet and the public shard, and reconstructs the full pinned index
   and routes. SCRIPT is the original BM25 implementation, SCAN the
   DG-EVAL-03 router and TOKENIZER the Aleph tokenizer JSON. Use PyArrow,
   pandas, tokenizers and the historical retriever dependencies.
4. Run `seal.py PRIVATE TOKENIZER --verify` with the original authored
   foils and pre-generation support file. One pair of nonempty contrast
   notes and five support bits per question are kept private. The
   [decoder](decode.py) records the single leased offline run, with
   snapshot and prompt checks inherited from DG-EVAL-02. There is no need
   to repeat it.
5. Use GDK offline recipe `dg_prose` with the private `panel`, `answers`,
   `prior` and `model` paths. The equivalent scoring command and separate
   exploratory analysis are

```sh
python -m datagoblin.hillclimb.prose --panel "$PRIVATE/panel.json" \
  --answers "$PRIVATE/answers.json" --prior "$DG04" --model "$DG05" --out "$NEW"
python "$gym/diagnose.py" "$PRIVATE/panel.json" "$DG04" "$DG05" "$NEW/errors.json"
```

Compare parsed prose.json and errors.json with the released receipts.
All inputs are pinned. Never repurpose this panel or its index for tuning
or fresh confirmation. Preserve the separate sealed evaluation boundary.
