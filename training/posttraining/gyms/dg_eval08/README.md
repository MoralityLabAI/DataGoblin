# DG-EVAL-08 · Passage selection under a fixed retrieval budget

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) ·
[Source exclusions](evidence/sources.json) · [Fit](evidence/fit.json) ·
[Sampling](evidence/enrollment.json) · [Freeze](evidence/freeze.json) ·
[Paired estimates](evidence/passage.json) · [Distillfall gates](evidence/qualification.json)

The question is whether a reader can get a better passage from the
same three BM25 pages. The primary sample measures gains without
conditioning on retrieval success. The two other samples supply
supported examples and missing sources for reader qualification.

## Intervention

[The selector](../../../../src/datagoblin/hillclimb/passage.py)
considers a paragraph opening and local windows around late relation
cues on each of the three pages. A linear score uses the page title,
subject, distance, relation markers and signs of a competing subject.
Return the highest scoring span with a citation, breaking ties by
retrieval and span order. Refuse if the best score falls below the
frozen cutoff. Only the selector and verifiers use a question adapter
for the quoted topic and explicit relation. BM25 and the reader see
the original question. A separate shortcut takes the first passage
on the first page. Both share the existing budget of 360 characters
per passage and 160 Aleph tokens for the whole note.

[fit08.py](fit08.py) uses only the 813-page DG-EVAL-03 training
partition. Reserve every fifth sorted page for development. Mining
prose witnesses, placing other works or relatives around them and
adding a competing page yields 1,170 fit spans. Each positive is
a weakly labeled witness. Fit summed logistic loss with a unit L2
penalty (including the intercept) using 32 Newton steps. Round weights
to eight decimals. Search cutoffs from −8 to 8.75 by 0.25, maximizing
correct selections minus twice the false accepts after removing the
witness. Break ties by correct selections, proximity to zero, then the
larger cutoff. Development reorders the same examples and uses distinct
authored forms. The real confirmation has untouched prose.

## Public verification

Use a checkout or extract the public archive. With NumPy, pytest and
Ruff installed, run these commands at the root.

```sh
export PYTHONPATH=src
g=training/posttraining/gyms/dg_eval08
python "$g/verify.py"
python -m pytest tests/unit/test_passage.py
ruff check .
```

With the pinned external checkout below, `python "$g/verify.py" --distillfall "$DF"`
also recomputes the qualification gates from public aggregates.
In the release checkout also run `python "$g/bundle.py"` to compare
the archive and its manifest with Git. The public checks cover the
locks, Wilson rates, subgroup sums, transition counts, decision rules,
and agreement with Distillfall on attempts, policy and task passes.
Private records are required to reconstruct individual judgments
and resample the paired differences.

## Private operator replay

Use [Distillfall at 0a18994](https://github.com/patrickdugan/Distillfall/tree/0a189948c1dcc0cbdc9c191dca1012d37212c149)
as an external checkout. The adapter checks all three scorer files.
Use a fresh process and a new output directory. No network or new
inference is needed. Keep the original private directory D beside the
DG-EVAL-07 directory wiki07, including the prior retirement ledger,
stimuli and pinned second training shard. D contains the private order,
forms, source inventory, screen, enrollment, support judgments, panel
and responses. Retain this entire pool and wording as spent.

1. Refit with `python "$g/fit08.py" "$TRAIN" "$FRESH_FIT"` using the
   pinned DG-EVAL-03 partition and a new directory. Verify the model
   digest against the fit receipt.
2. With PyArrow, pandas, tokenizers and the original BM25 dependencies,
   run the following read-only rechecks. SCRIPT is the pinned overnight
   retrieval module, SCAN the frozen DG-EVAL-03 model and TOKENIZER
   the original Aleph tokenizer. Keep DF at the external revision above.

```sh
python "$g/reserve08.py" "$D" --verify
python "$g/screen08.py" "$D" "$SCRIPT" "$SCAN" "$FRESH_FIT/model.json" "$TOKENIZER" --verify
python "$g/assemble08.py" "$D" "$DF" "$TOKENIZER" --verify
```

3. Set `DATAGOBLIN_DISTILLFALL` to the external checkout. Use the GDK
   research_loop recipe `dg_passage` on private run paths for study,
   answers, prior (DG-EVAL-06) and model (DG-EVAL-07). The standalone
   equivalent below replays the Distillfall freeze, validates the
   locked reader outputs, applies both verifiers, scores the controlled
   and retrieval arms, and writes only aggregate receipts.

```sh
python -m datagoblin.hillclimb.passage_eval --distillfall "$DF" \
  --study "$D/study.json" --answers "$D/answers.json" \
  --prior "$PRIOR" --model "$MODEL" --out "$NEW"
python "$g/flow08.py" "$D" "$PRIOR" "$MODEL"
```

The last command rechecks the source accounting and attributes paired
changes to missing evidence, reader errors or verifier refusals. Compare
its output with [the diagnostic counts](evidence/flow.json).

[decode.py](decode.py) documents the single budgeted run. It requires
the offline pinned snapshot, GPU lease and operator process cap. Keep
that step out of replay. Never publish the private files, checkpoints,
prompts, passages, generated text or per-case labels.

## Sources

[WikiText-103 raw v1, train](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)
by Merity et al., from Wikipedia contributors. The dataset lists
CC BY-SA 3.0 and GFDL. Source and model digests are recorded in code
or aggregate receipts. Neither corpus text nor private models are
redistributed.
