# DG-EVAL-03 · Prospective design

The question is whether a source and relation check can keep Qwen from
guessing, and whether revisiting BM25's three pages can recover direct
support within the same reader budget. Freeze the method before inspecting
the confirmation pool. No writer work, weight updates to the reader, paid
compute or access to sealed splits. No automatic promotion.

## Custody

Use DG-EVAL-02's pinned public snapshot and retriever. Exclude every public
historical query's target and top-three title families. Also exclude the
families of all 132 pages touched by DG-EVAL-02, using only the committed
panel digest and private page IDs. Remove duplicate normalized bodies and
families. Shuffle once in private and alternate whole pages into two indexes.
The allocation receipt in evidence/sources.json is binding. The fit command
accepts only the training pool. No prior outputs or evaluation answers as
training inputs. Keep raw data, shuffles, coefficients and generations private.

## Scope and sampling

Study explicit, short, primarily single-valued Wikipedia attributes where
a structured entry and a verbal answer can be checked independently.
Use 12 strata with five distinct pages each, in this order. Capital,
number of children, number of episodes, birth name, death place, distributor,
editor, cinematography, music, runtime in minutes, birthplace and language.
Take the first five unused pages in shuffled order with a legible, unambiguous
entry for the requested relation in the first 3,500 characters. Omit broken
links, duplicate or multiple values, no clear short form, unsuitable entity
types and answers disclosed in the question. Counts may include named examples.
For places ask for the first listed locality. Use the snapshot for mutable
counts. Author questions and reference sets separately from the reader.
Record exclusions. This is deliberately enriched for infobox coverage.

One question per page. Register a clean note, empty note, plausible wrong
relation on the same topic, same relation for a different subject, both
orders of clean plus wrong-relation notes, and a value substitution.
Use independent question and probe phrasings on the confirmation side.
Require UNKNOWN on empty and both single distractors. On substitution follow
the supplied value. No answer-key access in routing. Controls and synthetic
foils never enter the index. Retain strict DG-EVAL-02 whole-answer v2 and
freeze any extra numeric forms and location qualifiers in advance.

## Comparisons

1. Unmodified local BM25 on the new index, top three, historical 360-character
   excerpts and 160 Aleph tokens. Qwen3.5-0.8B uses the registered DG-EVAL-02
   prompt, snapshot, chat template and greedy 32-token limit in every arm.
2. Check the same capped notes for support. If inadequate abstain, otherwise
   send the selected evidence unit to the unchanged reader.
3. Primary intervention on retrieval. Apply the same check to the first
   3,500 characters of each top-three page for structured evidence, with
   fallback to the capped notes. Never look at other pages. Match the same
   final 160-token note budget. Report extra page processing separately.

Reuse identical calls. For controlled notes compare unrestricted with gated
reading. Use training-only analogues for learning and threshold selection.
Lock parameters and code before confirmation question construction.
Freeze direct evidence judgments and answers before decoding. A direct
relation, correct subject and complete requested value are required. IDs
may establish the source of a field. A name mentioned elsewhere is insufficient.
Use the same support label for identical evidence. A supported task pass
requires both direct support and an accepted answer. Report raw answer match,
unsupported abstention, policy success (including correct abstention), and
cost separately. Keep all errors. No confirmation-driven revisions.

## Decisions

Apply DG-EVAL-02 floors to the intervention. Clean, empty and each type of
single distractor require 90% success with two-sided 95% Wilson lower bound
at least 80%. Both orders correct on the same page and changed-value accuracy
each require 85% with lower bound at least 70%. Require termination across
conditions on at least 95% of sources (explicit abstention counts as stopped).

Also require all of the following.

* On unmodified notes, at least 85% gated abstention among originally
  unsupported cases (minimum 15 such cases), at least 80% gated accuracy
  among originally supported cases (minimum 10), and no net loss of supported
  passes versus unfiltered Qwen. No credit for abstaining on answerable notes.
* Primary paired changes in directly sufficient notes and supported task
  passes versus plain must each be at least +10 percentage points and have
  positive lower 95% whole-page bootstrap bounds. Require at least 80%
  primary accuracy conditional on sufficient notes. Report every denominator.
* Validate custody, complete pairs, all support labels and caps. Reject
  changing grades or rerouting after results. Resample the 60 target pages
  10,000 times. Report sensitivity grouping shared retrieval pages.

All gates are conjunctive. A failure holds writer training. Even a pass is
limited to this attribute task and needs independent verification before any
writer action. The diagnostic lane cannot authorize training.
