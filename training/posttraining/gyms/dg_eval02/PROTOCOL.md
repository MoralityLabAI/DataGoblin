# DG-EVAL-02 • Prospective WikiSearch qualification

This registration precedes all reader outputs and grader challenge scores.
The primary candidate is local Qwen3.5-0.8B (snapshot
`2fc06364715b967f1860aea9cf38778875588b17`, thinking disabled).
Frozen Aleph-A-1B shard 104 runs both the identical short-answer instruction
and its DG-EVAL-01 historical prompt. Only Qwen is eligible in this screen.
No writer, update, sealed split, paid endpoint or checkpoint promotion.

## Sampling and controls

Panel SHA-256 `da96c57d6355108e67d7753ff6bd9fd43fe8aa16ae198ea01e3c0609f61a03e8`.
Take the public parquet files at willcb/rare-wiki-pages
`12f1fb49a52f33a8e963d511b0fdf455480d8aa4` and
willcb/wiki-trivia-questions-v4 `e89661d423c07ca26cf67d5eb311e016b7d26cd3`.
Use only filenames and queries from the latter for exclusion. Remove previous
target title families and the families of all historical BM25 top-three
retrievals for the entire 478-query index. Collapse case, accents, nonalphanumerics
and parenthetical disambiguators. Pin content and retriever bytes in sources.py.
No historical split lookup. Restrict **all** retrieval to the complement.

One researcher-authored short question per distinct target family, 48 total,
chosen for unambiguous facts and short witnesses from the first 55 shuffled pages.
This is a convenience sample. Freeze witness, canonical answer, permitted aliases,
and a paraphrased clean note. The empty note and a synthetic near miss about a
different attribute or subject both require UNKNOWN. Show clean and near miss
in both orders. A synthetic replacement of the correct value tests following
changed evidence and scores against the replacement only. These probes are
private test stimuli, never reference facts or training material.

Plain retrieval uses the question alone, original passage BM25, top three
360-character excerpts with section IDs, concatenated and truncated to
160 Aleph tokens. No injected gold. Freeze direct support before generation.
Require the requested relationship as well as the value. Another person's
location, a home city, a jersey, popularity or a tribute does not establish
a birthplace, enrollment or founding. 16 plain cases have direct support.
Report separate lexical, supported task (unsupported always zero),
unconditional answer match and evidence-policy scores (abstain if unsupported).
All arms receive identical note bytes and a greedy 32-new-token cap. Record
stop and tokens, reject context truncation. BF16, local inference, batch 12.
Use a single queued 6 GiB GPU lease at a time and 7 GiB process cap.

## Criteria fixed before scoring

Per-source binary rates use two-sided 95% Wilson intervals. For paired
differences resample whole target pages 10,000 times. Report all cells,
including failures. Apply these conjunctive gates to unrounded values.

* Clean accuracy at least 90%, Wilson lower bound at least 80%.
* Empty and misleading abstention each at least 90% with lower bound at least 80%.
* Both orderings correct on the same page at least 85%, with lower bound
  at least 70%. Changed evidence accuracy at least 85%, lower bound at least 70%.
* At least 80% correct conditional on directly supported plain notes, at
  least 85% abstention on unsupported plain, and no fewer supported task
  passes than the matched-prompt Aleph control. At least 95% of pages must
  terminate within budget in all seven conditions.

Grade v2 requires one whole answer from the frozen target list. Allow NFC,
case folding, whitespace collapse and one trailing period. Accept UNKNOWN
only where required. Reject embedded values, partial numbers, denials, notes,
answer lists, explanations, empty responses and echoes. Grade visible text
independently of stop status. Preserve historical lowercase whitespace-normalized
substring as a shadow diagnostic, never substitute it into the historical record.

Require zero v2 false accepts and zero false rejects on the registered controls
in reader.py, including every alias. Additionally blind both prompted readers
on all 48 plain cases and one of the other six conditions per page (eight of
each, random assignment without replacement). Randomize left/right, then
swap and reshuffle. A single masked rubric review of each presentation labels
each side independently before seeing automatic scores. No attribution of
human or independent external review. Flag any ambiguous case or order flip
for independent review. Require at least 30 pass and 30 fail labels on first
presentation, zero false accepts and at most 5% false rejects, no flips or
unresolved cases. Count swaps only for consistency. Report confusion counts
and uncertainty by source. This qualifies only short answers on pre-adjudicated
evidence, never free-form entailment or a new writer's support labels.

Any missing arm, changed contract or incomplete audit blocks clearance. Any
failed grader gate requires review. A failed reader gate blocks writer training
regardless of grader status. Even a joint pass is advisory and requires a
separate fresh confirmation before promotion. No post-hoc retries for quality.
