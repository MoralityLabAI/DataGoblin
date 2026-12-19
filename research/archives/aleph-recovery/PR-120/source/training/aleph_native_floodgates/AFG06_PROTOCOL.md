# AFG-06: compact recurrent states as inputs to parallel multi-token heads (registered)

Prospective. AFG-03 measured a 14-visit draft call at 83% of a 24-visit
verifier call, so any drafter that re-runs blocks pays most of a target
call. AFG-06 drafts from the verifier's own recurrent state instead: no
draft block visits at all.

## Representation

Hidden states of the frozen target after core pass 1 (visit 10) and core
pass 2 (visit 20), optionally after the coda (visit 23), captured by the
bit-exact instrumented append. Each is compactified by a PCA projection
(r = 64, deterministic sign) fitted on train teacher-stream states; the
known next token enters through a fixed PCA projection of the tied
embedding. Arms: pass 2 only, pass 1 + pass 2, coda only; r in {16, 64}.

## Heads and decoding

J = 4 parallel heads. At decoder state (committed tokens t, cache holding
t[:-1]) the newest hidden state predicted t[-1]; head j predicts the
token j + 1 places after t[-1] from [compact state ; compact t[-1]],
through a linear map to model width and the frozen tied readout. Heads
train with AdamW, clipping 1.0, learning rates {1e-4, 3e-4, 1e-3}
selected on CAL teacher-forced acceptance, per-update loss logged. A
round drafts k in {1, 2, 4} guesses from the heads, verifies them in one
target call, keeps the longest exact prefix and the target's bonus
token, crops the cache and reads the next state from the same call.
Every output must equal the independent greedy reference.

## Comparison and reporting

Same cell as serial and suffix repetition, and the best AFG-04
fixed-depth drafter decoded alongside. Report measured tokens per second
and speedup (three timed repeats, per-row timing), accepted prefix
survival by position, tokens per verifier call, head
multiply-accumulates per token, peak memory and 95% intervals resampling
source documents. FP32, vramorama lease, thermal gate, watchdog and
failure receipts as in AFG-04; sealed test groups untouched. Prepared in
`afg06_mtp.py` with a CPU fixture and refit replay audit; the native run
waits for AFG-04's result.
