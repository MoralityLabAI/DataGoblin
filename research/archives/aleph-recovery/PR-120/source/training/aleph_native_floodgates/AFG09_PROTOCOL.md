# AFG-09: recurrent information and amortization audit (prospective, not run)

Companion to AFG-04–08. Do not change their registered endpoints or sealed split.
Question: when does intermediate-state information become useful enough to reduce
end-to-end inference cost, and does compactification retain that information?

## Stage A: representation atlas

For each finished AFG-08 checkpoint, collect frozen target states at every native
visit on identical teacher-forced train and CAL cuts. Use bounded streaming
statistics and retain only sampled states on local disk. Fit train-only ridge
probes for future offsets 1–4, with rank 16/64/256 and full-width controls.
Use the same committed-token conditioning and indexing convention as AFG-06.
Compare against token-only, suffix repetition, shuffled-state (within document
and offset), and uncompressed heads. Match train sample counts and head budgets;
report parameter counts and fit time. Separate first and second visits to the
same physical block. Select ridge strength and rank on CAL only.

Report held-out per-offset cross-entropy, top-1 agreement with frozen greedy
targets, exact accepted-prefix length and survival curves. Future tokens may
serve as labels only. Probe quality is predictive evidence, not a causal claim.
A learned probe is not evidence of an intrinsically sufficient statistic.

## Stage B: amortization audit

For the best CAL head and router, record actual proposed blocks independently
at k=1,2,4. A k=4 prefix is not automatically equivalent to the draft produced
at k=1 or k=2 (mask length can change logits). Measure online synchronized
draft, full verification, crop, controller and projection/head time, plus
end-to-end wall time. Include vocabulary projection cost even when there are
zero draft block visits. Retain serial, repetition, best fixed depth and
uncompressed-head controls. Compute aggregate emitted tokens / aggregate wall
time, not the arithmetic mean of per-cut rates. Account for terminal rounds,
EOS and output caps. Offline teacher cuts are a diagnostic, not a policy
throughput claim, since a policy changes which cuts are reached.

Compare the AFG-05 soft survival surrogate with realized exact greedy acceptance.
For fixed measured costs, the log denominator in its per-arm objective is
constant in the head weights; demonstrate cost sensitivity via depth/length
selection or joint mixture, rather than claiming a changed fixed-arm gradient.
Use empirical per-round exact acceptance for evaluation.

## Stage C: research decision

At each checkpoint, apply AFG-07 unchanged. Report failed-quality checkpoints
as engineering evidence. On qualified checkpoints, estimate the CAL-selected
policy's development speedup and grouped paired 95% bootstrap interval
(resample source documents, 10,000 draws). Retain AFG-04's repeat gate and
exact greedy parity requirement. Proposed additional advancement gate: lower
95% speedup bound > 1.05 versus serial and > 1.0 versus suffix repetition;
otherwise keep serial/repetition eligible and report the failure. Report
results by category and token offset. Checkpoint trends are descriptive,
with one trajectory and no independent training replicates. Never reopen the
sealed set for iteration.

Only after this gate passes, propose a separate post-training ablation:
frozen backbone + head versus auxiliary multi-token loss versus cost-aware
joint router/head training. Match data, updates, and measured training budget;
evaluate language quality and reasoning task regressions as well as throughput.
Do not alter ongoing pretraining or infer a scaling law from five observations.

## Resource and provenance contract

Reuse AFG-04/08 FP32 parity, VRAMorama, watchdog, thermal gate and local
checkpoint registry. CPU fixtures first; GPU only under a lease. Preserve
checkpoint, panel, source and policy digests, per-round receipts and failure
receipts. No paid compute and no reads of active pretraining files.
Implementation and native execution remain pending. The 10M collapsed model
is a regression fixture; prioritize the first available quality-qualified
checkpoint for language claims.
