# AFG-05: learned draft-depth router and cost-aware drafting objective (registered)

Prospective. Builds on the AFG-04 cell A receipts on the same native
checkpoint and token panel. The verifier stays frozen; every routed or
cost-aware decode must equal the independently checked greedy stream.

## Router

Arms per speculative round: serial; suffix repetition at k in {1, 2, 4};
each AFG-04 fixed-depth drafter (readouts at 2, 4, 6, 8, 12, 14 visits,
trained and untrained) at k in {1, 2, 4}. Decode-time features only:
position since the prompt, prompt length, trailing run length and its
log, and the top-two margin and entropy of the newest verifier logits
available before drafting (those that predicted the last committed
token). No feature reads a token the decoder has not committed.

Cost per arm comes from AFG-04's synchronized per-call measurements
(verifier call by width, draft call by schedule and k). Utility of an
arm at a cut = (1 + accepted tokens, capped at k) / cost in ms, using
the verified teacher-forced acceptance AFG-04 records for every legal
cut; for k < 4 the acceptance is read from the first k positions of the
k = 4 draft, which the offline table approximates.

Model: multinomial logistic router over arms trained by maximizing
expected utility on the train cuts, L2 strength chosen on CAL cuts from
{0, 1e-3, 1e-2, 1e-1}. Controls: serial, the best fixed arm on CAL, and
the per-cut oracle (an upper bound, not a policy). Offline result:
development tokens per ms under argmax routing, 95% intervals resampling
source documents. Online result (GPU run, queued through vramorama):
routed decoding on the development split with three timed repeats,
exact parity, per-row timing and the same grouped intervals, against
serial, suffix repetition, untrained drafters and every fixed-depth
drafter decoded in the same cell.

## Cost-aware post-training objective

For a drafter's k-token block with draft probabilities p_j of the
verified teacher tokens, expected accepted tokens are
E[a] = sum_j prod_{i<=j} p_i. The objective maximizes measured tokens per
millisecond: loss = -log((1 + E[a]) / (draft_ms + verify_ms)) + lambda *
cross-entropy, lambda in {0, 0.1, 1}. A soft depth mixture with router
probabilities pi_d maximizes sum_d pi_d (1 + E[a_d]) / sum_d pi_d cost_d
to train router and drafters jointly. Same draws, clipping (1.0), update
count, held-out acceptance checkpoints and failed-fit rule as AFG-04.
Compared against the cross-entropy drafters of AFG-04 at the same
learning rate per depth.

## Bounds and reporting

FP32, RTX 5080 under a vramorama lease, thermal gate, watchdog (12 GiB
process-tree RAM, 10.5 GiB free VRAM at start, 11.5 GiB dedicated and
1 GiB shared GPU memory, 95 C), 256 MiB host teacher KV, two threads,
3,600 s per cell. Failure receipts for every stopped cell. The sealed
AFG-04 test groups are not read. Implementation: `afg05_router.py`
(CPU fixture, refit replay audit, offline mode on AFG-04 receipts).
