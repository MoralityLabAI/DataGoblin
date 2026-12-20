# Aleph loop tournament | What should transfer to Bet?

**Keep the direct two-pass core as the reference for the proposed 2B pilot.** The local-loop candidate, A2, cleared both cost thresholds during selection. On the locked final it spent slightly more active compute to reach the shared loss and trailed by 0.000628 nats per byte at equal exposure. Later dev comparisons favored different block orders at different initializations. There is no demonstrated reason to replace the direct core.

**First experiment to fund** — stagger the second visits to the ten shared blocks. It tests whether the distance between visits matters while keeping the matrices, parameter count and number of visits fixed. The three designs below are proposals. None ran in this tournament.

## What the comparison measured

The reference traverses blocks 1–10 twice. A2 traverses 1–5 twice, then 6–10 twice. Both use one prelude, 20 shared-core visits, three coda blocks, a tied vocabulary projection and full gradients through both visits. The scaled reference has 119,232,640 parameters at width 640. Muon updates all 70 core matrices. AdamW updates the remaining parameters.

Each arm restarted at pack zero of the verified 90M Aleph continuation, without wrapping. A full update used eight 2,048-position packs. We summed next-token negative log likelihood over identical targets and divided by their exact UTF-8 bytes, excluding masked spans, separators and padding. Lower is better. Dev used 59 documents, 43,022 targets and 194,965 bytes. Only the locked final pair used the separate 48-document confirmation panel.

**Read the ratios as reference cost divided by candidate cost.** A larger value favors the candidate. Each comparison uses the lowest loss reached by both running minima. The first crossing uses an observed point or linear interpolation in log cost between adjacent observations. Disjoint ranges give no estimate. Both ratios must reach 1, at least one must exceed 1, and the stability and reference-learning checks must pass. Active training FLOPs exclude scoring, optimizer work and recomputation. Elapsed time at each update includes preceding evaluations. Total GPU charges also include final scoring and state transfer.

## Why the selection result did not carry through

| A2 comparison | Shared nats/byte | Time ratio | Active FLOPs ratio | Result |
|---|---:|---:|---:|---|
| 81M scout on dev | 1.635821 | 0.9712 | 1.2422 | Time below parity |
| 119M semifinal on dev | 1.374243 | 1.0766 | 1.0104 | Both passed |
| 119M locked final on confirmation | 1.531374 | 0.3209 | 0.9968 | Both below parity |

**The semifinal depended on a single measurement.** Only one of A2's 25 observations reached the reference's best loss. A2 recorded 1.363928 at update 300, then ended at 1.385512. The reference ended at 1.374243. The registered first crossing still counts. For the next experiment, also require evidence that the gain persists.

**The final had unequal exposure.** At 2,473,984 tokens, the reference scored 1.530746 and A2 scored 1.531374. The reference subsequently trained for another 114 updates, reaching 4,341,760 tokens. Comparing the two terminal losses directly would inflate the gap to 0.086596. At the shared loss the costs were 3.17630 versus 3.18656 active PFLOP and 539.36 versus 1,680.92 seconds, reference first. The RTX 5080 Laptop GPU had 0.00 GB in use at reference launch and 8.76 GB at A2 launch. The time ratio cannot identify an architectural slowdown.

**Extra passes did not rescue A2.** The terminal A2 checkpoint scored 1.515958, 1.533156 and 1.549110 on dev at two, four and six passes. Only A2 received this diagnostic. Keep two visits for the next matched comparison.

## The same-seed reruns

The letters identify different initializations. Rows sharing a letter reuse the same seed. All losses below are dev scores at exactly 819,200 tokens. Positive gaps favor BASE. Cost ratios use each pair’s own shared threshold.

| Run order | BASE | A2 | A2 minus BASE | Time ratio | FLOPs ratio |
|---|---:|---:|---:|---:|---:|
| R · A2 first, contention | 1.646263 | 1.650510 | +0.0042471 | 0.3715 | 0.9389 |
| X · A2 first, replacement BASE | 1.652598 | 1.651603 | -0.0009953 | 1.7607 | 1.0232 |
| Y · BASE first | 1.657116 | 1.657804 | +0.0006886 | 0.8349 | 0.8886 |
| Y · A2 first | 1.656780 | 1.657731 | +0.0009505 | 0.8777 | 0.8774 |

- **X favored A2** at all five matched checkpoints against the replacement baseline. The original baseline hit contention after 38 updates. The replacement ran in a separate session. Its unusually high time ratio is weak evidence for a speed advantage.
- **Y favored BASE** at all five checkpoints in both orders. When A2 ran first, both arms took about 97 seconds to finish 50 updates. The difference in time to the shared loss mainly reflects when the curves crossed it.
- **The reverse order at X is incomplete.** BASE finished at 1.652645. A2 stopped on a competing GPU client after 15 updates and 245,760 tokens. One A2 observation cannot support an endpoint comparison. No historical curve was substituted. The R pair also encountered contention after launch.

The completed repeats do not establish a seed-independent winner or a clean order effect. In shallow intervals a small loss shift can move the interpolated crossing substantially. The earlier selection result and the single locked final remain separate from these repeated dev observations.

## What was already tried

The tables use the same units and cost convention as above. Rows can have different targets. A time cap allowed different token counts, so terminal scores alone do not rank sample efficiency.

### Eight scouts against the 81,345,024-parameter reference

The reference ended at 1.631832. No scout cleared both costs. C2 mixed 10% second-next-token supervision into eligible targets. It reached the reference loss fastest, with a higher active compute cost. A2 had the strongest FLOPs ratio.

| Intervention | Final | Best | Shared loss | Time | FLOPs |
|---|---:|---:|---:|---:|---:|
| C2 · Two-horizon targets | 1.621241 | 1.621241 | 1.631832 | 1.0845 | 0.9552 |
| A2 · Two local loops | 1.635821 | 1.635821 | 1.635821 | 0.9712 | 1.2422 |
| B2 · AdamW on shared keys and values | 1.638476 | 1.638476 | 1.638476 | 0.9374 | 1.0883 |
| D2 · Half weight on repeated tokens | 1.647855 | 1.646571 | 1.646571 | 0.8446 | 0.9883 |
| B1 · Normalize shared MLP update rows | 1.666771 | 1.666771 | 1.666771 | 0.5935 | 1.2114 |
| D1 · Document-length weighting | 1.701087 | 1.701087 | 1.701087 | 0.5102 | 0.9940 |
| C1 · Sparse early readout | 1.716920 | 1.716920 | 1.716920 | 0.4833 | 0.9920 |
| A1 · 15% prelude reinjection | 1.862734 | 1.862734 | 1.862734 | 0.3693 | 1.1305 |

### Scaled candidates against the direct 119M reference

The reference ended at 1.374243. B2 also passed both thresholds, with only a 0.11% margin on compute. It received no confirmation test. Neither composition passed both thresholds. C2+B2 paid a large time cost despite near parity in active FLOPs.

| Intervention | Final | Best | Shared loss | Time | FLOPs |
|---|---:|---:|---:|---:|---:|
| C2 · Two-horizon targets | 1.396362 | 1.364564 | 1.374243 | 1.1202 | 0.9983 |
| A2 · Two local loops | 1.385512 | 1.363928 | 1.374243 | 1.0766 | 1.0104 |
| B2 · AdamW on shared keys and values | 1.393539 | 1.368499 | 1.374243 | 1.0660 | 1.0011 |
| C2+B2 · Two horizons with adaptive KV | 1.470788 | 1.460818 | 1.460818 | 0.7625 | 1.0025 |
| C2+A2 · Two horizons with local loops | 1.460335 | 1.460335 | 1.460335 | 0.7253 | 0.9066 |

## Three algorithms to test next

These are untried configurations in the 28 recorded attempts. The claims below are hypotheses about this model, with no claim of novelty outside the tournament. Test one change at a time.

### 1. Stagger the second visits

BASE separates the two visits to each block by ten positions in the execution order. A2 separates them by five and finishes one half of the stack before beginning the other. To test an intermediate schedule, execute these one-based block IDs in sequence.

```text
1 2 3 4 5   1 6 2 7 3 8 4 9 5 10   6 7 8 9 10
```

Every block runs exactly twice. The distances between visits range from five to nine. Later blocks can start processing before all early blocks have finished their second visit. This might retain A2’s early refinement while reducing the abrupt split at block five.

**Control and rejection.** Compare with BASE and A2 using the same weights, update rules and 20 visits. Assert the order and visit counts before launch. The candidate adds no parameters or block evaluations. Reject it if its terminal advantage disappears across seeds or if it misses the cost rule below. A gain would support this schedule, without isolating distance from ordering.

### 2. Let each visit rescale its inputs

A shared block sees different activations on its two visits. Keep the direct order and give each core RMSNorm a learned vector `d` initialized to zero. Apply gain `g + d` on visit one and `g − d` on visit two. Use the existing no-decay AdamW norm group. This adds 10 × 2 × 640 = **12,800 parameters** at width 640. The original gain `g` still learns from both visits. The difference vector receives the contrast between their gradients.

**Control and rejection.** With `d` frozen at zero, check that initial logits and gradients of the shared parameters match BASE to the chosen precision. Log the ratio of the norm of `d` to the norm of `g` by layer. If the candidate appears to win, rescore the same dev checkpoints with `d` disabled. An unchanged result weakens the claim that visit-specific scaling is needed at inference. Reject the training recipe if its measured benefit fails the cost rule.

### 3. Protect the refinement gradient when visits disagree

B1 changed row magnitudes after Muon and B2 changed the optimizer for keys and values. Neither separated contributions from the two uses of a shared matrix. First instrument only the ten core MLP down projections. Accumulate FP32 gradients `u` and `v` for the first and second uses of each matrix over the whole update, retaining all upstream gradient paths.

When their dot product is negative and `v` is nonzero, replace `u` by `u − (u·v / v·v) v`. Add `v` and rescale the sum to the original norm of `u + v`. Use the ordinary sum if either combined norm is zero or the gradients agree. Apply the original global clip and Muon update afterward. This favors the second visit only when the first would oppose it.

**Control and rejection.** Before training a candidate, verify that the instrumented sum reproduces BASE gradients and one optimizer step. Measure conflict frequency and the norm removed. Skip the intervention if conflicts are rare or tiny. A single extra FP32 buffer for those ten matrices costs about 68.4 MiB before temporary storage. Benchmark against both the instrumented sum and untouched BASE. Reject an apparent gain that depends on slowing down the control.

## Decision plan for the next budget

1. **Start with the schedule.** Use the 119M model, direct optimizer map, 500,000-position warmup, 0.000325 peak rate and the same ordered pack prefix. Use 819,200 tokens as a screening point, then require a matched 2,473,984-token comparison before drawing a transfer conclusion. Only 19 of its 50 updates start after warmup.
2. **Pair the runs.** Precommit to four fresh seeds and balance run order. Reserve the GPU, require idle checks and abort an entire pair on contention. Record time to the same update separately from time to the same loss. Charge all extra training work, including gradient manipulation, and report the unchanged model-only FLOP estimate separately.
3. **Require persistence.** Score every five updates in the last 30 updates and at the endpoint. Freeze one candidate before the longer comparison. As a proposed advancement rule, require lower terminal loss and both cost ratios at least one with one strict improvement on at least three of four same-seed pairs. Also require a lower median loss over the final three checks within each passing pair. Report all four outcomes and mark incomplete or nonoverlapping comparisons inconclusive. This screening rule does not establish statistical significance.
4. **Keep the old confirmation panel closed.** A future claim needs a newly frozen, disjoint holdout and a precommitted comparison. The proposed 2B model has not been trained in this study.

## Evidence boundary

The main bracket had 17 runs. Follow-ups added 11 attempts, including two contention aborts. Across all 28, the recorded charge was **347.85 of 360 GPU minutes**, leaving **12.15 minutes**. The replication plan needs a separate allocation. Neither a new training run nor another holdout evaluation was used to prepare this report.

The analysis used seven local run ledgers and the recorded score curves. It counted each physical attempt once, excluded aborted arms from paired estimates, and recomputed the 18 completed time and FLOP comparisons. This report publishes aggregate results only. Model states, panel text, hidden seeds and raw process logs stay local.
