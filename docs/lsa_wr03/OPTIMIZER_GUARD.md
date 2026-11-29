# WR03B: optimizer-aware trace guard

Motivation: WR03A observed one actual AdamW directional-descent violation among 24 sampled states despite zero raw violations for the budgeted rule. WR03's held-out results favored terminal-only supervision. The following is a bounded exploratory test of whether a stricter optimizer-aware rule is useful at all.

For each minibatch, snapshot parameters and AdamW state and trial the grid {0, 1/16, 1/8, 1/4} from that same state. The largest coefficient is eligible only if its actual terminal directional descent and finite same-batch terminal loss decrease are both at least those of the zero-weight reference. If the reference is nonpositive in directional descent or increases same-batch loss, choose zero. The rule constrains measured trials, not the unknown population loss or a continuous optimum. Future minibatches and optimizer states may change.

Terminal, fixed (1/4), and guarded arms perform the same four counterfactual trials and one committed update per minibatch. This deliberately matches trial overhead; the terminal arm is not an optimized terminal-only runtime baseline. Nominal training costs exclude the four discarded trial steps, state copying and additional evaluations; receipts separately count trials and elapsed time. This is a mechanism test, not an efficient production optimizer.

Smoke: two updates, one seed, two architectures. Pilot: 24 models, four seeds (631,641,647,653), 300 updates, checkpoints at 100 and 300. Shared fresh panel seed 290201 excludes reconstructed WR01 and WR02 roots and the WR03 pilot. Same initialization and batch order across arms. One panel and four seeds establish only exploratory paired evidence. Primary descriptive comparison: guarded vs terminal-only at step 300, target and macro OOD, with guarded vs fixed and selected weight distributions as diagnostics. Retain negative results. Do not promote based on local descent guarantees.

CPU only; no paid model API calls, live Aleph mutation or corpus admission. Workflow is gated on real CPU smoke and audit state-restoration tests.
