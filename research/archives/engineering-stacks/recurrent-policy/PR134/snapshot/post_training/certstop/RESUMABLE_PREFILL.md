# DG-CERTSTOP-03: resumable core with depth-specific answer branches

Implementation: resumable_prefill.py. Tested Git blob 2d05ffb7e483ba72412e8d948397d6749d77475b. CPU PyTorch reference using the archived compatible 14-block engine (engine.py SHA-256 9a8398c32ec3768a8cb4516ebd414f41d9cabbf38cc3817c74624759f866060b). No Rust native ABI changes and no trained-weight run.

## Exact reuse contract

At answer=1, the logical block word is (0, (1..10)^d, 11, 12, 13). For fixed tokens, the causal core prefix at any depth is independent of the number of future repeats. Save the core frontier and distinct KV slots for every executed logical visit. On depth increase, append only newly requested core visits on the saved frontier, then regenerate all three tail blocks. A fresh answer branch overwrites only visible suffix positions. The earlier branch's tail is never reused. Sequential single-owner operation; no batch or concurrent branch claim.

SharedPrompt.open(d) restarts decoding from the current fixed prompt, allowing deeper greedy choices to diverge. SharedPrompt.promote(d) commits the already-fed generated history, including its saved per-token core states and logical-visit KV prefix, and extends that history's core. This is conditional continuation given the same token history; it does not establish equivalence to unconstrained deeper greedy decoding before the committed history. Prefill and incremental decode may differ slightly in floating-point arithmetic.

For a P-token prompt, k increasing depths d_j and maximum D, cold prefills cost P*sum_j(10*d_j+4) block-token visits. Shared prefills cost P*(1+10*D+3*k). Decode work remains charged in both arms. For depths 1,2,4,8,10, cold cost is 270P, shared cost 116P, a saving of 154P. Promotion from d to e costs P*(10*(e-d)+3), for the committed P-token history, excluding already-incurred work. KV/frontier reservation is bounded; kernel temporaries, transient tensors and process RSS are outside that bound. Block visits are not wall-time or FLOPs.

## Local receipt

Run: python post_training/certstop/resumable_prefill.py --engine /path/to/compatible/engine.py --out fixture.json

Seed 2911, width 32, 14 physical blocks, 9 prompt/generation length pairs, 45 depth branches. The 270 greedy logit comparisons had zero maximum absolute error and identical greedy tokens; 18 forced-divergence comparisons passed the stated tolerance. Across the 9 sweeps: 122310 cold versus 59478 shared block-token visits. Four fixed-history promotions and four post-promotion decode checks passed; maximum absolute logit error 7.62939453125e-6 and top-token agreement. Three negative controls passed. This is synthetic random-weight CPU evidence, not Baby Goblin task accuracy.

## Actual checkpoint custody

Stage 100M completed: MoralityLabAI/DataGoblin commit 4c03b73c3d66b18d7f95c34b4db6f09508651e23. Private HF repository AlephFunk/aleph-10b-stage-100m-checkpoints, runs/stage_100m_tpu_v5e1/group_0383_bd4563db4b30; manifest SHA-256 722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301. This is a training checkpoint, and native inference needs an independently hashed native export. The earlier 2e40e32d... export belongs to 10M and is not interchangeable. Current runtime cannot access private HF weights or the user's local host; no actual checkpoint or task rollout was executed. Next checkpoint test should compare cold and resumable generation at matched depths and verify top-token/logit parity, full memory, time and certified-task coverage before any trained-model promotion.
