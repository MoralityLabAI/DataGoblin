# CAD-02: matrix-free recurrent transformer adjoints

Run `python research/categorical_adjoint/cad02.py > cad02-receipt.json` under CPU PyTorch 2.10.0.

The explicit VJP composes causal two-head attention, fixed RoPE, RMSNorm, SwiGLU, residual connections, trainable embedding and shared readout. It accounts for intermediate losses and initial-state parameter dependence. No dense Jacobians; no autograd in explicit backward. PyTorch still provides forward tensor operations. No production architecture or native backend claimed.

For losses L_t and initial state E(w), accumulate a_t = D_h L_t + A_t^T a_{t+1} (with consistent visit indexing), and grad = D_w E^T a_0 + sum_t B_t^T a_{t+1} + sum_t D_w L_t. Checkpointed reverse recomputes an identical segment before applying the same pullbacks, holding shared weights fixed until the backward pass ends.

## CPU pilot

60/60 gradient comparisons, three seeds and depths 1/2/4/8/16/32/64, four candidate checkpoint intervals (deduplicated). Max component difference 1.509903313490213e-14, max relative L2 error 8.40384455377722e-16. Single-threaded float64 run ~16.1 seconds.

Depth 64, seed 11:

| Interval | Forward-end retained bytes | Accounted peak forward state bytes |
|---:|---:|---:|
|1|918400|918400|
|4|15232|71680|
|8|8064|121856|
|64|1792|918400|

The accounting deduplicates tensor backing storage, excludes parameter storage and counts scheduled checkpoint and local segment tensors. It does not measure process RSS, transient operator workspace, or autograd memory. Checkpointing is a known algorithm, also available with autograd. Under uniform cache size C, checkpoint state H, interval k, and T visits, leading scheduled storage is O(TH/k + kC); a continuous optimum is sqrt(TH/C), rounded and validated for actual tensor sizes. Recomputed arms add T block forwards. No novel asymptotic claim.

Training: 160 Adam steps, depth 4, width 16, 3 seeds, 512 train and 256 dev examples selected without replacement from a finite catalog of 1024 distinct world/query pairs (same worlds may occur with different queries; unused 256 reserved). Same initialization, minibatches and optimizer equations. These are stand-alone toys, not integration with the existing production DataGoblin gyms.

|Task|Autograd mean dev accuracy|Explicit checkpoint mean dev accuracy|Max final weight component difference|
|---|---:|---:|---:|
|Two-hop pointer|0.6861979166666666|0.6861979166666666|1.3322676295501878e-15|
|Two-bit XOR constraint repair|0.5794270833333334|0.5794270833333334|8.26942680998144e-15|

The explicit checkpoint arm averaged about 30% more training wall time on this toy. Comparison to equally checkpointed autograd, hardware profiling, and disjoint world-level splits remain open.

## Next gate: CAD-03

1. Matched autograd checkpoint policy and isolated subprocess peak RSS, warmed repeated timing with fixed thread count and data. Sweep widths, batches, sequence lengths and depths; include float32 and bf16 where supported.
2. Add JVPs, directional finite differences and inner-product duality checks; formalize the recurrent adjoint and checkpoint equivalence.
3. Test loop-local selective approximation with numerical residual and conservative norm budget; charge the cost of obtaining a bound. Investigate matrix-free equilibrium solves with separate objectives and conditioning gates.
4. Add optimizer-state derivatives with continuous data weights, matched discrete intervention baseline, and held-out data-value prediction. Use actual DataGoblin task manifests and disjoint worlds before claiming downstream benefits.
5. Port exact primitives to a standalone CPU or native HRX backend only after these gates. No paid compute needed.
