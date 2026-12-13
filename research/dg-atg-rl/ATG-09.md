# ATG-09: static-shape XLA qualification and blocked polynomial evaluation

2026-12-13. Verdict: CPU_XLA_REFERENCE_PASS; BF16_RETRY_REJECTED; TPU_UNQUALIFIED; KEEP_INCUMBENT. Research-only continuation of e4f9ec146541086d111c7b747387dc6d8817eebe. Read AGENTS.md. No model weights, training job, optimizer-state mutation, device allocation or generated runs committed.

## Source reconciliation

The previously missing Prime schedule and physical weight dimensions are now available on the separate DataGoblin branch research/dg-tpu-muon-03-gram-buckets at 61744388869340bed6a7634d0e8a6b45fd537901. Read training/aleph_next/muon01/{muon_variants.py,prime_buckets.py,tpu_gram03/VERIFICATION.md,tpu_gram03/cpu_probe.py}. The pinned Prime v0.12 coefficient table is in muon_variants.py, blob e3e18dccbb273228794bc8e58e57939715c70953. The independent verification report documents the actual six shape classes and the native TorchTPU qualification plan; it has not qualified native TPU execution. This continuation is the separate damped-polar research path. No production trainer edits and no merging of research branches.

| Physical shape | Count |
|---|---:|
|2048 x 2048|28|
|512 x 2048|28|
|8960 x 2048|20|
|2048 x 8960|10|
|8192 x 2048|8|
|2048 x 8192|4|

These are the 98 Muon matrices documented by that branch, not a live observation of the active TPU. The separate TorchTPU bucket path preserves the Prime direction and is the appropriate first throughput experiment. This JAX kernel changes the direction; it needs a distinct optimizer-quality study. Do not use a JAX result as native TorchTPU evidence.

## Mathematical reduction

Use the smaller Gram orientation, G=M^T M, and H=(G+eps^2 I)/c with c=1.02*(eps^2+min(trace(G),||G||infinity,||G||F)). In exact arithmetic, spec(H) is inside [a,1], a=eps^2/c. The 1.02 safety factor is a heuristic when G is computed in FP32. A certified degree-11 Chebyshev fit on [1/16,1] from ATG-06 can be evaluated with half as many square matrix products by switching to a blocked power representation.

Let T=(2H-(1+1/16)I)/(1-1/16), and write the dyadic polynomial as p(T)=sum_{j=0}^{11} b_j T^j. Group it into four polynomials B_j=b_{3j}I+b_{3j+1}T+b_{3j+2}T^2:

    p(T)=B_0+T^3(B_1+T^3(B_2+T^3 B_3)).

Compute T^2 and T^3 once, then three block Horner products. This is five square GEMMs instead of ten for the original Chebyshev recurrence. Both require the initial Gram and final rectangular multiplication. The exact-rational Bernstein certificate in the earlier source verifies sup |1-x p(x)^2| < 0.002 over the entire interval, with p positive. Actual computed residual bound ~0.0018195523, corresponding to a conservative ideal relative error ~0.0009102 with the tighter square-root inequality. The proof covers the rational polynomial, not roundoff in its power conversion or XLA execution.

For the documented 98 physical matrices, counting two FLOPs per multiply-add and assuming every matrix meets the interval gate, the ideal blocked-polynomial work is 13.2317 TFLOP per direction sweep versus 19.2823 TFLOP for ten square products (31.38% lower modeled arithmetic). A fixed five-step coupled Gram NS sweep is 25.3328 TFLOP, but may miss its error budget. None of these counts include reductions, transfers, HBM, dtype costs, or dispatch, and the different direction target prevents a throughput comparison against unchanged Prime.

## Static-shape implementation

xla_damp.py implements per-matrix normalization and a batch-wide conservative spectral bound. XLA control flow selects a common path across the batch to avoid host scalar synchronization and per-matrix branch expansion. The preferred FP32 path selects blocked degree 11 when a>=1/16 and NS would need at least two iterations; otherwise, it runs the smallest coupled NS count with ideal relative error <=0.005, capped at 12. This is a bounded-work selection rule, not a compiled-time speed guarantee. Invalid damping, nonfinite results or an insufficient iteration budget return code 3 and a zero sentinel; a caller must treat this as rejection and must not advance optimizer state. No integration with a trainer exists.

The diagnostic mixed path attempts BF16 operand/FP32 output blocked polynomial when a>=1/16, measures max over the batch of min(||ZHZ-I||F,||ZHZ-I||infinity) in FP32, and falls back to the FP32 polynomial if this exceeds 0.005. This residual test is a conservative engineering heuristic, not a complete finite-precision certificate; positivity/commutation of Z and rounding-error bounds would also be required for rigorous a posteriori guarantees. Since the mixed path failed the heuristic in every eligible batch below, prefer FP32 and avoid wasted retries.

Both kernels use lax.cond/fori_loop, no host scalar decisions inside jit. HIGHEST dot precision and FP32 preferred output do not assert any particular TPU MXU implementation. Static-shape StableHLO lowering succeeded for batch size 2 at all six physical shapes using abstract input specifications. This checks front-end graph lowering only, not backend compilation, HBM use, execution or time at those dimensions.

## Local CPU audit

Python 3.13.5, JAX 0.9.0.1, CPU device, NumPy 2.3.5. Three scaled shapes (64x64, 64x256, 280x64), a dense and rank-eight-plus-noise matrix per batch, four eps/sigma_max values (0.1,0.5,1,2), one public fixture seed 991, 24 total matrix cases. The exact SVD is used only to set damping and generate the FP64 target reference; no SVD in the timed kernels. These damping levels are synthetic, not inferred from an RL rollout.

| Rule | Cases <=1% target error | Worst relative Frobenius error (%) |
|---|---:|---:|
|Fixed FP32 Gram NS5|20/24|13.7869|
|Condition-matched FP32 NS|24/24|0.01781|
|FP32 blocked-poly / NS selector|24/24|0.06819|
|Mixed retry / FP32 fallback selector|24/24|0.06819|

The blocked polynomial was selected in 9/12 batches. NS needed nine iterations on all three weakest-damping batches. On the nine polynomial batches, the worst observed relative difference between FP32 blocked and original Chebyshev evaluation was 3.07e-7, or 0.0000307%. All nine mixed-polynomial attempts were rejected by the heuristic residual test (observed residuals ~0.00717 to 0.02394); the returned outputs used FP32. Thus the apparent success rate of the mixed retry route is not BF16 qualification. Unit tests exercise both rectangular orientations, coefficient certificate, zero matrix, tiny-damping rejection, negative/zero/nonfinite damping rejection, and reference parity.

Illustrative synchronized CPU JIT timing, seven warm calls per case after a first invocation, median of per-case medians:

| Rule | Median warm ms per batch |
|---|---:|
|Fixed NS5|0.4008|
|Condition-matched NS|0.4091|
|FP32 selector|0.4183|
|Mixed retry selector|0.5081|
|JAX Prime coefficient transcription|1.5271|

Median paired matched-NS/FP32-selector speed ratio 1.093 (all cases), 1.087 (nine polynomial cases). Ratio of median times differs because timings vary by case. CPU timings are noisy, taken in fixed order, and do not demonstrate a sustained speed win. First calls of the FP32 selector for the three small shapes, including compilation, ~369-510 ms. No host transfer timing, gradient-estimation cost, optimizer state update or training throughput measurement.

### Prime direction comparison

The JAX script transcribes the pinned five BF16 coefficient updates with explicit rounding. It was not checked bitwise against native torch.addmm or TorchTPU. Its direction differs from the damped polar even if each is computed exactly. Observed cosine between FP32 damped direction and this Prime-style transcription was 0.856-1.000 for dense matrices and 0.349-0.528 for low-rank fixtures. No Prime-equivalence claim. Scaling to equal RMS cannot eliminate these angular differences. The timing of this transcription must not be interpreted as a speedup over the incumbent at matched optimizer semantics.

## Reproduction, status and next gates

From this directory with JAX, NumPy, SciPy, PyTorch and pytest installed (no downloads triggered by the scripts):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q pilot.py recurrent.py tensor_trust.py poly_damp.py uncertainty.py adaptive.py xla_damp.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python xla_damp.py

Actual local test invocation: 11 passed in 12.49 s. Experiment executed successfully, JSON parsed. py_compile/compileall for xla_damp.py passed. Tested local Git blob 8c46b3f33399b900c26dd75942d07b6e9323f203, verified against connector readback at 8817b9c34ae0c444506903e275e9c2e9ad477dc6. Full repository pytest and Ruff remain blocked: git ls-remote failed with "Could not resolve host: github.com" and Ruff is absent. No generated JSON committed. User-selected prior 1% target retained; new 0.5% ideal NS budget, degree/block selection, 1.02 guard and 0.005 residual cutoff are exploratory author choices.

The next device study should keep two tracks separate:
- Unchanged Prime pretraining throughput: use the already prepared research/dg-tpu-muon-03-gram-buckets at the pinned commit above, follow its documented native kernel gates, actual operator CU/HBM limits, and immutable checkpoint continuation requirements. Do not change precision/normalization or zero live momentum. First validate native scalar vs bucket; only then consider scratch continuation with matched data, group-time, NLL, positions/s and restart evidence.
- AC-Muon RL: run the FP32 selector on captured or synthetic appropriately sanitized gradient fixtures in a separate authorized device trial. Audit damping distribution, independent FP64 reference error, HBM, dispatch and compilation. Compare against matched-fidelity damped NS, not Prime as a performance-equivalent reference. For any training comparison include Prime and AdamW, raw plus KL, match data/rollout budgets and tune learning-rate/RMS fairly. Reject if the 1% accuracy or finite output gates fail. Keep default optimizer unchanged until an independent reward or held-out-loss improvement per unit compute is established.

The next mathematical study (ATG-10) should remove dense Jacobian construction from Tensor Trust. Use matrix-free JVP/VJP edge maps and a warm-started approximate dual, with exact prefix KL and raw-gradient baselines. No Schanuel-dependent learning theorem or exponential decision algorithm has been obtained yet.
