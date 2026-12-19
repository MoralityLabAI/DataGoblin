# BPD-INFER-01 Architecture Specification: Extended Loop Schedule Algebra

## 1. Extended Loop Schedule Algebra

We extend the LoopedTransformers Loop Schedule Algebra to explicit adaptive inference:

$$\mathcal{A} = (S, \Phi, w, \rho, g, \sigma, \pi)$$

| Symbol | Operator | Role in `Agonist/bpd_infer/` | Exact vs Approximate Classification |
|---|---|---|---|
| $S$ | State space & KV geometry | `StateSpaceSpec`: width, GQA heads (`16/4`), `14` physical blocks (`[0, (1..10)^K, 11, 12, 13]`), `999,352,320` physical params, physically distinct per-visit KV caches (`10K + 4` KV pairs). | **Structural invariant** (Theorem 4 proves shared-KV aliasing breaks exactness). |
| $\Phi$ | Physical block operator | `BlockOperatorSpec`: shared physical blocks with persistent pre-cast BF16 weights and shared-entry (`block 0`) incremental loop continuation across $K \in \{1,2,3,4,6,8\}$. | **Exact execution optimization** (`0.0` max abs error vs cold depth-$K$). |
| $w$ | Component selection | `ComponentSelectionSpec`: BPD read/write projector weights $w_k(h)$ selectively scaling BPD-aligned vs orthogonal delta subspaces $(V_{\text{bpd}}, U_{\text{bpd}})$ fit strictly on calibration roots. | **Approximate model modification** (evaluated against matched random, shuffled, and ordinary-SVD controls). |
| $\rho$ | Inference-time routing | `RoutingSpec`: active-batch / core-loop routing mask $\rho_k(h)$ compacting unhalted examples so halted roots execute zero further core blocks. | **Exact** when driven by fixed schedule; **Approximate** when coupled to adaptive $\sigma_k$. |
| $g$ | Gated residual updates & steering | `ResidualGateSpec`: epistemically gated update $h_{k+1} = h_k + g_k(h_k)\Delta_k$ (HG-EPD-07 state-dependent damping) and BPD low-rank residual steering $\Delta_k + \alpha \|\Delta_k\| v_{\text{bpd}}$. | **Approximate model modification** (evaluated against constant damping and permuted donor-gate controls). |
| $\sigma$ | Adaptive stopping | `StoppingSpec`: halting rule $\sigma_k(h_k) \in \{0, 1\}$ — fixed-$K$, confidence margin, prospective BPD $\widehat{\Delta V}_k \le 0$, shuffled-depth control, and retrospective oracle ceiling. | **Approximate** (adaptive); **Diagnostic ceiling** (oracle, non-deployable). |
| $\pi$ | Speculative drafting | `SpeculativePolicySpec`: Floodgates shallow $K=1$ drafter with BPD-selected rank-$r$ adapter directions verified by exact chunked target $K_{\text{verify}}$ with KV rollback. | **Exact execution optimization** when `exact_verification=True` (100% lossless greedy parity). |

## 2. Primary Target Geometry: Aleph Direct-A (`999,352,320` Parameters)

- **Physical blocks (`14`):** Entry shell `block 0` (`ff=8192`), shared recurrent core `blocks 1..10` (`ff=8960`), exit shell `blocks 11..13` (`ff=8192`), tied `embed`/`lm_head` (`49152 x 2048`), final `RMSNorm`.
- **Logical schedule at depth $K$:** `[0] + [1..10] * K + [11, 12, 13]` ($10K + 4$ executed block visits per token).
- **Per-visit KV footprint (BF16):** `2 * 4 * 128 * 2 = 2,048` bytes per token per visit (`28.0 KiB/tok` at $K=1$, `48.0 KiB/tok` at $K=2$, `168.0 KiB/tok` at $K=8$; `96.0 MiB` at $K=2, L=2048$).

## 3. FUSE-01..14 Inference Applicability Boundary

- **Excluded from inference speedup accounting (backward-pass-only):**
  - `FUSE-05..11`: `StepResidualPool`, independent factor adjoints, mask-only PGD scopes, calibration residual caches.
  - `FUSE-12..13`: CUDA BF16 residual storage and `_SharedCastPrimal.backward`.
  - `FUSE-14`: `FrozenProjectionCastPool` autograd saved-tensor deduplication (inference runs under `@torch.inference_mode()` with no saved backward graph).
- **Admitted exact inference optimizations:**
  - Persistent pre-cast BF16 weights (`0.0` error vs autocast BF16; halves memory bandwidth `3.81 -> 1.91 GiB`).
  - Shared-entry incremental multi-depth execution across $K \in \{1, 2, 3, 4, 6, 8\}$ (`0.0` error vs cold-$K$).
  - Exact Floodgates speculative drafting with target verification and KV rollback (`100%` greedy parity).
- **Explicitly non-accelerating exact form:** Dense $xW$ vs exact factored $(xV)U + xD$ adds $2r(d_{\text{in}}+d_{\text{out}})$ MACs; factored BPD execution only saves FLOPs when truncating/gating $D$ (strictly classified as an approximate model modification).

## 4. Reusable Agonist Backend API (`Agonist/bpd_infer/`)

- `Agonist.bpd_infer.backend.load_native_aleph_checkpoint`: Meta-device strict loader verifying SHA-256 and `999,352,320` parameters under `RAMWatchdog`.
- `Agonist.bpd_infer.backend.AgonistBPDInferenceBackend`: Unified execution interface supporting `forward_cold_k`, `forward_incremental_depths`, `fit_bpd_calibration`, `greedy_decode_serial`, and `speculative_decode_floodgates`.
- `Agonist.bpd_infer.campaign`: CLI entrypoint `python -m Agonist.bpd_infer --mode {ci-fixture|local-native}`.
