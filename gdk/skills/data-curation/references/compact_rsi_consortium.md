# CompactRSI & Periodic Learning for Mechinterp-Steered Looped Model Consortiums

This reference encodes the empirically qualified curation, steering, routing, and sleep-phase
consolidation gates for periodic Recursive Self-Improvement (CompactRSI) over mechinterp-steered
looped model consortiums. All anchor metrics below come from frozen, independently audited CPU/GPU
experiments across the `CBS-20`, `CHS-01..03`, `AEG-02`, `CGC-02/03`, `FC-14/15`, `NOR-10B/C`,
and `DCF-25/26` research bundles.

## 1. Core architecture: Awake-phase execution vs. Sleep-phase consolidation

A periodic CompactRSI cycle alternates two strictly separated phases around a monotone certified
atlas $(Z_k, B_k)$ — where $Z_k$ is the union of verified exceptional/failure loci and $B_k$ is
the certified bound/horizon envelope:

1. **Awake phase (serving, steering, and logging):**
   - Looped consortium workers execute tasks while guarded by three lightweight, zero-retraining
     geometric monitors:
     - $Z_{\text{sep}}$: recurrent separatrix & saddle-node ghost boundary (halting & steering).
     - $Z_{\text{cond}}$: conditioning-tax & singular-tensor boundary (adapter & quantization guard).
     - $Z_{\text{cons}}$: three-locus consortium belief-propagation boundary (routing & abstention).
   - Every trajectory outside the safe interior emits a compact structured trace (public state,
     locus flags, steering/routing action, independent verifier receipt) into the offline sleep
     queue. No model weights mutate online.
2. **Sleep phase (mining, curating, auditing, and gated updating):**
   - Mine failure traces for new low-dimensional exceptional loci $Z_{\text{new}}$ using Regime-3
     Hybrid numerical-plus-exact certification (`CHS-03`).
   - Curate non-saturated, split-disjoint, conditioning-screened training slices (`curate` +
     `curation_audit`).
   - Train or redistribute adapters offline under explicit conditioning budgets (`CGC-03`) and
     relational feature representations (`FC-15`).
   - Consolidate monotonically:
     $$Z_{k+1} = Z_k \cup Z_{\text{new}}, \qquad B_{k+1} = \max(B_k, B_{\text{new}}).$$
   - Promote only after independent verifier replay passes all frozen selection gates.

## 2. Gate A: Anti-saturation & relational difficulty (`FC-14/15`, `CBS-20`)

Periodic self-training fails silently when its task generator saturates or when models exploit
shallow correlations that collapse on sharp OOD boundaries.

- **Saturation guard (`random_legal` ceiling):**
  - Measure a random legal action baseline at tight budget $K$.
  - Empirical anchor (`FC-14/15`): tightening RefutationBench from saturated `FC-05` to budget
    $K=8$ drove `random_legal` down to `13.2%`, exposing genuine model gaps (a live 3B local model
    scored `44.4%` zero-shot: `100%` on tensor witnesses vs `11.1%` on Vojta refutations, with
    `0` false certificates).
  - **Curation rule:** Flag any periodic curriculum slice with `random_legal_rate > 0.50` at its
    target budget as `saturated_curriculum`. Do not promote saturated slices as difficulty upgrades.
- **Relational/symbolic deficit preservation:**
  - Empirical anchor (`FC-15`): a trained MLP reached `94.0%` aggregate accuracy yet passed `0/12`
    sharp quadratic refutation tests, whereas a relational/symbolic deficit representation achieved
    `216/216 (100%)` at $K=4$ with `0.00 pp` OOD gap.
  - **Curation rule:** Preserve explicit relational deficit fields, algebraic invariants, and sharp
    OOD boundary slices in curated rows. Never collapse structured verifier feedback into raw scalar
    reward labels alone.
- **Honest amortization accounting (`CBS-20`):**
  - Proof compression and quotient merging can cut exact arithmetic operations dramatically (`>96%`
    weighted terms eliminated under a 16,384-value cache; `3.23%` to `37.04%` fewer Bellman visits
    under mutual-before-prune composition) while still **failing** a wall-clock amortization gate
    when setup/decoding overhead or payload growth dominates.
  - **Curation rule:** Always record arithmetic/operation savings separately from wall-clock
    amortization; keep composition and compression toggles optional unless measured break-even
    $N(T_{\text{direct}} - T_{\text{reduced}}) > T_{\text{setup,reduced}} - T_{\text{setup,direct}}$
    actually holds for the deployment query volume $N$.

## 3. Gate B: Conditioning-tax separation & adapter placement (`CGC-02/03`)

Parameter compression and periodic LoRA consolidation degrade abruptly near singular geometric
loci even when stored information bits remain constant.

- **Separate information bits from conditioning tax:**
  - Empirical anchor (`CGC-03`, real `Qwen3-0.6B` & `Qwen3-4B` checkpoints):
    - Conditioning explains the compression knee ($R^2$ lifted from `0.014` to `0.625` vs
      `0.003` for raw info bits across 64 runs).
    - Across 30,000 weight blocks in `Qwen3-4B`, mid-depth projections (`L20 gate_proj`) sit
      `3.33x` closer to the Cayley hyperdeterminant singular locus $V(\operatorname{Det})$, CP
      rank-2 knees shift `+0.91` to `+1.02` bits/octave, and blocks with $\operatorname{Det} < 0$
      (real-rank-3 boundary) suffer `10.7x` to `16.4x` worse 8-bit CP quantization error.
    - Real 4B LoRA updates (`L35`/`L16`) incur `+1.00` to `+1.05` bits/octave conditioning tax at
      constant `128` memorized bits.
- **Curation & consolidation rules:**
  - Attach conditioning telemetry (`info_bits_delta`, `cond_tax_bits_delta`, `wq50_delta`,
    `det_negative`, `dist_to_v_det`) to adapter-consolidation receipts whenever available.
  - Reject or quarantine consolidation candidates whose conditioning tax (`wq50_delta > 0` or
    `cond_tax_bits_delta > 0`) increases without positive net `info_bits_delta > 0`.
  - Flag $\operatorname{Det} < 0$ blocks as quantization-cliff risk (`quarantine_quantization_cliff`)
    and redistribute adapter rank away from near-singular layers rather than raising bit-width
    blindly.

## 4. Gate C: Saddle-aware looped steering & halting (`NOR-10B/C`, `BPD/SCCG-09`)

Recurrent and looped neural modules exhibit codimension-1 hyperbolic index-1 saddles $s^*$ separating
decision basins, plus far-field slow-channel saddle-node ghosts ($\lambda_{\max} \approx 1$).

- **Empirical anchor (`NOR-10B/C`, frozen 12D GRU separatrix):**
  - Exact Newton location of the codimension-1 index-1 saddle $s^*$ ($\|F(s^*) - s^*\| \le
    2.9 \times 10^{-31}$, unstable eigenvalue $\mu_u = 1.6132$) yielded a zero-training linear
    normal classifier $\phi_1(h) = v_u^\top (h - s^*)$ achieving `88.9%` at $t=0$ and `100.0%`
    (`432/432`) by $t=24$.
  - A second-order Sylvester jet $\phi_2$ improved accuracy `23.5x` to `371x` **inside** the
    curvature radius $R_{\text{curv}} = 3.01$, but **folded back and inverted sign outside**
    $R_{\text{curv}}$ near a far-field saddle-node ghost ($\lambda_{\max} = 0.9969$, $\|y\| = 4.65$).
- **Curation & runtime steering rules:**
  - Project mechinterp steering interventions onto the left unstable normal $v_u^\top$ only outside
    the verified separatrix uncertainty tube $Z_\tau$.
  - **Strict curvature guard:** Permit quadratic/higher-order jet steering ($\phi_2$) **only**
    when $\|y\| < R_{\text{curv}}$; enforce automatic fallback to flat linear $\phi_1$ outside
    $R_{\text{curv}}$. Flag any trace using `jet_order >= 2` with `norm_y >= r_curv` as
    `separatrix_foldback_risk`.
  - Tag trajectories stalling near $\lambda_{\max} \in [0.98, 1.02)$ as `saddle_node_ghost` and
    route them to extra loop budget or consortium escalation rather than premature halting.

## 5. Gate D: Three-locus consortium routing (`DCF-25/26`, `AEG-02`)

Multi-model consortiums passing messages across cyclic debate or tool-verification graphs fail in
three distinct ways that cannot be collapsed into a single confidence score.

- **Exact three-locus decomposition:**
  $$Z_{\text{cons}} = Z_{\text{spec}}(B_{\text{cav}}) \cup Z_{\text{readout}} \cup Z_{\text{bethe}}$$
  1. $Z_{\text{spec}}(B_{\text{cav}})$: non-contractive cavity/message-passing spectral regime.
  2. $Z_{\text{readout}}$: joint readout-scope mismatch (node marginals look safe while joint
     decision predicates are uncertified).
  3. $Z_{\text{bethe}}$: cyclic Bethe echo-chamber regime where local fixed points appear stable
     yet multiple symmetry-broken global phases exist.
- **Empirical anchor (`DCF-25/26` across 783 graphs):**
  - Evidence-conditioned Interval-BP cavity boxes paired with Weitz SAW-tree enclosures broke a
    `0/88` hard-graph wall (`22` to `26/88` certified up to width `16`; pooled `+39.5%` to `+54.4%`)
    with `0.00%` false-safe error, while honestly keeping symmetry-broken dense graphs (`0/32`)
    inside $Z_{\text{cav}}$ for exact/abstention routing.
- **Curation rules:**
  - Never admit a multi-model consensus trace as `verified_consensus` solely on local fixed-point
    agreement or confidence self-reports (`local_contraction_only` is **not** a global proof).
  - Require either an exact two-tier algebraic/environment check (`AEG-02` achieved `13.35x`
    operation savings on exceptional-locus checks with `21/21` forgery rejections) or an explicit
    cavity-box / SAW certificate; route $Z_{\text{cav}}$ and $Z_{\text{bethe}}$ cases to abstention
    or exact solver fallback.

## 6. Gate E: Sleep-phase failure-locus mining (`CHS-01..03`)

During offline sleep consolidation, raw floating-point failure traces are noisy and cannot be fed
directly into exact modular algebra.

- **Empirical anchor (`CHS-03` noisy stress test):**
  - **Regime 1 (exact float-to-CRT):** shatters completely at noise $\epsilon = 10^{-12}$.
  - **Regime 2 (coordinate continued-fraction snapping):** fails on irrational trajectory points.
  - **Regime 3 (Hybrid QR/SVD + rational coefficient snap + exact BigInt post-certification):**
    recovers exact algebraic invariants (binary cubic discriminant $\Delta$, Cayley $2\times 2\times 2$
    hyperdeterminant $\operatorname{Det}$, 4-qubit Luque–Thibon $H, L, M$ + syzygy $L - M + N = 0$)
    from stagnant floating-point trajectories with **`0%` false positives**, while cleanly
    rejecting noise-swamped trajectories.
- **Curation & consolidation rules:**
  - Accept newly mined sleep-phase loci $Z_{\text{new}}$ **only** when produced by Regime-3 hybrid
    extraction with an exact post-certification receipt (`exact_post_cert: true`, `false_positives: 0`).
  - Enforce integral-domain / reducibility checks (`CHS-01`): reducible unions such as $V(xy)$
    must be recorded as explicit locus unions rather than forced into a single irreducible polynomial.
  - Verify monotone atlas consolidation across periodic cycles: $Z_{k+1} \supseteq Z_k$ and
    $B_{k+1} \ge B_k$.
