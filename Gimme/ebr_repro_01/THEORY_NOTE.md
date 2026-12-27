# EBR-REPRO-01 — Theory & Methodology Note

## 1. Scientific Motivation and Non-Conflation with `EBR-TOY-02`

This experiment (`EBR-REPRO-01`) separates two distinct scientific questions that must never be conflated:

1. **Faithful Upstream Reproduction (Phases A & B):** Does the released `wwillchen/ebr@5036bda8` Energy-Based Reasoner (`arXiv:2611.08977v1`, `d = 256`, `2` layers, `~1.78M` parameters, `7`-step truncated second-order differentiation through $\nabla_z E_\theta(z; x)$, `21` microsteps/segment, `4` training segments, `K = 2` Forward SXM, `stablemax` cross-entropy + correctness-conditioned convergence loss $\lambda = 0.75$, Muon + AdamW + EMA `0.999`, `60K` updates at global batch `768`) reproduce its reported Sudoku-Extreme performance (`99.4%` at `N = 1`, `99.9%` at `N = 5`) and train stably from random initialization?
2. **Stagecraft Mechanism Transfer (Phase C):** When the **same** full-scale native EBR learning mechanism (NOT Sudoku weights by assumption, and NOT a tiny `3.9K`-parameter `4`-step toy) is trained from scratch on root-disjoint, multi-depth theatrical **Stagecraft** constraint satisfaction worlds (spool-gate temporal causality, binding vs. voided obligations, unique/multiple/UNSAT regimes, counterfactual flips, meaning-preserving paraphrases, and two-stage symbolic vs. narrative-only isolation), how does it place on the **non-compensatory 3-axis EvalMath `MAM-02` frontier** `(Utility, Assurance, -Cost)` against parameter- and FLOPs-matched baselines and exact symbolic solving?

> [!IMPORTANT]
> Historical `Gimme/ebr_toy_02` (`MoralityLabAI/DataGoblin@f2b0c27c67a0e14bffb2ed9b723df776628d34b7`) remains strictly unmodified and is cited solely as a **small-scale negative control** (`3,941` params, `T = 4` steps, CPU `AdamW`, custom decoy contrastive terms). Its negative findings do NOT substitute for a faithful `1.78M`-parameter, `Muon`+`SXM`, `7`-step second-order CUDA reproduction of `wwillchen/ebr`.

---

## 2. Exact Native EBR Dynamics and Objective (`wwillchen/ebr@5036bda8`)

Given an input token board $x \in \{0,\dots,V-1\}^{H \times W}$ embedded as $X = \sqrt{d}\, \mathrm{Emb}(x) \in \mathbb{R}^{S \times d}$ with $S = H \cdot W$, EBR defines a scalar energy $E_\theta(z; X) = \sum_{i=1}^{S} f_{\text{cell}}(\mathrm{Blocks}_\theta(z + X)_i)$ using `2` bidirectional 2D-RoPE post-RMSNorm Attention + SwiGLU blocks.

One descent microstep updates the latent state $z_t \in \mathbb{R}^{S \times d}$ on the unit-RMS board sphere via projected Langevin-like gradient descent:

$$v_t = \mathrm{RMSNorm}(z_t) + \sigma_s \varepsilon_t, \qquad z_{t+1} = \mathrm{Sphere}\!\left(v_t - \alpha \nabla_{v_t} E_\theta(v_t; X)\right)$$

where $\mathrm{Sphere}(u) = u / \sqrt{\mathrm{mean}_{i,j}(u_{ij}^2) + \epsilon}$ and $\sigma_s$ anneals across segments from $\sigma_{\text{hot}} = 0.4$ to $\sigma_{\text{cold}} = 0.05$.

- **Truncated Second-Order Differentiation:** Each training segment runs $L \sim \mathcal{U}[L_{\min}, L_{\max}]$ microsteps; the first $L - G_{\text{grad}}$ microsteps run without an autograd graph, and the final $G_{\text{grad}}$ microsteps (`7` on Sudoku, `5` on Stagecraft) build a second-order graph (`create_graph=True`) so outer parameter updates differentiate through $\nabla_v E_\theta$.
- **Forward & Reverse SXM:** Forward SXM (`explore_k = 2`) rolls out $K$ candidate trajectories without a graph, selects the lowest-CE winner per row, benches the $K-1$ losers as next-segment challengers, and replays the winner's exact noise for the graded window. On multi-solution domains (Phase C Stagecraft), Reverse SXM (`late_nearest_ce_steps = 3`, `late_nearest_pool_coverage = 0.75`) grades trajectories against the nearest unused valid solution in the batch to prevent mode collapse.
- **Native Loss & Rest-Halting Convergence:** Let $\ell_{\text{smax}}(z, y)$ denote `float64` `stablemax` cross-entropy over graded cells and let $r = \frac{1}{W_c}\sum_{t} \frac{\|z_t - z_{t-1}\|_2}{\|z_{t-1}\|_2}$ be the mean relative move over the final `convergence_window = 2` microsteps. The convergence logit is $c = (\delta - r)/\kappa$ ($\delta = 0.25, \kappa = 0.05$), trained by binary cross-entropy against exact endpoint correctness $\mathbf{1}[\hat{y} = y]$ with weight $\lambda = 0.75$, plus ramp-weighted interior microstep CE (`microstep_ce = 0.5`).
- **Optimization:** `Muon` (Nesterov momentum `0.95`, `5` Newton-Schulz iterations, RMS-matched scaling $0.2\sqrt{\max(m, n)}$) on all hidden 2D matrices, `AdamW` (`beta1 = 0.9, beta2 = 0.95, wd = 0.1` on Sudoku / `0.05` on Stagecraft) on embeddings, `lm_head`, `energy_head.output`, and 1D vectors, with `EMA` decay `0.999`.

---

## 3. Phase C Stagecraft Formulation & Two-Stage Input Isolation

### 3.1 Multi-Depth Spool-Gate CSP with Binding vs. Voided Obligations
We construct fresh root-disjoint Stagecraft worlds across three progressive depth tiers (`D1: G=6, T=3, K=4`, `D2: G=8, T=4, K=4`, `D3: G=10, T=5, K=4`), balanced equally across `UNIQUE` ($|Y^*|=1$), `MULTIPLE` ($2 \le |Y^*| \le 16$, all valid solutions enumerated), and non-trivial `UNSAT` ($|Y^*|=0$, $\ge 2$ locally legal choices per encounter).

Every world specifies:
1. Per-scene unary legality and temporal **spool-gate** preconditions (`requires_spool`, `forbids_spool`, `emits_spool`) across sequential acts $0 \dots T-1$ with a terminal climax spool goal;
2. Up to `10` cross-scene **obligations** (`forbid_pair`, `imply_pair`, `neq_choice`), each marked strictly `BINDING` (upheld by sovereign authority or dual-warden quorum) or `VOIDED` (repealed/suspended/uncorroborated; must be ignored).

Every `dev` and fresh `sealed_confirm` root forms a **4-way Counterfactual & Paraphrase Quad**:
- `(orig_binding, orig_voided)`: flipping the pivotal obligation's status strictly alters the valid solution set ($Y^*_{\text{bind}} \neq Y^*_{\text{void}}$, e.g. switching `UNSAT` $\leftrightarrow$ `SAT` or eliminating valid trajectories);
- `(para_binding, para_voided)`: meaning-preserving rewrites ($Y^*_{\text{para}} = Y^*_{\text{orig}}$) via obligation-table permutation and symmetric direction flips in Stage 1, and cross-genre prose rewrites with two-hop named cue-alias indirection (`Stage Manager Rigging Protocol` vs. `Backstage Chronicle Dispatch`) in Stage 2.

### 3.2 Lossless `16 x 12` Symbolic Board (Zero Privileged Leakage)
Every Stagecraft world maps bijectively onto a `[16, 12]` (`seq_len = 192`, exact multiple of Triton block size `64`, `vocab_size = 64`) token board:
- Row `0`: world dimensions `(G, T)` + required/forbidden climax spool goals; graded output at `(0, 0)` is `SAT_TOK` vs. `UNSAT_TOK`.
- Rows `1..10`: act index, 4-bit unary legality mask, `(req_sp, emit_sp)` codes, and `forb_sp` codes for each scene's 4 options; graded outputs at `(1+g, 0)` are choice tokens `CHOICE_0..3` (or `UNSAT_TOK`).
- Rows `11..15`: up to `10` obligations (`status, kind, src_g, tgt_g, opt_a, opt_b`).

A deterministic inverse decoder (`decode_board_to_spec`) verifies `100%` exact roundtrip structural fingerprint identity across all `1,728` worlds with zero privileged solver fields.

### 3.3 Exact Parameter Parity & Analytical Training-FLOPs Parity
All four neural arms share identical `2`-layer, `d = 256`, `4`-head, `expansion = 4` backbone capacity (`1,802,504`–`1,802,762` params, max relative difference **`0.0142%`**, identical `1,769,472` Muon matrix parameters):
- **Arm 1 (`ebr_native`):** Unmodified official `EnergyReasoner` + `LossHead` (`K = 2` Forward SXM, Reverse SXM `late_nearest_ce_steps = 3`, `noisy_solution_init = True`, $\lambda = 0.75$). Per-step FLOPs multiplier $= 123\times F_{\text{blk}}$.
- **Arm 2 (`recurrent_transformer`):** Ordinary recurrent transformer with matched residual projection (`step_proj`), no energy scalar or inner $\nabla_z E$ differentiation. Per-step multiplier $= 25\times F_{\text{blk}}$; receives `5.35x` as many optimizer steps (`6,417` vs `1,200`) to match total training FLOPs within `0.0061%`.
- **Arm 3 (`ebr_ablated`):** Same `EnergyReasoner` with `explore_k = 1`, `late_nearest_ce_steps = 0`, `noisy_solution_init = False`, $\lambda = 0.0$. Per-step multiplier $= 69\times F_{\text{blk}}$ (`2,139` steps, `0.0061%` FLOPs parity).
- **Arm 4 (`ebr_progress_sup`):** Separate experimental arm adding independent verifier-labeled deficit alignment strictly during training (`0` verifier calls at inference; `1,171` steps, `0.0366%` FLOPs parity).
- **Arm 5 (`exact_symbolic_solver`):** Independent exact act-layered backtracking CSP solver + forward-replay verifier, charging full compilation, search, verification (and in Stage 2, extraction) costs honestly.

### 3.4 Non-Compensatory EvalMath `MAM-02` Frontier & Sealed Confirmation Discipline
Rather than collapsing evaluation to a single accuracy leaderboard, every arm is plotted on the upward-oriented 3-axis `MAM-02` frontier (`MoralityLabAI/EvalMath#149@dc5a0d28`):

$$F(m) = \big(\text{Verified Solve Rate},\; 1 - \text{False-Consistency Error},\; -\text{Complete Wall Cost (ms/root)}\big)$$

with simultaneous Bonferroni-adjusted paired root-bootstrap intervals across all `N = 72` independent `dev` roots and unmodified pinned `evalmath_preflight.py` (`bc45006d...`) receipts. Fresh `stagecraft_sealed_confirm.json` (`72` disjoint roots) remains strictly unopened unless the pre-registered `dev` gate passes.
