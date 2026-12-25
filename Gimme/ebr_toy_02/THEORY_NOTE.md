# EBR-TOY-02 — Theory Note: Native Riemannian Energy Descent, SXM Training, and False-Consistency Attractors

**Scope:** Formal specification and mechanistic analysis of `EBR-TOY-02` (faithful CPU-only reproduction of *Energy-Based Reasoners*, Chen et al., `arXiv:2611.08977v1`, on a transparent `G=6, K=3` Stagecraft CSP fixture).  
**Related Work:** `Gimme/qwen_gimme_ebr_01/LSA_ENERGY_DIAGRAM.md` (closed frozen-parent qualification) and `BLC-16` (`EvalMath` PR `#149` / MAM-02 non-compensatory frontier contract).

---

## 1. Unit-RMS Manifold & Riemannian Energy Dynamics

Let a reasoning instance $x = (X_{\text{node}}, X_{\text{edge}})$ specify a Stagecraft CSP over $G = 6$ scenes with $K = 3$ discrete choices per scene ($3^6 = 729$ assignments). Each scene carries a continuous latent state $z_i \in \mathbb{R}^d$ constrained to the **unit-RMS product sphere**
$$\mathcal{M} = \left\{ z \in \mathbb{R}^{G \times d} : \mathrm{RMS}(z_i) = \sqrt{\frac{1}{d}\sum_{j=1}^d z_{ij}^2} = 1\quad \forall i \in \{1,\dots,G\} \right\}.$$
The radial retraction onto $\mathcal{M}$ is
$$\Pi_{\mathcal{M}}(z)_i = \frac{z_i}{\sqrt{\frac{1}{d}\|z_i\|_2^2 + \epsilon}}.$$

A smooth $C^\infty$ scalar energy network $E_\theta(z; x)$ couples the scene states over the full constraint graph via edge-conditioned multi-head attention and global pooling, outputting strictly positive per-scene cell energies:
$$E_\theta(z; x) = \sum_{i=1}^G \phi\!\left(e_i(h_i(z, x))\right), \qquad \phi(u) = \operatorname{softplus}(u) > 0.$$
Because $\mathcal{M}$ is an embedded product of spheres of radius $\sqrt{d}$, the Riemannian gradient at $z \in \mathcal{M}$ is the exact orthogonal projection of the Euclidean gradient $g = \nabla_z E_\theta(z; x)$ onto the tangent space $T_z\mathcal{M} = \{v : \langle v_i, z_i \rangle = 0\ \forall i\}$:
$$\nabla_{\mathcal{M}} E_\theta(z; x)_i = g_i - \frac{\langle g_i, z_i \rangle}{\|z_i\|_2^2} z_i.$$

Projected Riemannian Langevin descent initializes $z_0 = \Pi_{\mathcal{M}}(\xi_0)$ from isotropic noise and iterates $t = 0, \dots, T-1$:
$$z_{t+1} = \Pi_{\mathcal{M}}\!\left(z_t - \alpha \, \psi\!\left(\nabla_{\mathcal{M}} E_\theta(z_t; x)\right) + \sigma_t \, \Pi_{T_{z_t}\mathcal{M}}(\xi_t)\right),$$
where $\alpha = \alpha_{\max}\sigma(a_\theta) \in (0, \alpha_{\max})$ is a learnable step size, $\psi(v)_i = v_i / (1 + \|v_i\|_2 / c)$ is a $C^\infty$ radial tangent bound preserving exact orthogonality $\langle \psi(v)_i, z_i \rangle = 0$, and $\sigma_t = \sigma_0 (1 - t/T)$ anneals exploration noise. A linear readout head $q_\theta(z_T) = \operatorname{softmax}(W_{\text{out}} z_T + b_{\text{out}})$ decodes discrete scene assignments $\hat{y}_i = \arg\max_c q_\theta(z_{T,i})_c$.

**Small-Step Lyapunov Descent Lemma:** For $\sigma_t = 0$ and sufficiently small $\alpha > 0$,
$$E_\theta(\Pi_{\mathcal{M}}(z - \alpha \nabla_{\mathcal{M}} E_\theta(z; x)); x) = E_\theta(z; x) - \alpha \|\nabla_{\mathcal{M}} E_\theta(z; x)\|_F^2 + \mathcal{O}(\alpha^2),$$
verified to $< 10^{-7}$ first-order relative error in `verify_ebr_gradients.py`.

---

## 2. Native SXM Multi-Trajectory Training & Second-Order Unrolling

Under **State-Based Explorative Modeling (SXM)** (`arXiv:2611.08977v1`), training rolls out $K$ parallel noisy trajectories $\{z_0^{(k)} \to \dots \to z_T^{(k)}\}_{k=1}^K$ per instance with **`create_graph=True`** so outer parameter gradients $\nabla_\theta \mathcal{L}_{\text{SXM}}$ backpropagate exact mixed derivatives $\frac{\partial^2 E_\theta}{\partial \theta \, \partial z_t}$ through all $T$ descent steps.

To support multi-solution SAT instances $\mathcal{Y}^*(x) = \{y^{(1)}, \dots, y^{(M)}\}$ without forcing mode averaging, each trajectory's cross-entropy is smoothly matched to its nearest valid mode via Boltzmann softmin ($\tau_m = 0.25$):
$$\mathrm{CE}_k(x) = \sum_{m=1}^M w_{k,m} \, \mathrm{CE}\!\left(q_\theta(z_T^{(k)}), y^{(m)}\right), \qquad w_{k,m} = \frac{\exp(-\mathrm{CE}_{k,m}/\tau_m)}{\sum_{m'} \exp(-\mathrm{CE}_{k,m'}/\tau_m)}.$$
The full SXM objective combines:
1. **Explorative winner-weighted supervised CE:** $\mathcal{L}_{\text{CE}} = 0.70 \sum_k \tilde{w}_k \mathrm{CE}_k + 0.30 \frac{1}{K}\sum_k \mathrm{CE}_k$, where $\tilde{w} = \operatorname{softmax}(-\mathrm{CE}/\tau_k)$.
2. **Contrastive decoy & corrupted energy shaping:** Using a fixed orthonormal unit-RMS choice frame $P \in \mathbb{R}^{3 \times d}$ (preventing contrastive updates from distorting the decoder `readout.weight`) and gentle frame alignment $\mathcal{L}_{\text{frame}} = \|\Pi_{\mathcal{M}}(W_{\text{out}}) - P\|_F^2$, verified valid states $z^+ = \Pi_{\mathcal{M}}(P[y^+] + \sigma_p \epsilon)$ are pushed below explicit local-consistency decoys ($V_C = 0, \Phi_{\text{exact}} = 0$) and corrupted states $z^-$ via $\mathcal{L}_{\text{contrast}} = \operatorname{softplus}(m + E_\theta(z^+; x) - E_\theta(z^-; x))$.
3. **Stationarity & online trajectory ranking:** $\mathcal{L}_{\text{stat}} = \lambda_g \overline{\|\nabla_{\mathcal{M}} E_\theta(z^+; x)\|^2} + \lambda_E \overline{E_\theta(z^+; x)^2}$ encourages valid states to become low-energy stationary minima, while $\mathcal{L}_{\text{traj}}$ ranks lower-CE rollout endpoints below higher-CE rollout endpoints.

Every term is $C^\infty$ smooth, enabling double-precision (`float64`) central finite-difference verification of **every** inner gradient $\nabla_z E_\theta$ and outer unrolled gradient $\nabla_\theta \mathcal{L}_{\text{SXM}}$ (`max_rel_err <= 3.51e-7`, `receipts/gradient_and_loss_verification.json`).

---

## 3. Why Conservative Energy Descent Can Underperform Matched Non-Energy Recurrence

Comparing `EBR_native_sxm` against an **exact parameter-matched and step-matched** recurrent baseline `CTRL_matched_recurrent_ce` ($z_{t+1} = \Pi_{\mathcal{M}}(z_t + \alpha \psi(\Pi_{T_{z_t}\mathcal{M}}(f_\theta(z_t; x))) + \sigma_t \xi_t)$) isolates three fundamental structural differences:

1. **Integrability / Curl-Free Restriction (Helmholtz Decomposition):** On $\mathcal{M}$, any smooth vector field decomposes as $f_\theta = -\nabla_{\mathcal{M}} E_\theta + R_\theta$ where $R_\theta$ is a non-conservative rotational/solenoidal component. Restricting dynamics strictly to $-\nabla_{\mathcal{M}} E_\theta$ eliminates non-conservative backtracking and asymmetric constraint-propagation flows (e.g., cyclic message passing or asymmetric variable-ordering sweeps) that unconstrained recurrent updates $f_\theta$ can represent directly.
2. **Second-Order Optimization Stiffness & Multi-Objective Interference:** Backpropagating through $T$ unrolled inner gradients $\nabla_z E_\theta$ multiplies Hessian factors $(I - \alpha \nabla_{\mathcal{M}}^2 E_\theta)$ across steps. When combined with simultaneous contrastive margin, stationarity, and frame losses on finite data (`N_train = 256`), the resulting loss landscape exhibits severe cross-seed variance (`±17.2%` vs `±5.0%` for recurrent CE) and optimization drag (`3.0×` slower cold training, `-38.5 pp` heldout accuracy gap).
3. **Eager Autograd Inference Penalty:** Evaluating $\nabla_z E_\theta(z_t; x)$ at inference time requires reversing the energy network graph at every step. Even for tiny `3,941`-parameter models, isolated eager `torch.autograd.grad` accounts for **`69.9%`** of `EBR_native_sxm_k1` CPU latency (`28.93` of `41.38 ms/root`), making EBR **`3.80×` slower** than parameter- and step-matched `CTRL_matched_recurrent_ce` (`10.90 ms/root`) and **`33.1×` slower** than exact symbolic CSP enumeration (`1.25 ms/root`).

---

## 4. Stationarity Is Not Verification: False-Consistency Attractors

A central scientific question tested across `BLC-16`, `QWEN-GIMME-EBR-01`, and `EBR-TOY-02` is whether **dynamical stationarity and low learned energy**
$$\|\nabla_{\mathcal{M}} E_\theta(z_T; x)\|_F \le \tau \quad \wedge \quad E_\theta(z_T; x) \le \eta$$
certifies symbolic correctness $\Phi_{\text{exact}}(x, \hat{y}) = 1$.

**Mechanistic Failure Mode (Three Distinct Obstacles):**
1. **Spurious Local Minima & Decoy Basins:** Any smooth scalar energy $E_\theta(\cdot; x)$ on the compact manifold $\mathcal{M}$ admits multiple critical points (by Morse theory) and can create deep basins around assignments that satisfy all local constraints ($V_C = 0$) yet violate a cross-scene global constraint ($V_G > 0$). At such a basin, $\nabla_{\mathcal{M}} E_\theta \approx 0$ and $E_\theta$ is small, yet $\Phi_{\text{exact}} = 0$.
2. **Cross-Instance Energy Non-Calibration (Additive Gauge Offset):** Even if $E_\theta(z^+; x) < E_\theta(z^-; x)$ *within* a fixed instance $x$, the minimum energy level $\min_z E_\theta(z; x)$ varies unpredictably *across* unseen instances $x$ as a function of constraint density and graph structure. Consequently, raw $-E_\theta(z_T; x)$ can achieve chance-level cross-instance AUROC (`0.485`) even when within-instance `argmin_k E` yields a small directional best-of-$K$ lift (`+5.2 pp` over random pick).
3. **Selection-Induced Goodhart Compression (`Bo8`):** Applying `argmin_k E` across $K = 8$ candidates actively selects trajectories that fell into the deepest available energy well—including *wrong* low-energy attractors—raising the fraction of errors hiding inside `(Stationary & Low-E)` from `63.1%` (`k1`) to `73.4%` (`bo8`) and degrading raw `-E` AUROC from `0.485` down to `0.353`.

By contrast, even a *partial* exact symbolic check ($V_C$, checking only unary + adjacent local constraints) directly measures real constraint satisfaction without gauge drift, raising observer AUROC from `0.629` (`base`) / `0.641` (`+energy`) to **`0.918`** (`+local_deficit`, `+0.078` `1 - Brier`, $p = 2.0 \times 10^{-8}$). Therefore, learned energy must **never** substitute for an independent symbolic verifier $\Phi_{\text{exact}}$.
