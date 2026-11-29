# BPD-INFER-01 Phase D: Mechanistic Mathematical Theory & Exact Finite Witnesses

All five theorems below have independently executable exact witnesses in `Agonist/bpd_infer/theory.py` and are verified in CI by `tests/unit/test_bpd_infer_01.py::test_phase_d_all_five_exact_mathematical_witnesses` and recorded in `reports/bpd_infer_01/phase_d_exact_witnesses.json`.

---

## Theorem 1 — Continuation Sufficiency & Scalar-Value Quotient Obstruction

**Statement.** Let $T: \mathbb{R}^d \to \mathbb{R}^d$ be a recurrent transition and $R: \mathbb{R}^d \to \mathbb{R}^m$ a readout. A linear projection $\Pi_V$ is *$K$-step continuation-sufficient* iff $\ker(\Pi_V)$ is $T$-invariant up to readout:

$$\forall j \in \{0, \dots, K\},\qquad R \circ T^j \circ (I - \Pi_V) = 0.$$

By contrast, scalar value equality $V(z) = V(z')$ (where $V = \phi \circ R$) does **not** certify continuation sufficiency whenever $\ker(R)$ contains nonzero carry coordinates mapped into $\mathrm{im}(R^\top)$ by $T$.

**Exact Finite Witness (`fractions.Fraction`).** On $\mathbb{Q}^3$ with $T(s_{\text{now}}, s_{\text{carry}}, s_{\text{nuis}}) = (s_{\text{now}} + s_{\text{carry}}, 0, \tfrac{1}{2} s_{\text{nuis}})$ and $R(z) = s_{\text{now}}$:
- States $z_a = (\tfrac{1}{2}, +\tfrac{1}{2}, 0)$ and $z_b = (\tfrac{1}{2}, -\tfrac{1}{2}, 0)$ collide at depth $0$ ($V_0 = \tfrac{1}{2} = \tfrac{1}{2}$) yet diverge by $1$ at depth $1$ ($V_1 = 1$ vs $0$).
- The BPD continuation projection $\Pi_V(z) = (s_{\text{now}}, s_{\text{carry}})$ preserves the exact rollout $R(T^j(z_a)) = R(T^j(z_c))$ for all $j \ge 0$ when $z_c = (\tfrac{1}{2}, +\tfrac{1}{2}, \tfrac{1}{4})$.

---

## Theorem 2 — State-Dependent Residual Damping & Epistemic Drift Suppression

**Statement.** Decompose the recurrent update $\Delta(h) = (\Delta_{\mathcal{U}}(h), \Delta_{\perp}(h))$ into useful signal $\mathcal{U}$ and orthogonal epistemic drift $\mathcal{U}^\perp$. Suppose $\Delta_{\mathcal{U}}(h^*) = 0$ at convergence while $\|\Delta_{\perp}(h^*)\| = \delta > 0$. Under quadratic loss $L(u, e) = \|u^* - u\|^2 + \|e\|^2$:
1. Unconditional recurrence ($g \equiv 1$) diverges linearly in drift: $L_K = (K\delta)^2$.
2. Any constant damping $g \in (0, 1]$ suffers an irreducible bias-drift tradeoff between convergence rate $(1-g)^K$ and accumulated drift $(Kg\delta)^2$.
3. A state-dependent epistemic gate $g_k(h) = \mathbb{I}[\|\Delta_{\mathcal{U}}(h)\| > 0]$ (or smooth contraction when $\|I + g_k J_{\perp,k}\|_2 < 1$) halts drift immediately upon signal saturation, strictly dominating both unconditional recurrence and every constant damping schedule.

**Exact Finite Witness (`fractions.Fraction`).** With $u_0 = e_0 = 0$, $u^* = 1$, $\Delta(u, e) = (1-u, \tfrac{1}{2})$, $K = 4$:
- Unconditional ($g=1$): $L_4 = 4$.
- Constant ($g=\tfrac{1}{2}$): $L_4 = \tfrac{257}{256} \approx 1.0039$.
- Optimal constant gate on $\tfrac{1}{32}$-grid: strictly worse than state-dependent gating.
- State-dependent epistemic gate: reaches $(1, \tfrac{1}{2})$ at $k=1$ and freezes, achieving $L_4 = \tfrac{1}{4}$ (exact strict dominance).

---

## Theorem 3 — Local Jacobian Geometry & Marginal Loop-Value Bound

**Statement.** For differentiable value $V(z)$ with local readout Jacobian $J_R(z_k) = \nabla_z V(z_k)$ and loop step $\Delta_k = F(z_k) - z_k$:

$$|\Delta V_k^{\text{1st}}| = |J_R(z_k) \Delta_k| \le \|J_R(z_k)\|_2 \|\Delta_k\|_2.$$

However, $\Delta_k \in \ker(J_R(z_k))$ does **not** imply zero continuation value: if $J_R(F(z_k)) J_F(z_k) \Delta_k \neq 0$, then the marginal two-loop value is strictly positive while single-loop logit/readout monitors observe zero change. This formalizes why BPD latent-subspace features predict $\Delta V_k$ where logit-only confidence monitors are blind to dark-fiber carry progress.

**Exact Finite Witness (`fractions.Fraction`).** With $J_R = (1, 0)$, $J_F = \begin{pmatrix}1 & 1 \\ 0 & 1\end{pmatrix}$, and dark-fiber step $\Delta_{\text{dark}} = (0, \tfrac{3}{4}) \in \ker(J_R)$:
- 1-loop readout gain: $J_R \Delta_{\text{dark}} = 0$.
- 2-loop transported gain: $J_R J_F \Delta_{\text{dark}} = \tfrac{3}{4} > 0$.

---

## Theorem 4 — Recurrent Aliasing & Per-Visit KV Distinctness Necessity

**Statement.** In a weight-tied looped attention block $\Phi$ executed at visits $k=1, \dots, K$, the hidden state evolves across loops ($h^{(k)} \neq h^{(k-1)}$), shifting both keys $K^{(k)} = h^{(k)} W_K^\top$ and values $V^{(k)} = h^{(k)} W_V^\top$. Sharing or overwriting KV caches across distinct loop visits introduces an irreducible aliasing error:

$$\|h^{(2)}_{\text{exact}} - h^{(2)}_{\text{aliased}}\|_2 = \|\mathrm{Attn}(Q^{(2)}, K^{(2)}, V^{(2)}) - \mathrm{Attn}(Q^{(2)}, K^{(1)}, V^{(1)})\|_2 > 0.$$

Consequently, Aleph Direct-A's `10K + 4` physically distinct per-visit KV caches are mathematically necessary for exactness.

**Exact Finite Witness (`float64`).** Verified on a 2-token, 2-loop causal attention witness (`witness_recurrent_aliasing_kv_distinctness`), producing strictly positive KV drift and state aliasing L2 error $> 0.1$.

---

## Theorem 5 — Cross-Loop Causal Transport & BPD Support Fidelity

**Statement.** Let $M = \sum_{j=0}^{r-1} e_{(j+1)\bmod r} e_j^\top$ be an exact rank-$r$ cyclic cross-loop transport chain embedded in $\mathbb{R}^d$. Projecting inter-loop updates onto the true BPD read/write support $\Pi_{\text{BPD}}$ preserves exact unit transport norm across arbitrary depth $K$ ($\|\Pi_{\text{BPD}} M^K e_0\|_2 = 1$), whereas a rank-matched random orthogonal projection $\Pi_{\text{rand}}$ contracts geometrically as $\mathbb{E}[\|\Pi_{\text{rand}} M^K e_0\|_2^2] \approx (r/d)^K$.

**Exact Finite Witness (`float64`).** Verified for $d=32, r=4, K=8$: BPD chain norm remains identically $1.00000000$ at every loop $k=1..8$, while the matched random orthogonal control decays to $< 10^{-3}$ (over $10^3\times$ preservation ratio).
