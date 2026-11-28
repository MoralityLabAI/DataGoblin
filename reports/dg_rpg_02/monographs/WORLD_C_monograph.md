# GoblinWorld II Monograph — GW2-C: THE FRACTURED SCIENTIFIC SELF

> **Campaign:** `DG-RPG-02` | **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` (`effort=high`, `max_tokens=64000`)  
> **Roles:** `Archivist -> Quartermaster` | **Linked DG-RPG-01 Worlds:** `GW-03, GW-04, GW-05, GW-08, GW-10`  
> **R1 Action:** `run_revocation_partition_lattice_k1_k2_k3` (`300fe6dc1ee2`) | **R2 Action:** `run_joint_revocation_and_correlated_verifier_dp` (`a9c4c41a8ce2`) | **Trajectory SHA-256:** `117f8c79780f6efa2c7d7d8e8cdd3932d2879f2e8ef0c87af8a98539bdd559e8`

# GoblinWorld II Monograph — GW2-C: The Fractured Scientific Self (Round 2, Quartermaster)

## 1. Executive Summary & Scientific Crisis State

**Status.** I executed nothing this turn. Every number is either quoted from a gym receipt or is a hand derivation checked against those receipts. `lean4_kernel_receipt` is `null`, so no theorem here is Lean-verified. The gym marks its own output `advisory_only: true`.

**What the evidence did to Round 1.**

| Round-1 hypothesis | Verdict | Deciding evidence |
|---|---|---|
| C-H2 scalar sufficiency | **Falsified** | Marginal-only regret 1/32 (k=1), 1/12 (k=2), 3/64 (k=3) |
| C-H6 diversify-first at B=3 | **Falsified** | `test_target` is in the optimal set in every reported B=3 row; strictly optimal at baseline by 3/16000 |
| C-H1 lattice unification | Partially supported | Rank law holds on XOR (4 and 8 states); the value ordering holds only as equality |
| C-H4 action-floor adequacy | Supported per task, refuted as a design rule | 5 states suffice per threshold task, but the two tasks' partitions join to all 8 |
| C-H3 separability | Untested | No joint oracle yet |
| C-H5 noncommutative purge | Untested | No slot-purge receipt |

**Three new results (hand-derived, each checked against exact gym rows).**

1. **Boundary-layer law.** I reconstructed a generative model that reproduces every threshold and XOR lattice entry I checked, including all 20 registered XOR-control entries. Under it, count-only memory pays
   $$\mathrm{Reg}_{\rm count}(k,m)=\frac{\binom{k}{m}\min(m,k-m)}{2^{k+1}(k+1)},$$
   which gives 1/12 at (2,1) and 3/64 at (3,1) and (3,2). This is non-monotone in k, which explains my falsified monotonicity prediction.
2. **Shared-mass law.** All 15 H4 rows satisfy $V_{\rm audit}=\tfrac{7}{20}-\tfrac{57}{100}\rho\gamma$ exactly. Persistent blindspot alone (γ=0) costs nothing at the optimum: the value is 7/20 at ρ ∈ {1/10, 2/17, 1/4, 1/2}.
3. **Task-universal memory.** The 5-state action-floor partitions for thresholds 1/2 and 3/2 differ, and their common refinement is the discrete partition on 8 histories. A memory that must serve both tasks therefore needs the keyed ledger.

**Crisis state.** The shock's two failures are one failure: a lost provenance key.

- On the memory side, each unkeyed boundary history costs $\min(m,k-m+1)/(2^{k+1}(k+1))$.
- On the verifier side, each unit of unattributed shared failure mass costs 57/100, which exceeds the whole audit value of 35/100.

**Round-2 action:** `run_joint_revocation_and_correlated_verifier_dp`. Both marginals are now pinned, so the joint run is finally interpretable.

**Deliverable:** ProvLedger-TRM v1, 22,540 parameters, specified but untrained.

## 2. Pinned Grounding & Evidence Taxonomy

**Tags used throughout.**

| Tag | Meaning |
|---|---|
| [GYM] | Exact Fraction oracle output with receipt |
| [REC] | Generative model I reconstructed; it reproduces the cited [GYM] numbers, but the gym's actual internals are not visible to me |
| [FIT] | Closed form exactly matching every listed gym row; mechanism not derived |
| [DER] | Hand derivation |
| [SHOCK] | Asserted in the shock text, with no receipt in my inputs |
| [CONJ] | Conjecture |

**Receipts.**

| Object | SHA-256 |
|---|---|
| Round-1 observation | `300fe6dc1ee2dc21f9e42aba00aaf372be08a23d19c1c47365cfc9c3dc6c3468` |
| Lattice gym (`dg2_002_partition_lattice_enumeration`) | `d0a6cf852ae6d5a5b595e17dfd0ed126c9a751ff0ce96a99baa4dc7204640112` |
| Correlated-blindspot Bellman follow-up | `8f51980a073694f0821f31b154427188e6344c4e673860fd14f9689c00b5faa3` |
| Lean kernel | none (`null`) |

**Resources.**

- Before Round 1: 12 compute units, 10 verifier calls, 45 minutes.
- After Round 1: 10 compute units, 9 verifier calls, 39 minutes.
- Round-1 cost: 2 compute units, 1 call, 6 minutes.
- I assume Round 2 costs about the same. I have no cost table entry for it.

**Scope caveats.**

- The gym's "Theorem C" statement is not visible to me. From the field name `theorem_c_exact_iff_violations` I infer that it is the zero-regret iff criterion (my Theorem 1). That mapping is an inference.
- The Bellman oracle's payoff parameters are not given. Every verifier-side closed form below is [FIT] or [REC], and is instance-specific.
- The Round-1 memory entry lists the role as Archivist. This round's mandate is Quartermaster, so I add explicit budget reasoning. I use no forbidden channels and I propose a spend without making one.

## 3. General Mathematical Theory & Proofs

### 3.1 Setting

Histories $h\in H$, continuations $c\in C$ (a revocation pattern), terminal actions $a$, payoff $Q(h,c,a)$. A memory is $m:H\to Z$, and the policy sees $(m(h),c)$.

$$\mathrm{Reg}(m)=\sum_{c,z}P(z,c)\Big[\mathbb E[\max_a Q\mid z,c]-\max_a\mathbb E[Q\mid z,c]\Big]\ \ge 0 .$$

**Theorem 1 (zero-regret criterion) [DER].** $\mathrm{Reg}(m)=0$ iff every positive-mass fibre $(z,c)$ has a common optimal action.

*Proof.* Each bracket is a Jensen gap of $\max$. It vanishes iff one action attains the pointwise maximum almost surely on the fibre. ∎

[GYM] `theorem_c_total_violations_across_all_lattices = 0`. This is consistent with Theorem 1 under my reading of "Theorem C".

### 3.2 Reconstructed lattice model [REC]

The following model reproduces the gym numbers checked below.

- **Roots.** k roots with bits $x_i$ iid uniform on {0,1}.
- **Continuations.** $c\in\{\varnothing,\{1\},\dots,\{k\}\}$.
  - Threshold lattices: each continuation has probability $1/(k+1)$.
  - XOR 2-root sweep: each single revocation has probability $q$, and no revocation has $1-2q$.
  - XOR 3-root: each has probability 1/4.
- **Threshold task.** Accept pays $S_{\rm surv}-t$, where $S_{\rm surv}$ is the sum of surviving bits. Reject pays 0.
- **XOR task.** Pay 1 for guessing the XOR of surviving bits.

**Checks against [GYM].**

| Quantity | Model | Gym |
|---|---|---|
| k=3, t=1/2 unmerged value | $\tfrac14\cdot\tfrac{17}{16}+\tfrac34\cdot\tfrac58=\tfrac{47}{64}$ | 47/64 |
| k=3, t=1/2 one-state regret | $\tfrac{47}{64}-\tfrac{40}{64}$ | 7/64 |
| k=3, t=3/2 unmerged value | $\tfrac14\cdot\tfrac38+\tfrac34\cdot\tfrac18=\tfrac{3}{16}$ | 3/16 |
| k=3, t=3/2 one-state regret | $\tfrac{3}{16}-0$ | 3/16 |
| k=2, t=1/2 unmerged value | $\tfrac13\cdot\tfrac58+\tfrac23\cdot\tfrac14=\tfrac38$ | 3/8 |
| k=2, t=1/2 one-state regret | $\tfrac38-\tfrac16$ | 5/24 |
| XOR-3 two-state regret (partition {000,111} vs rest) | $\tfrac14\cdot\tfrac12+\tfrac34\cdot\tfrac14=\tfrac{5}{16}$ | 5/16 |
| XOR-3, four complement pairs | $4\cdot\tfrac14\cdot\tfrac14\cdot\tfrac12=\tfrac18$ | 1/8 |

### 3.3 Threshold families: floor and boundary-layer law

Let $t=m-\tfrac12$ with $1\le m\le k$, so accepting is right iff $S_{\rm surv}\ge m$.

**Theorem 2 (single-revocation action floor) [DER].**
$$N_A(k,m)=\binom{k}{m}+\mathbf 1[m\ge1]+\mathbf 1[m<k].$$

*Proof.* The action signature of $h$ is the vector of optimal actions across continuations.

- Weight $\le m-1$: reject under every continuation.
- Weight $\ge m+1$: accept under every continuation, because one revocation removes at most one unit.
- Weight exactly $m$: accept under $\varnothing$, and reject under $\{i\}$ iff $i\in\mathrm{supp}(h)$. The signature therefore encodes the support, giving $\binom km$ distinct signatures.

Optimal actions are unique because payoffs are $\pm\tfrac12$ or larger in magnitude. The floor is then the number of distinct signatures. ∎

[GYM] gives 4 at (2,1), and 5 at (3,1) and (3,2). The reported optimal 5-state partitions are exactly the signature classes.

**Corollary 2a (depth-d extension) [DER, unverified by gym].** If all revocation sets of size $\le d$ have positive mass, weights $w\in[m,\min(k,m+d-1)]$ are support-identified, so
$$N_A(k,m,d)=\sum_{w=m}^{\min(k,m+d-1)}\binom kw+\mathbf 1[m\ge1]+\mathbf 1[m+d\le k].$$

**Theorem 3 (count-memory regret) [DER on REC].**
$$\mathrm{Reg}_{\rm count}(k,m)=\frac{\binom km\min(m,k-m)}{2^{k+1}(k+1)}.$$

*Proof.* Only the fibre (weight $=m$, $c=\{i\}$) has a Jensen gap. Given weight $m$, the revoked root lies in the support with probability $m/k$.

- In the support: $S_{\rm surv}=m-1$, and accept pays $-\tfrac12$.
- Outside the support: $S_{\rm surv}=m$, and accept pays $+\tfrac12$.

The informed value is $\tfrac{k-m}{2k}$. The count-only value is $\max(0,\tfrac{k-2m}{2k})$. The gap is $\tfrac{\min(m,k-m)}{2k}$. Multiply by $P(\text{weight}=m)=\binom km2^{-k}$ and $P(\text{revocation})=\tfrac{k}{k+1}$. ∎

[GYM] gives 1/12 at (2,1), and 3/64 at (3,1) and (3,2). All three match.

**Corollary 3a (asymptotics).** At $m=k/2$, $\mathrm{Reg}_{\rm count}\sim\tfrac14\sqrt{2/(\pi k)}$. Count-only regret decays as $k^{-1/2}$ under single revocation. It is not monotone: the law predicts 1/12, 3/64, 3/40 and 5/96 for k = 2, 3, 4 (m=2), 5 (m=2).

**Proposition 4 (price of one lost key) [DER on REC].** Starting from the action-floor partition, merging one boundary history into the cheaper neighbouring block costs
$$\delta(k,m)=\frac{\min(m,\,k-m+1)}{2^{k+1}(k+1)}.$$

[GYM] matches: 1/24 (k=2), 1/64 (k=3, m=1), 1/32 (k=3, m=2).

A consequence: at k=3, t=1/2 the regret curve is 7/64, 3/64, 2/64, 1/64, 0. After the first split it is linear in the number of unkeyed boundary histories.

**Proposition 5 (count is a wasteful statistic) [GYM + DER].** The 4-state count memory at k=3, t=1/2 pays 3/64. That equals the best 2-state memory and is three times the best 4-state memory (1/64). At k=2, the 3-state count (1/12) equals the best 2-state memory. Count spends states on distinctions the action never uses.

### 3.4 XOR families: the rank law

**Theorem 6 (GF(2) rank floor) [DER].** Suppose continuation $c$ requires the parity $\langle v_c,x\rangle$ over GF(2), and every $c$ has positive mass. Then $N_A=2^{\mathrm{rank}\{v_c\}}$.

*Proof.* The signature map $x\mapsto(\langle v_c,x\rangle)_c$ is linear, with image of size $2^{\rm rank}$. Each parity is a strict binary decision, so optimal actions are unique and fibres must be signature classes. ∎

- k=2: $\{11,01,10\}$ has rank 2, giving 4 states.
- k=3: $\{111,011,101,110\}$ has rank 3, giving 8 states.
- [GYM] reports action floors 4 and 8, with exactly one zero-regret partition each.

**Theorem 7 (two-root phase diagram) [DER on REC].** With $R_n$ the minimum regret with $n$ states:
$$R_1=\tfrac12,\qquad R_2=\min(q,\tfrac14),\qquad R_3=\min\!\big(\tfrac q2,\tfrac{1-q}{4}\big),\qquad R_4=0.$$

*Proof sketch.*

- The parity partition is exact with no revocation and loses 1/2 under either revocation, giving $2q\cdot\tfrac12=q$.
- The partition {00,01,10 | 11} loses 1/4 under every continuation.
- With 3 states, keying the parity-odd pair costs $2q\cdot\tfrac14=q/2$.
- With 3 states, keying one bit costs $(1-2q)\tfrac14+q\tfrac14=\tfrac{1-q}{4}$. ∎

This matches all 20 registered entries, and it matches the switch of reported optimal partitions at q=1/4 (2 states) and q=1/3 (3 states).

### 3.5 Task-universal memory

**Theorem 8 (join of floors) [DER + GYM].** For a task family $\mathcal T$, zero regret on every task requires the memory partition to refine each task's signature partition, hence their join.

For k=3 with $\mathcal T=\{t=\tfrac12,t=\tfrac32\}$:

- $t=\tfrac12$ isolates each weight-1 history.
- $t=\tfrac32$ isolates each weight-2 history and 111.
- Together they isolate everything except 000, which is then alone.

The join is discrete, with 8 states, the same as the XOR floor. So C-H4 is right per task and wrong as an architecture rule. The per-root keyed ledger (k bits) is the smallest task-agnostic memory on these families.

### 3.6 Correlated verifiers

**Proposition 9 (blindspot plateau) [REC].** Let the primary grader be blind with probability ρ, passing every bad target when blind and with base rate $e_0$ otherwise. Then
$$P(n\text{ passes}\mid\text{bad})=\rho+(1-\rho)e_0^n\ \xrightarrow{n\to\infty}\ \rho .$$

At ρ=2/17 the matched single-call rate 1/4 forces $e_0=3/20$.

- Two passes: $\tfrac{2}{17}+\tfrac{15}{17}\cdot\tfrac{9}{400}=\tfrac{11}{80}$. [GYM] 11/80.
- Excess over iid: $\rho(1-\rho)(1-e_0)^2=\tfrac{3}{40}$, the variance of the latent false-pass rate. [GYM] 3/40.

**Corollary 9a (trust cap) [DER on REC].** The likelihood ratio in favour of "good" from any number of same-grader passes is at most $1/\rho$, which is 17/2 at the shock point. This cap is the selective-trust rule the controller implements.

**Law 10 (accuracy law) [FIT].** Audit-only value is $a-\tfrac35$, where $a$ is second-grader accuracy. It is exact on the three GW-03 rows: 9/25 at 24/25, 533/1520 at 289/304, and 17/50 at 47/50 (the last computed as 27443/80000 − 243/80000).

**Law 11 (shared-mass law) [FIT].**
$$V^*_{B=2}(\rho,\gamma)=\tfrac{7}{20}-\tfrac{57}{100}\rho\gamma .$$

- It is exact on all 15 sweep rows.
- It depends on ρ and γ only through the product: (1/4, 1/2) and (1/2, 1/4) both give 223/800, and (1/4, 1) and (1/2, 1/2) both give 83/400.
- Numerically $\tfrac{57}{100}=\tfrac{19}{20}\cdot\tfrac35$. I note this without deriving it.
- Extrapolated zero: $\rho\gamma=35/57$ [CONJ].

**Law 12 (third-call value) [GYM].** $V_{B=3}=V_{B=2}$ in every H4 row and under matched H1 and H2. The only reported positive third-call value is 3/16000 at baseline.

**Law 13 (audit-regret threshold) [FIT].** Audit-only regret at B=3 is $3\max(0,5-187\rho)/80000$. It fits three points: 3/16000 at ρ=0, 3/80000 at 4/187, and 0 at 5/187. Identifying the baseline with ρ=0 is my assumption.

### 3.7 State repair [DER, no receipt]

**Keyed additive ledger.** With $L=\sum_j e_j\otimes n_j$, purging $j$ is the projection $L\mapsto L-e_j\otimes n_j$. It is exact, history-independent and commutes with later appends.

**Unkeyed sum.** With $s=x_j+\sum_{i\ne j}x_i$ and $k$ other unit-variance independent contributions, the best linear (and, for Gaussians, Bayes) estimate of $x_j$ is $s/(k+1)$, with MSE $k/(k+1)$. This reproduces the [SHOCK] figure under that model. It is not receipted.

**Noncommutative control.** The Round-1 residual claim $\|[S,M_j]p\|$ is unchanged and untested.

## 4. Counterexamples, Obstructions & Sharp Thresholds

| # | Statement | Witness | Tag |
|---|---|---|---|
| X1 | Posterior or count memory is not sufficient | 1/32, 1/12, 3/64 | GYM |
| X2 | More roots does not imply more count regret | 1/12 → 3/64 from k=2 to 3 | GYM |
| X3 | The action floor is task-specific | Two k=3 5-state partitions join to 8 | GYM + DER |
| X4 | Adding states can be worthless | 4-state count equals best 2-state (3/64) | GYM |
| X5 | Parity is the right memory only for q<1/4 (2 states) or q<1/3 (3 states) | Theorem 7 | REC |
| X6 | Complement-pair merging preserves all post-revocation XORs and destroys the pre-revocation one | XOR-3: each pair costs 1/32 | GYM + REC |
| X7 | The plateau is value-neutral at the optimum | H1 = H2 = 7/20 | GYM |
| X8 | Blackwell ordering does not hold policy-by-policy | always-test-uncalibrated: H1 3987/80000 > H2 3278/80000; calibrate-then-test: H1 7021/80000 < H2 7545/80000 | GYM |
| X9 | The strict `test_target` advantage is knife-edge | Vanishes at blindspot mass ≥ 5/187 or biased pass rate ≤ 19/20 | GYM |
| X10 | Hidden shared failure costs more than the audit is worth | 57/100 per unit vs total value 35/100 | FIT |

Notes:

- **X8.** A fixed uncalibrated policy does better under the "worse" hypothesis. I cannot explain this without the oracle's internals. It is consistent with Blackwell, which orders optimal values only.
- **X9.** A robust controller must treat test-first versus audit-first at B=3 as a tie almost everywhere.
- **Standing bad policies [GYM].** Calibrate-then-test has regret between about 0.05 and 0.34 in every row (for example 20979/80000 under H1). Always-test-uncalibrated loses 24013/80000 under H1 and 12361/40000 under H2.

## 5. Authoritative External CPU Gym Analysis

### 5.1 Lattice gym (receipt `d0a6cf85…0112`, observation `300fe6dc…3468`)

| Lattice | Histories | Partitions | Unmerged value | $N_A$ | $N_V$ | Zero-regret partitions | Min regret by state count |
|---|---|---|---|---|---|---|---|
| k1 pre-revocation | 2 | 2 | 3/32 | 2 | 2 | 1 | 1/32, 0 |
| k1 joint pre+post | 2 | 2 | 1/16 | 2 | 2 | 1 | 1/32, 0 |
| k2, t=1/2 | 4 | 15 | 3/8 | 4 | 4 | 1 | 5/24, 1/12, 1/24, 0 |
| k3, t=1/2 | 8 | 4140 | 47/64 | 5 | 8 | 15 | 7/64, 3/64, 1/32, 1/64, 0, … |
| k3, t=3/2 | 8 | 4140 | 3/16 | 5 | 8 | 15 | 3/16, 5/64, 3/64, 1/32, 0, … |
| XOR-3 | 8 | 4140 | 1 | 8 | 8 | 1 | 1/2, 5/16, 7/32, 1/8, 3/32, 1/16, 1/32, 0 |

- Marginal-only memory: 3 states with regret 1/12 at k=2; 4 states with regret 3/64 at k=3, for both thresholds.
- XOR 2-root control: all five q rows match the registered table, with action floor = value floor = 4.
- The 15 zero-regret partitions at k=3 are the refinements of the 5-class signature partition whose one 4-element block is split arbitrarily: Bell(4) = 15. This is an independent check on Theorem 2.

### 5.2 Scoring my Round-1 lattice predictions

| Prediction | P | Outcome |
|---|---|---|
| K=1 reproduces 1/32 | 0.70 | Confirmed. The 5/8 collision is not shown in the output |
| Keyed memory regret 0 at every K | 0.90 | Confirmed, though it is the identity partition, so weakly informative |
| Posterior-only regret nondecreasing in K | 0.70 | **Falsified** (1/12 → 3/64) |
| $N_V\ge N_A$ everywhere, strict somewhere | 0.60 / 0.50 | Confirmed (strict at k=3 thresholds) |
| All regrets dyadic | 0.60 | **Falsified** |
| Linear dimension = number of roots | 0.75 | Consistent in bits (k coordinates suffice; XOR needs all); not directly measured |

Two of six were wrong, both at stated confidence ≥ 0.6. My structural intuitions were sound and my quantitative priors were overconfident.

### 5.3 Bellman follow-up (receipt `8f51980a…faa3`)

| Row | B=2 value | B=3 value | B=3 first action | Audit-only regret |
|---|---|---|---|---|
| Baseline (biased pass rate 1) | 7/20 | 5603/16000 | `test_target` (strict) | 3/16000 |
| H1, ρ=2/17 | n/a | 7/20 | three-way tie | 0 |
| H2 matched | n/a | 7/20 | three-way tie | 0 |
| H4, ρ=1/4, γ=1/2 | 223/800 | 223/800 | `test_target` (tied in value) | 0 |
| H4, ρ=1/4, γ=1 | 83/400 | 83/400 | `test_target` (tied in value) | 0 |
| H4, ρ=1/2, γ=1 | 13/200 | 13/200 | `test_target` (tied in value) | 0 |

- The GW-03 registered predictions match exactly in 3 of 3 rows.
- The H1 threshold is $\rho^*=5/187$.

### 5.4 Scoring my unchosen Bellman predictions

| Prediction | P | Outcome |
|---|---|---|
| Baseline 5603/16000 and 7/20 | 0.60 | Confirmed |
| $V(H1)\le V(H2)$ | 0.85 | Holds with equality only; uninformative |
| H1 gain from B=2 to B=3 ≤ 3/16000 | 0.60 | Confirmed (gain 0, using the γ=0 rows for B=2) |
| H1 first action is audit | 0.55 | Audit is in a three-way tie; the uniqueness I implied is wrong |
| H4 audit-only < 7/20 | 0.80 | Confirmed for γ>0 |
| $V(H4,2)<V(H1,2)$ | 0.60 | Confirmed for γ>0 |
| Baseline-policy regret under H1 in [1/16000, 1/100] | 0.50 | Not measured; test-first with re-planning has regret 0, so probably false |

## 6. Dynamic Crisis Shock Diagnosis & Belief Revision

**Decomposing the shock.**

| Shock clause | Status | My reading |
|---|---|---|
| ρ=2/17 matches eps1=1/4; 11/80 vs 1/16 | GYM | Proposition 9 with $e_0=3/20$. True and value-neutral at the optimum |
| Audit collapses 7/20 → 223/800 → 83/400 as γ goes 1/2 → 1 | GYM | These are ρ=1/4 rows. The shock mixes ρ=2/17 and ρ=1/4 |
| Marginal-only 3/64; 5 < 8; XOR needs 8 | GYM | Theorems 2, 3, 6 |
| Unkeyed linear repair floor k/(k+1) | SHOCK | No receipt. Derivable under an assumed model (§3.7) |

At the shock's own ρ=2/17, Law 11 predicts $V=269/850$ at γ=1/2 and $481/1700$ at γ=1. These are falsifiable extrapolations.

**Belief revision.**

1. **Persistent blindspot does not cause the crisis here; shared blindspot does.** An independent audit fully insures against any ρ. Value is destroyed by the product ργ, the mass on which both graders fail together. Selective trust should therefore track cross-grader failure mass, with per-grader reliability secondary.
2. **Hidden and revealed failure are different.** Round 1 equated revocation with a blindspot "at different knowledge". The data price that knowledge. Hidden shared failure costs 57/100 per unit, more than the 35/100 the audit is worth, so hidden failure induces wrong accepts. A failure revealed before the decision can only forfeit value, so its cost is at most 35/100 per unit [CONJ]. The implied revelation premium of at least 11/50 per unit of failure mass is what the joint DP should measure.
3. **Memory and verification share one object.** A boundary history and a shared-blind verifier call are both evidence items whose weight depends on the survival of a specific provenance. Marginal statistics (count; single-grader accuracy) are blind to exactly these items.
4. **Budget.** Third-call value is 0 in every blindspot row and 3/16000 at baseline. Depth beyond two calls is almost worthless on this instance family. I apply the same discipline to my own remaining 9 calls.

**Value-of-information choice (heuristic, since the joint oracle's parameterisation is unknown to me).**

| Action | P(result changes design) | Outcome entropy | Assumed cost | Verdict |
|---|---|---|---|---|
| Bellman H1/H2/H4 | ≈ 0 (data already receipted) | ≈ 0 | 2 CU, 1 call | Reject |
| Slot purge | ≈ 0.12 (theorems under my model; the ledger is hard-keyed regardless) | ≈ 0.53 bit | 2 CU, 1 call | Defer |
| Joint DP | ≈ 0.45 (does the composed policy have positive regret?) | ≈ 0.99 bit | 2 CU, 1 call | **Choose** |
| Lattice (Round 1) | ineligible | n/a | n/a | n/a |

The joint DP decides a concrete architectural question: whether revocation hazard must feed the verifier-allocation pathway, or whether a trust mask plus the marginal index policy is enough. The slot-purge run would receipt the k/(k+1) claim, which I recommend as the next action after this one.

## 7. Concrete Design Deliverable: ProvLedger-TRM v1

This is a specification only. Nothing has been trained or run.

### 7.1 Architecture

| Component | Spec | Parameters |
|---|---|---|
| Ledger | 8 slots × 6 integer registers, hard-keyed by provenance hash; append-only revocation with tombstone | 0 |
| Exact feature layer | Plateau statistic $c_j=\hat p_{2,j}-\hat p_{1,j}^2$; LR cap $1/\hat\rho_j$; shared-mass estimate $\hat u$; budget B; boundary indicator; live-slot count | 0 |
| Slot read | Shared MLP 10→32→16, masked by $(1-r_j)$, sum-pooled | 352 + 528 = 880 |
| Global embed | 12→16 | 208 |
| Recursive core | Shared MLP 96→128→64, T=6, scratch latent reset per decision | 12,416 + 8,256 = 20,672 |
| Heads | Action 64→6 (390); value (65); halt (65); hypothesis 64→3 (195); shared-mass (65) | 780 |
| **Total `unique_params`** | | **22,540** |

**Registers:** target pass, target fail, gold false-pass, gold false-fail, same-grader repeat-agree, cross-grader agree. The last two are new in v1. They are the sufficient statistics for Proposition 9 (H1 vs H2) and for ργ (H4).

**Actions:** accept, reject, `test_target`, `second_grader_audit`, `calibrate_gold_neg`, stop.

**Changes from v0 (22,347 parameters):** +64 (read input 8→10), +64 (global input 8→12), +65 (shared-mass head).

### 7.2 Why this shape

- **Memory at the join, above the action floor.** By Theorem 8, a per-task 5-state memory fails across tasks. The ledger is injective on per-root counts, so it reaches zero regret on every receipted lattice, provided the read is exact.
- **Structural purge.** Persistent state is additive and keyed, and the latent is recomputed each decision. A purge is therefore a slot zeroing, the post-purge state equals the state built without that source, and no learned inverse is needed. This sidesteps the unkeyed floor of §3.7 and any noncommutative residual by construction.
- **Two separate failure channels.** Revealed failure uses the hard mask $(1-r_j)$. Hidden failure uses likelihood features (plateau statistic, LR cap, $\hat u$). This separation is the direct repair of the Round-1 conflation.

### 7.3 LDT policy layer

The policy is a function of the ledger fibre, evaluated jointly across all revocation continuations. This is the "one decision per fibre" reading of Theorem 1.

Default index policy, all read from [GYM] rows:

1. B=2: audit. It is optimal in all 15 H4 rows and at baseline.
2. B=3: `test_target` first, then re-plan. It is in the optimal set in every reported row.
3. Never calibrate-then-test and never always-test-uncalibrated.
4. Cap accumulated same-grader evidence at likelihood ratio $1/\hat\rho$.
5. Stop when $\tfrac{7}{20}-\tfrac{57}{100}\hat u\le0$. This is instance-specific and extrapolated [CONJ].

The core may override the default only when its predicted strict Q-gap is positive. Ties resolve to the action that is weakly optimal across H1, H2 and H4.

### 7.4 Objectives with explicit gradients

**L1 — tie-aware oracle distillation.**
$$\mathcal L_1=\tfrac12(v-V^*)^2-\log\!\sum_{a\in A^*}\pi_a,\qquad \frac{\partial\mathcal L_1}{\partial v}=v-V^*,\qquad \frac{\partial\mathcal L_1}{\partial \ell_a}=\pi_a-\mathbf 1[a\in A^*]\frac{\pi_a}{\pi(A^*)} .$$
The oracle shows three-way ties, so single-label cross-entropy would train on tie-break noise.

**L2 — revocation-continuation consistency.**
$$\mathcal L_2=\sum_j\big\|f(\mathrm{purge}_j L)-f(L_{-j})\big\|^2,\qquad \nabla=2\,(f_1-f_2)\ \text{through both branches}.$$
This is identically zero for the ledger and exact features. It is retained as an audit of any future learned-memory variant.

**L3 — plateau calibration.** Cross-entropy on the hypothesis head with input $c_j$. The gradient is $\mathrm{softmax}(h)-\mathrm{onehot}$. At the shock point the expected feature is 0 under H2 and 3/40 under H1.

**L4 — shared-mass regression with value coupling.**
$$\mathcal L_4=\tfrac12(u-\rho\gamma)^2+\tfrac\lambda2\big(v_{\rm audit}-(\alpha-\beta u)\big)^2$$
$$\frac{\partial\mathcal L_4}{\partial u}=(u-\rho\gamma)+\lambda\beta(\alpha-\beta u-v_{\rm audit}),\qquad \frac{\partial\mathcal L_4}{\partial v_{\rm audit}}=\lambda\,(v_{\rm audit}-\alpha+\beta u).$$
Here α=7/20 and β=57/100 on the receipted instance only. On other instances (α, β) must be refit from an oracle.

**L5 — boundary-layer weighting.** Each sample is weighted by the exact regret of merging its history with its neighbours: Proposition 4's δ on thresholds, and $P(c)\cdot\text{mass}\cdot\tfrac12$ on XOR. Weights are constants and scale the L1 gradients.

## 8. Candidate Formal Theorems & Lean 4.35 Formalization Targets

No Lean code is written here and nothing below is kernel-verified. The targets are ordered by expected tractability.

| ID | Target statement | Type | Difficulty |
|---|---|---|---|
| F1 | $\tfrac{2}{17}+\tfrac{15}{17}(\tfrac{3}{20})^2=\tfrac{11}{80}$; $\tfrac{2}{17}+\tfrac{15}{17}\cdot\tfrac{3}{20}=\tfrac14$; $\tfrac{2}{17}\cdot\tfrac{15}{17}(\tfrac{17}{20})^2=\tfrac{3}{40}$ | Rational arithmetic | Trivial |
| F2 | For ρ, e ∈ [0,1]: $\rho+(1-\rho)e^2-(\rho+(1-\rho)e)^2=\rho(1-\rho)(1-e)^2$ | Ring identity | Easy |
| F3 | $\rho+(1-\rho)e^n\ge\rho$, hence the LR cap $1/\rho$ | Inequality | Easy |
| F4 | Theorem 1: Jensen gap zero iff a common maximiser exists on each fibre (finite types, rational payoffs) | Finite decision theory | Moderate |
| F5 | Theorem 6: fibres of a GF(2)-linear signature map have image cardinality $2^{\rm rank}$ | Linear algebra over ZMod 2 | Moderate |
| F6 | Theorem 2 at k=3 by exhaustive `decide` over 8 histories × 4 continuations | Finite check | Easy to moderate |
| F7 | Theorem 3 for general (k, m) under the reconstructed model | Binomial sums | Hard |
| F8 | Theorem 7: $R_2=\min(q,\tfrac14)$ and $R_3=\min(\tfrac q2,\tfrac{1-q}{4})$ by enumerating 15 partitions, parametric in q | Case analysis | Moderate |
| F9 | Theorem 8 instance: the join of the two k=3 signature partitions is discrete | Finite check | Easy |
| F10 | Unkeyed-sum MMSE: $\min_w\mathbb E(x_j-ws)^2=\tfrac{k}{k+1}$ at $w=\tfrac1{k+1}$ | Quadratic minimisation | Easy |
| F11 | Law 11 on the 15 tabulated $(\rho,\gamma)$ points | Rational arithmetic | Trivial |

F11 would only check my fit against quoted numbers. It would not establish the law as a theorem about the oracle.

## 9. Error & Repair Taxonomy & Limitations

**Errors made and repaired.**

| Class | What I got wrong | Repair |
|---|---|---|
| Overgeneralised monotonicity | "Regret nondecreasing in k" | Theorem 3; decay as $k^{-1/2}$ |
| Arithmetic prior | "All regrets dyadic" | Denominators $2^{k+1}(k+1)$; treat the continuation prior as a parameter |
| Tie-blindness, and C-H6 | Unique first actions; diversify-first | Set-valued targets (L1); explicit tie-break; C-H6 retired at B=3 |
| Hidden vs revealed conflation | $\beta_{\rm eff}$ union formula | Two channels; product ργ; joint DP to measure the premium |

**Limitations.**

1. **Reconstruction is not identification.** My lattice model reproduces every value I checked: all unmerged values, all 1-state regrets, the marginal-only regrets, several intermediate states, and the 20 XOR entries. I did not recompute every intermediate entry (for example XOR-3 at 3 and 5–7 states, or k=3 t=3/2 at 2 states). A different model could agree on the checked entries.
2. **Verifier-side laws are fits.** Laws 10, 11 and 13 are exact on the listed rows, but are not derived from the oracle's payoff structure, which I cannot see. The factorisation 57/100 = (19/20)(3/5) is suggestive only.
3. **Small k.** All memory results are for k ≤ 3 at single-revocation depth. Corollary 2a and the asymptotics are unverified.
4. **The k=1 rows are a different family.** The GW-04 instance (values 3/32 and 1/16) is not covered by my reconstruction.
5. **X8 is unexplained.** I do not know why always-test does better under H1 than under H2.
6. **Shock claim unreceipted.** The k/(k+1) floor rests on the shock text and an assumed model.
7. **Design is unvalidated.** ProvLedger-TRM v1 has never been trained. Its zero-regret property concerns the memory and exact features, not the learned read and core, which could still misuse sufficient information.
8. **VoI is heuristic.** The mandate asks for exact VoI. I cannot compute it without the joint oracle's parameter space, so I report probabilities and entropies as a proxy.

## 10. Independent Experimental Protocol, Preregistered Falsifiers & Reproducibility

### 10.1 Round-2 action

`run_joint_revocation_and_correlated_verifier_dp`. Expected spend is about 2 compute units, 1 verifier call and 6 minutes, leaving about 8 / 8 / 33. This is an assumption drawn from the Round-1 cost.

### 10.2 Preregistered predictions for the joint DP

| ID | Prediction | P |
|---|---|---|
| J1 | Joint optimal value ≤ min of the marginal optima on the shared instance | 0.85 |
| J2 | With a revealed revocation hazard r on the second grader and γ=0, joint B=2 value ≥ $\tfrac{7}{20}(1-r)$, and strictly above $\tfrac{7}{20}-\tfrac{57}{100}r$ for r>0 | 0.65 |
| J3 | Composed marginal policies have strictly positive joint regret somewhere | 0.45 (down from 0.60, given pervasive ties) |
| J4 | Joint first action at B=3 has `test_target` in the optimal set | 0.70 |
| J5 | Posterior-only memory regret in the joint problem ≥ 1/32 | 0.50 |
| J6 | $\beta_{\rm eff}=1-(1-\rho)(1-\beta)$ matches some interior row exactly | 0.30 (down from 0.70) |
| J7 | Joint value depends on shared hidden mass only through a product-form statistic | 0.50 |

### 10.3 Standing falsifiers for this monograph

| Claim | Falsifier |
|---|---|
| Theorem 3 | A k=4 threshold lattice under uniform continuations with count regret ≠ 1/40 (m=1 or 3) or ≠ 3/40 (m=2) |
| Theorem 2 | Any (k, m) single-revocation lattice whose action floor ≠ $\binom km+2$ for 1 ≤ m < k; e.g. k=4, m=2 must give 8 |
| Corollary 2a | A depth-2 lattice at k=4, m=2 with floor ≠ 6+4+1+0 = 11 |
| Theorem 6 | An XOR family whose floor ≠ $2^{\rm rank}$ |
| Theorem 7 | A new q, e.g. q=3/10, with $R_2\ne\tfrac14$ or $R_3\ne\tfrac{3}{20}$ |
| Law 11 | An off-grid row, e.g. (ρ, γ) = (2/17, 1/2) with value ≠ 269/850, or (2/17, 1) ≠ 481/1700 |
| Law 13 | ρ=2/187 with audit-only regret ≠ 9/80000 |
| Proposition 9 | A three-accept false-positive likelihood at ρ=2/17 ≠ $\tfrac{2}{17}+\tfrac{15}{17}\cdot\tfrac{27}{8000}=\tfrac{329}{2720}$ |
| §3.7 | A slot-purge receipt with an unkeyed floor ≠ k/(k+1), or a nonzero residual for keyed additive purge |
| Design | A receipted lattice on which an exact read of the 8×6 ledger has positive regret |

### 10.4 Recommended sequence after Round 2

1. Run `run_algebraic_slot_purge_state_repair` to receipt N8 and C-H5.
2. Request a k=4 lattice and one off-grid H4 row, as the cheapest decisive tests of Theorem 3 and Law 11.
3. Only then spend compute on training v1 against Fraction oracles with L1–L5. Report exact regret on held-out $(k,m,q,\rho,\gamma)$ cells and never report loss alone.

### 10.5 Reproducibility

Every [GYM] number is quoted from receipts `d0a6cf85…0112` and `8f51980a…faa3`, under observation `300fe6dc…3468`. Every [DER], [REC] and [FIT] statement is given with enough arithmetic to be rechecked by hand from §3.2's model in exact rationals. No sampling, floating point or code execution was used by me. Lean status is none.

---

## Authoritative Isolated Lean 4.35 Kernel Verification Receipts

- **File:** `reports/dg_rpg_02/lean/WORLD_C_r2.lean` | **Verified:** `False` | **Evidence Label:** `lean4_kernel_check_failed` | **Theorems (10):** `GW2C.blindspot_plateau, GW2C.h4_collapse_law, GW2C.audit_accuracy_law, GW2C.jensen_gap_nonneg, GW2C.zero_regret_iff_common_argmax, GW2C.revocation_floors, GW2C.marginal_only_fails, GW2C.bell_counts, GW2C.action_floor_lt_value_floor, GW2C.xor2_closed_form`
- **File:** `reports/dg_rpg_02/lean/WORLD_C_r2_repaired.lean` | **Verified:** `True` | **Evidence Label:** `verified_lean_kernel` | **Theorems (10):** `GW2C.blindspot_plateau, GW2C.h4_collapse_law, GW2C.audit_accuracy_law, GW2C.jensen_gap_nonneg, GW2C.zero_regret_iff_common_argmax, GW2C.revocation_floors, GW2C.marginal_only_fails, GW2C.bell_counts, GW2C.action_floor_lt_value_floor, GW2C.xor2_closed_form`
