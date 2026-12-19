# BPD-INFER-01 Phase D: scoped mathematical propositions and witnesses

The five executable fixtures in the original Phase D receipt remain unchanged as historical numerical evidence. Rational calculations are exact; float64 calculations are numerical witnesses. The following statements specify the hypotheses under which the general claims hold.

## 1. Continuation sufficiency and the observable quotient

Let T be a deterministic transition, R a readout, and H a nonnegative horizon. Define F_H(z) = (R(z), R(Tz), ..., R(T^H z)). An encoder E is continuation-sufficient on a domain if and only if F_H is constant on each fiber of E. Equivalently F_H factors through E on its image. This statement holds for nonlinear maps.

For linear T=A, R=C and a linear encoder E, form the observability matrix O_H = [C; CA; ...; CA^H]. Sufficiency holds iff ker(E) is contained in ker(O_H), equivalently row(O_H) is contained in row(E). The minimal dimension of a linear sufficient encoder on the whole vector space is rank(O_H). Indeed any sufficient encoder has at least that rank, and a row-space basis of O_H attains it.

For a linear idempotent projection P, the equivalent test is O_H(I-P)=0. Applying a nonlinear map only to the discarded component is insufficient: T(x,y)=(x+xy,y), R(x,y)=x, P(x,y)=(x,0) gives R(T^j((I-P)z))=0 for all j, yet (1,1) and (1,0) share P and have different one-step readouts.

Finite-horizon sufficiency gives a decoder of future readouts; it need not give an autonomous compressed recurrence. The relation at horizon H maps under T to the relation at H-1. For linear E, an autonomous transition exists iff A ker(E) is contained in ker(E). For the minimal observable quotient, rank(O_H)=rank(O_{H+1}) is sufficient for invariance and all later rank stabilization. Proof: the row space is then closed under right multiplication by A.

Original witness: T(s,c,n)=(s+c,0,n/2), R(s,c,n)=s. The two states (1/2,+1/2,0) and (1/2,-1/2,0) collide at depth zero and separate to 1 and 0. Keeping (s,c) is an invariant sufficient quotient; ignoring n is exact for all depths. Equality of a scalar value alone cannot certify this property.

## 2. State-dependent damping in a specified drift model

Assume u*=1, initial state (u,e)=(0,0), and update (du,de)=(1-u,1/2), with a common scalar gate g in [0,1]. At four steps a constant gate yields loss f(g)=(1-g)^8+4g^2. Unconditional recurrence yields 4. The state-dependent policy g=1 while u differs from 1 and g=0 thereafter yields 1/4.

This example admits strict dominance over the entire continuous interval of constant gates, beyond the historical 1/32 grid check. f is convex and its tangent at a=1/5 is a global lower bound. Both endpoint values of that affine tangent on [0,1] exceed 1/4, so f(g)>1/4 throughout. The exact rational regression test checks the endpoint inequalities.

For general dynamics, constant aligned nonzero drift produces quadratic loss after signal convergence if the drift is additive and persists in a fixed direction. Orthogonal, canceling, state-varying or contracting drift can behave differently. The witness supplies no unconditional dominance theorem for arbitrary T, and a useful update may be temporarily invisible in the readout. Learned epistemic gating therefore needs prospective calibration.

## 3. Dark-fiber transport and signed marginal value

For differentiable scalar V, Cauchy-Schwarz bounds the first-order perturbation by |DV(z)[delta]| <= ||DV(z)|| ||delta||. If DV(z)[delta]=0, the next readout perturbation can nevertheless have nonzero first-order derivative D(V composed with T)(z)[delta] = DV(Tz) DT(z)[delta]. Its sign depends on the direction; the actual finite difference also has a nonlinear remainder. For a linear readout and linear transition, this identity is exact for finite perturbations.

Original witness: C=(1,0), A=[[1,1],[0,1]], delta=(0,3/4). Current gain is zero and the transported gain is 3/4. Reversing delta gives -3/4. Hidden-state features may expose delayed progress or delayed harm; improved prediction over logits remains empirical.

## 4. Per-visit KV semantics

Tied attention weights can yield different keys and values at different visits. The supplied two-token float64 fixture demonstrates a positive error (L2 about 1.327) when the wrong visit's KV is substituted. Different hidden states alone do not imply different KV: a state difference in the joint null space of the key and value projections leaves both unchanged. Distinct KV can also occasionally produce identical attention outputs.

Exact execution must provide the correct visit-specific attention semantics, including causal positions and masks. A logical cache per visit is the conservative implementation. Physical duplication is not mathematically necessary when exact equality, lossless compression, recomputation, or another equivalence is proved. The native parity test concerns shared-entry prefill; cached decode and speculative decoding report tested greedy parity, not universal bitwise equality.

## 5. Cross-loop transport and random projections

Let A cyclically permute an r-dimensional support S and vanish on its orthogonal complement. For v in S, the true support projection P_S satisfies ||(P_S A)^K v||=||v|| for every K. For a single independent Haar rank-r projector P in dimension d and fixed vector x, E||Px||^2=(r/d)||x||^2, by rotational invariance. With fresh independent projectors at each step and ||A||<=1, conditional expectation gives E||v_K||^2 <= (r/d)^K ||v_0||^2. Equality needs preservation of the pre-projection norms.

For a fixed reused random projector, repeated applications are dependent; the geometric expectation formula does not follow. For example A=I and P^K=P, so the expectation stays r/d for unit input. For a fixed projector report the actual powers of PA and their norms or a separately proved bound. The original d=32,r=4,K=8 seeded fixture is a numerical contrast, not a universal random-subspace law.

## Research consequence

BPD-INFER-06 tests learned finite-horizon encoders and autonomous compressed dynamics separately. A supervised continuation subspace is a proxy for a BPD-derived encoder; the synthetic pilot cannot establish compression of native Aleph or its KV state. See [the preregistration](../bpd_infer_06/README.md).
