# ATG-19: quantified exponential-policy feasibility over continuous states

2026-12-14 (Asia/Manila). Verdict: BOUNDED_EXISTS_FORALL_REFERENCE_PASS; GRID_COUNTEREXAMPLE_CERTIFIED; TRANSCENDENTAL_EQUALITY_UNRESOLVED_BY_INTERVAL_ENGINE; NO_OPTIMIZER_PROMOTION.

Continuation of 515f350e9621d286c1ddb2391a5fdc23c0ab7b83. AGENTS.md read. Offline CPU mathematical study only. No checkpoint, model download, generated run files, accelerator allocation or training-lane changes.

## 1. Quantified synthesis specification

Let s range over [0,1], and let z(s), a(s), b(s), l(s), h(s), B(s) be rational-coefficient polynomials. The old binary policy has log odds z(s); candidate coefficients (u,v) in a compact rational rectangle X give log-odds change

    d(s,u,v)=u a(s)+v b(s).
    p=sigmoid(z), q=sigmoid(z+d).
    G=q-p, K=KL(Bernoulli(p)||Bernoulli(q)).

The reward is the indicator of action one; the gain is its immediate expected reward change. Decide

    exists (u,v) in X, forall s in [0,1]:
        l(s)<=G(s,u,v)<=h(s) and K(s,u,v)<=B(s).

This asks for one update coefficient pair satisfying a whole continuous family, not a coefficient chosen separately at each state. The finite-state policy controller from ATG-15 did not answer this question. The present binary polynomial family is deliberately narrow; actual neural policies, changing state distributions, arbitrary computable inputs, and sampled reward inference are outside its guarantees.

### Real exponential field encoding

Set E=exp(z), T=exp(z+d), p=E/(1+E), q=T/(1+T). Positivity permits clearing denominators in the two gain constraints. The KL constraint has an equivalent log-free formulation:

    1+T <= (1+E) exp(B+p*d).

Indeed K=log(1+T)-log(1+E)-p*d. Division can be eliminated by adding the unique p satisfying p(1+E)=E. Thus the quantified sentence is a first-order sentence in the ordered real exponential field, with rational constants. The classical conditional decidability result for that field under Schanuel would decide such sentences, including exact equality cases. This project has not independently verified the claimed new Schanuel proof, installed a complete decision procedure, established a practical complexity bound, or produced a Schanuel-dependent optimizer. The implemented interval engine is a constructive partial solver, not a general decision procedure.

## 2. Exact rational interval bounds

For rational z,d define S(x)=log(1+exp(x)), p(x)=sigmoid(x), and

    G(z,d)=p(z+d)-p(z),
    K(z,d)=S(z+d)-S(z)-p(z)d.

The elementary bounds 0<=p'<=1/4 and |p''|<=1/4 imply

    |G_d|<=1/4,  |G_z|<=min(1,|d|)/4,
    |K_d|<=|d|/4, |K_z|<=d^2/8.

The last follows from Taylor's formula for p(z+d)-p(z)-p'(z)d, including negative d. If an input box encloses z and d with center z0,d0, radii rz,rd, and D=max(|d_lo|,|d_hi|), then uniform error budgets around center values are

    e_G=min(1,D)*rz/4+rd/4,
    e_K=D^2*rz/8+D*rd/4.

Interval Horner evaluation gives rational enclosures for all six polynomials and the bilinear update expression. Center exp values use an alternating Taylor enclosure on [-1/2,0] with outward dyadic rounding and repeated squaring. S(x)=max(0,x)+log(1+exp(-|x|)); log on [1,2] uses the positive atanh series and an explicit rational geometric-tail bound. These primitives are self-contained and implement the same ideas as ATG-13; no floating transcendental evaluations in the certificate path. Arithmetic uses arbitrary-size Python Fraction, not IEEE FP32 even when bits=32. Clamp the KL lower bound by zero. The three slacks are G-l, h-G, and B-K. A box is inside when all slack lower endpoints are >=0; outside when at least one slack upper endpoint is strictly negative. Other boxes are unknown. The derivative bounds and exact-arithmetic interval operations are the proof of the enclosures; the high-precision tests below are independent numerical cross-checks, not the proof.

## 3. Checkable quantifier certificates and partial search

For a rational coefficient witness, recursively bisect the state interval. If every terminal interval is inside, their complete cover certifies the universal quantifier. If a rational state sample violates a constraint, it refutes that witness. For coefficient-domain search, a common rational violating state for every coefficient in a box excludes the entire box. Subdivide unresolved coefficient rectangles on the longest side. A full exclusion cover certifies UNSAT. Resource exhaustion retains all unresolved boxes and returns UNKNOWN; those boxes are over-approximations, not asserted feasible sets.

The verifier rebuilds boxes from binary paths, checks prefix-freeness and exact Kraft sum 1, and recomputes each enclosure. For a SAT certificate it checks the rational witness is in the domain and every state leaf is inside. For UNSAT/UNKNOWN it checks a complete partition into excluded and unresolved leaves and independently verifies the state counterexample at each excluded coefficient leaf. It rejects a claimed UNSAT status if any unresolved boxes remain. The search and checker share the same arithmetic primitives, so this is a reference checker, not a separately formalized verification stack or a hardened untrusted-input parser. Bounded search uses fixed precision, at most 255 coefficient boxes and 127 state intervals per coefficient center by default. It is intentionally incomplete, and the depth-first inner procedure can spend its budget near a boundary.

## 4. Executed public fixture panel

Five constructed exact-rational problems; no claim of frequency or learning performance. Default 32-bit outward enclosure precision. A separate 17-point uniform state grid checks the coefficient-domain midpoint with the same rational point enclosures, so this comparison isolates grid coverage rather than floating rounding.

| Problem | Result | Coefficient boxes visited | State intervals visited | Terminal proof leaves | Unresolved coefficient leaves | Grid accepts midpoint |
|---|---|---:|---:|---:|---:|---|
|Complementary|SAT|1|35|18 state leaves|0|Yes|
|Conflicting state requirements|UNSAT|65|65|33 exclusion leaves|0|No|
|Exact equality|UNKNOWN|255|23061|38 exclusion leaves|180|No|
|Equality gap|UNSAT|15|15|8 exclusion leaves|0|No|
|Hidden state dip|UNSAT|1|53|1 exclusion leaf|0|Yes|

All five emitted proof/partial-proof covers passed verification.

Complementary: z=2s-1, a=1-s, b=s, gain>=.08, KL<=.04, upper gain<=1. The rational pair u=v=1/2 passes the full state interval using 18 leaves.

Conflict: z=0, a=b=1+3s, gain>=.08, KL<=.05. Requirements at different states conflict, although checking a single state cannot rule out the domain as a whole. The coefficient exclusion cover proves infeasibility.

Hidden state dip: z=0, b=0, a=64(s-13/32)^2-1/100; u in [1/2,1], v=0, gain>=.005, KL<=40. The grid misses s=13/32 and accepts u=3/4 at all 17 grid points. At the missed state d=-u/100<0 for every allowed coefficient, so G<0 and the entire domain is infeasible. The interval engine locates exactly s=13/32 and excludes the full coefficient rectangle in one leaf. This is a continuum-verification failure of grid testing even with exact point arithmetic.

### Equality boundary and its explicit mathematical solution

Set z=0, a=1, b=0, u in [0,1], v=0, with gain limits

    l(s)=1/6-s/4,
    h(s)=5/12-s/4,
    B(s)=1.

At s=0 the lower limit demands G>=1/6; at s=1 the upper limit demands G<=1/6. Thus feasibility is equivalent to sigmoid(u)=2/3, or exp(u)=2. The unique real coefficient u=log(2) is in (0,1); all intermediate gain limits hold, and K=log(3/2)-log(2)/2<1. Hence the exact mathematical answer is SAT. The rational-witness interval engine returns UNKNOWN. A positive rational u cannot equal log(2), by the classical Hermite-Lindemann theorem. Increasing subdivision alone cannot provide a rational SAT witness for this fixture. For the nearby infeasible variant, increase l by 1/512; its constraints at s=0 and s=1 now demand incompatible gains. The interval solver certifies UNSAT in 15 coefficient boxes.

This demonstrates a concrete distinction between strict feasibility, strict contradiction and feasibility attained only on a transcendental equality boundary. The log(2) example itself is elementary and solved symbolically; it is not evidence that Schanuel is necessary for this special problem. A general real-exponential decision backend would need to resolve more complex equality boundaries without custom analytic reasoning. An interval certificate can still be a useful fast path for positive margins.

## 5. Verification and reproduction

From research/dg-atg-rl/atg13 with Python, pytest and mpmath installed:

    python -m pytest -q test_robust19.py
    python robust19.py

Actual local Python 3.13.5 result: three test functions passed in 2.99 s. 40 randomized rational polynomial boxes with 240 sampled interior/boundary points independently checked at 70 decimal digits using mpmath, with 1e-65 numerical slack. Tests also check all five fixture outcomes using smaller search budgets, cover mutations, invalid witnesses, out-of-domain counterexamples, false UNSAT on incomplete coverage and the grid trap. py_compile passed for both files. Full panel completed successfully after the final input-validation edit. No generated outputs tracked.

Tested local Git blobs:
- robust19.py ffd3bbd08828e3501d764e5ec42bb66f3e65aa33
- test_robust19.py 3a2349ade491db8684ae02ce8f25f4962013c8be

Full repository pytest could not be run: git ls-remote failed with Could not resolve host: github.com. python -m ruff check . failed with No module named ruff. No full lint/CI or Lean claim. Author selected all polynomial fixtures, precision and subdivision budgets. No model, real rollout data, accelerator benchmark or optimizer learning improvement.

## 6. Next gate: ATG-20

Separate a symbolic equality-aware fast path from the bounded interval engine. For binary log-odds families, characterize analytically reducible probability constraints and propagate monotone logit inequalities. For example the equality fixture becomes a symbolic log(2) witness. Extend the benchmark to multiclass policies and two continuous state coordinates, with honest unresolved outputs. Formalize the exact first-order sentences and assess a complete real-exponential decision procedure under the relevant theorem; mere proof of decidability provides neither a practical solver nor a latency bound. A separate engineering question is whether offline quantified synthesis can produce compact numerical rules with a certified positive slack, so no symbolic solver enters the training loop. Keep the current production optimizer and separate Prime throughput qualification unchanged.
