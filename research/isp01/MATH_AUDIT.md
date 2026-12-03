# ISP-01 mathematical audit

The gym studies finite polynomial reachability and its cost in precision. Its
30-dimensional example implements one instance of Lemma 3.2 from the
[pinned manuscript](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex).
The exact matrix checks described below concern that instance. The repository's
[upstream Lean verification instructions](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/README.md)
describe how to check the infinite-dimensional theorem separately.

## What the infinite-dimensional statement means

For a bounded operator T on a complex Hilbert space H, define

\[
M_x=\overline{\operatorname{span}\{x,Tx,T^2x,\ldots\}}.
\]

Boundedness makes M_x invariant: applying T to limits of polynomial combinations
of x preserves membership in M_x. If T has only the closed invariant subspaces
{0} and H, then M_x=H for every nonzero x. Conversely, if each nonzero x has
M_x=H, any nonzero closed invariant subspace contains some such x and therefore
contains H. Thus the theorem's statement is equivalent to every nonzero vector
being cyclic.

The polynomial orbit {p(T)x : p in C[z]} is itself a linear subspace, so its
density says the same thing. Hypercyclicity instead asks for density of the
sequence {T^n x : n >= 0}. When ||T|| <= 1, that sequence lies inside the ball
of radius ||x||. A bounded orbit cannot be dense in H. The contraction in the
paper therefore has dense polynomial orbits while each orbit of raw iterates
stays bounded.

Finite-dimensional examples preserve a smaller property. A cyclic nilpotent
operator of dimension Q has a distinguished cyclic vector, while its kernel
already supplies a proper nonzero invariant subspace when Q > 1. Every complex
matrix of dimension greater than one has an eigenvector, which spans such a
subspace. Finite experiments can measure conditioning, polynomial degree and
coefficient growth; the infinite-dimensional conclusion requires the limit
argument.

## Spectral radius: the inference that requires correction

The spectral radius of the manuscript's final operator remains an audit item
here. Norm convergence of nilpotent operators, even through nested replicated
matrix algebras, permits a positive spectral radius. The following explicit
example proves this claim.

Let v_2(m) be the exponent of 2 in a positive integer m. On the standard basis of
ell^2(N_0), set

\[
W e_j = 2^{-v_2(j+1)}e_{j+1}.
\]

For n >= 1, form W_n by replacing the weights at multiples of 2^n with zero.
Every string of 2^n consecutive weights then contains a zero. Hence

\[
W_n^{2^n}=0,\qquad \|W-W_n\|=2^{-n}.
\]

The surviving weights repeat in blocks of length 2^n. Thus W_n is an orthogonal
sum of copies of a single nilpotent matrix of that size. The matrix algebras
embed by A -> diag(A,A), so the approximants also satisfy the nested-algebra
condition used in the earlier discussion.

For k consecutive positive integers, at least floor(k/2^r) are divisible by
2^r. Summing over r shows

\[
\sum_{m=j+1}^{j+k}v_2(m)\geq
\sum_{r\geq1}\lfloor k/2^r\rfloor=v_2(k!).
\]

Equality holds for j=0. Since the norm of a power of a weighted shift is the
supremum of the products of k consecutive weights,

\[
\|W^k\|=2^{-v_2(k!)}.
\]

The identity v_2(k!)=k-s_2(k), where s_2(k) counts binary ones, gives

\[
r(W)=\lim_{k\to\infty}\|W^k\|^{1/k}=\frac12.
\]

This example has an elementary invariant tail subspace. Its purpose is to test
the proposed spectral inference, independently of the manuscript's conclusion.

For the manuscript's construction, a direct perturbation estimate gives
||T^q|| <= q ||T - T_hat_n|| whenever T and T_hat_n are contractions and
T_hat_n^q=0. Extracting a vanishing spectral radius from this estimate would
require sufficient control of the q-th root as q grows. The construction's
qualitative norm convergence alone supplies no such rate relative to q.

## A finite step with exact rational data

Take d=3 and let t be the nilpotent shift with both nonzero weights equal to
1/2. Set tau=1/2 and D=10. Choose the multipliers

\[
(u_0,\ldots,u_9)=
(-1,i/2,-i/2,i/2,-i/2,i/2,-i/2,i/2,-i/2,1).
\]

They satisfy D >= 2d+1 and

\[
\prod_{j=0}^{9}(1-u_jz)=(1-z^2)(1+z^2/4)^4
\equiv1\pmod {z^3}.
\]

The paper's multiplier lemma asserts existence. These particular Gaussian
rationals meet its conclusion with a smaller D than the paper's general
sufficient bound would prescribe.

On ten copies of C^3, let x=t tensor I and define y by
(yv)_j=u_j t v_j + tau v_{j-1}, with v_{-1}=0. For e=(1,0,0), put
g_{i,j}=x^i y^j [e]_0. Ordering the columns by i+3j gives a matrix B with

\[
\det B=2^{-165}.
\]

Let R send g_{2,j} to g_{0,j+1} and send g_{0,j}, g_{1,j} to zero. The last
carry vanishes. Exact row and column sums, using |Re a|+|Im a| as a bound for
|a|, give ||R|| <= 19/2. Choose epsilon=1/21 and S=x+epsilon R. Then

\[
\|S-x\|\leq\frac{19}{42}<\frac12,
\qquad \|S\|\leq\frac{20}{21}<1.
\]

The exact checks in `paper_step.py` verify y^10=0 and S^3=epsilon y. They also
verify S B=B N, where N is the weighted shift whose successive weights are
(1,1,epsilon) repeated through the chain. Invertibility of B proves that S is
nilpotent of index 30 and has characteristic polynomial z^30.

For the seed [e]_0, its Krylov matrix K satisfies

\[
K=B\operatorname{diag}
(\epsilon^{\lfloor k/3\rfloor})_{k=0}^{29},
\qquad
\det K=2^{-165}\epsilon^{135}\ne0.
\]

That equality certifies exact cyclicity. The smallest singular value and the
rank returned by a floating-point threshold describe the numerical cost of
recovering the corresponding polynomial coefficients. They are diagnostic
values without interval enclosures. A small singular value can push an exact
nonzero direction below a numerical rank threshold.

## Split and Reach in this example

Since t^3=0, the ideal t^2 C[t] consists of scalar multiples of t^2. Its unit
ball is {4 alpha t^2 : |alpha| <= 1}, and the paper's coefficient bound is
L(t)=4. For boundary choices A_plus=4 alpha_plus t^2 and
A_minus=4 alpha_minus t^2, the construction gives

\[
W_\pm=\frac12(y^2\pm Sy),\quad
G_0=4(\alpha_+W_++\alpha_-W_-),\quad G=G_0/25.
\]

Using S^3=epsilon y expresses G exactly as a polynomial with degrees 4 and 6:

\[
G=\frac{2(\alpha_+-\alpha_-)}{25\epsilon}S^4
+\frac{2(\alpha_++\alpha_-)}{25\epsilon^2}S^6.
\]

The implementation checks this identity and certifies ||G|| <= 1 using an
exact bound from its Frobenius norm. It reports the operator norm of the error
against the prescribed boundary matrix using float64.

The paper's bound 24 L(t) tau equals 48 here. A unit target makes that bound
too large to certify useful approximation accuracy. Smaller tau would improve
the bound and require more copies for this choice of multipliers. For
tau=1/(2m), there must be 4m^2 imaginary pairs to cancel the endpoint squares,
giving D=8m^2+2. Also ||t||=1/2 keeps L=4 fixed, so the bound becomes 48/m.
An informative bound below one therefore starts at m=49 for this family, where
Q=57,630. The small instance supports exact identity checks and a study of
conditioning with modest CPU resources.

There is also a direct Reach witness for the boundary pair consisting of the
first standard basis vector in the first slot and the last standard basis
vector in the last slot. Exact computation gives

\[
S^{29}=2^{-11}\epsilon^9 E_{29,0},\qquad
q(S)=2^{11}\epsilon^{-9}S^{29}=E_{29,0}.
\]

This transfer has norm one and sends the chosen source exactly to the chosen
target. At epsilon=1/21 the degree-29 polynomial coefficient is
1,626,685,535,397,888. Reducing epsilon increases this coefficient as
epsilon^(-9), while its resulting operator retains norm one.

The full Reach statement quantifies over all admissible pairs (v,w) and
produces one uniform positive constant mu. Its compactness argument belongs to
the paper and its Lean development. The finite witness above concerns one
specific pair; estimation of the uniform mu remains outside this experiment.

## Verification boundaries

The upstream repository states its mathematical problem using Mathlib in
[Statement.lean](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/Statement.lean).
The discussion here uses the pinned source and its accompanying
[deviations record](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/DEVIATIONS.md).
Reported upstream CI and external kernel checks retain their upstream status.
An independent local build of that Lean development needs its own receipt.
The Python checks prove finite identities within SymPy's exact arithmetic;
they provide a different kind of evidence from a Lean kernel certificate.

All formulas in the weighted-shift counterexample and the finite parameter
choices above are derived here. The infinite-dimensional invariant-subspace
theorem remains attributed to the supplied manuscript.
