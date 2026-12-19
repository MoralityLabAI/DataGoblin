# ATG-25: general polynomial fixed-cell certificates

Status: TARGETED_CPU_PASS; NO_PRODUCTION_PROMOTION. Parent e1ecd586bcf03c73a21c1ca86ff93a19ffaa8095. AGENTS.md read. Offline mathematical reference; no model, accelerator, training lane, or generated run files.

For strictly positive rational polynomial old weights W_i on [0,1], Z=sum W_i, and a fixed positive rational executed distribution q in a nearest-grid cell, gain for polynomial reward vector r equals (Z sum q_i r_i - sum W_i r_i)/Z. Clearing the positive Z gives polynomial lower/upper gain slacks. The Renyi-2 ratio guard clears Z^2 to give B Z^2 - sum W_i^2/q_i >=0. This is sufficient for KL <= log B, not equivalent to the weaker KL inequality. These constraints verify the actual fixed table, not a neighborhood in optimizer coefficients.

The nearest-grid cells are closed for verification. Each has a nonempty interior assigned to its own row; continuity means a strict negative value on its closure implies a violation at an interior point. Thus checking both cell closures is necessary and sufficient for universal nonnegativity, independent of nearest-grid tie convention.

Use exact Bernstein coefficient nonnegativity as a fast sufficient check. On failure, use exact rational polynomial signs: check endpoints, square-free factorization, strip endpoint roots and count interior roots of odd-multiplicity factors with Sturm-based root counting. Any odd root strictly inside implies a sign change and hence failure. If none exist, one nonzero interior sample determines the sign throughout the interval except at zeros. The zero polynomial is accepted for non-strict inequalities. Strict positivity of old weights requires nonzero polynomial, nonnegativity and absence of roots on the closed domain. A development bug permitted identically zero weights because SymPy counts no roots for the zero polynomial; fixed and regression tested. This reference trusts SymPy's exact arithmetic, factorization and root counting. No Lean proof, separate certificate verifier, hard resource bound or hardened parser. Refuted results identify cell and constraint but do not yet serialize a rational violating point. The runtime table must separately be bound to the actual executed rule.

## Fresh constructed panel

36 cases, public seeds 2500-2503, positive old weights of degree 2/4/6, two actions, 33 rounding cells and a constant executed probability row with denominator 8. Use reward vector (0,Z) so the true gain is polynomial. Construct lower limits with a positive quadratic margin, an exact double-root contact or a negative dip, respectively. The dip center lies between the 65 exact grid samples, its radius is 1/256. All 12 dip cases therefore deliberately escape that grid. This is a stress test, not an estimate of naturally occurring constraint failures. The three modes share the seed and weight configuration.

| Weight degree | Cases | Verified | Refuted | Exact grid false accepts | Hybrid median ms | Direct sign median ms | Exact grid median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12 | 8 | 4 | 4 | 21.854 | 42.112 | 2.944 |
| 4 | 12 | 8 | 4 | 4 | 51.212 | 72.427 | 3.719 |
| 6 | 12 | 8 | 4 | 4 | 102.002 | 117.555 | 4.833 |

All 36 hybrid decisions agree with direct exact sign checks and the constructed analytic outcomes. All 12 equality-contact cases verified. Across the panel, 2850 constraint checks passed the Bernstein fast path and 36 used the exact sign fallback (including early termination at refutations). Timing is single-run per case, median within each degree; fixed order, includes table validation in hybrid but not in direct sign comparison, and excludes construction of the problem and cached slack polynomials. No hardware or full compiler speedup claim. A prior neighborhood-proof comparison is in ATG-24; this panel does not benchmark that stronger proof.

## Reproduce

From research/dg-atg-rl/atg13:

    python -m pytest -q cell25.py
    OPENBLAS_NUM_THREADS=1 python panel25.py
    python -m py_compile cell25.py

Actual targeted run after the positivity fix: 3 passed in 0.47 s. All 36 panel cases completed and assertions passed. SymPy 1.14.0. Tested local Git blobs: cell25.py 5932a3c920a1247787495e3397c7690748a22f28; panel25.py d8e8084b2b8841a9fa589ec23d20a879143ea1eb. Full repository tests blocked by DNS (git ls-remote: Could not resolve host: github.com). Ruff unavailable (No module named ruff). The fixture family, degrees, seed panel, grids and margins are author choices. No model learning, moving-reference policy, real accelerator timing or Schanuel-dependent result.

Next: bind executed tables to the checked native payload, coalesce adjacent identical rows into maximal intervals, produce independently replayable rational counterexamples and measure certificate costs for varying output rows. For moving-reference control specify a fresh trust contract and charge repeated compilation and rollout costs. Keep production optimizers unchanged.
