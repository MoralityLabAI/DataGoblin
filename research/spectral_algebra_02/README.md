# SPECTRAL-ALGEBRA-02: mixed-basis graph scheduling

Run from repository root:

```sh
python -m unittest discover -s research/spectral_algebra_02 -v
python -m research.spectral_algebra_02.schedule > /tmp/spectral-algebra-02.json
```

Each multiplication vertex operates in a two-bit quotient algebra. The input and output basis may differ. The explicit mode charges per-operand conversion into the output basis; fused mode indexes the mixed-coordinate multiplication tensor directly. All graph sinks return to canonical coordinates. The local cost is `weight * products + XORs`, with weights 1, 4, 16. The index is exhaustive for at most four distinct rank-one atoms; the XOR cost is the explicit local circuit model from SPECTRAL-ALGEBRA-01. No inter-gate common subexpression elimination or reuse of conversion gates across fanout is modeled. No backend timing or constraint count is claimed.

The exact frontier quotient keeps the cheapest prefix for each tuple of bases of processed vertices with unprocessed consumers. Local and sink costs are already charged at each vertex. Future costs depend only on that tuple; hence merging preserves the optimal score, product/XOR tie-break and lexicographic schedule. With b bases and maximum live frontier w, the number of transitions is O(n*b^(w+1)), excluding local factorization indexing, key construction and trace-copying overhead.

Public qualification: four graph shapes, four homogeneous algebras and three weights (48 configurations); 64 deterministic mixed-modulus configurations; both explicit and fused modes; five policies (fixed, greedy, beam4, exhaustive, quotient). Mixed modulus gates are synthetic linear-space kernels rather than a single field program. Every one of 1,120 schedules passed local full-pair and whole-graph exhaustive input replay. Four dedicated unit tests passed.

| Mixed mode | Fixed optimum matches | Greedy | Beam4 | Exhaustive | Quotient |
|---|---:|---:|---:|---:|---:|
| Explicit | 28 | 44 | 49 | 64 | 64 |
| Fused | 4 | 14 | 34 | 64 | 64 |

Mixed fused aggregate weighted cost: fixed 6807, greedy 6661, beam4 6608, exact/quotient 6558. Exact fused beats exact explicit in 58/64 cases, ties six. Homogeneous greedy already matches exact in 48/48 cases for each mode. The quotient matches the exhaustive schedule on all 224 mode-specific configurations; 255,360 expansions versus 6,444,480 (25.24x fewer). The four graphs have only three external inputs. These small public roots are qualification data, not a blinded evaluation.

Next: vary frontier width and operator families, use a separate custody-controlled held-out graph generator, compare quotient-aware beam and branch-and-bound before adding learned policies. Train on exact suffix regret and certificate-bearing decisions, with matched resource budgets. Lean replay, real ZK synthesis, and DataGoblin GDK lane integration remain separate gates. No live model rollouts or training were run. Local Ruff and full repository CI were not available in this execution environment. Generated receipts are excluded from Git per AGENTS.md.
