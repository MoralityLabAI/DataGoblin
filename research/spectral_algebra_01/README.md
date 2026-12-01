# SPECTRAL-ALGEBRA-01

Offline binary multiplication-tensor discovery pilot. No model, network, or GPU required.

```sh
python -m unittest discover -s research/spectral_algebra_01 -p 'test_*.py' -v
python -m research.spectral_algebra_01.gym --out /tmp/spectral-algebra-receipt.json
```

## Contract

- Instances: every monic polynomial of degrees 2 and 3 over GF(2); bitmask encoding with low bit the constant.
- Certificate: ordered nonzero triples (u,v,w) of bitmasks, representing the bilinear expression sum u(a)v(b)w. The basis columns encode the map from native to polynomial coordinates. Recompute all input pairs independently by carryless multiplication and reduction.
- Record the term count, implemented XOR count, and boundary-conversion cost separately. Identical input forms are cached; output sums and different forms are charged independently. This is an explicit implementable cost model, not a globally minimal XOR network or a measured proof-system gate count.
- Dimension 2 exhausts all 27 choose up to 4 distinct atoms, including the empty sum: 20,854 subsets covering all 256 tensors. Repeated identical atoms cancel in characteristic two. Minimum rank is certified by exhaustive enumeration; the cost frontier is restricted to at most four terms.
- Dimension 3 sweeps all 168 invertible bases for schoolbook and transported pairwise-convolution candidates. This is a bounded family of algorithms, not an exhaustive rank search.
- No generated receipts or hidden evaluation seeds are committed.

## Mathematical lower bound

For a division algebra of dimension d over GF(2), multiplication by each nonzero a has matrix rank d, hence at least d active first-input forms are required. Every nonzero binary linear form is active on exactly 2^(d-1) vectors. Counting incidences yields r * 2^(d-1) >= d * (2^d-1). The independent argument annihilating d-1 forms gives r >= 2d-1. For d=3, the incidence bound is six. The verifier checks absence of zero divisors in the tiny instance before reporting this bound. Both monic irreducible cubics attain it via the pairwise algorithm.

## Local pilot

Four tests passed in Python 3.13.5. Degree-two native/boundary tradeoffs at minimum rank: x^2=0 (3 products, 1/1 XOR); x^2=1 (3, 1/4); x^2=x (2, 0/3); x^2=x+1 (3, 4/4). Boundary totals apply to two independent input conversions and one output conversion. For both GF(8) presentations schoolbook uses nine products; pairwise convolution uses six, which matches the lower bound. This is a 33.3% reduction in product count. Cubic XOR optimality is unproved.

## Next experiment: SPECTRAL-ALGEBRA-02

Freeze source hashes, held-out algebra isomorphism classes and CPU budgets before model rollouts. Compare random, greedy, beam, exact solver, retrieval and LDT policies. Expose only the instance, residual and public bounds; require independent full-pair verification before promoting an answer. Use no hidden seeds in the repo. Report exact success, product count, XOR and conversion cost, CPU time and verifier calls. Generate repair tasks by deleting or perturbing certified atoms. Record provenance, proposal/rejection reasons and complete verified certificates. Add region-level basis scheduling with shared intermediates, and a real backend adapter before claiming ZK performance. Formal Lean replay is a separate gate. No neural training or backend proving run in this pilot.
