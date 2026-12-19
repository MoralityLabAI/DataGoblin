# ATG-26: Native payload binding and coalesced exact policy certificates

## Scope

Continuation of ATG-25 (5c67117a38bbc30d52acf577b5ac9695578a03e2). This iteration qualifies fixed dyadic odds payloads against the existing native integer kernel and checks continuous-state reward and Rényi constraints over maximal adjacent runs of identical executed probability counts. It is a synthetic CPU reference experiment, not a live optimizer or model-training result.

## Construction

- Rebuild the native integer weight coefficients from the rational polynomial weights using a common positive denominator. Bind the payload to those coefficients and the problem normalizer.
- Check the runtime22.c Git blob pin, compile the existing C11 kernel, and enumerate every represented state for the selected payload. The reference wrapper limits state precision to 12 bits.
- Independently evaluate rational masses, normalize them, and apply largest-remainder rounding with index tie-breaking in a Fraction oracle. Require exact native/oracle equality at every state and strictly positive integer counts.
- Coalesce adjacent identical count vectors. A run of grid indices a through b has closure [max(0,(2a-1)/(2H)), min(1,(2b+1)/(2H))], where H=2^sb.
- On each closure, use the ATG-25 cleared-denominator polynomial slacks. Bernstein coefficients provide a sufficient fast path; exact signs provide the fallback.
- If a slack fails, search for a rational interior point with strictly negative slack. The search has a 128-step cap; exhaustion returns unknown.
- Bind problem, payload, table and canonical run cover in a JSON-roundtrippable receipt. Replay recomputes the oracle, canonical cover and exact polynomial signs, or checks the rational witness against the actual nearest-grid count vector. Modified hashes, rows, covers and witnesses are rejected in the targeted tests.

The proof covers the entire continuous interval, conditional on the fixed policy table, valid nearest-grid state encoding, the supplied polynomial problem, and the exact arithmetic implementation. The native audit is exhaustive over the selected finite represented-state domain; it is not a formal proof of arbitrary C binaries, ABI environments or future hardware.

## CPU panel

Three-action varying-weight fixture, odds (2,2), lower gain requirement 1/50 for each of the two tilted actions, upper bounds 1, Rényi ratio budget 3/2. Six combinations of state bits and probability bits. Each timing is one local run, sequential fixed order. Clear the slack cache between the baseline, certificate generation, and replay. Native time includes compilation and table enumeration. Certificate generation and replay each include a full rational-oracle table check. Baseline does not include this additional binding check. Times are milliseconds.

| State bits | Probability bits | Grid states | Runs | Native | Per-cell baseline | Bound certificate | Replay |
|---:|---:|---:|---:|---:|---:|---:|---:|
|8|4|257|2|98.79|132.98|16.86|18.78|
|8|8|257|47|67.21|145.22|51.48|93.48|
|8|12|257|257|62.99|570.14|409.49|635.74|
|10|4|1025|2|78.42|439.39|50.69|53.26|
|10|8|1025|47|65.08|546.56|108.66|148.62|
|10|12|1025|374|81.52|1130.67|686.30|1065.62|

All six payloads verified and all per-cell baselines agreed. All 3,846 native count vectors matched the independent rational oracle. Across the six certificates, the maximal-run count totals 729; all 3,645 polynomial checks passed through the Bernstein fast path. In the 10/4 case, 1,025 cells reduce to two runs and ten polynomial checks instead of 5,125. Certificate generation including the oracle is 8.67x faster than the per-cell baseline in this case, or 4.23x if certificate generation and replay are both charged. These single-run numbers are descriptive, not statistical performance claims. When few or no rows coalesce, replay can cost more than the baseline; the 8/12 and 10/12 cases demonstrate that limitation.

## Exact negative control

Take W=(1,1), odds (3,1), exponents ((0,0),(1,0)), state bits 4, probability bits 2. All 17 native rows are (1,3). The reward is (0,1) and the lower gain requirement is 1/4-(s-1/64)^2+1/100000000. Every point i/32 for i=0,...,32 misses the narrow violation. The emitted witness is s=1/64 and the cleared-denominator lower slack is exactly -1/50000000. Replay checks the witness using the actual rounded state and returns true for the refutation receipt. The certificate does not claim the payload is safe.

## Reproduction

From research/dg-atg-rl/atg13:

```sh
python -m pytest -q cell25.py bind26.py
python -m py_compile bind26.py
OPENBLAS_NUM_THREADS=1 python bind26.py
```

Targeted tests: 5 passed (0.74 s on final rerun). The six-row panel completed. Python 3.13.5, SymPy 1.14.0, GCC 14.2.0. Tested bind26.py blob 4409920724e96dd8c8d5b018654959af6ca85705, SHA-256 92b99b346349c3828191e9e806b054613701d33f7246068fead3350627a5874e; native source blob 09439bb514d2f9014983fccf924925172717400a; cell25.py blob 5932a3c920a1247787495e3397c7690748a22f28. Full repository checkout and tests remain blocked by container DNS resolution of github.com; Ruff unavailable (No module named ruff). The fixture, precision grid, timing protocol and state audit cap are author-selected. Generated timing files and shared libraries are not committed.

## Continuation gate

Build a moving-reference two-action sampled-reward toy controller with a predeclared update budget and per-reference requalification. Require exact binding and proof for every accepted step, charge compilation, oracle, certificate and replay costs, and compare against the previous full-cell verifier and a numerical guard. Record abstentions and proof failures. The present work is a fixed-payload qualification; it establishes neither cumulative trust-region control nor a learning improvement. No production optimizer promotion.
