# Verification and receipt semantics

The evaluator computes the target with an independent stack interpreter and a separately written primitive table. `finite_exhaustive` means equality on every input in the declared finite domain. `empirical` means equality on the listed probes. `refuted` includes a concrete mismatching assignment. Typed programs use a strict JSON grammar and bounded fuel.

The archive validates macro definitions against the interpreter on the whole signature universe, then verifies application and original solution instances separately where those instances are available. Existing records remain immutable. Loading the archive checks record digests, dependency ordering and the canonical abstraction certificate.

`verify.replay` recomputes the receipt. `actions.replay` recomputes deterministic research-action outcomes from the same public observation, bounds and ancestor list. A timed-out synthesis is a measured event with a stop reason. The verifier makes no equality claim beyond the declared universe.
