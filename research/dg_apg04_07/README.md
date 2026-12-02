# DG-APG-04..07: robust privacy accounting and guarded distillation

## Reproduction

```sh
python -m datagoblin.apg_privacy --out /tmp/apg-privacy
python -m datagoblin.hillclimb.curate --inputs /tmp/apg-privacy/candidate_train.jsonl --max-per-root 8 --out /tmp/apg-curated
```

Standard-library CPU experiment. Synthetic binary latent variables and local signals only. No personal data, live target, hosted inference or network calls.

APG-04 uses exact rational arithmetic to bound conditional Shannon mutual information. For Bernoulli posterior q and prior p, KL in bits is at most (3/2)*(q-p)^2/(p*(1-p)), since ln(t)<=t-1 and 1/ln(2)<3/2. Degenerate priors have zero conditional leakage for feasible responses. The guard accumulates this conservative bound separately for each model; it also checks every feasible posterior against a 3/4 confidence ceiling. The disclosure policy uses the public transcript and fixed public model, with no extra information in query choices or denials. The result applies only to the enumerated models and assumes known query semantics and no additional observable channels. It is not a differential-privacy guarantee.

APG-05 factorizes the joint mass into local conditional factors sharing a binary latent state. 384/384 transcript masses agree with full-world enumeration; 168 train records and 704 action labels replay identically with brute-force masses. A 12-zone fixture represents 137438953472 joint assignments using 192 local rows. The scale test checks 65 transcript inputs and cache behavior (5590 hits, 2210 misses); it does not enumerate the full scale oracle.

APG-06 implements a lock-protected effect boundary and MCP-shaped dispatch with an authoritative Store.read-shaped callback. Tokens are actor-bound, single-session, versioned, rechecked on commit, and invalidated on successful disclosure or local revocation. 32 two-thread races, actor substitution, stale token, cross-session replay and sequential claim revocation checks pass. No real transport, authentication service, external Cairn deployment or cross-store transaction is tested; a production store and effect boundary must share atomic authorization semantics. The in-process lock does not prove distributed atomicity. Cairn projection is not an authority source. This follows the interface described by Cairn Mesh PR #260, without importing its unmerged code.

APG-07 trains a five-coefficient linear student on 24 synthetic roots. 8 dev and 16 confirm roots are held apart by ordered structural signatures; confirm introduces nonlinear local signal types absent in train. Roots may still have isomorphic substructures. This is a deterministic pilot, not a blinded independent study. The teacher uses exact two-step lookahead, evaluated over a three-decision horizon. Candidate train rows contain bound receipts and training_ready=false. The student never bypasses the rational guard. It matches the greedy baseline; no superiority over that baseline is demonstrated. The fixed utilities are synthetic, not measured task utility.

## Local measurements

| Policy | Dev utility | Confirm utility | Dev in-family violations | Confirm in-family violations | Dev fifth-prior violations | Confirm fifth-prior violations |
|---|---:|---:|---:|---:|---:|---:|
| nominal greedy | 20.5 | 18.6875 | 2/8 | 0/16 | 5/8 | 8/16 |
| four-prior fixed | 12.375 | 13.6875 | 0/8 | 0/16 | 8/8 | 9/16 |
| four-prior greedy | 20.25 | 18.6875 | 0/8 | 0/16 | 5/8 | 8/16 |
| expanded five-prior greedy | 17.875 | 17.546875 | 0/8 | 0/16 | 0/8 | 0/16 |
| teacher | 20.25 | 18.6875 | 0/8 | 0/16 | 5/8 | 8/16 |
| student | 20.25 | 18.6875 | 0/8 | 0/16 | 5/8 | 7/16 |

Teacher/student confirm mean candidate inspections: 144.625/32. Greedy uses 32 as well. Fifth-prior expansion is a diagnostic, not an independently selected holdout policy. The exact four-prior guard guarantees only the model family, so the fifth-prior violations are preserved as a negative result. Runtime on local container: 4.06 s, peak RSS 109596 KiB. Local candidate custody audit: 168 rows, 24 roots, max seven per root, every receipt verified, no split overlap.

GDK registration is an offline research_loop recipe with 1G requested RAM, no promotion metric and no model dependency. The proposed CI runs the real DataGoblin curator and checks admission, but CI, the installed GDK tool invocation, Lean kernel formalization of the analytic inequality, and production deployment have not been qualified locally.
