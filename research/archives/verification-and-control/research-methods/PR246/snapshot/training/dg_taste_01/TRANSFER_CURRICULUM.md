# DG-TASTE-12: certificate transport and representation costs

Levels 25–27; twelve context labels share a finite affine proof simulator.
There are 324 context/difficulty cells through level 27. The simulator is
not a Lean kernel or a neural model. Each 24-problem stream has four
independent GF(2) basis templates with two target supports each. Recurrent
targets have fresh affine RHS observations, random coordinate permutations,
random premise order and distractor rows. On 25–35% of draws a witness
premise is replaced by two new premises whose XOR is the removed premise.
A redundant premise may allow an alternative proof. Hidden generating
assignments are never exported; the role permutation is explicitly public.

A proof consists of distinct local premise indices whose masks XOR to the
target. The target RHS is the XOR of the corresponding current RHS bits,
not a cached result. For an unreachable target, a dual separator has zero
inner product with every premise and unit inner product with the target.
The independent verifier checks these identities directly in local
coordinates. This certifies consequences of a consistent affine system;
the generator constructs consistency by design.

The memory capacity is four certificates by default. A cache entry is a
canonical target and a canonical set of premises, not the old prediction.
Policies deduplicate target/support entries and evict the least recent
insertion. Cold solves in local coordinates. Recency attempts the newest
certificate; overlap ranks source row-set Jaccard similarity; the ridge
gate learns transfer applicability from five public features (target
equality, Jaccard, support length, age and target Hamming distance).
Train labels come from the indexed policy's visited memory states.
Thresholds tune on dev row-work, not test. A shuffled-label control uses
the same fit. Indexed retrieval scans target matches and verifies each
support. Lazy transport avoids decoding all premises, translating the
target and individual candidate witnesses instead; a newly solved witness
is encoded for storage. It retains the same exact transport criterion.
All failed attempts fall back to local elimination.

## Cost accounting

Row work counts scans and eliminations, target reductions, dictionary
construction and probes, lookup attempts, verification and RHS
accumulation (one unit per premise), and a conservative sum of source and
current row-set sizes for each overlap/learned comparison. Map work counts
every coordinate examined by mask permutation, and construction of the
inverse coordinate mapping in the lazy policy. The sum weights those two
different primitives equally for illustration. It is not a hardware cycle
count. Sorting, cache maintenance and numeric fitting/inference are not
fully counted by these proxies. Selector CPU time includes actual
decoding, retrieval, verification and cache updates, but excludes world
generation, training, dev tuning and the auxiliary stress proofs.
The memory is bounded in certificate count, not bytes; full row-set
features retain additional metadata compared with lazy transport.

## Public local diagnostic

Distinct public reproduction roots public-transfer-train-v1,
public-transfer-dev-v1, public-transfer-test-v1. Count 1, all three levels,
36 streams per split, length 24, capacity 4. There are 864 test problems,
3,039 candidate training pairs, positive rate .0806186. Learned threshold
.1, shuffled threshold 2. These roots are public and are not independent
sealed confirmation roots.

| Arm | Solved | Transferred | Row work | Map work | CPU seconds |
|---|---:|---:|---:|---:|---:|
| cold | 864 | 0 | 143646 | 0 | .021950 |
| recency | 864 | 161 | 138891 | 541152 | .071251 |
| overlap | 864 | 218 | 271952 | 541152 | .073254 |
| learned | 864 | 212 | 271624 | 541152 | .090294 |
| shuffled | 864 | 0 | 305540 | 541152 | .096155 |
| indexed | 864 | 248 | 128970 | 541152 | .069782 |
| lazy | 864 | 248 | 120504 | 171184 | .034901 |

Lazy reduces row work 16.1% versus cold, and translation work 68.4%
versus indexed. Its total proxy work and actual CPU time remain higher
than cold. Paired stream-bootstrap lazy-minus-cold row work:
-642.833 [-850.028,-454.306], 2,000 resamples. Indexed minus cold:
-407.667 [-609.444,-225]. This deliberately charges transport overhead;
learned similarity does not establish useful amortized computation on
these small systems. Exact applicability is cheaply decidable here.
A larger or more expensive underlying solver, stable native role
identities, a support-aware cache or a learned representation could
change that tradeoff, but these are untested extensions.

Six focused tests pass locally, including 640 small exhaustive span
comparisons, separator checks, deterministic split separation, transport
rejections and all three difficulty levels. The export smoke produced
12 streams, 144 verified proof receipts, 433 applicability labels and
144 premise-removal stress certificates (26 repaired proofs, 118 dual
separators), 158865 serialized bytes using default JSON serialization.
The test module import and line wrapping were adapted to the repository,
and all six tests reran successfully.

## Work receipts and reproduction

Every training receipt includes current observations, local witness
indices, RHS result, prior source ID or null, attempted transports and
rejection reasons, counted row and coordinate work. Remove the first
used premise and independently verify either a repaired proof or a dual
separator. The stress proof uses the reduced row list's indexing.
Candidate transfer labels are separate outcome-derived supervision,
not predecision prompt inputs. Preserve stream ordering; split entire
streams. The CLI exports only from a training root. The campaign reports
aggregate results without hidden assignments or per-test-world labels.

Set distinct evaluator-only DG_TASTE12_TRAIN_ROOT,
DG_TASTE12_DEV_ROOT, DG_TASTE12_TEST_ROOT. Public roots above reproduce
the diagnostic. For labels only a train root is needed.

    python -m pytest tests/unit/test_taste_transfer.py
    python -m datagoblin.training_gym.taste_transfer bench --output runs/taste12.json
    python -m datagoblin.training_gym.taste_transfer labels --count 32 --output runs/taste12-labels.jsonl

Next: policy-relative support signatures, bounded certificate bytes,
amortization break-even curves over solver size and recurrence rate,
canonicalization-free semantic IDs, and separate roots for confirmation.
Actual neural/BPD feature capture, tokenizer accounting and corpus
materialization are still external.
