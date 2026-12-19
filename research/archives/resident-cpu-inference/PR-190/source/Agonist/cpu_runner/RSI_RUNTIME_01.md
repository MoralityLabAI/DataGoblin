# RSI-RUNTIME-01: Resident-weight CPU profile gym

Status: implementation / unqualified. Inspired by [SGLang #53817](https://github.com/sgl-project/sglang/pull/53817).
This first rung uses the existing CPU-LOOP-03 Rust FFI and retains one native
packed-weight handle for the entire run. A candidate is a typed, precompiled
ISA / thread-count / affinity profile. It is not executable agent-supplied
code, a new kernel, a graph hot-reload API, or a live serving change.

## Invariants

Frozen checkpoint, packing, precision, cyclic schedule, fixed depth, per-visit
FP32 KV, identical prompt and teacher-forced continuation tokens. Each trial
constructs a private pool and new sessions. The pool is destroyed before the
next profile. Compare all teacher-forced logits against the original profile
and compare exact top-1 and greedy native decode sequences. Log absolute error,
paired decode time, prefill time, pool setup time and resident weight bytes.
After every pair, recreate the baseline and check its outputs again. Stop on
failed restore or exception. A native process crash requires an isolated worker
restart; pointer identity is not a proof of weight contents or process integrity.

## Run

From repository root, with the native crate built and PyTorch installed:

    python -m pytest Agonist/cpu_runner/test_rsi_runtime.py
    python -m Agonist.cpu_runner.rsi_runtime --fixture --dtype fp32 \
      --baseline auto:2:os_default --candidate auto:1:os_default \
      --candidate auto:4:os_default --out /tmp/rsi_fixture.json

Real run: use an isolated operator-owned CPU process with an external hard
wall-time and RSS cap. No GPU or model download. Supply the verified native
FP32 safetensors checkpoint and a private dev cases file. The checkpoint is
hashed and geometry-checked before streaming, with the assumption that the
operator does not mutate the file during load. Never commit private inputs.
Example case file format (real runs require 2..32 cases):

    [{"prompt":[[11,12]],"continuation":[[13,14]]},
     {"prompt":[[21,22]],"continuation":[[23,24]]}]

    python -m Agonist.cpu_runner.rsi_runtime --checkpoint /path/model.safetensors \
      --sha256 <64-character-source-digest> --cases /path/dev.json \
      --dtype q4 --baseline auto:2:os_default \
      --candidate auto:4:os_default --candidate avx2:2:os_default \
      --thread-cap 4 --budget-s 600 --out /path/dev_receipt.json

Select on dev; freeze one candidate and repeat the exact command on separate
operator-custodied confirm cases with --split confirm and a fresh output path.
The program labels evidence eligible_confirmation only, even on confirm.
A human or independent verifier must check split custody, checkpoint/profile
identity, code commit, process resource receipts and quality before promotion.
Fixture results cannot promote anything. CLI budget is a cooperative limit
between pairs, not a hard interrupt; the KV cap excludes model and scratch RAM. Reference logits are independently bounded by --oracle-mib (default 128 MiB); the estimate excludes transient comparison buffers.
Log native library digest, source commit, resource cap and machine/power state
in the operator handoff. Run at least three paired rounds with alternating
order. All observed ratios must meet the 3% floor; this minimum is not a
confidence bound. No real run has been executed by the implementation author. Timed native greedy output is also checked outside the timing window.

## Follow-up experimental ladder

1. Native real-weight dispatch qualification (this PR). Confirm on separate
   prompts, context/batch buckets and a restarted worker. Report failed trials.
2. Compare a real cold reload against resident-profile selection with equal
   wall-clock budgets and fixed candidate evaluation counts. Keep deployment,
   decode and full task cost separate; no cold-speedup claim from this PR.
3. Use phase profiling to nominate exactly one native kernel family. Introduce
   versioned ABI and immutable candidate binary identities. Build, review, and
   qualify candidates in isolated workers before linking them to resident
   weights; a new shared library is not automatically safe or unloadable.
4. Compare conventional autotuning, agent proposal, profiler-informed agent,
   mechanistic-informed agent, and retrieval-informed agent under equal
   budgets, with cold and resident deployment crossed where practical.
   Include rejected candidates, crashes, setup costs and censoring.
5. Keep exact-preservation and approximate semantic changes in separate tracks.
   Adaptive depth, shared KV, altered quantization and block-major schedules
   require independent task-quality gates. Export only train-split verified
   trajectories; keep dev and confirm evidence out of training.
6. Integrate a reviewed recipe into GDK hillclimb before autonomous promotion.
   Do not expose arbitrary code execution to a serving engine.

For a deployment horizon H, report the observed saved CPU-seconds
H*(baseline seconds/request - candidate seconds/request) divided by total
discovery, build, verification and deployment CPU-seconds. Do not infer
self-improvement from a microbenchmark or a fixture. 

## RSI-RUNTIME-02: matched deployment cost

Run the same fixture or real checkpoint command with `--deployment-study`.
This uses the source streaming path for the real checkpoint. It constructs a
common frozen baseline oracle once, closes its model, and alternates paired
episodes. The resident episode loads once and tests every profile; the cold
episode reconstructs and closes the model for every profile. Both evaluate
identical profiles in identical order on the same cases, with a rotated
candidate order and alternating arm order across rounds. After each candidate,
the baseline is checked again. Incomplete or failed rounds are retained and
excluded from matched speedup ratios. No simultaneous model handles.

Report model load/close, pool setup, prefill, decode, verification, restore,
total wall time and process CPU time independently. The common oracle cost is
reported separately and included in the soft overall budget. The budget is
checked between matched rounds, not during a round. Each matched round has
equal candidate work; this is not yet equal-budget adaptive search.

Cold here means actual native model reconstruction in the same process; it
does not mean process restart or cold filesystem cache. Source safetensors
streaming may be slower than a verified packed cache load. Do not extrapolate
the result to SGLang or a production server. No fixture ratio qualifies a
model optimization. Use an external process wall/RSS cap for real runs.

    python -m Agonist.cpu_runner.rsi_runtime --fixture --dtype fp32 \
      --baseline auto:1:os_default --candidate scalar:1:os_default \
      --candidate auto:2:os_default --thread-cap 2 --deployment-study \
      --out /tmp/rsi_deployment_fixture.json

    python -m pytest tests/unit/test_rsi_deployment.py

The next rung is a persistent worker vs fresh process benchmark with the
fastest verified packed-weight load, followed by versioned kernel ABI
selection and a separate quality-gated policy search. No native code
candidate is loaded by this implementation.

## RSI-03: persistent process and reviewed binary qualification

The independent baseline process creates a private numeric oracle. An operator
manifest pins the baseline and optionally candidate binary by SHA-256, the
source checkpoint digest, packed artifact digest and fixed cases. Candidate
workers must export `aleph_runtime_abi_version() == 1`. A resident worker tests
the entire batch of profiles in one process; the cold arm starts a new process
per profile, using the same verified packed file. A distinct candidate binary
also receives matched baseline-binary decode comparisons. Processes never
exchange model pointers or load candidate code in the supervisor. An ABI
number and digest do not prove native code safe: these are reviewed binaries,
run under external resource and network restrictions. No live binary swapping.
OS cache state is not purged; actual process startup is included.

Manifest example (replace library digest and path; fixture only):

```json
{
  "fixture": true,
  "dtype": "fp32",
  "baseline_library": {"path": "/absolute/path/libaleph_cpu_kernels.so", "sha256": "<64 hex>"},
  "source_sha256": "<64 hex fixture identity>",
  "baseline": {"isa": "auto", "threads": 1, "affinity": "os_default"},
  "profiles": [{"isa": "scalar", "threads": 1, "affinity": "os_default"}],
  "cases": [
    {"prompt": [[1, 2]], "continuation": [[3, 4]]},
    {"prompt": [[5, 6]], "continuation": [[7, 8]]}
  ],
  "thread_cap": 1, "rounds": 3, "timeout_s": 90, "budget_s": 600
}
```

For real Aleph use `fixture:false`, the source safetensors digest,
and `"packed":{"path":"/path/model.alephp","sha256":"<64 hex>"}` from the
operator's verified pack receipt. Optional `candidate_library` has the same
schema as baseline_library. Supply actual token cases, never commit them.
Build with cargo first; the old library does not expose the ABI symbol.

    python -m Agonist.cpu_runner.rsi_worker --manifest /private/job.json --out /private/process.json

## RSI-04/05: profile-guided local research search

Use `--search-study` in the RSI-01 command and repeat `--search-arm`.
Default arms are autotune and uniform. The local-model arms are agent,
profiler, mechanistic, retrieval and student. Each arm receives the same
candidate catalog and maximum proposal count, and a separate wall budget.
Phase profiling and local model response time consume that budget; the common
reference is built once. Each candidate must still pass the paired evaluator
against the frozen original. The search records the best qualified candidate,
including rejected/invalid proposals; no autonomous production promotion.
The CPU time in this process excludes CPU/GPU work in the proposer server.
For full economics record its provider/host usage separately. A local server
must already exist; the controller does not start or stop it.

Example real dev search flags (alongside the checkpoint and case arguments):

    --search-study --search-arm autotune --search-arm uniform \
    --search-arm agent --search-arm profiler --search-arm mechanistic \
    --agent-port 8080 --agent-model <local-model-id> --max-proposals 8 --budget-s 600

Choose a sufficiently large distinct candidate catalog. All model requests
use 127.0.0.1 only. Model responses must be JSON; malformed proposals are
recorded as failed attempts. No paid calls. Retrieval additionally requires
the digest-pinned verified training JSONL and custody ledger:

    --search-arm retrieval --memory /private/verified.jsonl --memory-sha256 <digest> \
    --train-roots /private/custody.json --train-roots-sha256 <digest>

The target-local proposal generator can write a single-file Rust unified diff
as an **untrusted artifact** from a real train/dev receipt:

    python -m Agonist.cpu_runner.rsi_kernel_proposal \
      --source Agonist/cpu_runner/native_kernels/src/kernels.rs \
      --receipt /private/search.json --model <local-model-id> --port 8080 \
      --out /private/proposal.json

Review the patch independently, build in a restricted scratch checkout and
pin the resulting candidate binary in the RSI-03 manifest. The controller
does not apply or run proposed source. Repeat from the last accepted
reviewed version only after separate held-out qualification.

## RSI-06: student research competence

Real train search runs use `--split train`. Independent approvals bind
receipt digest, reviewer and exact arm/attempt IDs. Custody is a separate
operator-owned JSON file with disjoint train and heldout prompt-root hashes;
lineage-level split custody remains the operator's responsibility. Export
only verified eligible train choices (four presentations per root maximum)
with messages compatible with the selector response schema. No raw token
prompts, hidden seeds, teacher rationale, dev or confirmation evidence.

    python -m Agonist.cpu_runner.rsi_export --approval /private/approved.json \
      --approval-sha256 <digest> --custody /private/custody.json \
      --custody-sha256 <digest> --out /private/verified.jsonl

Approval list shape:
`[{"receipt":"/private/train.json","receipt_sha256":"<digest>","reviewer":"<independent reviewer>",
"independently_verified":true,"trials":[{"arm":"mechanistic","attempt":0}]}]`.
The export is a candidate SFT corpus. Pass it through the existing GDK curation
recipe (`root_id`, `family`, `split` and `messages` are included); independent
training admission and capped adapter/training launch are separate operator
actions. No checkpoint is changed by the exporter.

After fitting the student, compare retrieval and student arms with identical
catalog, evidence, frozen checkpoint, train memory, budgets and disjoint
confirm roots. Supply `--student-model`, `--student-port`, `--search-arm student`
and `--search-arm retrieval` with `--split confirm`. Repeat on independent
roots and pin each receipt in a JSON list of {path, sha256}. Use:

    python -m Agonist.cpu_runner.rsi_compare --manifest /private/confirm.json \
      --manifest-sha256 <digest> --custody /private/custody.json \
      --custody-sha256 <digest> --out /private/student_comparison.json

The comparison reports paired changes in best validated speedup, descriptively.
A statistical power analysis and independent replication remain required.

GDK exposes only the bounded offline `rsi_runtime_fixture` recipe in
research_loop. Real runs and binary admission remain operator-owned.

## RSI-K01: first reviewed two-binary fixture candidate

The optional Rust feature `rsi-rope-chunks` rewrites the interleaved RoPE
inner loop using bounded disjoint two-element slices, with a hypothesis of
fewer bounds checks and better optimization. The original code stays the
default. Rust tests compare bitwise outputs for multiple head dimensions,
including odd tails, and verify untouched trailing data. CI compiles and
qualifies distinct binaries in separate workers against the same packed
public random-weight model. The fixture records matched process and
decode ratios in `rsi-k01.json` even if the candidate fails qualification.
A passing correctness test establishes finite-case agreement, and a fixture
timing establishes only engineering evidence, not a real-weight gain or
promotion. No feature-enabled library replaces the default build.

## RSI-K01 disposition (2026-11-30)

At commit `7499497`, all five workflows passed. Full repository:
708 tests passed / 14 skipped; native Python: 57 passed; both Rust RoPE
tests passed. CI run 46330599536 reported three matched public-fixture
rounds, median cold/resident process ratio 1.9315388488851672 and median
baseline/candidate decode ratio 0.9944198015119746. The candidate is
rejected for speed and remains disabled. Artifact 15338370453 preserves
the paired receipts. These are fixture-only results.

## RSI-K02: AVX2 P16 Q4 integer-dot fallback

CPU-LOOP-03's real-weight after-profile reports gate/up and down projection
shares summing to 69.4% at B=1 and 58.7% at B=8. The current P16 Q4
dispatcher falls back to scalar without VNNI, even when AVX2 is available.
The optional `rsi-q4-p16-avx2` feature evaluates eight output rows per
AVX2 register with unsigned nibble times signed activation dot products.
The pairwise absolute bound is 2*15*128 = 3840, below i16 saturation.
The integer sums are exact and the per-block FP32 arithmetic is unchanged.
The scalar and VNNI paths remain the default build. This candidate targets
AVX2 hosts, not an improvement claim for the existing AVX-512 VNNI route.

Direct Rust tests cover output tails, partial tile ranges, multiple K-blocks,
signed activation extremes, batch tails and untouched sentinels. CI builds
a distinct K02 binary and qualifies it against the original at forced AVX2
dispatch on width-256 three-block random-weight Q4 fixtures. Record minimum
and median paired decode ratios and require every completed round to meet
the 3% gate for eligibility. Real-weight confirmation remains necessary.

## RSI-K03: split integer dot-product dependency chains in Q4 VNNI GEMV

The feature `rsi-q4-vnni-split-dot` targets the single-stream AVX-512 VNNI
kernel used by the Ryzen AI 9 365 path. Instead of accumulating 16 successive
dot products into one integer register for each 64-element K-block, it
accumulates low and high nibbles into independent registers and combines them
once before the unchanged FP32 FMA scaling. The worst-case magnitude is
64*15*128 = 122880, safely inside i32; grouping these integer additions
preserves the result. The performance hypothesis is improved instruction
level parallelism, at the cost of extra registers and one integer add.
Batch >= 2 retains the original algorithm. The default build uses the original
single-chain path.

The direct Rust test compares both implementations bitwise across partial
output tiles, single- and multi-tile ranges, K up to 2048, signed activation
extremes, and batch sizes 1, 3, and 8. The end-to-end benchmark uses a
separate feature-enabled binary and matched Q4 single-stream fixtures with
different prefix lengths. If the CI host lacks VNNI, it archives an explicit
unsupported-host receipt; that is not correctness or speed qualification.
Three completed rounds with a minimum speedup of 1.03 are necessary for
fixture eligibility; real-weight qualification is still required.

## Candidate dispositions at c2f08f71 (2026-11-30)

Run 46331661953, artifact 15338560771, executed all three candidate
benchmarks and the direct K03 VNNI parity test. All five workflows passed;
the repository run 46331661992 recorded 708 passed, 14 skipped, Ruff clean.

| Candidate | Matched rounds | Median binary decode speedup | Minimum | Gate |
|---|---:|---:|---:|---|
| K01 | 3 | 0.9931537088339598 | 0.7386796626432917 | reject |
| K02 | 3 | 6.138628050693355 | 6.089759267512088 | eligible for confirmation |
| K03 | 3 | 1.0300060126859876 | 0.9999595070724633 | reject |

Independent earlier run 46331412510 measured median K02 gain
6.112946073646115. K02 is a strong **fixture** result against the previous
scalar P16 fallback at forced AVX2 dispatch. It does not improve the existing
VNNI path. Do not enable it by default before real-weight confirmation.
K03 passes correctness but misses the minimum-per-round speed floor.

## RSI-K04: preserve two-tile VNNI GEMV work units

The Q4 VNNI B=1 kernel has a two-tile fast path, yet guided scheduling
can hand workers a single tile. The optional feature
`rsi-q4-vnni-pair-schedule` changes only that path's work-unit geometry:
one claimed unit is two 16-row tiles, with a final odd tile clipped.
No tile is shared, dropped or repeated. Dynamic scheduling, worker
synchronization, all other kernels, and default dispatch are unchanged.
The hypothesis is fewer claims, less cache-line sharing, and more use of
the two-tile instruction-level parallel path; a larger minimum unit can
also worsen the tail barrier on heterogeneous cores.

Test exact coverage using actual WorkerPool dispatch (1, 2 and 4 threads,
multiple spans, repeated generations, odd tails). Compare distinct
feature binaries on single-stream Q4 with at least two workers. The
timed decode stays uninstrumented. Separate profile probes record
barrier-wait share and trigger another baseline parity check. The
overall process metric includes the added probe cost. A fixture gain
requires the same three-round minimum ratio of 1.03 and subsequent
real-weight confirmation on the intended CPU, including high contention.

## Candidate dispositions at 9889197 (2026-11-30)

Native CI run 46333369949 / artifact 15338932308 completed all four
candidate benchmarks; all five workflows passed and run 46333369947
recorded 708 passed, 14 skipped, Ruff clean.

| Candidate | Median binary decode speedup | Minimum | Gate |
|---|---:|---:|---|
| K01 | 1.0274595263373711 | 1.0229134767865684 | reject |
| K02 | 5.85255127217888 | 5.7561465764629975 | eligible |
| K03 | 1.1075179450251074 | 1.0683638576061638 | eligible this campaign only |
| K04 | 1.1685563452115095 | 0.9793358269709614 | reject |

K02 has replicated its large AVX2-fallback fixture gain three times.
K03 has mixed gate outcomes; K04's separate profiled barrier share
was 4.53% baseline and 4.975% candidate. The data do not establish a
reproducible reduction in barrier cost. No change to default features.

## RSI-K05: balanced K03 x K04 factorial

Build four separate reviewed binaries with neither feature, split-dot only,
pair-schedule only, and both. Each of the four rounds uses the same packed
model and common baseline oracle, with a Williams-design order that balances
position and adjacent arm transitions. Run single-stream Q4 at width 256 and
512 with separate thread-count strata. Aggregate timing within each fixed
workload only; compare each stratum against the same-round original.
Record the multiplicative interaction: combined speedup divided by the
product of the individual speedups. Every stratum must independently clear
all four paired 3% gates to be eligible in that stratum. Missing or invalid
rounds cannot produce eligibility. Fixture eligibility never promotes code.

CI archives both factorial receipts. The same controller can run a real
checkpoint with an operator-owned manifest: fixture=false, libraries keyed
control/split/pair/both (each path and SHA256), packed (path and SHA256),
source_sha256, cases, profiles (AVX512, 1..16 threads, affinity),
thread_cap, rounds (4 or 8), timeout_s and budget_s. Use:

    python -m Agonist.cpu_runner.rsi_factorial --manifest /private/k05-real.json --out /private/k05-real-receipt.json

Use independent dev and confirmation cases under operator custody, external
hard RSS and wall caps, real CPU feature and power-state records, and no
concurrent native jobs. Never commit checkpoint paths or private cases.
K05 measures the joint effect of reviewed existing features; it does not
introduce a new default kernel.

## K05 replicated factorial dispositions (2026-11-30)

Both runs 46338064292 (artifact 15340704874) and 46341322409
(artifact 15341518932) completed the width-256 and width-512 fixtures.
Latest head 555dfd0e: all five workflows passed; full CI 46341322404
recorded 712 passed, 14 skipped, Ruff clean; native Python 61 passed.

| Width / threads | K04 median range (two runs) | K04 both gates | K05 median range | K05 both gates |
|---|---:|---|---:|---|
| 256 / 1 | 1.001–1.046 | no | 1.021–1.042 | no |
| 256 / 2 | 1.100–1.199 | no | 1.123–1.208 | yes |
| 256 / 4 | 1.161–1.302 | yes | 1.155–1.226 | yes |
| 512 / 1 | 0.995–1.029 | no | 1.022–1.039 | no |
| 512 / 2 | 1.005–1.028 | no | 1.047–1.076 | no |
| 512 / 4 | 1.044–1.099 | yes | 1.052–1.095 | no |

K04 at four threads is the most reproducible VNNI candidate across the
two model widths. K05 has replicated gates at width 256 and remains
experimental at width 512. No universal speedup or positive interaction
claim. K02's last two median gains were 5.7268865 and 6.0031945 against
the forced AVX2 scalar fallback. Fixture medians do not qualify Aleph.

## RSI-K06: prospective real-weight qualification

Freeze one candidate and one exact runtime profile per campaign. Use K02
with AVX2, K04 with AVX512 and four threads, and K05 with AVX512 and four
threads as the initial experimental catalog. Each candidate runs on the
real Q4 P16 packed 1B checkpoint under externally capped CPU-only workers.
A separate control process builds the oracle using the same ISA and
thread profile. Four, six or eight alternating pairs compare the same
workload; startup is outside the primary decode metric. Each candidate
must match all teacher-forced logits, top-1 and greedy tokens and restore
parity. Every paired decode speedup must be at least 1.03.

A dev campaign can only become eligible_confirmation. A confirm campaign
requires a SHA256-pinned real dev receipt with the same contract and
recomputed passing gate. The shape sequence, profile, source commit,
host/condition tag, packed/source/binary digests, custody digest and
budget are fixed. Both phases use disjoint operator-owned prompt roots,
hashed separately per prompt regardless of batch grouping. This checks
literal-root overlap, not semantic lineage. CPU capability records must
match. A confirmation pass is only eligible_independent_review; no
automatic installation, policy change or promotion. The operator must
still record hardware model, power state, CPU load, external cap evidence
and lineage custody, and review absolute throughput and failure records.
Use stable pinned paths; do not modify artifacts while workers use them.

Manifest outline (replace all private paths and digests; not committed
operator inputs):

```json
{
  "phase": "dev",
  "candidate": "k04",
  "source_commit": "<40 hex reviewed source commit>",
  "host_tag": "ryzen365-idle-cpu",
  "profile": {"isa": "avx512", "threads": 4, "affinity": "os_default"},
  "source_sha256": "<64 hex source safetensors>",
  "packed": {"path": "/private/aleph.alephp", "sha256": "<64 hex>"},
  "libraries": {
    "control": {"path": "/private/lib-control.so", "sha256": "<64 hex>"},
    "candidate": {"path": "/private/lib-k04.so", "sha256": "<64 hex>"}
  },
  "cases": {"path": "/private/dev-cases.json", "sha256": "<64 hex>"},
  "custody": {"path": "/private/custody.json", "sha256": "<64 hex>"},
  "rounds": 4,
  "timeout_s": 300,
  "budget_s": 2400
}
```

Cases retain the earlier prompt/continuation token-array format; choose
two or more short single-stream cases initially (VNNI candidates require
B=1). K02 permits batched cases; use distinct campaigns per batch bucket
rather than averaging unrelated workloads. Custody JSON has exactly
train/dev/confirm arrays of prompt-root SHA256s, generated via
`roots_and_shape(cases)`. The real oracle and KV caps are 128 MiB each;
reduce cases if necessary. Run with a hard external RSS and wall limit:

    python -m Agonist.cpu_runner.rsi_confirm --manifest /private/k04-dev.json --out /private/k04-dev-receipt.json

For confirm change phase and cases to the sealed holdout with the same
shape sequence, and add dev_receipt {path, sha256}. Leave all other
contract fields unchanged. Use a new receipt file. Repeat separately for
K02 (forced avx2) and K05 (combined VNNI). A failed candidate or timed-out
pair remains in the receipt. Do not infer actual real-weight speedup from
the controller tests.

## Operator handoff: stage K06 without editing manifests

Build the reviewed control and the candidate from the same pinned source
checkout in distinct Cargo target directories. Use only the selected feature:
K02 = rsi-q4-p16-avx2; K04 = rsi-q4-vnni-pair-schedule;
K05 = rsi-q4-vnni-split-dot,rsi-q4-vnni-pair-schedule.
Do not overwrite the default shared library.

Supply existing Q4 P16 packed weights, their independently recorded original
checkpoint SHA256, and private disjoint tokenized dev and confirmation case
files with identical workload shapes. Staging checks the packed header,
hashes all artifacts, writes root custody and freezes the contract. If using
existing training roots, pass --train-roots with a JSON array of their
individual prompt hashes. The operator remains responsible for lineage
custody and the independence of the held-out prompts.

    python -m Agonist.cpu_runner.rsi_handoff stage \
      --packed /private/aleph.alephp --source-sha256 <source-digest> \
      --source-commit <reviewed-git-sha> --host-tag ryzen365-idle-cpu \
      --control-library /private/lib-control.so --candidate-library /private/lib-k04.so \
      --dev-cases /private/dev-cases.json --confirm-cases /private/confirm-cases.json \
      --candidate k04 --profile avx512:4:os_default --threads-cap 4 \
      --out /private/rsi-k04

The private output must be outside the current checkout. Keep the
confirmation plan and case file with the independent operator and record
the plan SHA256 before any dev measurements. Under an external hard
CPU/RSS/wall cap, run:

    python -m Agonist.cpu_runner.rsi_confirm --manifest /private/rsi-k04/dev.json \
      --out /private/rsi-k04/dev-receipt.json

Only after a passing development gate, the independent operator runs:

    python -m Agonist.cpu_runner.rsi_handoff finalize \
      --plan /private/rsi-k04/confirm-plan.json --plan-sha256 <frozen-plan-digest> \
      --dev-receipt /private/rsi-k04/dev-receipt.json --out /private/rsi-k04/confirm.json

Then use rsi_confirm with confirm.json and a fresh confirmation receipt.
The staging/finalization tools never execute native code, train, or alter the
weights; they do hash the packed checkpoint and may take time on large files.
If staging fails after creating the output directory, inspect it and use a
fresh path rather than reusing a partial handoff. No real run was executed here.

## Windows CPU host: resource-gated execution

The parent runtime PR #129 is still open and has conflicts with master as
observed after 724744c. Use the stacked research checkout, not a presumed
master installation. All five workflows at 724744c passed; full CI
46346251607 reported 717 passed / 14 skipped and Ruff clean. Native
46346251595 replicated K02 at median 5.7379173 / minimum 5.7219952.
K04 passed its standalone run at median 1.1297805, but the four-thread
factorial cells remain variable in this third campaign. K05 passed both
width-256 multithreaded cells. The default library is unchanged.

On native Windows, `rsi_host_run run` wraps the reviewed real-weight
campaign in vramorama's RAM admission and Job Object cap. It refuses to
run if vramorama is missing or the plan is not CPU-only ramcap. Supply an
explicit budget and cap, and check actual free memory first. Example
4 GiB job-wide **committed memory** limit (not an RSS measurement).
Set a smaller cap only if the workload fits; do not displace another job.

    python -m Agonist.cpu_runner.rsi_host_run run \
      --manifest /private/rsi-k04/dev.json --manifest-sha256 <digest> \
      --out /private/rsi-k04-dev-run --limit-mib 4096 --wall-s 2700 --wait-s 0

The outer deadline includes admission. The wrapper kills the ramcap
parent on timeout, relying on vramorama's Windows kill-on-close Job
Object for process-tree cleanup. A missing resource report, timeout,
failed admission, cap hit, failed parity or speed gate cannot qualify.
The console log, campaign.json, resource.json and host.json remain private.
The host receipt pins the resource and campaign files. Use the
campaign.json for the independent operator's existing finalize step.
Run the confirm manifest under identical cap, priority and wall limit.

    python -m Agonist.cpu_runner.rsi_host_run review \
      --dev-host /private/rsi-k04-dev-run/host.json --dev-sha256 <digest> \
      --confirm-host /private/rsi-k04-confirm-run/host.json --confirm-sha256 <digest> \
      --out /private/rsi-k04-review.json

The review rechecks pinned resource/campaign receipts, disjoint roots,
contract and dev-receipt identity. It produces eligibility for independent
review, never automatic promotion. Operator must still check actual CPU
model/power/idle conditions and custody. This is native Windows only:
vramorama's Linux/macOS RLIMIT_AS is per-process address space, not a
tree-wide RAM cap. For WSL use an independently managed cgroup/tree cap
and archive its resource evidence separately. No Windows host run was
executed by this author.
