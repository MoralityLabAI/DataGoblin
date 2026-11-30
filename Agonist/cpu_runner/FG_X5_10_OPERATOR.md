# FG-X5.10 local operation

This branch contains the benchmark. The local operator need only locate immutable
checkpoint/tokenizer files and execute a command. There are no downloads, paid
APIs, GPU operations, service configuration changes or writes to checkpoint sources.

From the repository root in the existing CPU runner Python environment:

    python -m Agonist.cpu_runner.fg_x5_10 --tokenizer /path/tokenizer.json --out runs/fg-x5-10-smoke --preset smoke --threads 2 --min-free-mib 2048 --max-rss-gib 8 --max-wall-seconds 7200 --model 100m known /path/100m.safetensors /path/100m-q4.alephp --model step1179 known /path/step1179.safetensors /path/step1179-q4.alephp

Use only models present. Each model argument has four fields: label, source
SHA-256, source safetensors path, packed Q4 P16 cache path. The literal known
uses the pinned digest for 100m or step1179. For the latest immutable export
use its trusted SHA-256 from the export receipt. A dash in SOURCE means an
existing verified packed cache is used; the source bytes are then not
independently rehashed. A dash in PACKED means create a new cache inside the
new output directory. Existing caches are verified and never replaced. The
runner records the packed file hash and validates source identity, payload
integrity, and geometry. On an AVX2-capable host without VNNI, the experimental
loader may permit a P16 cache despite its older conservative AVX512 header
flag; it still verifies payload and source digests. Server loading unchanged.

The launcher builds the pinned native library and explicitly uses that
release artifact, avoiding stale adjacent libraries. Child CPU/RAM watchdog
terminates only its own subprocesses. Stop if the host is saturated or RAM
is below the floor; do not kill training or other jobs. The wall budget is
global for all child operations. Outputs are flushed incrementally; failure
or a resource stop produces a report rather than requiring manual reconstruction.
Run another preset in a fresh directory if permitted.

Presets: smoke (21 authored text roots, 16 emitted tokens, one repeat);
standard (42 roots, 32/64 tokens, two repeats); full (63 roots, 32/64/128
tokens, three repeats). The fixture uses separate constructed periodic roots.
The standard/full block sweep includes 2,3,5,9,17,32 where feasible;
neural heads predict at most four guesses, contextual heads at most eight.
The smoke sweep is smaller. Output length is fixed (no EOS stopping) to
preserve equal token budgets. This is an inference engineering panel, not a
capability test or evidence that its prompts are absent from pretraining.

The worker runs real same-ISA parity audit, serial phase profiling, synthetic
Q4 GEMM and memory-bandwidth diagnostics, teacher collection, separate
fit/cal/test roots, cheap/context/compiled adaptive arms, matched full-logit
and compact native verifier arms, geometry-vs-logit/shuffled/RLT proxy heads,
and host-gated routing. Oracle proposals are nondeployable. Source model
arithmetic and tokenizer remain fixed. Cross-ISA matches are diagnostic;
same-ISA exact greedy parity is the promotion gate. Actual source and
tokenizer hashes are recorded. On a frontier teacher mismatch, neural
arms are explicitly blocked; the cheap token-table arm remains separate.
The 3% conservative route margin and four-root minimum are fixed provisional
design choices. The report includes every failure and partial denominator.

Inspect FG_X5_10_RESULTS.md and operation.json; raw kernels, calibration,
held, ISA audit, profile, panel, and fit receipts are in stage directories.
Do not commit weights, packed caches, private paths, or other host files.
The report may contain local paths; remove them before publishing if needed.
No deployment switch is automatic. A new host or changed checkpoint needs
its own qualification.

### Experimental Q4 fused readout

The tile-local vocabulary path uses the same packed Q4 projection microkernels and activation quantization, writes only thread-local strips, and reduces finite maxima with first-index tie breaking. A new native suffix transaction consumes those winners without materializing the full vocabulary matrix. A full target parity and rollback test and separate 49152 × 2048 synthetic projection timing qualify the path. The worker compares fused adaptive, lookup and compiled local against their existing compact counterparts; ordinary and existing service paths stay unchanged. A real-model result is still required.

The instrumented suffix phase diagnostic separately measures the full KV validity scan, recurrent blocks plus normalization, vocabulary readout, separate argmax (where applicable), and commit/rollback for accepted and forced-rejected suffixes. It uses the same target; the full-logit diagnostic includes temporary allocation and is not the primary timing arm. The existing native serial profiler provides finer-grained attention, MLP, quantization, and worker synchronization figures. Further scale-conversion or cache-guard changes require these actual host measurements.
