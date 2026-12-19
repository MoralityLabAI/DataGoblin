# DG-MEM-01: persistent fast-weight memory

Status: public development, offline NumPy fixture. Extends the symbolic retention
questions in MOLT-03/04; does not alter the pretraining path or promote a model.
Independent reference: [MemT llama.cpp extension](https://github.com/kabedayo/llama.cpp-memt),
[released GGUF](https://huggingface.co/kabe0515/memt-Qwen3.8-27b-nf4-gguf).
This is an independent implementation of an elementary delta rule, not a port
of the Qwen adapter or a reproduction of its reported recall.

## Stage A

Each root provides seven deterministic episodes: empty, basic, overwrite,
mixed related facts, delayed recall, modular composition and unknown. Facts
are random 16-way values; four adjacent entities share a random key prototype.
Writes see clean entity features; reads have independently generated noise.
The host computes latest-write truth independently of the memory. Composition
is also scored at the component level to expose accidental correct sums.
Every arm receives the same write sequence and query. Queries are revealed
after writes. Only the byte snapshot crosses the object-recreation boundary.

Eight arms form a 2x2x2 factorial: dense versus group-routed block addresses,
ordinary delta versus state-dependent damping, one versus three read passes.
The update is S <- S + eta k (v - S^T k)^T. The gate is the fixed proxy
eta = 1/(1+0.5 ||S^T k||^2), not a learned BPD selector. Loop refinement is
anchored to the original noisy query; the two feedback passes use softmax
posteriors without an early abstention. All arms share fixed final abstention
thresholds, selected for public development only. Block routing masks
off-bank feedback. It uses dense NumPy operations, so no kernel speedup is
claimed. Bank allocation and key dimensions vary with the memory budget.

The host's latest-value dictionary is an unbounded exact oracle. The bounded
symbolic comparator gets exact integer entity IDs and has FIFO eviction,
8 bytes per slot and 8 bytes for its cursor. It is privileged relative to
noisy neural addressing and is often unsaturated at these budgets. It is not
a semantic RAG baseline. All neural snapshots are little-endian float32,
exactly the allocated state bytes. This counts payload only, excluding
fixed configuration, temporary arrays and process RSS. Re-creation in the
same process tests state sufficiency; production process-restart persistence
and authenticated checkpoint metadata remain separate qualification gates.

## Reproduction

Install the existing project with its dev dependencies. Use one BLAS thread.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/unit/test_dg_mem01.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m datagoblin.training_gym.dg_mem01 --roots 32 --load 64 --budget-kib 64 --out /tmp/dg-mem01.json

For a paired 64 KiB through 4 MiB scale sweep, keep roots, seed and load fixed,
vary --budget-kib over 64, 256, 1024, 4096, and use an operator-provided CPU/RAM
cap for longer runs. Retain all rows, per-family exact results, component
correctness, payload digests, and wall time. Visit counts are heterogeneous
operator counts, not equal FLOPs or a speedup measure. Keep generated reports
outside git. The default seed is public development only. Confirmation roots
must be stewarded separately before any selection or training.

## Stage B: optional real-weight integration, gated

1. Pin the Baby Goblin checkpoint, tokenizer, architecture, exact tap
   location and recurrent-pass convention; run under the existing hard
   resource wrapper. Freeze all backbone weights and record their digest
   before and after fitting.
2. Project actual hidden activations to normalized key/query and value
   features using trainable projections. Write once per committed event,
   not once per recurrent visit. Pass memory state explicitly, separate
   per episode and namespace. Learn write/retain gates on TRAIN roots
   only. Distill full-context logits and exact verified answers on matched
   truncated-context episodes; measure the no-memory and zero-adapter
   controls, trainable parameter count, updates, FLOPs, bytes and wall time.
3. Compare plain delta, gate, learned block routing and recurrent recall
   with matched initialization and explicit equal-compute controls.
   Include frozen-backbone full context, recent-context and semantic
   external retrieval controls with the same information access and budget.
   Record interference, overwrite freshness, false recall and
   compositional errors. Select against a separate calibration cohort.
4. Persist the memory payload with an authenticated manifest binding schema,
   checkpoint digest, adapter digest, dtype, shape and namespace; reject
   mismatched, malformed and cross-session states. Verify a fresh process,
   atomic writes, restart recovery, reset/delete and adversarial writes.
   Memory is evidence, not a verification certificate; untrusted text
   never gains authority by being stored.
5. Use the existing MOLT host for receipt freshness, then adapt verified
   Agonist/Storyworld tasks under their existing custody rules. Score
   downstream actions and verifier cost independently of recall.
   Use GDK recipes for any live hill-climb or model promotion. No live
   model, paid endpoint or hidden confirmation is needed for Stage A.

The Stage A gate is a damping proxy, not a full BPD implementation. The loop
rule is deliberately an ablation and may degrade performance; do not select
a combined mechanism until a separately stewarded confirmation demonstrates
benefit. Do not claim the fixture evaluates natural language, real checkpoint
behavior, process restart, learned write gates or actual memory-kernel speed.
