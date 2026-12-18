# BPD-INFER-03: native shared-depth latency qualification

PR #129 already contains the Rust DG-CERTSTOP-05 shared-prompt primitive, a Python single-owner wrapper, and parity tests across precisions. Reuse it. This campaign measures the speed of the existing implementation against the ordinary optimized native sessions on exactly the same increasing depth grid. It makes no changes to the deployed server or kernels.

For n prompt tokens, q fed tokens per depth, and an increasing grid D, cold block-token visits equal (n+q) sum_{k in D}(10k+4). Shared visits equal n(1+10 max(D)+3|D|)+q sum_{k in D}(10k+4). On D=(1,2,3,4,6,8), cold prefill uses 264 visits per prompt token and shared uses 99; the arithmetic upper-level work ratio is 2.6667. Actual latency includes KV allocations, the depth-specific tail, LM head, Python coordination and cleanup. Greedy continuations diverging by depth are reset to the same original prompt. The benchmark compares each depth against the corresponding native cold run and gates speed on every checked logit and greedy sequence plus exact visit accounting.

## Fixture

```sh
cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
python -m pytest Agonist/cpu_runner/test_native_shared_prefill.py
python -m Agonist.cpu_runner.bench_bpd_infer_03 --fixture --dtype fp32 --isa scalar --out runs/bpd-infer-03/fixture.json
```

## Native checkpoint

Use an existing source-bound Prepacked16 artifact, matching dtype and original tokenizer. Supply fresh JSONL prompts (unique id, text) and full digests. Avoid GPU/training preemption.

```sh
python -m Agonist.cpu_runner.bench_bpd_infer_03 --packed /path/to/aleph-q4.alephp \
  --source-sha256 FULL_SOURCE_SHA256 --tokenizer /path/to/tokenizer.json \
  --tokenizer-sha256 FULL_TOKENIZER_SHA256 --prompts /path/to/panel.jsonl \
  --dtype q4 --threads 10 --steps 0 8 32 --repeats 3 --out runs/bpd-infer-03/native.json
```

Separate pure multi-depth prefill from multi-depth branches with generation. Report the median paired ratio only when all corresponding parity gates pass. This is a batch-one increasing-depth workload, not ordinary fixed-depth throughput. Measure real task-conditioned stopping and fixed-depth selection separately in BPD-INFER-02. Native checkpoint latency remains unmeasured by this commit.
