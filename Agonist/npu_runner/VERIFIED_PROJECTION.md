# DG-NPU-06: full exact-verified MLP projection substitution

## Confirmed DG-NPU-05 results

At 446777e, all four workflows passed. Hosted run [46362919343](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46362919343) passed all 24 native shadow cases (four projection/ISA combinations x six cases). Each session retained identical CPU logits across both tokens, including fault cases. This was a real Rust runner using synthetic weights and a CPU-stream candidate; no NPU dispatch.

## New full-projection mode

The source-pinned disposable overlay exports a distinct `dg_npu_verified_arm` function. It shares the session-bound one-shot selector with the 32-row shadow API, requires first_row=0, and emits request ABI version 1. The old ABI version 0 and 32-row bound remain intact. The full mode permits up to 32768 output rows and at most 32 MiB of packed weights plus f16 scales; K remains capped at 16384. Both Rust and Python enforce those bounds before exposing or reading pointer extents. Only dense Q4P16, batch one, single-token ordinary MLP projections with supported scalar/FMA policy qualify.

The original Rust GEMV runs first. The callback fills a separate NaN-initialized candidate, then Rust checks every output bit and finite value before a single whole-projection copy into the native output buffer. A failed callback, incomplete result or mismatch preserves the original output. Status 2 means the full candidate was committed after exact verification; status 0 still means slice shadow parity. This does not eliminate CPU GEMV work or establish a speedup. The callback remains trusted same-process code, not a memory sandbox. The ordinary native model schedule, KV validity and adaptive-depth logic are unchanged.

Use `make_callback(..., full=True)` and `probe(..., full=True)` together with the instrumented library and the existing verified HRX adapter. Select first_row=0 and the correct physical block, logical visit and position. For gate/up choose the matching compiled stream size (280 rounds on the 17920x2048 core projection); for down choose 32 rounds at 2048x8960. Start with the smaller bounded hardware smoke and prior 32-row shadow mode. Stop on any error; keep receipts local and do not upload checkpoint weights or activations.

```python
cb = make_callback(run, host_library, rounds, metadata, full=True)
logits, status = probe(lib, session_ptr, (1, 11, position, 1, 0),
                       cb, advance_one_token, full=True)
assert status["status_code"] == 2, status
```

## Qualification added to CI

- Re-run the original slice shadow tests and native capture tests.
- Four full-mode native synthetic repeated-block combinations, each with seven cases: exact commit, miss, wrong session, callback error, incomplete output, corruption of final row and error after a partial write. Invalid nonzero-first-row arms are also refused. Compare logits through a third token to check downstream state.
- Full-geometry CPU-stream callback tests at 17920x2048 and 2048x8960, scalar and FMA: 39936 expected bitwise comparisons against the previously qualified per-tile C path. Verify one/five candidate calls respectively.
- ABI v1 opt-in and byte-cap parser tests.

Four local Python ABI boundary tests passed with mocked projection backend, including version opt-in, full-projection identity and byte-cap refusal. The two tested source files match local Git blob hashes exactly. The native full-mode and full-geometry CPU-stream tests are pending hosted execution. Local Rust/AIE toolchains and the physical NPU are unavailable. This commit leaves #188 and all compiled graph sources unchanged. Real trained weights, NPU parity and the future CPU-skipping production path require further qualification. No speedup claim.
