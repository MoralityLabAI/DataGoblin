# DG-NPU-05: synchronous native shadow callback

## Confirmed prior stage

All four CI workflows at 71cf765 passed. Hosted projection run [46360670148](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46360670148) built the pinned real CPU runner with capture instrumentation. Four synthetic repeated-block sessions (gate/up and down, scalar and effective VNNI/FMA) captured logical visit 2 of physical block 0 at token position 1. Each matched 32 projected f32 values bit-for-bit on CPU stream replay, and 248 CPU logit bytes per session stayed identical with capture off/on. No trained checkpoint or physical NPU was involved.

## In-process qualification

The optional `--with-shadow` installer flag adds a second instrumented module to the disposable CPU crate. Native arm/finish exports select a particular live session pointer, physical block, logical visit, position, MLP operation and aligned first row. The one-shot synchronous callback receives an ABI-versioned request with at most 32 output rows, original native activation quantization, packed weights and scales. Its output buffer is private and prefilled with NaNs. Rust compares every returned finite f32 bit pattern with its already-computed CPU projection. It never substitutes the candidate or changes the CPU session, KV state or depth policy. The callback is trusted code running in the process; this is not a memory isolation boundary.

Return status: 0 exact parity; 1 selector not reached; -1 unarmed/wrong session; -2 unsupported input; -3 callback error; -4 mismatch or incomplete output; -5 active callback. A negative or missed status is a failed qualification, even when the CPU inference itself succeeded. The Python helper binds the C ABI, copies only bounded input slices during the callback, catches Python exceptions before crossing C, and disarms in a finally block. It does not retain raw pointers or write files. Keep the callback and session alive until finish; arm, advance and finish on the same thread, no reentrancy, destroy only after disarming. The operator must stop after device errors; a callback cannot guarantee hardware cancellation. Run with an external process timeout. Do not pass untrusted native callbacks or pointers.

CI runs the previous capture tests unchanged and adds 24 synthetic shadow cases (four projection/ISA combinations, six cases each: correct output, missed selector, different real session, unsupported row slice, backend error, incomplete output). It compares all CPU logit bytes in every case. Three local ctypes/parser tests passed with a mocked projection backend, including 12 invalid ABI/geometry cases, normal candidate, injected error, NaN and short candidate. Rust compiler and actual NPU unavailable locally; the combined native build and callback smoke are pending CI.

## Operator path after hosted tests pass

Build the pinned disposable CPU crate using the capture instructions with the extra `--with-shadow` flag. Use the instrumented library and the existing local ordinary batch-one CPU session. Instantiate a verified HRX stream runner only after the earlier hardware smoke passes. The callback is opt-in; use a known single-token advance, an explicit logical visit and a fresh receipt dictionary. For example the default Aleph schedule revisits physical block 1 at logical visit 11:

```python
from shadow_bridge import make_callback, probe
from projection_bridge import hrx_runner

run = hrx_runner(bundle, target, 8, allow_device_execution=True)
metadata = {}
cb = make_callback(run, host_library, 8, metadata)
# Session pointer and advance callable come from the existing local native runner.
logits, status = probe(lib, session_ptr, (1, 11, position, 1, 0), cb, advance_one_token)
assert status["status_code"] == 0, status
print({**metadata, **status})
```

Here op 1 is gate/up and op 2 down. This qualification does not yet replace a live LinearOp; it avoids exporting captures and preserves exact native semantics while testing a real checkpoint on the same execution path. Use no weight uploads or extra training. Existing Hydrogen branch #188 and compiled stream source hashes remain unchanged. No performance or hardware parity claim.
