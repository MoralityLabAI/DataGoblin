# DG-NPU-04: bounded native projection capture

DG-NPU-03 passed all four hosted workflows at b8df8ad (including the compiler matrix). This stage adds a one-shot instrumentation overlay for the actual native CPU runner at pin cbaf5ea83b5c0b156bcb5b1cd53b65763ff2c382. It leaves PR #188 and the production CPU runner unchanged. The installer checks the exact Git blob hashes of model.rs, kernels.rs and lib.rs and requires an explicit scratch modification flag; use a disposable copy of the pinned runner. Four injection anchors were verified to occur exactly once in the pinned model source.

The selected ordinary session_advance visit sets a scoped logical identity. After native gate_up or down projection returns, the capture hook uses the actual native Q4P16 packed weights, qx, sx, bias and CPU output, with the original scalar or VNNI/FMA policy. Up to 32 contiguous output rows (aligned first row) from one selected logical visit, physical block and position, batch=1 and seq_t=1 only. Explicit AVX2, factored projections, alternate speculative/CCX paths and replay backfill are outside the pilot. The original CPU logits, KV state and exit behavior are retained; capture I/O failures do not replace projection results. One process may emit at most one capture. No capture unless all selectors and an absolute, fresh output directory are supplied. Files contain trained weights and activation information: keep them private and outside version control. Do not upload them, even as CI artifacts.

## Operator procedure

In the local DG-NPU checkout at the revision containing this file, create a separate scratch checkout of the CPU runner pin above. Build only its native_kernels crate after installing the overlay:

```sh
python Agonist/npu_runner/install_capture.py --disposable-crate /scratch/pinned/Agonist/cpu_runner/native_kernels --allow-modify-scratch
cargo build --release --offline --manifest-path /scratch/pinned/Agonist/cpu_runner/native_kernels/Cargo.toml
```

For a fresh local ordinary CPU-runner process, set ALEPH_NATIVE_LIBRARY to the built instrumented shared library. Use the existing operator-owned native model loading and inference invocation (no downloads). Enable capture for a known valid visit; for the default Aleph schedule, physical block 1 is revisited at logical visit 11:

```sh
export DG_NPU_CAPTURE_DIR=/private/fresh-capture-dir
export DG_NPU_CAPTURE_OP=gate_up
export DG_NPU_CAPTURE_PHYSICAL=1
export DG_NPU_CAPTURE_VISIT=11
export DG_NPU_CAPTURE_POS=1
export DG_NPU_CAPTURE_FIRST_ROW=0
```

Execute single-token advances so position 1 actually passes through the selected visit. Use dense Q4 Prepacked16, ordinary serial session_advance, scalar or auto/VNNI. Inspect the output directory for projection.bin; if absent, check selectors/dispatch path. Do not retry automatically with a less restrictive selector. The capture does not itself attest the checkpoint digest: keep the checkpoint provenance receipt separately.

Build the host bridge and first replay in CPU mode:

```sh
cd Agonist/npu_runner
c++ -std=c++17 -O2 -ffp-contract=off -shared -fPIC q4p16_dot.cc q4p16_host.cc stream_cpu.cc -o /tmp/dg_capture_host.so
python replay_capture.py /private/fresh-capture-dir/projection.bin --host-lib /tmp/dg_capture_host.so --cpu
```

After CPU parity and physical device smoke qualification pass, repeat in a fresh process with NPU_RUNTIME=hrx, --allow-device-execution --target <actual-target> --bundle <matching-unfolded-8-round-build-dir> in place of --cpu. Use an external timeout and stop on mismatch or device failure; the adapter does not guarantee hardware cancellation. Only share metadata/digests and parity status from stdout, never capture payloads. This is shadow projection qualification, not live NPU inference.

## Evidence

Local Python syntax checks and three parser/overlay tests passed, including eleven malformed binary variants, exact signed-zero bit comparison using a mocked projection and source mismatch refusal. The Rust toolchain and actual bridge files are not available in the offline development container, so the local replay test used a mocked projection; no Rust capture or real-checkpoint parity claim. Hosted CI builds the pinned native runner with the overlay and tests synthetic two-physical-block/four-visit sessions for gate/up and down under requested scalar/AVX512 policies, comparing original CPU logits with capture disabled/enabled and replaying captured data through the CPU stream. Capture bytes remain temporary on the CI runner. CI and physical checkpoint runs are pending. Five new source blobs match the local source files.