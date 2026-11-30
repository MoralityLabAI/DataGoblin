# DG-NPU-WIN-01: packed projection on native Windows

## Physical execution receipt

Operator report from XDNA-WIN-01: Ryzen AI 9 365, PCI 1022:17F0, Windows driver 32.0.203.314. Both tile64 and session256 returned exact CPU-oracle parity for one nontrivial fixture each using the four-column NPU2 graph. Reported dispatch+wait: 6,801,100 ns and 8,460,200 ns. The host executable, runtime DLL, and both graph/transaction SHA-256 pairs independently match hosted build logs from run 46372521114, artifact 15354538075. This is operator-reported physical execution with corroborating artifact provenance, not independently observed hardware telemetry; firmware and actual allocated columns remain unverified. No model-weight run yet.

DG-NPU-06 at 7a5884f passed all four workflows, including full geometry CPU-stream tests (39,936 bitwise FP32 outputs) and 28 native full-projection cases. The next qualification combines the two paths. Reuse unfolded four-column graphs (8/32/280 rounds) from run 46369354708 artifact 15352929747, rechecking source and artifact hashes. Use the same Windows HRX release and DLL digest as the working smoke. The Windows package includes a raw-dot executable, exact host reduction DLL and pinned capture-enabled CPU DLL. CI builds and checks these binaries offline; actual hardware execution is an operator task. Existing PRs #188, #198, #207 are unchanged.

## Minimal operator commands

Use native Windows x64 Python in the extracted successful dg-windows-q4-operator package. No compiler, WSL, XRT, Python AIE library, driver change or download of model weights needed.

```powershell
python windows_stream.py --out offline8.json --offline-check
python windows_stream.py --out live8.json --allow-device-execution --accept-unverified-partition
```

The first live test performs one 8-round stream (512 output rows, 2048 inputs, 16,384 raw integer group dots), comparing all results to the existing CPU implementation. Stop on any failure. Only after success test larger rounds if desired. The adapter runs a new subprocess for each packet. Timing excludes preparation, initialization, transfers outside dispatch/wait and Python reconstruction. Do not infer throughput or weight residency from it.

For a **trusted, already existing** native Aleph1B Q4P16 .alephp checkpoint (14 blocks, 2048 width, 49152 vocabulary, dense), use the source checkpoint SHA-256 from the local original checkpoint receipt, not a guessed hash. Do not use an untrusted packed file. Check available RAM (the existing 1B CPU runner uses about 1–2 GiB); stop if insufficient. No automatic repacking or loading a different checkpoint. This narrow helper selects two fixed token IDs 3 and 7 and captures the first 32 gate/up rows from physical block 1, logical visit 11 at position 1 with scalar CPU reference. It verifies the packed cache via the pinned native loader and retains original model semantics. The exact learned checkpoint path and digest are operator inputs.

```powershell
python capture_packed.py --checkpoint <local-trusted.alephp> --source-sha256 <recorded-source-sha256> --out private-capture --allow-local-weights
python windows_stream.py --capture private-capture/projection.bin --out capture-cpu.json --offline-check
python windows_stream.py --capture private-capture/projection.bin --out capture-live.json --allow-device-execution --accept-unverified-partition
```

Run down projection only after gate/up passes, with a separate fresh capture directory and --op down. The private capture and packet files contain trained weights and activations; keep them local and do not upload them. Return only scrubbed receipt metadata, digest, status, mismatch count, and timings. Native runtime errors stop dispatch; a subprocess timeout is not guaranteed hardware cancellation. CPU reference is always explicit and there is no CPU fallback for failed live dispatch. No claim of full model NPU inference or speedup. The prebuilt host and CPU capture DLLs need Windows CI qualification; no local build/test claimed.
