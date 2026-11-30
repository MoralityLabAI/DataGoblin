# DataGoblin NPU Goose GDK console

Native GDK alpha.12 standalone qualification app, stacked on [PR #207](https://github.com/MoralityLabAI/DataGoblin/pull/207) and the native Windows HRX/MCDM backend at 3a79d0bbb181258b3d8951744f68ce875df6a503.

Supports tile64 and session256, both XDNA2 targets npu2_4col and npu2. Default workflow uses the already tested four-column candidate. Physical dispatch is exclusively via the existing explicit operator command. Goose only receives a minimized, bounded read-only receipt tool. The Rust app records messages, evidence and usage in separate JSONL runs, limits inference preparations to four, and requests cancellation after 90 seconds.

## Run on the native Windows NPU host

Use the extracted **trusted** xdna-windows-operator artifact from PR #207; do not use WSL. See [WINDOWS_HRX.md](../../Agonist/xdna_loop/WINDOWS_HRX.md). Use fresh output directories and preserve prior receipts.

```powershell
$pkg = "C:\path\to\xdna-windows-operator"
python "$pkg\windows_qualify.py" --inspect
python "$pkg\windows_qualify.py" --target npu2_4col --design tile64 --out offline64 --offline-check
python "$pkg\windows_qualify.py" --target npu2_4col --design session256 --out offline256 --offline-check
```

Only if preflight passes and you explicitly accept the still-unverified partition allocation, run the existing operator commands below. Stop on errors; no retry or target substitution. A timeout cannot guarantee device work stops.

```powershell
python "$pkg\windows_qualify.py" --target npu2_4col --design tile64 --out live64 --allow-device-execution --accept-unverified-partition
python "$pkg\windows_qualify.py" --target npu2_4col --design session256 --out live256 --allow-device-execution --accept-unverified-partition
```

If you already have receipts from today's successful runs, reuse them rather than redispatch. From this app directory:

```powershell
python bridge.py --package $pkg --receipt offline64/native.json --receipt offline256/native.json --receipt live64/native.json --receipt live256/native.json --out evidence.json
$env:OPENAI_API_KEY = "your-key"
$env:GOOSE_NPU_MODEL = "your-tool-capable-model"
cargo run -- evidence.json runs "Inspect the XDNA evidence, identify qualification gaps, and propose the next CPU-oracle checkpoint test."
```

Set GOOSE_NPU_BASE_URL for an operator-controlled compatible endpoint (provider root). Use synthetic kernel receipts only. The bridge checks the upstream release hash, package script hashes against the checked-out backend, manifest and bundle artifacts, DDR ABI, complete selected fixture set, actual CPU fixture bytes, saved runner stdout and native timing/device gate. Failed/started runs remain explicitly unqualified. Package/runner receipts are unsigned; the runner binary hash matches its package manifest, not a separately signed build. The capture is a cross-check of local evidence, not independent hardware attestation.

Offline checks are packet checks; successful native runner receipts report exact full packet parity. Neither establishes model checkpoint execution, sustained NPU throughput, firmware version or actual partition allocation. Timing is dispatch+wait only. No driver installation, device action, firmware modification, fallback, automatic retry or checkpoint execution tool is exposed to Goose.

## Qualification

Python classification tests and the native GDK Rust build/test plus loopback mock-provider tool round trip run on CI; the mock is a clearly labeled synthetic fixture. Physical hardware and package capture require the actual operator artifact and local receipts.
