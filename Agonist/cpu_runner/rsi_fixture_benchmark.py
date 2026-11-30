"""Generate a real two-binary qualification receipt on public fixture weights."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from statistics import median

from .rsi_runtime import file_sha256
from .rsi_worker import study, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--candidate-library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate", choices=("k01", "k02"), default="k01")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh receipt path required")
    baseline, candidate = args.baseline_library.resolve(), args.candidate_library.resolve()
    before, after = file_sha256(baseline), file_sha256(candidate)
    if before == after:
        parser.error("candidate must be a distinct binary")
    cap = min(2, os.cpu_count() or 1)
    if args.candidate == "k02":
        from . import native_backend as nb

        caps = nb.cpu_caps()
        if not caps["avx2"] or not caps["fma"]:
            parser.error("K02 requires AVX2/FMA dispatch support")
        # Force AVX2 in both binaries; the control uses the existing scalar P16 fallback.
        profiles = [{"isa": "avx2", "threads": t, "affinity": "os_default"} for t in range(1, cap + 1)]
        dtype, variant, identity = "q4", "q4-medium", "RSI-K02-q4-p16-avx2"
    else:
        profiles = [{"isa": "scalar", "threads": 1, "affinity": "os_default"},
                    {"isa": "auto", "threads": cap, "affinity": "os_default"}]
        dtype, variant, identity = "fp32", "tiny", "RSI-K01-rope-chunks"
    # Public synthetic tokens; no private checkpoint, roots, or external model calls.
    cases = [{"prompt": [[(i * 13 + b * 7 + 1) % 128 for i in range(p)] for b in range(batch)],
              "continuation": [[(i * 11 + b * 3 + 5) % 128 for i in range(s)] for b in range(batch)]}
             for batch, p, s in ((1, 8, 16), (2, 16, 16), (4, 24, 16))]
    source = hashlib.sha256(("fixture-v1:" + variant).encode()).hexdigest()
    spec = {"fixture": True, "dtype": dtype, "fixture_variant": variant, "source_sha256": source,
            "baseline_library": {"path": str(baseline), "sha256": before},
            "candidate_library": {"path": str(candidate), "sha256": after},
            "baseline": {"isa": "avx2" if args.candidate == "k02" else "auto",
                         "threads": 1, "affinity": "os_default"},
            "profiles": profiles, "cases": cases, "thread_cap": cap, "rounds": 3,
            "timeout_s": 120, "budget_s": 720}
    with tempfile.TemporaryDirectory(prefix="rsi-binary-") as tmp:
        receipt = study(spec, Path(tmp))
    receipt["candidate"] = identity
    receipt["scope"] = "public_random_weight_fixture_only"
    pairs = receipt["rounds"]
    if receipt["fully_matched"]:
        receipt["median_process_speedup"] = median(r["ratio"] for r in pairs)
        receipt["median_binary_decode_speedup"] = median(r["binary_decode_ratio"] for r in pairs)
        receipt["minimum_binary_decode_speedup"] = min(r["binary_decode_ratio"] for r in pairs)
        receipt["speed_gate"] = receipt["minimum_binary_decode_speedup"] >= 1.03
    write_json(args.out, receipt)
    print(f"{identity} complete={receipt['fully_matched']}; "
          f"rounds={receipt['completed_rounds']}; "
          f"process ratio={receipt.get('median_process_speedup')}; "
          f"binary decode ratio={receipt.get('median_binary_decode_speedup')}")
    if not receipt["fully_matched"]:
        raise SystemExit("candidate did not pass matched qualification")


if __name__ == "__main__":
    main()
