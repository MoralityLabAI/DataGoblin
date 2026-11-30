"""Generate an untrusted single-file kernel patch proposal for independent review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .rsi_runtime import file_sha256
from .rsi_search import local_completion
from .rsi_worker import write_json

TARGETS = ("kernels.rs", "kernels_p16.rs", "model.rs", "pool.rs")


def propose(source, receipt, *, model, port, timeout_s):
    root = Path(__file__).resolve().parent / "native_kernels" / "src"
    path = source.resolve(strict=True)
    if path.parent != root or path.name not in TARGETS:
        raise ValueError("target must be an allowlisted native source file")
    text = path.read_text()
    if len(text) > 160_000:
        raise ValueError("source too large; nominate a smaller reviewed target")
    data = json.loads(receipt.read_text())
    if data.get("schema") != "rsi-runtime-search-v1" or data.get("fixture") is not False:
        raise ValueError("kernel proposals require real search evidence")
    if data.get("split") not in ("train", "dev"):
        raise ValueError("confirmation data cannot guide patch proposals")
    result = local_completion(port, model, [
        {"role": "system", "content": "Propose one small optimization for the supplied Rust kernel file. "
         "Preserve C ABI, numeric tolerance, weight layout, KV and recurrence semantics. Return JSON with "
         "hypothesis, invariant, unified_diff, and falsification_test strings. Do not execute code."},
        {"role": "user", "content": json.dumps({
            "source_file": path.name, "source": text,
            "context": data["search"]["context"],
            "arms": [{"arm": r["arm"], "best_speedup": r["best_observed_speedup"]}
                     for r in data["search"]["arms"]],
        })},
    ], timeout_s, max_tokens=4096)
    required = ("hypothesis", "invariant", "unified_diff", "falsification_test")
    if not isinstance(result, dict) or any(not isinstance(result.get(k), str) for k in required):
        raise ValueError("malformed proposal")
    if not 1 <= len(result["unified_diff"]) <= 32_000:
        raise ValueError("patch size")
    return {"schema": "rsi-kernel-proposal-v1", "state": "untrusted_review_required",
            "target": path.name, "source_sha256": file_sha256(path), "receipt_sha256": file_sha256(receipt),
            "proposer_model": model, "proposal": {k: result[k] for k in required}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output required")
    write_json(args.out, propose(args.source, args.receipt, model=args.model, port=args.port,
                                 timeout_s=args.timeout_s))


if __name__ == "__main__":
    main()
