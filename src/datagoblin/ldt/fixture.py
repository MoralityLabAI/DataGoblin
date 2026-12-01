"""A small offline wiring recipe for the existing research_loop lane."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .service import Investigation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = {"task_id": "public-parity-wiring", "version": "1", "split": "dev", "state_bound": 2,
           "alphabet": 2, "teacher": {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0}}
    with tempfile.TemporaryDirectory() as tmp:
        inv = Investigation(cfg, Path(tmp))
        inv.query([[], [1], [0], [1, 0], [1, 1]])
        result = inv.submit_cover([[], [1]], [[]])
        if not result["verified"]:
            raise RuntimeError("fixture proof failed")
        replay = Investigation(cfg, Path(tmp)).reuse()
        if not replay["verified"]:
            raise RuntimeError("fixture replay failed")
        output = {"kind": "wiring_fixture", "promotion_eligible": False, "proof_verified": True,
                  "reuse_verified": True, "queries": len(inv.ledger), "symbols": inv.symbols,
                  "model_calls": 0}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "result.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
