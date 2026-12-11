"""CLI entry point for GoblinBench v4.03 (GB-V4-03) offline & live workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .interference_gym import generate_v43_sealed_pack
from .phase0_audit import complete_original_vs_archived_v4_comparison, reconcile_v4_02_paired_statistics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagoblin.goblinbench_v4_03")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate fresh sealed GB-V4-03 interference & mixed-mode pack.")
    p_gen.add_argument("--out", type=Path, required=True)
    p_gen.add_argument("--seed", type=int, default=20261243)
    p_gen.add_argument("--repo-root", type=Path, default=None)

    p_rec = sub.add_parser("reconcile-v4-02", help="Reconcile V4-02 statistical units and V4 original vs archived.")
    p_rec.add_argument("--repo-root", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        manifest = generate_v43_sealed_pack(args.out, seed=args.seed, repo_root=args.repo_root)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.cmd == "reconcile-v4-02":
        out = {
            "v4_02_reconciliation": reconcile_v4_02_paired_statistics(
                args.repo_root / "reports/goblinbench_v4_02/receipts/v4_02_ood_rows.json"
            ),
            "v4_orig_vs_archived": complete_original_vs_archived_v4_comparison(args.repo_root),
        }
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
