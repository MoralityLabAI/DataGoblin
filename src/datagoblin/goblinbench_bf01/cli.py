"""CLI entrypoint for GB-BF-01: GoblinBench Budget Frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import SCHEMA, implementation_digest
from .corpus import generate_independent_corpus
from .evaluator import compute_exact_skill_factory_oracle


def main() -> int:
    parser = argparse.ArgumentParser(description="GB-BF-01: GoblinBench Budget Frontier CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("digest", help="Print GB-BF-01 implementation digest")

    gen = sub.add_parser("generate-corpus", help="Generate independently verified GB-BF-01 training corpus")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=2026112901)
    gen.add_argument("--per-family", type=int, default=40)

    ora = sub.add_parser("oracle", help="Compute exact full-menu Skill Factory oracle for a gym")
    ora.add_argument("--hybrid", type=Path, required=True)
    ora.add_argument("--gym", required=True)
    ora.add_argument("--role", default="development")
    ora.add_argument("--index", type=int, default=0)
    ora.add_argument("--work-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "digest":
        print(json.dumps({"schema": SCHEMA, "implementation_sha256": implementation_digest()}, indent=2))
        return 0
    if args.command == "generate-corpus":
        manifest = generate_independent_corpus(out_dir=args.out, seed=args.seed, per_family=args.per_family)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    if args.command == "oracle":
        res = compute_exact_skill_factory_oracle(
            hybrid=args.hybrid,
            gym=args.gym,
            role=args.role,
            index=args.index,
            work_dir=args.work_dir,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
