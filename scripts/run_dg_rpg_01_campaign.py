"""CLI runner for DG-RPG-01 — GoblinWorld Fable 5.2 Research Campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_rpg_01.campaign import run_dg_rpg_01_campaign


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("."))
    p.add_argument("--checkouts", type=Path, required=True)
    p.add_argument("--ledger", type=Path, default=Path("runs/dg_cotp_02_live/budget_ledger.json"))
    p.add_argument("--run-dir", type=Path, default=Path("runs/dg_rpg_01_live"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/dg_rpg_01"))
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--no-wave4", action="store_true")
    args = p.parse_args()

    raw_checkouts = srs.read(args.checkouts)
    checkouts = {k: Path(v) for k, v in raw_checkouts.items()}
    res = run_dg_rpg_01_campaign(
        repo_root=args.repo_root.resolve(),
        checkouts=checkouts,
        ledger_path=args.ledger,
        run_dir=args.run_dir,
        reports_dir=args.reports_dir,
        preflight_only=args.preflight_only,
        enable_wave4=not args.no_wave4,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
