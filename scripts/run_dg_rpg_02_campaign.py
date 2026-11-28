"""CLI runner for DG-RPG-02 — The Goblin's Scientific Crisis (GoblinWorld II)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagoblin.training_gym.dg_rpg_02.campaign import run_dg_rpg_02_campaign


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("."))
    p.add_argument("--run-dir", type=Path, default=Path("runs/dg_rpg_02_live"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/dg_rpg_02"))
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()

    res = run_dg_rpg_02_campaign(
        repo_root=args.repo_root.resolve(),
        run_dir=args.run_dir,
        reports_dir=args.reports_dir,
        preflight_only=args.preflight_only,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
