"""Execute and resume the audited, public creative-induction pipeline."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--profile", choices=("smoke", "development"), default="smoke")
    parser.add_argument("--teacher", choices=("none", "inky"), default="none")
    args = parser.parse_args()
    output, tokenizer = args.out.resolve(), args.tokenizer.resolve()
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}

    def run(*argv):
        subprocess.run([sys.executable, *map(str, argv)], cwd=ROOT, env=env, check=True)

    run("-m", "datagoblin.creative_induction.run", "--campaign", "all", "--profile", args.profile,
        "--teacher", args.teacher, "--verify", "--emit-distillation", "--out", output, "--tokenizer", tokenizer)
    legacy = output / "ci12-legacy-train"
    audited = output / "ci12-audited-train"
    if not (audited / "manifest.json").exists():
        run(ROOT / "research/creative_induction_tail/export_train.py", output / "ci12-followup/train.jsonl", legacy)
        run(HERE / "audit_ci12_intake.py", "--initial", output / "ci12-initial", "--followup", output / "ci12-followup",
            "--legacy-export", legacy, "--tokenizer", tokenizer, "--out", audited)
    run(HERE / "recurrence.py", "--run", output, "--out", output / "recurrence.json")
    run(HERE / "transfer.py", "--source", output, "--out", output / "transfer.json")


if __name__ == "__main__":
    main()
