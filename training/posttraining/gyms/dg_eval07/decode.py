"""DG-EVAL-07 fixed-input confirmation under an operator-provided GPU lease and process RAM cap."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval02"))
from infer import PINS, candidate
from sources import checked, load, save

from datagoblin.hillclimb.name_eval import inputs
from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.work_eval import PANEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "snapshot", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if not os.getenv("VRAMORAMA_LEASE") or os.getenv("HF_HUB_OFFLINE") != "1":
        raise SystemExit("requires offline operator RAM cap and GPU lease")
    panel = load(args.panel)
    check(sha(panel) == PANEL and not args.output.exists(), "locked panel or destination")
    prompts = list(inputs(panel).items())
    check(len(prompts) <= 480, "call budget")
    for name, digest in PINS.items():
        checked(args.snapshot / name, digest)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_per_process_memory_fraction(0.30)
    tok = AutoTokenizer.from_pretrained(
        args.snapshot, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    lm = (
        AutoModelForCausalLM.from_pretrained(
            args.snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
        )
        .eval()
        .to("cuda")
    )
    answers = {}
    with torch.inference_mode():
        for i in range(0, len(prompts), 12):
            batch = prompts[i : i + 12]
            cases = [case for key, case in batch]
            outputs = candidate((tok, lm), cases, "qwen")
            for (key, _), out in zip(batch, outputs, strict=True):
                answers[key] = out
            print(len(answers), "/", len(prompts), flush=True)
    save(args.output, answers)
    print(sha(answers))


if __name__ == "__main__":
    main()
