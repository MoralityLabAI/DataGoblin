"""Generate independently verified research decisions and qualification receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import corpus


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate")
    g.add_argument("--out",type=Path,required=True)
    g.add_argument("--count",type=int,default=256)
    g.add_argument("--eval-count",type=int,default=64)
    g.add_argument("--seed",type=int,default=20261209)
    g.add_argument("--tokenizer",type=Path)
    g.add_argument("--target-train-tokens",type=int)
    a=p.parse_args()
    manifest=corpus(a.out,count=a.count,eval_count=a.eval_count,seed=a.seed,
                    tokenizer_path=a.tokenizer,target_train_tokens=a.target_train_tokens)
    print(json.dumps(manifest,indent=2,sort_keys=True))
    if manifest.get("target_met") is False:
        raise SystemExit("token target not met within registered row cap")


if __name__=="__main__":
    main()
