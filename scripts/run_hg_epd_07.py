"""Run the CPU-only EPD-07 experiment, exact audit or split-safe corpus export."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datagoblin.training_gym.hg_epd_01 import canonical, digest
from datagoblin.training_gym.hg_epd_07 import ALL_ACTIONS, CONSULT_ONLY, Config, FAMILIES, dataset
from datagoblin.training_gym.hg_epd_07_campaign import continuation_audit, run
from datagoblin.training_gym.hg_epd_07_model import ARMS


def export(out, split, count, seed, tokenizer_path=None):
    out.mkdir(parents=True,exist_ok=False)
    rows=dataset(split,count,seed)
    tokenizer=None
    tokenizer_sha=None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer
        tokenizer_sha=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        tokenizer=Tokenizer.from_file(str(tokenizer_path))
    totals={"public_tokens":0,"gold_tokens":0}
    paths={"public":out/"public.jsonl","gold":out/"gold.jsonl"}
    with paths["public"].open("x",encoding="utf-8") as p, paths["gold"].open("x",encoding="utf-8") as g:
        for public,gold in rows:
            if public["id"]!=gold["id"]:
                raise AssertionError("root join mismatch")
            a=canonical(public)+"\n";b=canonical(gold)+"\n"
            p.write(a);g.write(b)
            if tokenizer is not None:
                totals["public_tokens"]+=len(tokenizer.encode(a,add_special_tokens=False).ids)
                totals["gold_tokens"]+=len(tokenizer.encode(b,add_special_tokens=False).ids)
    manifest={"schema":"dg.hg_epd07.corpus.v1","split":split,"seed":seed,
              "roots":len(rows),"root_sha256":digest(sorted(p["id"] for p,_ in rows)),
              "files":{k:{"name":v.name,"sha256":hashlib.sha256(v.read_bytes()).hexdigest(),
                          "bytes":v.stat().st_size} for k,v in paths.items()},
              "tokenizer_sha256":tokenizer_sha,"tokens":totals if tokenizer is not None else None,
              "teacher_data_included":False,"training_admission":"pending_independent_audit",
              "gold_role":"evaluator_and_independently_verified_supervision; never actor context",
              "scope":"generated distinct seed roots; structural equivalence audit still required"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    fit=sub.add_parser("train")
    fit.add_argument("--out",type=Path,required=True)
    fit.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=list(ARMS))
    fit.add_argument("--seeds",nargs="+",type=int,default=[137,163])
    fit.add_argument("--steps",type=int,default=200)
    fit.add_argument("--batch-size",type=int,default=16)
    fit.add_argument("--count",type=int,default=32)
    fit.add_argument("--eval-count",type=int,default=16)
    fit.add_argument("--policy-count",type=int,default=12)
    fit.add_argument("--width",type=int,default=32)
    fit.add_argument("--data-seed",type=int,default=20261207)
    fit.add_argument("--policy-seed",type=int,default=20261208)
    fit.add_argument("--wall-seconds",type=int,default=1800)
    audit=sub.add_parser("audit")
    audit.add_argument("--out",type=Path,required=True)
    gen=sub.add_parser("generate")
    gen.add_argument("--out",type=Path,required=True)
    gen.add_argument("--split",choices=("train","dev","ood"),required=True)
    gen.add_argument("--count",type=int,default=32)
    gen.add_argument("--seed",type=int,default=20261207)
    gen.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    if args.command=="train":
        kw=vars(args).copy();kw.pop("command")
        result=run(**kw)
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","baselines")},indent=2))
    elif args.command=="audit":
        result={}
        for family in FAMILIES:
            result[family]={}
            for name,actions in (("consult_only",CONSULT_ONLY),("full_actions",ALL_ACTIONS)):
                c=Config(family,horizon=2,allowed_actions=actions)
                result[family][name]=continuation_audit(c)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x",encoding="utf-8") as h:
            json.dump(result,h,indent=2,sort_keys=True)
        print(args.out)
    else:
        print(json.dumps(export(args.out,args.split,args.count,args.seed,args.tokenizer),indent=2))


if __name__=="__main__":
    main()
