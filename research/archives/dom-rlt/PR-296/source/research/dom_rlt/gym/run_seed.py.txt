"""Shard frozen studies by seed; record each independent output directory."""
import argparse,importlib
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',choices=['gym','plasticity','plasticity_balanced'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--prior04',type=Path,required=True);p.add_argument('--prior05',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--suites',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();m=importlib.import_module(a.study);assert a.seed in m.SEEDS;m.SEEDS=(a.seed,);m.main(a)
