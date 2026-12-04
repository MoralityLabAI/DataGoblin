"""Decode the exact UTF-8 receipt archive without executing or extracting arbitrary files."""
import argparse,base64,gzip,json
from pathlib import Path
FILES={'results.json','plasticity.json','plasticity_balanced.json','run01/results.json','run02/results.json','run.log','run02.log','plasticity.log','balanced.log','audit.json','full_audit.json','balanced_export.json','smoke/receipt.json'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,default=Path(__file__).with_name('receipts.json.gz.b64'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();obj=json.loads(gzip.decompress(base64.b64decode(a.archive.read_bytes())));assert set(obj)==FILES;a.out.mkdir(parents=True,exist_ok=False)
    for k,v in obj.items():
        dst=a.out/k;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(v.encode())
