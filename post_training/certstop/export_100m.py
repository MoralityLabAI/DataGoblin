#!/usr/bin/env python3
"""Read-only, hash-pinned Stage-100M training-shard to native FP32 exporter."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

PIN = '722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301'
REPO = 'AlephFunk/aleph-10b-stage-100m-checkpoints'
PREFIX = 'runs/stage_100m_tpu_v5e1/group_0383_bd4563db4b30'
TOKENIZER = '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def shapes(d=2048, vocab=49152, heads=16, kv=4, core_ff=8960):
    out = {'embed.weight': [vocab, d], 'norm.weight': [d]}
    for i in range(14):
        ff = core_ff if 1 <= i <= 10 else 4*d
        for name, shape in {'n1.weight':[d], 'n2.weight':[d], 'q.weight':[d,d],
                            'kp.weight':[kv*(d//heads),d], 'v.weight':[kv*(d//heads),d],
                            'o.weight':[d,d], 'up.weight':[ff,d], 'gate.weight':[ff,d],
                            'down.weight':[d,ff]}.items():
            out[f'blocks.{i}.{name}'] = shape
    return out


def manifest(path, expected, geometry):
    require(sha(path)==expected, 'manifest hash mismatch')
    m=json.loads(Path(path).read_bytes())
    require(m['schema']=='aleph.direct-a.continuation.v1' and m['step']==383 and m['absolute_positions']==100_000_000, 'wrong checkpoint')
    require(m['identity']['tokenizer']==TOKENIZER, 'tokenizer mismatch')
    rows=m['parameters']; require(len(rows)==len(geometry), 'parameter count')
    seen=set(); names=set()
    for row in rows:
        name=row['name']; file=row['file']; digest=row['sha256']
        require(name in geometry and name not in names and row['shape']==geometry[name], 'parameter identity/shape')
        require(re.fullmatch(r'p[0-9]{4}\.pt',file) and file not in seen, 'unsafe/duplicate shard filename')
        require(re.fullmatch(r'[a-f0-9]{64}',digest), 'shard digest')
        seen.add(file); names.add(name)
    return rows


def export(manifest_path, expected, source, out, geometry):
    import torch
    require(os.sys.byteorder=='little', 'little-endian host required')
    rows=manifest(manifest_path,expected,geometry)
    out=Path(out); require(not out.exists(),'output exists')
    receipt=out.with_suffix(out.suffix+'.receipt.json'); require(not receipt.exists(),'receipt exists')
    header={}; offset=0
    for r in rows:
        n=4*math.prod(r['shape']); header[r['name']]={'dtype':'F32','shape':r['shape'],'data_offsets':[offset,offset+n]}; offset+=n
    raw=json.dumps(header,separators=(',',':')).encode(); raw+=b' '*((-len(raw))%8)
    require(shutil.disk_usage(out.parent).free >= offset+len(raw)+8+(64<<20),'insufficient output disk space')
    # Stage in destination directory; no visible partial output or replacement.
    fd,tmp=tempfile.mkstemp(prefix=out.name+'.',suffix='.partial',dir=out.parent)
    tmp=Path(tmp)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(struct.pack('<Q',len(raw))); f.write(raw)
            for r in rows:
                path=Path(source(r['file']))
                require(sha(path)==r['sha256'],'shard hash mismatch: '+r['file'])
                blob=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                w=blob['weight']; require(w.dtype==torch.float32 and list(w.shape)==r['shape'] and w.device.type=='cpu','weight dtype/shape')
                # Chunk finiteness checks to bound temporary memory.
                flat=w.contiguous().view(-1)
                for chunk in flat.split(1<<20):
                    require(bool(torch.isfinite(chunk).all()),'nonfinite weight')
                    f.write(memoryview(chunk.numpy()).cast('B'))
                del chunk,flat,w,blob
            f.flush(); os.fsync(f.fileno())
        require(tmp.stat().st_size==offset+len(raw)+8,'byte count mismatch')
        data={'schema':'dg-certstop-100m-native-export-v1','manifest_sha256':expected,'step':383,'positions':100_000_000,'parameters':offset//4,'tensor_count':len(rows),'weight_bytes':offset,'file_bytes':tmp.stat().st_size,'sha256':sha(tmp),'optimizer_state_loaded_for_training':False,'optimizer_moments_exported':False,'state_pt_deserialized':False,'inference_only':True}
        # Link refuses overwrite even if another writer raced the initial check.
        os.link(tmp,out)
        with receipt.open('x') as f:json.dump(data,f,indent=2);f.write('\n')
        return data
    finally:
        tmp.unlink(missing_ok=True)


def self_test():
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    g=shapes(d=8,vocab=17,heads=2,kv=1,core_ff=24)
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp); rows=[]; weights={}
        for i,(name,shape) in enumerate(g.items()):
            w=torch.arange(math.prod(shape),dtype=torch.float32).reshape(shape)+i; weights[name]=w
            f=p/f'p{i:04d}.pt';torch.save({'weight':w,'m':torch.zeros_like(w),'v':torch.ones_like(w)},f)
            rows.append({'name':name,'shape':shape,'file':f.name,'sha256':sha(f)})
        m={'schema':'aleph.direct-a.continuation.v1','step':383,'absolute_positions':100_000_000,'identity':{'tokenizer':TOKENIZER},'parameters':rows}
        mp=p/'manifest.json';mp.write_text(json.dumps(m));pin=sha(mp);out=p/'native.safetensors'
        data=export(mp,pin,lambda n:p/n,out,g);actual=load_file(out)
        require(actual.keys()==weights.keys() and all(torch.equal(actual[k],v) for k,v in weights.items()),'roundtrip')
        rejects=0
        def reject(fn):
            nonlocal rejects
            try:fn()
            except (ValueError,FileExistsError):rejects+=1;return
            raise AssertionError('negative control accepted')
        reject(lambda:export(mp,'0'*64,lambda n:p/n,p/'bad.safetensors',g))
        reject(lambda:export(mp,pin,lambda n:p/n,out,g))
        first=p/rows[0]['file'];first.write_bytes(first.read_bytes()+b'corrupt')
        reject(lambda:export(mp,pin,lambda n:p/n,p/'bad.safetensors',g))
        require(not (p/'bad.safetensors').exists() and not list(p.glob('*.partial')),'partial output leak')
        rows[0]['file']='../escape.pt';mp.write_text(json.dumps(m))
        reject(lambda:export(mp,sha(mp),lambda n:p/n,p/'bad.safetensors',g))
        rows[0]['file']='p0000.pt';rows[0]['shape']=[1];mp.write_text(json.dumps(m))
        reject(lambda:export(mp,sha(mp),lambda n:p/n,p/'bad.safetensors',g))
        return {'schema':'dg-certstop-export-fixture-v1','fixture_only':True,'tensor_roundtrips':len(g),'weight_values':data['parameters'],'negative_controls':rejects,'full_geometry_parameters':sum(map(math.prod,shapes().values()))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--checkpoint-dir',type=Path);p.add_argument('--hf-revision');p.add_argument('--out',type=Path);a=p.parse_args()
    if a.self_test: print(json.dumps(self_test(),indent=2));return
    require(a.out is not None and (a.checkpoint_dir is not None) != (a.hf_revision is not None),'choose local checkpoint or exact HF revision, and output')
    g=shapes();require(sum(map(math.prod,g.values()))==999_352_320,'full geometry mismatch')
    if a.checkpoint_dir:
        source=lambda n:a.checkpoint_dir/n
    else:
        from huggingface_hub import hf_hub_download
        require(re.fullmatch(r'[0-9a-f]{40}',a.hf_revision),'require immutable HF commit')
        source=lambda n:hf_hub_download(repo_id=REPO,filename=PREFIX+'/'+n,revision=a.hf_revision,token=True)
    print(json.dumps(export(source('manifest.json'),PIN,source,a.out,g),indent=2))


if __name__=='__main__':main()
