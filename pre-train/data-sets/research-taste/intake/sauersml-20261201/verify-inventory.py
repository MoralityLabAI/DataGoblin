#!/usr/bin/env python3
"""Verify canonical SauersML inventory metadata; optionally hydrate pinned Git blobs."""
import argparse, hashlib, json, re, subprocess, sys, tempfile
from collections import defaultdict
from pathlib import Path

HEX = re.compile(r"[0-9a-f]{40}\Z")

def verify(directory):
    index = json.loads((directory / 'index.json').read_text(encoding='utf-8'))
    if index['status'] != 'complete_for_selected_scope_metadata_only':
        raise ValueError('inventory is incomplete')
    rows, seen, seen_paths, seen_shards = [], set(), set(), set()
    for shard in index['shards']:
        name = shard['path']
        if Path(name).name != name or name in seen_shards:
            raise ValueError('invalid or repeated shard path')
        seen_shards.add(name)
        count = volume = 0
        with (directory / name).open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if name.startswith('expansion-'):
                    row = [index['expansion_repo'], index['expansion_source_ref'], *row]
                repo, ref, path, sha, size = row
                if not (isinstance(repo,str) and repo.count('/') == 1 and HEX.fullmatch(ref) and HEX.fullmatch(sha) and isinstance(path,str) and path and not path.startswith('/') and '..' not in path.split('/') and type(size) is int and size >= 0):
                    raise ValueError('bad row: '+name)
                key = (repo, ref, path)
                if sha in seen or key in seen_paths:
                    raise ValueError('duplicate blob or path: '+name)
                seen.add(sha); seen_paths.add(key); rows.append(row)
                count += 1; volume += size
        if count != shard['rows'] or ('source_bytes' in shard and volume != shard['source_bytes']):
            raise ValueError('shard count or size mismatch: '+name)
    volume = sum(r[4] for r in rows)
    if len(rows) != index['materialized_rows'] or volume != index['materialized_source_bytes'] or len(rows) != index['expected_unique_total_from_reconciliation'] or volume != index['expected_source_bytes'] or len(seen_shards) != index['shard_count']:
        raise ValueError('global inventory totals mismatch')
    return rows, {'status':'PASS','documents':len(rows),'source_bytes':volume,'shards':len(seen_shards),'unique_blob_sha1':len(seen),'released_training_positions':0}

def hydrate(rows, repo_map, out, tokenizer_path=None):
    tok = None
    if tokenizer_path:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_path))
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[:2])].append(row)
    counts = defaultdict(int); token_total = 0
    with out.open('x', encoding='utf-8') as f:
        def emit(row,status,**extra):
            counts[status]+=1
            f.write(json.dumps(dict(zip(('repo','ref','path','sha','source_bytes'),row))|{'status':status,'training_positions':0}|extra,ensure_ascii=False)+'\n')
        for (repo,ref),items in groups.items():
            if repo not in repo_map:
                for row in items: emit(row,'missing_local_repo')
                continue
            cmd=['git','-C',repo_map[repo]]
            try:
                tree=subprocess.check_output(cmd+['ls-tree','-r','-l','-z',ref],stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                for row in items: emit(row,'missing_pinned_commit')
                continue
            paths={}
            for record in tree.split(b'\0'):
                if not record: continue
                meta,path=record.split(b'\t',1); fields=meta.split()
                if fields[1]==b'blob' and fields[0] in (b'100644',b'100755'):
                    paths[path.decode('utf-8','surrogateescape')]=(fields[2].decode(),int(fields[3]))
            with subprocess.Popen(cmd+['cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
                for row in items:
                    _,_,path,sha,size=row
                    if paths.get(path)!=(sha,size):
                        emit(row,'path_blob_mismatch'); continue
                    child.stdin.write((sha+'\n').encode());child.stdin.flush()
                    header=child.stdout.readline().split()
                    if header!=[sha.encode(),b'blob',str(size).encode()]: raise ValueError('invalid Git batch header')
                    raw=child.stdout.read(size)
                    if child.stdout.read(1)!=b'\n' or len(raw)!=size: raise ValueError('invalid Git batch framing')
                    if hashlib.sha1(f'blob {size}\0'.encode()+raw).hexdigest()!=sha: raise ValueError('blob SHA mismatch')
                    try: text=raw.decode('utf-8','strict')
                    except UnicodeDecodeError: emit(row,'invalid_utf8');continue
                    if '\0' in text or text.startswith('version https://git-lfs.github.com/spec/v1'):
                        emit(row,'binary_or_lfs');continue
                    # Whole-document token count, no special tokens; not a packed training count.
                    n=len(tok.encode(text,add_special_tokens=False).ids) if tok else None
                    if n is not None: token_total+=n
                    emit(row,'verified_source_held',raw_sha256=hashlib.sha256(raw).hexdigest(),document_tokens=n)
                child.stdin.close()
                if child.wait()!=0: raise ValueError('git cat-file failed')
    return {'statuses':dict(counts),'verified_document_tokens':token_total if tok else None,'tokenizer_sha256':hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest() if tok else None,'released_training_positions':0}

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--repo-map',type=Path);p.add_argument('--receipt',type=Path);p.add_argument('--tokenizer',type=Path);a=p.parse_args()
    rows,s=verify(a.directory)
    if a.repo_map:
        if not a.receipt:p.error('--receipt is required with --repo-map')
        s['hydration']=hydrate(rows,json.loads(a.repo_map.read_text()),a.receipt,a.tokenizer)
    elif a.tokenizer or a.receipt:p.error('hydration requires --repo-map')
    print(json.dumps(s,indent=2))
if __name__=='__main__': main()
