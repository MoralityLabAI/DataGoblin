#!/usr/bin/env python3
"""Pinned local Git screening, metadata only. Never admits or exports training text."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import subprocess
import unicodedata
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent.parent
MAX_BYTES = 1_000_000
HEX = re.compile(r'^[0-9a-f]{40}$')
NOTICE = re.compile(r'^(?:licen[cs]e|copying|notice|copyright|authors)(?:[._-].*)?$', re.I)
BLOCK = re.compile(
    r'(^|/)(?:raw|upstream|vendor|vendored|third[-_]?party|external|node_modules|checkpoints?|'
    r'secrets?|credentials?|transcripts?|logs?|exports?|test[-_]?data|heldout|holdout|sealed|'
    r'answers?|fixtures?|prompts?|training_data|datasets?|private)(/|$)|(^|/)(?:AGENTS|CLAUDE|'
    r'GEMINI)\.md$',
    re.I,
)
SECRET = re.compile(
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-(?:proj-|ant-)?|ghp_|github_pat_|hf_|xox[baprs]-|'
    r'AKIA|AIza)[A-Za-z0-9_-]{16,}|\b(?:api[_-]?key|access[_-]?token|'
    r'password)\s*[:=]\s*[\'\"][^\'\"\n]{8,}[\'\"]',
    re.I,
)
PII = re.compile(
    r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|[A-Za-z]:[\\/]Users[\\/]|/(?:home|Users)/[^/\s]+/|'
    r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
)
HOLD = re.compile(
    r'\b(?:all rights reserved|proprietary|confidential|private dataset|train[- ]ineligible|'
    r'training (?:ineligible|excluded)|never train|do not train|not for training|answer key|'
    r'hidden test (?:items|questions|answers))\b',
    re.I,
)
SCOPE = re.compile(r'\b(?:sealed|holdout|held.out|protected|benchmark|test set|confirmation)\b', re.I)
SIGNALS = re.compile(
    r'\b(?:preregister\w*|ablation|baseline|calibrat\w*|replicat\w*|counterexample|falsif\w*|'
    r'identifiab\w*|theorem|information budget|certificate|uncertainty|negative result|'
    r'claim boundary)\b',
    re.I,
)

def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def blob(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def git(folder, *args):
    return subprocess.run(
        ['git', '--no-replace-objects', '--literal-pathspecs', '-C', str(folder), *args],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=45,
    ).stdout

def origin(value):
    value = value.strip().rstrip('/')
    if value.endswith('.git'):
        value = value[:-4]
    for prefix in ('https://github.com/','git@github.com:','ssh://git@github.com/'):
        if value.startswith(prefix):
            return value[len(prefix):].casefold()
    return ''

def valid_path(path):
    return (
        bool(path) and not path.startswith(('/', '-'))
        and not any(c in path for c in '\\\r\n\0:')
        and all(x not in ('', '.', '..') for x in path.split('/'))
        and PurePosixPath(path).suffix.lower() in {'.md', '.rst', '.txt', '.tex'}
        and not BLOCK.search(path)
    )

def tree(folder, commit):
    output = {}
    for part in git(folder,'ls-tree','-r','-z',commit).split(b'\0'):
        if not part:
            continue
        header,path = part.split(b'\t',1)
        mode,typ,oid = header.decode('ascii').split()
        output[path.decode('utf-8','surrogateescape')] = (mode,typ,oid)
    return output

def inspect_content(raw, license_id):
    if b'\0' in raw or raw.startswith(b'version https://git-lfs.github.com/spec/'):
        return 'binary_or_lfs_hold', None
    try:
        text = raw.decode('utf-8','strict')
    except UnicodeError:
        return 'utf8_hold', None
    for pattern,status in ((SECRET,'secret_pattern_hold'),(PII,'pii_pattern_hold'),(HOLD,'rights_or_exclusion_hold')):
        if pattern.search(text):
            return status,None
    spdx = re.findall(r'(?im)SPDX-License-Identifier:\s*([^\r\n]+)',text)
    if any(x.strip().rstrip('*/ ').strip()!=license_id for x in spdx):
        return 'inline_license_hold',None
    clean = norm(text)
    if not clean:
        return 'empty_hold',None
    return 'verified_review_required', {
        'raw_sha256': sha(raw), 'normalized_sha256': sha(clean.encode()), 'characters': len(text),
        'protected_scope_terms': bool(SCOPE.search(text)),
        'research_signals': sorted(set(x.casefold() for x in SIGNALS.findall(text))),
    }

def screen(row, root, allow, cache, seen):
    repo,commit,path,oid = (row[k] for k in ('repository','source_commit','path','blob_sha'))
    out = {k:row[k] for k in ('repository','source_commit','path','blob_sha','bytes')}
    out['training_admission']=False
    def done(status):
        return dict(out,status=status)
    if repo not in allow:
        return done('source_rights_hold')
    if not HEX.fullmatch(commit) or not HEX.fullmatch(oid) or not valid_path(path):
        return done('path_or_ref_hold')
    if not 0 < row['bytes'] <= MAX_BYTES:
        return done('size_hold')
    folder = root / repo.split('/')[-1]
    try:
        key=(repo,commit)
        if key not in cache:
            if origin(git(folder,'config','--get','remote.origin.url').decode()) != repo.casefold():
                return done('origin_mismatch')
            cache[key]=tree(folder,commit)
        entries=cache[key]
        license_id,license_blob=allow[repo]
        if entries.get('LICENSE') not in (('100644','blob',license_blob),('100755','blob',license_blob)):
            return done('root_license_mismatch')
        notices = [
            n for n in entries if NOTICE.fullmatch(PurePosixPath(n).name) and n != 'LICENSE'
            and (str(PurePosixPath(n).parent) == '.' or path.startswith(str(PurePosixPath(n).parent) + '/'))
        ]
        if notices:
            out['additional_notice_paths']=sorted(notices)
            return done('additional_notice_hold')
        if entries.get(path) not in (('100644','blob',oid),('100755','blob',oid)):
            return done('pinned_mode_or_blob_mismatch')
        if int(git(folder,'cat-file','-s',oid))!=row['bytes']:
            return done('size_mismatch')
        raw=git(folder,'cat-file','blob',oid)
        if len(raw)!=row['bytes'] or blob(raw)!=oid:
            return done('content_hash_mismatch')
    except (OSError, ValueError, subprocess.SubprocessError):
        return done('missing_clone_ref_or_read_failure')
    out['source_verified']=True
    status,fields=inspect_content(raw,license_id)
    if fields:
        out.update(fields)
        fp=fields['normalized_sha256']
        if fp in seen:
            out['duplicate_of']=seen[fp]
            status='normalized_duplicate_hold'
        else:
            seen[fp]=oid
    return done(status)

def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def run(root, manifest, out):
    m=json.loads(manifest.read_text(encoding='utf-8'))
    allow = {
        x['repository']: (x['root_license'], x['root_license_blob']) for x in m['inventory']
        if x.get('source_disposition') == 'permissive_root_file_review_required'
        and x.get('root_license') in {'MIT', 'Apache-2.0'} and HEX.fullmatch(x.get('root_license_blob', ''))
    }
    cache,seen,counts={},{},collections.Counter()
    with out.open('x',encoding='utf-8',newline='\n') as f:
        for shard in m['candidate_queues']:
            target=(manifest.parent/shard).resolve()
            if manifest.parent.resolve() not in target.parents:
                raise ValueError('queue escapes manifest directory')
            for row in rows(target):
                result=screen(row,root,allow,cache,seen)
                counts[result['status']]+=1
                f.write(json.dumps(result,ensure_ascii=True)+'\n')
    return dict(counts)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=HERE/'manifest.json')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.root,a.manifest,a.out),sort_keys=True))

if __name__=='__main__':
    main()
