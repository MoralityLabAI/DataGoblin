import importlib.util
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

spec=importlib.util.spec_from_file_location('bulk', Path(__file__).with_name('bulk_screen.py'))
bulk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bulk)

def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.DEVNULL).decode().strip()

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    folder=root/'BPD'
    folder.mkdir()
    git(folder,'init')
    git(folder,'config','user.name','Fixture')
    git(folder,'config','user.email','fixture@example.invalid')
    git(folder,'remote','add','origin','https://github.com/MoralityLabAI/BPD.git')
    texts = {
        'LICENSE':'synthetic license receipt\n',
        'good.md':'A calibrated baseline was evaluated.\n',
        'duplicate.md':'A CALIBRATED BASELINE WAS EVALUATED.\n',
        'nested/NOTICE':'additional terms\n',
        'nested/report.md':'A theorem was tested.\n',
        'sensitive.md':'api_key = "fixture_test_value_12345"\n',
        'pii.md':'Contact example@example.invalid.\n',
        'exclude.md':'Do not train on this document.\n',
        'spdx.md':'SPDX-License-Identifier: GPL-3.0\n',
        'scope.md':'A sealed confirmation remains separate.\n',
        'binary.md':'binary\0payload',
        'lfs.md':'version https://git-lfs.github.com/spec/v1\n',
        'empty.md':'  \n',
        'raw/session.md':'A calibrated baseline.\n',
    }
    for p,s in texts.items():
        f=folder/p
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(s.encode())
    git(folder,'add','.')
    git(folder,'commit','-m','fixture')
    commit=git(folder,'rev-parse','HEAD')
    license_blob=git(folder,'rev-parse',commit+':LICENSE')
    repo='MoralityLabAI/BPD'
    allow={repo:('MIT',license_blob)}
    cache={}
    seen={}
    def row(p):
        return {
            'repository': repo, 'source_commit': commit, 'path': p,
            'blob_sha': git(folder, 'rev-parse', commit + ':' + p),
            'bytes': len((folder / p).read_bytes()),
        }
    cases = [
        ('good.md','verified_review_required'),
        ('duplicate.md','normalized_duplicate_hold'),
        ('nested/report.md','additional_notice_hold'),
        ('sensitive.md','secret_pattern_hold'),
        ('pii.md','pii_pattern_hold'),
        ('exclude.md','rights_or_exclusion_hold'),
        ('spdx.md','inline_license_hold'),
        ('scope.md','verified_review_required'),
        ('binary.md','binary_or_lfs_hold'),
        ('lfs.md','binary_or_lfs_hold'),
        ('empty.md','empty_hold'),
        ('raw/session.md','path_or_ref_hold'),
    ]
    for p,expected in cases:
        actual=bulk.screen(row(p),root,allow,cache,seen)
        assert actual['status']==expected,(p,actual,expected)
        assert actual['training_admission'] is False
        if p == 'scope.md':
            assert actual['protected_scope_terms'] is True
    more = [
        (dict(row('good.md'),blob_sha='a'*40),allow,'pinned_mode_or_blob_mismatch'),
        (dict(row('good.md'),bytes=1),allow,'size_mismatch'),
        (row('good.md'),{repo:('MIT','a'*40)},'root_license_mismatch'),
        (dict(row('good.md'),repository='MoralityLabAI/Unknown'),allow,'source_rights_hold'),
        (dict(row('good.md'),source_commit='HEAD'),allow,'path_or_ref_hold'),
    ]
    for r,a,e in more:
        result=bulk.screen(r,root,a,cache,seen)
        assert result['status']==e,(result,e)
        assert result['training_admission'] is False
    manifest = root / 'manifest.json'
    queue = root / 'queue.jsonl'
    queue.write_text('\n'.join(json.dumps(row(p)) for p, e in cases) + '\n')
    manifest.write_text(json.dumps({
        'inventory': [{
            'repository': repo, 'root_license': 'MIT', 'root_license_blob': license_blob,
            'source_disposition': 'permissive_root_file_review_required',
        }],
        'candidate_queues': ['queue.jsonl'],
    }))
    out = root / 'receipt.jsonl'
    counts = bulk.run(root, manifest, out)
    assert counts == dict(Counter(e for p, e in cases))
    assert len(out.read_text().splitlines()) == len(cases)
    try:
        bulk.run(root, manifest, out)
    except FileExistsError:
        pass
    else:
        raise AssertionError('overwrote existing receipt')
    print(json.dumps({
        'fixture_cases': len(cases) + len(more),
        'end_to_end_rows': len(cases),
        'exclusive_output_check': 'pass',
        'status_counts': counts,
        'training_admission': False,
        'runner_git_blob': git(folder, 'hash-object', str(Path(bulk.__file__))),
    }, indent=2))
