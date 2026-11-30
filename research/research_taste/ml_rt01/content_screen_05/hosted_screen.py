#!/usr/bin/env python3
"""Bounded public-source HTTP screening. Output metadata only; never admit training rows."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content_screen_04"))
import bulk_screen as gate

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
REPO = re.compile(r"^MoralityLabAI/[A-Za-z0-9_.-]+$")
ALLOW = {"BPD", "EvalMath", "percolation-interp", "Pixieology", "BlueBeam",
         "metta-storyworld", "trm_observability_harness", "TRMStoryworld", "AICourt"}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def download(url, limit):
    # Public HTTPS only, no credentials or redirects.
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.netloc not in {"api.github.com", "raw.githubusercontent.com"}:
        raise ValueError("unexpected host")
    opener = urllib.request.build_opener(NoRedirect())
    req = urllib.request.Request(url, headers={"User-Agent": "MLRT05-public-source-audit",
        "Accept": "application/vnd.github+json" if u.netloc == "api.github.com" else "text/plain"})
    for attempt in range(2):
        try:
            with opener.open(req, timeout=20) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("response size cap")
                return data
        except urllib.error.HTTPError as e:
            if attempt or e.code not in (500, 502, 503, 504):
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt:
                raise
    raise RuntimeError("unreachable")

def safe_repo(repo):
    return bool(REPO.fullmatch(repo)) and repo.split("/", 1)[1] in ALLOW

def raw_url(repo, commit, path):
    if not safe_repo(repo) or not gate.HEX.fullmatch(commit):
        raise ValueError("repository/ref outside allowlist")
    return RAW + "/" + repo + "/" + commit + "/" + urllib.parse.quote(path, safe="/")

def get_tree(repo, commit, read=download):
    if not safe_repo(repo) or not gate.HEX.fullmatch(commit):
        raise ValueError("repository/ref outside allowlist")
    data = json.loads(read(API + "/repos/" + repo + "/git/trees/" + commit + "?recursive=1", 16_000_000))
    if data.get("truncated") is not False or not isinstance(data.get("tree"), list):
        raise ValueError("incomplete tree")
    out = {}
    for e in data["tree"]:
        if e["path"] in out:
            raise ValueError("duplicate tree path")
        out[e["path"]] = (e["mode"], e["type"], e["sha"], e.get("size"))
    return out

def make_tree_receipt(key, license_blob, read=download):
    repo, commit = key
    entries = get_tree(repo, commit, read)
    lic = entries.get("LICENSE")
    if lic is None or lic[:3] not in (("100644","blob",license_blob),("100755","blob",license_blob)):
        return "root_license_mismatch", None
    raw = read(raw_url(repo, commit, "LICENSE"), 200_000)
    if gate.blob(raw) != license_blob:
        return "root_license_content_mismatch", None
    return "verified", entries

def check(row, allow, trees, read=download, encode=None):
    repo, commit, path, oid = (row[k] for k in ("repository","source_commit","path","blob_sha"))
    out = {k:row[k] for k in ("repository","source_commit","path","blob_sha","bytes")}
    out["training_admission"] = False
    def result(status): return dict(out, status=status)
    if repo not in allow or not safe_repo(repo):
        return result("source_rights_hold")
    if not gate.HEX.fullmatch(commit) or not gate.HEX.fullmatch(oid) or not gate.valid_path(path):
        return result("path_or_ref_hold")
    if type(row["bytes"]) is not int or not 0 < row["bytes"] <= gate.MAX_BYTES:
        return result("size_hold")
    state, entries = trees.get((repo,commit), ("missing_pinned_tree",None))
    if state != "verified":
        return result(state)
    notices = [n for n in entries if gate.NOTICE.fullmatch(PurePosixPath(n).name)
               and n != "LICENSE" and (str(PurePosixPath(n).parent) == "."
               or path.startswith(str(PurePosixPath(n).parent) + "/"))]
    if notices:
        out["additional_notice_paths"] = sorted(notices)
        return result("additional_notice_hold")
    entry = entries.get(path)
    if entry is None or entry[:3] not in (("100644","blob",oid),("100755","blob",oid)):
        return result("pinned_mode_or_blob_mismatch")
    if entry[3] != row["bytes"]:
        return result("size_mismatch")
    try:
        raw = read(raw_url(repo,commit,path),row["bytes"])
    except (OSError, ValueError, urllib.error.URLError):
        return result("source_read_failure")
    if len(raw) != row["bytes"] or gate.blob(raw) != oid:
        return result("content_hash_mismatch")
    out["source_verified"] = True
    status, fields = gate.inspect_content(raw,allow[repo][0])
    if fields:
        out.update(fields)
        if encode is not None:
            out["raw_review_tokens"] = len(encode(raw.decode("utf-8")))
    return result(status)

def load_manifest(manifest):
    m = json.loads(manifest.read_text(encoding="utf-8"))
    allow = {x["repository"]:(x["root_license"],x["root_license_blob"])
             for x in m["inventory"] if safe_repo(x["repository"])
             and x.get("source_disposition") == "permissive_root_file_review_required"
             and x.get("root_license") in {"MIT","Apache-2.0"}
             and gate.HEX.fullmatch(x.get("root_license_blob",""))}
    rows = []
    for shard in m["candidate_queues"]:
        p = (manifest.parent/shard).resolve()
        if manifest.parent.resolve() not in p.parents or p.suffix != ".jsonl":
            raise ValueError("unsafe queue path")
        rows.extend(gate.rows(p))
    if len(rows) != m["unique_candidate_documents"] or len({r["blob_sha"] for r in rows}) != len(rows):
        raise ValueError("queue count or identity mismatch")
    return m, allow, rows

def run(manifest, out, workers, encode=None):
    m,allow,rows = load_manifest(manifest)
    keys = sorted({(r["repository"],r["source_commit"]) for r in rows
                   if r["repository"] in allow and gate.HEX.fullmatch(r["source_commit"])})
    trees = {}
    for key in keys:
        try:
            trees[key] = make_tree_receipt(key,allow[key[0]][1])
        except (OSError, ValueError, KeyError, urllib.error.URLError):
            trees[key] = ("tree_read_failure",None)
    counts, seen = collections.Counter(), {}
    verified_bytes = verified = raw_tokens = 0
    tokens_by_status = collections.Counter()
    out.mkdir(parents=True,exist_ok=False)
    with (out/"receipts.jsonl").open("x",encoding="utf-8",newline="\n") as f:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(lambda x: check(x,allow,trees,encode=encode), rows):
                if r.get("source_verified"):
                    verified += 1
                    verified_bytes += r["bytes"]
                fp = r.get("normalized_sha256")
                if fp:
                    if fp in seen:
                        r["status"] = "normalized_duplicate_hold"
                        r["duplicate_of"] = seen[fp]
                    else:
                        seen[fp] = r["blob_sha"]
                        raw_tokens += r.get("raw_review_tokens",0)
                counts[r["status"]] += 1
                if "raw_review_tokens" in r:
                    tokens_by_status[r["status"]] += r["raw_review_tokens"]
                f.write(json.dumps(r,ensure_ascii=True)+"\n")
    summary = {"schema":"mlrt05-hosted-screen-v1","queue_records":len(rows),
               "permissive_queue_records":sum(r["repository"] in allow for r in rows),
               "tree_refs":len(keys),"tree_status_counts":dict(collections.Counter(v[0] for v in trees.values())),
               "source_verified":verified,"verified_source_bytes":verified_bytes,
               "status_counts":dict(counts),"raw_review_tokens_unique":raw_tokens if encode else None,
               "raw_tokens_by_status":dict(tokens_by_status) if encode else None,
               "training_approved_tokens":0,"training_admission":False,
               "token_scope": ("full raw UTF-8 source after metadata/content gates, no special tokens; "
                               "distinct normalized source only; not pruned or approved training text"),
               "limitations": ("public pinned source and conventional rights/PII/exclusion screen; "
                               "protected scope terms require review; no semantic, per-file authorship "
                               "or independent scientific admission")}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(summary,sort_keys=True))
    return summary

def self_test():
    repo, commit = "MoralityLabAI/BPD", "a"*40
    lic, data = b"fixture MIT notice\n", b"A registered baseline was evaluated.\n"
    license_oid, oid = gate.blob(lic), gate.blob(data)
    tree = {"truncated": False, "tree": [
            {"path": "LICENSE", "mode": "100644", "type": "blob", "sha": license_oid, "size": len(lic)},
            {"path":"study.md","mode":"100644","type":"blob","sha":oid,"size":len(data)}]}
    def read(url, cap):
        if "/git/trees/" in url:
            return json.dumps(tree).encode()
        if url.endswith("/LICENSE"):
            return lic
        if url.endswith("/study.md"):
            return data
        raise AssertionError("unexpected fixture URL")
    allow = {repo:("MIT",license_oid)}
    state, entries = make_tree_receipt((repo,commit),license_oid,read)
    assert state == "verified"
    trees = {(repo,commit):(state,entries)}
    row = {"repository":repo,"source_commit":commit,"path":"study.md","blob_sha":oid,"bytes":len(data)}
    r = check(row,allow,trees,read,lambda s:s.split())
    assert r["status"] == "verified_review_required" and r["raw_review_tokens"] == 5
    assert r["training_admission"] is False
    assert check(dict(row,repository="MoralityLabAI/VPD"),allow,trees,read)["status"] == "source_rights_hold"
    assert check(dict(row,blob_sha="b"*40),allow,trees,read)["status"] == "pinned_mode_or_blob_mismatch"
    assert check(dict(row,bytes=1),allow,trees,read)["status"] == "size_mismatch"
    assert check(dict(row,path="../study.md"),allow,trees,read)["status"] == "path_or_ref_hold"
    assert check(row,allow,{},read)["status"] == "missing_pinned_tree"
    assert make_tree_receipt((repo,commit),"b"*40,read)[0] == "root_license_mismatch"
    entries["NOTICE"] = ("100644","blob","b"*40,1)
    assert check(row,allow,trees,read)["status"] == "additional_notice_hold"
    print("hosted screen fixture: 8 cases PASS; mock HTTP and mock tokenizer only")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=ROOT/"manifest.json")
    p.add_argument("--out",type=Path)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--self-test",action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.out is None or not 1 <= a.workers <= 8:
        p.error("--out and workers in [1,8] required")
    enc = None
    if a.tokenizer:
        sys.path.insert(0,str(ROOT/"content_screen_03"))
        import count_review_tokens as frozen
        import tokenizers
        if (frozen.sha(a.tokenizer.read_bytes()) != frozen.TOKENIZER_SHA
                or tokenizers.__version__ != frozen.TOKENIZERS_VERSION):
            raise SystemExit("tokenizer identity mismatch")
        t = tokenizers.Tokenizer.from_file(str(a.tokenizer))
        t.no_padding()
        t.no_truncation()
        def enc(s):
            return t.encode(s, add_special_tokens=False).ids
    run(a.manifest,a.out,a.workers,enc)

if __name__ == "__main__":
    main()
