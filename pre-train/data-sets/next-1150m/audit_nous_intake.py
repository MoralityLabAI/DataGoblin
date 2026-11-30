"""Nous Research source intake: source-pinned candidate manifests, never run upstream code."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path, PurePosixPath

import audit_ai_research_corpus as bulk
import audit_verse_intake as verse
from bs4 import BeautifulSoup
from huggingface_hub import HfApi, hf_hub_download
from harvest_public_code import LICENSE, PERMISSIVE, root_license
from reconcile_ai_research_corpus import Near, keys, load_prior, rows
from replay_ai_research_corpus import restore_index

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "nous-intake-plan.json"
PLAN = json.loads(PLAN_PATH.read_text())
RESEARCH = re.compile(
    r"\b(?:machine learning|neural network|transformer|attention mechanism|"
    r"language model|reinforcement learning|mathematical proof|prove that|"
    r"theorem|linear algebra|probability distribution|optimization|"
    r"statistical inference|experimental design|game theory|"
    r"constraint satisfaction|dynamic programming|scientific method|"
    r"reasoning|hypothesis|algorithm complexity|computational complexity)\b", re.I
)
HOLD = re.compile(
    r"\b(?:AIME|MATH-500|GPQA|MMLU|GSM8K|LiveCodeBench|HumanEval|"
    r"SWE-bench|benchmark answer|system prompt extraction|jailbreak|"
    r"bypass safety|ignore previous instructions|malware|ransomware|"
    r"phishing|exploit|weapon|explicit sexual|write (?:a |an )?"
    r"(?:python|java|javascript|c\+\+|rust|sql|bash) (?:script|program|function))\b", re.I
)
PATH_HOLD = re.compile(r"(?i)(?:^|[/_.-])(?:tasks?|examples?|gold|answers?|solutions?|"
                       r"logs?|runs?|traces?|skills?|prompts?|transcripts?|"
                       r"conversations?|sessions?|memory|fixtures?|evals?|tests?|"
                       r"benchmarks?|generated|outputs?|datasets?|data)(?:$|[/_.-])")
ROLE = {"human": "user", "gpt": "assistant", "user": "user", "assistant": "assistant",
        "system": "system", "tool": "tool", "function": "tool",
        "function_call": "tool_call", "function_response": "tool", "tool_call": "tool_call"}


def bind_receipt(sink, worker):
    sink.close(worker)
    p = sink.out / "receipt.json"
    r = json.loads(p.read_text())
    r["nous_plan_sha256"] = bulk.file_digest(PLAN_PATH)
    bulk.dump(p, r)


def api(path):
    req = urllib.request.Request("https://api.github.com/" + path, headers={
        "User-Agent": bulk.UA, "Accept": "application/vnd.github+json",
    })
    token = os.environ.get("GH_TOKEN")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=45) as response:
        bulk.need(urllib.parse.urlparse(response.geturl()).hostname == "api.github.com", "redirect")
        raw = response.read(25_000_001)
    bulk.need(len(raw) <= 25_000_000, "API response too large")
    return json.loads(raw)


def raw_blob(repo, commit, path, meta, limit=2_000_000):
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/" + urllib.parse.quote(path, safe="/")
    raw = bulk.fetch(url, limit, {"raw.githubusercontent.com"})
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    bulk.need(blob == meta["sha"] and len(raw) == meta["size"], "blob mismatch")
    return raw


def repos(out):
    sink = bulk.Sink(out, PLAN["repo_ceiling"])
    for name in PLAN["selected_repos"]:
        report = {"repo": name}
        sink.sources.append(report)
        try:
            meta = api("repos/" + name)
            canonical = meta["full_name"]
            report["canonical_repo"] = canonical
            report["repo_id"] = meta["id"]
            bulk.need(not meta["private"], "private repo")
            if meta.get("fork"):
                report["fork_parent"] = (meta.get("parent") or {}).get("full_name")
                # Forks need a separate changed-file audit to avoid whole-upstream copies.
                raise ValueError("fork review required")
            ref = api(f"repos/{canonical}/commits/" + urllib.parse.quote(meta["default_branch"], safe=""))
            commit = ref["sha"]
            tree_sha = ref["commit"]["tree"]["sha"]
            bulk.need(bulk.HEX40.fullmatch(commit) and bulk.HEX40.fullmatch(tree_sha), "invalid pin")
            data = api(f"repos/{canonical}/git/trees/{tree_sha}?recursive=1")
            bulk.need(not data.get("truncated") and data["sha"] == tree_sha, "incomplete tree")
            tree = {x["path"]: x for x in data["tree"] if x["type"] == "blob" and x["mode"] == "100644"}
            notices = [x for x in tree if "/" not in x and LICENSE.fullmatch(x)]
            bulk.need(len(notices) == 1, "ambiguous root notice")
            lp = notices[0]
            notice = raw_blob(canonical, commit, lp, tree[lp], 100_000)
            license_id = root_license(notice.decode("utf-8"))
            bulk.need(license_id in PERMISSIVE, "license hold")
            nested = [
                x.rsplit("/", 1)[0] + "/" for x in tree
                if "/" in x and LICENSE.fullmatch(x.rsplit("/", 1)[1])
            ]
            paths = [
                x for x, m in tree.items() if 256 <= m.get("size", 0) <= 2_000_000
                and PurePosixPath(x).suffix.lower() in bulk.DOC
                and not bulk.HOLD.search(x) and not PATH_HOLD.search(x)
                and not any(x.startswith(n) for n in nested)
            ]
            paths.sort(key=lambda x: (not x.lower().startswith("readme"), bulk.digest(x.encode())))
            n = 0
            for path in paths[:1000]:
                if n >= PLAN["per_repo_positions"] - 96:
                    break
                try:
                    raw = raw_blob(canonical, commit, path, tree[path])
                    text = raw.decode("utf-8")
                    spdx = bulk.SPDX.search(text)
                    if (spdx and spdx.group(1).strip() != license_id) or bulk.GENERATED.search(text):
                        sink.counts["notice_or_generated_hold"] += 1
                        continue
                    if HOLD.search(text) and not RESEARCH.search(text):
                        sink.counts["content_hold"] += 1
                        continue
                    n += sink.add(bulk.doc_text(text), {
                        "root": f"git:{canonical.casefold()}:{path}", "kind": "repo_doc",
                        "repo": canonical, "commit": commit, "path": path,
                        "source_sha256": bulk.digest(raw), "git_blob_sha1": tree[path]["sha"],
                        "source_url": f"https://github.com/{canonical}/blob/{commit}/{path}",
                        "license": license_id, "license_notice_path": lp,
                        "license_notice_sha256": bulk.digest(notice), "tree_sha": tree_sha,
                        "lane": "research_taste", "projection": "strip_fenced_code_v1",
                    }, cap=PLAN["per_repo_positions"] - n)
                except (ValueError, OSError, UnicodeError, KeyError):
                    sink.counts["blob_hold"] += 1
            report.update({"status": "candidate_only", "commit": commit, "tree_sha": tree_sha,
                           "positions": n, "eligible_paths": len(paths)})
        except (ValueError, OSError, UnicodeError, KeyError) as exc:
            report.update({"status": "source_hold", "reason": str(exc)[:200]})
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {403, 429}:
                report["provider_hold"] = exc.code
                break
        print(json.dumps(report), flush=True)
    bind_receipt(sink, "repos")


def papers(out):
    sink = bulk.Sink(out, PLAN["paper_ceiling"])
    for p in PLAN["papers"]:
        report = {"id": p["id"]}
        sink.sources.append(report)
        try:
            raw = verse.get(p["url"], 2_000_000, pause=3)
            info, reason = verse.parse_abs(raw, p)
            if reason:
                raise ValueError(reason)
            url = "https://arxiv.org/abs/" + info["version"]
            pinned = verse.get(url, 2_000_000, pause=3)
            confirmed, reason = verse.parse_abs(pinned, p)
            bulk.need(not reason and confirmed == info and info["authors"], "version/author/license mismatch")
            html = verse.get("https://arxiv.org/html/" + info["version"], 20_000_000, pause=3)
            text = verse.paper_text(html)
            bulk.need(text, "no structured HTML body")
            n = sink.add(text, {
                "root": "arxiv-fulltext:" + p["id"], "arxiv_id": p["id"], "kind": "paper",
                "lane": "research_taste", "source_url": "https://arxiv.org/html/" + info["version"],
                "version": info["version"], "authors": info["authors"], "license": info["license"],
                "license_evidence_url": url, "license_evidence_sha256": bulk.digest(pinned),
                "html_sha256": bulk.digest(html), "projection": "verse_paper_text_v1",
                "abstract_overlap_review_required": True,
            })
            report.update({"status": "candidate_only", "positions": n, **info})
        except (ValueError, OSError, KeyError) as exc:
            report.update({"status": "source_hold", "reason": str(exc)[:200]})
    bind_receipt(sink, "papers")


def hf_info(repo, revision=None):
    return HfApi().dataset_info(repo, revision=revision, files_metadata=True, token=False)


def conversation(row, mode):
    seq = row.get("conversations", row.get("messages"))
    if not isinstance(seq, list) or len(seq) < 2 or len(seq) > 64:
        return None, None
    messages = []
    for m in seq:
        if not isinstance(m, dict):
            return None, None
        role = ROLE.get(str(m.get("from", m.get("role", ""))).lower())
        value = m.get("value", m.get("content"))
        if not role or not isinstance(value, str) or not value.strip():
            return None, None
        if role != "system" or mode == "tool_conversations":
            messages.append((role, value.strip()))
    prompts = [v for r, v in messages if r == "user"]
    if not prompts or not any(r == "assistant" for r, _ in messages):
        return None, None
    if mode == "research_conversations" and not RESEARCH.search(prompts[0]):
        return None, None
    text = "\n\n".join(r + ":\n" + v for r, v in messages)
    if HOLD.search(text) or (mode == "research_conversations" and "~~~" in text):
        return None, None
    if mode == "research_conversations":
        if re.search(r"(?m)^ *(?:\x60{3}|def \w+\(|class \w+[:(]|import \w+)", text):
            return None, None
    else:
        tools = row.get("tools")
        if isinstance(tools, (list, dict)):
            tools = json.dumps(tools, sort_keys=True, ensure_ascii=False)
        if isinstance(tools, str) and tools.strip() not in {"", "[]", "{}"}:
            text = "Tool definitions:\n" + tools.strip() + "\n\n" + text
    prompt_hash = bulk.digest(" ".join(prompts[0].casefold().split()).encode())
    return text, prompt_hash


def iter_dataset(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield i, json.loads(line)
    else:
        with path.open(encoding="utf-8") as f:
            value = json.load(f)
        bulk.need(isinstance(value, list), "unexpected JSON schema")
        yield from enumerate(value)


def dataset(number, out):
    spec = PLAN["datasets"][number]
    sink = bulk.Sink(out, spec["cap"])
    revision = "dae3e1d28cfbcf4b915c04ea1e072030529b4bda" if number == 1 else None
    info = hf_info(spec["repo"], revision)
    bulk.need(bulk.HEX40.fullmatch(info.sha), "revision missing")
    bulk.need(revision is None or revision == info.sha, "source revision mismatch")
    bulk.need("license:" + spec["license"] in info.tags, "dataset license hold")
    members = {s.rfilename: s for s in info.siblings}
    for name in spec["members"]:
        s = members[name]
        bulk.need(isinstance(s.size, int) and 0 < s.size <= 2_000_000_000, "member size hold")
        path = Path(hf_hub_download(spec["repo"], name, repo_type="dataset", revision=info.sha, token=False))
        bulk.need(path.stat().st_size == s.size, "member size mismatch")
        h = bulk.file_digest(path)
        blob = None
        if s.lfs is not None:
            expected = s.lfs.sha256 if hasattr(s.lfs, "sha256") else s.lfs["sha256"]
            bulk.need(bulk.HEX64.fullmatch(expected) and expected == h, "member LFS hash mismatch")
            identity = "lfs_sha256"
        else:
            expected = s.blob_id
            bulk.need(isinstance(expected, str) and bulk.HEX40.fullmatch(expected), "missing Git blob ID")
            hasher = hashlib.sha1(f"blob {s.size}\0".encode(), usedforsecurity=False)
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    hasher.update(block)
            blob = hasher.hexdigest()
            bulk.need(blob == expected, "regular Git member hash mismatch")
            identity = "git_blob_sha1"
        sink.sources.append({
            "repo": spec["repo"], "revision": info.sha, "member": name, "sha256": h,
            "identity": identity, "git_blob_sha1": blob, "bytes": s.size,
        })
        for ordinal, row in iter_dataset(path):
            if sink.counts["positions"] >= sink.cap - 96:
                break
            sink.counts["source_rows"] += 1
            text, prompt_hash = conversation(row, spec["mode"])
            if not text:
                sink.counts["topic_or_quality_hold"] += 1
                continue
            sink.add(text, {
                "root": f"hf:{spec['repo']}:{name}:{ordinal}", "kind": "conversation",
                "source": spec["repo"], "revision": info.sha, "member": name,
                "member_sha256": h, "member_identity": identity, "member_git_blob_sha1": blob,
                "row": ordinal, "license": spec["license"],
                "lane": "research_conversation_reserve" if number == 0 else "tool_conversation_reserve",
                "prompt_sha256": prompt_hash, "projection": spec["mode"],
                "verification": "unverified_upstream_conversation",
                "underlying_provenance_review_required": True,
            })
    bind_receipt(sink, f"dataset-{number}")


def census(out):
    out.mkdir(parents=True, exist_ok=False)
    datasets = []
    for d in HfApi().list_datasets(author="NousResearch", full=True, token=False):
        tags = d.tags or []
        held = bool(re.search(r"(?i)(?:^|[/_-])(?:eval|bench|test|refusal|oracle)(?:$|[/_-])", d.id))
        datasets.append({"id": d.id, "sha": d.sha, "license_tags": [t for t in tags if t.startswith("license:")],
                         "status": "evaluation_hold" if held else "discovery_only"})
    pages = {}
    for url in PLAN["blog_urls"]:
        try:
            raw = bulk.fetch(url, 5_000_000, {"nousresearch.com", "www.nousresearch.com"})
            soup = BeautifulSoup(raw, "html.parser")
            links = sorted({
                urllib.parse.urljoin(url, a["href"]).split("#")[0]
                for a in soup.select("a[href]")
                if urllib.parse.urlparse(urllib.parse.urljoin(url, a["href"])).hostname == "nousresearch.com"
            })
            title = soup.title.get_text(" ", strip=True) if soup.title else None
            pages[url] = {"title": title, "sha256": bulk.digest(raw), "links": links,
                          "status": "rights_hold_no_payload"}
        except (ValueError, OSError) as exc:
            pages[url] = {"status": "source_hold", "reason": str(exc)[:200]}
        time.sleep(1)
    bulk.dump(out / "census.json", {"datasets": datasets, "blog": pages, "registry": PLAN["registry"],
                                   "admitted_positions": 0})


def reconcile(workers, indexes, out, supplemental=False):
    out.mkdir(parents=True, exist_ok=False)
    parent = out / "parent.jsonl.gz"
    receipt = restore_index(HERE / "ai-research-corpus-index", parent)
    db = sqlite3.connect(out / "scratch.sqlite")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("CREATE TABLE seen (k TEXT PRIMARY KEY) WITHOUT ROWID")
    prior = load_prior(db, indexes)
    near = Near()
    for r in rows(parent):
        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in keys(r)])
        near.add(r["sketch"])
    parent.unlink()
    prior_nous = None
    if supplemental:
        previous = out / "prior-nous.jsonl.gz"
        prior_nous = restore_index(HERE / "nous-intake-index", previous)
        bulk.need(prior_nous["index_sha256"] == "cf35b2eabe4c2c127c02dd2f7c8683d6d9dd6d2ac567ebb7464a0927713416a2",
                  "prior Nous index changed")
        for row in rows(previous):
            db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in keys(row)])
            near.add(row["sketch"])
        previous.unlink()
        db.commit()
    counts, lanes = Counter(), Counter()
    completed = []
    expected = ("dataset-1",) if supplemental else ("papers", "repos", "dataset-0", "dataset-1")
    selected = out / "selected-rows.jsonl.gz"
    with gzip.open(selected, "wt", encoding="utf-8", compresslevel=3) as f:
        for worker in expected:
            folder = workers / ("nous-worker-" + worker)
            if not folder.is_dir():
                continue
            r = json.loads((folder / "receipt.json").read_text())
            path = folder / "rows.jsonl.gz"
            bulk.need(r["nous_plan_sha256"] == bulk.file_digest(PLAN_PATH), "plan mismatch")
            bulk.need(r["tokenizer_sha256"] == PLAN["tokenizer_sha256"], "tokenizer mismatch")
            bulk.need(r["index_sha256"] == bulk.file_digest(path), "index mismatch")
            local = Counter()
            for row in rows(path):
                n = row["positions"]
                local.update({"input_rows": 1, "input_positions": n})
                ks = keys(row)
                bulk.need(row["training_ready"] is False and ks and 96 <= n <= 100000, "invalid row")
                if any(db.execute("SELECT 1 FROM seen WHERE k=?", (k,)).fetchone() for k in ks):
                    local.update({"exact_hold_rows": 1, "exact_hold_positions": n})
                    continue
                if near.duplicate(row["sketch"]):
                    local.update({"near_hold_rows": 1, "near_hold_positions": n})
                    continue
                db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(k,) for k in ks])
                near.add(row["sketch"])
                bulk.write_row(f, {**row, "worker": worker})
                local.update({"selected_rows": 1, "selected_positions": n})
                lanes[row["lane"]] += n
            bulk.need(local["input_rows"] == r["counts"].get("rows", 0), "row count mismatch")
            bulk.need(local["input_positions"] == r["counts"].get("positions", 0), "token count mismatch")
            counts.update(local)
            completed.append({"worker": worker, "counts": dict(local)})
            db.commit()
    db.close()
    (out / "scratch.sqlite").unlink()
    bulk.dump(out / "receipt.json", {
        "schema": "aleph.nous-intake.reconciled.v1", "counts": dict(counts),
        "positions_by_lane": dict(lanes), "completed_workers": completed,
        "missing_workers": sorted(set(expected) - {x["worker"] for x in completed}),
        "prior_index_sha256": receipt["index_sha256"], "prior_manifests": prior,
        "prior_nous_index_sha256": prior_nous["index_sha256"] if prior_nous else None,
        "index_sha256": bulk.file_digest(selected), "plan_sha256": bulk.file_digest(PLAN_PATH),
        "tokenizer_sha256": PLAN["tokenizer_sha256"], "training_ready": False, "admitted_positions": 0,
        "boundary": "Exact and approximate new-index screening. Prior private data, sibling prompt banks, "
                    "evaluation passage screening and dataset/source rights still pending.",
    })


def self_test():
    valid = {"conversations": [{"from": "human", "value": "Prove that this theorem holds."},
                               {"from": "gpt", "value": "Consider the assumptions."}]}
    assert conversation(valid, "research_conversations")[0]
    assert conversation({"conversations": [{"from": "human", "value": "GPQA problem"},
                                           {"from": "gpt", "value": "Answer"}]},
                        "research_conversations")[0] is None
    assert conversation({"conversations": []}, "research_conversations")[0] is None
    print("PASS: source conversation projection fixtures")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", choices=("repos", "papers", "dataset-0", "dataset-1", "census"))
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=Path)
    p.add_argument("--indexes", type=Path)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--supplemental", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.worker == "repos":
        repos(a.out)
    elif a.worker == "papers":
        papers(a.out)
    elif a.worker == "census":
        census(a.out)
    elif a.worker:
        dataset(int(a.worker.split("-")[-1]), a.out)
    else:
        bulk.need(a.workers and a.indexes and a.out, "reconciliation paths missing")
        reconcile(a.workers, a.indexes, a.out, a.supplemental)


if __name__ == "__main__":
    main()
