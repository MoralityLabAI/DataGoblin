"""Catalog-driven public research intake: immutable source pointers, no payload publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path, PurePosixPath

from harvest_public_code import (
    LICENSE,
    PERMISSIVE,
    PRIVATE_PATH,
    SECRET,
    content_gate,
    eligible_path,
    root_license,
    sha,
    tokenizer,
)
from prune_indexed_sources import normalize, repetitive

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "verse-intake-plan.json").read_text())
MAX_FILE = 128_000
HEX40 = re.compile(r"^[0-9a-f]{40}$")
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")
HOLD = re.compile(
    r"(?i)(?:^|[/_.-])(?:artifacts?|benchmarks?|evals?|heldout|sealed|logs?|sessions?|"
    r"transcripts?|raw[-_]?(?:chat|conversation)|chat[-_]?history|runs?|fixtures?|"
    r"testdata|datasets?|corpus|prompts?|generated|private|credentials?|outputs?|"
    r"vendor|third[-_]party|node_modules|archives?|golden|weights|checkpoints)(?:$|[/_.-])"
)
DOC_EXT = {".md", ".rst", ".tex", ".txt"}
CODE_EXT = {".py", ".rs", ".pl", ".cpp", ".c", ".h", ".hpp", ".js", ".ts", ".jl", ".go"}
# Keep only explicit permissive CC text licenses. Unknown, NC, ND, and the arXiv
# distribution-only license remain on hold.
CC = re.compile(r"^https?://creativecommons\.org/(licenses/by/(?:3\.0|4\.0)|publicdomain/zero/1\.0)/?$")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def get(url, ceiling, *, pause=0):
    if pause:
        time.sleep(pause)
    req = urllib.request.Request(url, headers={"User-Agent": "Aleph-Research-Source-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=45) as response:
        final = urllib.parse.urlparse(response.geturl())
        need(final.scheme == "https" and final.hostname in {
            "raw.githubusercontent.com", "api.github.com", "arxiv.org", "www.arxiv.org"
        }, "unexpected redirect host")
        raw = response.read(ceiling+1)
    need(len(raw) <= ceiling, "source exceeds byte cap")
    return raw


def raw_url(repo, commit, path):
    need(bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)), "unsafe repo")
    need(bool(HEX40.fullmatch(commit)), "invalid commit")
    parts = PurePosixPath(path)
    need(not parts.is_absolute() and ".." not in parts.parts and "\\" not in path, "unsafe path")
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path, safe='/')}"


def git_blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode()+raw, usedforsecurity=False).hexdigest()


def tree_for(source):
    if source.get("catalog_tree"):
        cat = PLAN["catalogs"]["goodfire"]
        raw = get(raw_url(cat["repo"], cat["commit"], source["catalog_tree"]), 20_000_000)
        data = json.loads(raw)
        need(data["repository"] == "https://github.com/"+source["repo"]
             and data["revision"] == source["commit"] and not data["truncated"], "catalog tree mismatch")
    else:
        url = f"https://api.github.com/repos/{source['repo']}/git/trees/{source['tree_sha']}?recursive=1"
        raw = get(url, 20_000_000)
        data = json.loads(raw)
        need(data["sha"] == source["tree_sha"] and not data["truncated"], "tree mismatch")
    return {x["path"]: x for x in data["tree"] if x["type"] == "blob"}, sha(raw)


def fetch_blob(source, path, row, ceiling=MAX_FILE):
    need(row["mode"] in {"100644", "100755"} and 0 < row["size"] <= ceiling, "invalid blob")
    raw = get(raw_url(source["repo"], source["commit"], path), ceiling)
    need(len(raw) == row["size"] and git_blob(raw) == row["sha"], "Git blob identity mismatch")
    return raw


def prior(indexes):
    names = set()
    for name in PLAN["prior_registries"]:
        d = json.loads((HERE/name).read_text())
        for row in d.get("repositories", d.get("sources", [])):
            value = row.get("repo", row.get("repository"))
            if value:
                names.add(value.casefold())
    roots, hashes, blobs = set(), set(), set()
    ledger = json.loads((HERE/"first-tranche-unified-bundle.json").read_text())
    checked = []
    for p in ledger["packages"]:
        if p["id"] not in PLAN["prior_package_ids"]:
            continue
        path = indexes/p["artifact"]/p["manifest"]
        raw = path.read_bytes()
        need(sha(raw) == p["manifest_sha256"], "prior manifest digest mismatch")
        n = 0
        for line in raw.splitlines():
            row = json.loads(line)
            n += 1
            for k, dest in (("root", roots), ("canonical_root", roots), ("source_sha256", hashes),
                            ("text_sha256", hashes), ("normalized_sha256", hashes), ("git_blob_sha1", blobs)):
                if isinstance(row.get(k), str):
                    dest.add(row[k])
        checked.append({"id": p["id"], "rows": n, "sha256": p["manifest_sha256"]})
    need(len(checked) == len(PLAN["prior_package_ids"]), "incomplete prior package manifests")
    return names, roots, hashes, blobs, checked


def lane_for(path, size, nested):
    if HOLD.search(path) or not 64 <= size <= MAX_FILE or any(path.startswith(p) for p in nested):
        return None
    suffix = PurePosixPath(path).suffix.lower()
    if suffix == ".metta":
        return "metta_symbolic"
    if suffix in DOC_EXT:
        return "research_taste"
    if suffix == ".lean":
        return "formal_math_source_reserve"
    if suffix in CODE_EXT and eligible_path(path, size, nested):
        return "code_reserve"
    return None


def audit_repos(group, indexes, out):
    names, roots, hashes, blob_ids, checked = prior(indexes)
    tok = tokenizer()
    counts, lane_totals, reports = Counter(), Counter(), []
    idx = out/"selected-files.jsonl"
    with idx.open("w", encoding="utf-8") as f:
        for src in PLAN["repos"]:
            if src["cohort"] != group:
                continue
            if src["repo"].casefold() in names:
                reports.append({"repo": src["repo"], "status": "prior_registry_hold"})
                continue
            local, lanes = Counter(), Counter()
            try:
                tree, tree_digest = tree_for(src)
                notices = [p for p in tree if "/" not in p and LICENSE.fullmatch(p)]
                need(len(notices) == 1, "missing or ambiguous root notice")
                lp = notices[0]
                notice = fetch_blob(src, lp, tree[lp], ceiling=100_000)
                license_id = root_license(notice.decode("utf-8"))
                need(license_id in PERMISSIVE and license_id == src["license"], "root license mismatch")
            except (ValueError, KeyError, OSError) as exc:
                reports.append({"repo": src["repo"], "status": "source_hold", "error": type(exc).__name__})
                continue
            nested = [p.rsplit("/", 1)[0]+"/" for p in tree if "/" in p and LICENSE.fullmatch(Path(p).name)]
            options = [(p, x, lane_for(p, x.get("size", 0), nested)) for p, x in tree.items()]
            options = [x for x in options if x[2] is not None]
            # Symbolic programs and research docs before ordinary source code.
            priority = {"metta_symbolic": 0, "research_taste": 1, "formal_math_source_reserve": 2, "code_reserve": 3}
            options.sort(key=lambda x: (priority[x[2]], sha(x[0].encode())))
            for path, meta, lane in options[:PLAN["caps"]["per_repo_files"]]:
                if local["positions"] >= PLAN["caps"]["per_repo_positions"]-32:
                    break
                root = "git:"+src["repo"].casefold()+":"+path
                if root in roots or meta["sha"] in blob_ids:
                    local["prior_identity_hold"] += 1
                    continue
                try:
                    raw = fetch_blob(src, path, meta)
                    reason = content_gate(raw, license_id)
                    if reason:
                        local[reason] += 1
                        continue
                    text = raw.decode("utf-8")
                except (ValueError, KeyError, OSError) as exc:
                    local["blob_hold_"+type(exc).__name__] += 1
                    continue
                h, norm = sha(raw), sha(normalize(text).encode())
                if h in hashes or norm in hashes or repetitive(text):
                    local["duplicate_or_repetitive"] += 1
                    continue
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if not 32 <= n <= min(PLAN["caps"]["per_document_positions"],
                                      PLAN["caps"]["per_repo_positions"]-local["positions"]):
                    local["length_or_budget_hold"] += 1
                    continue
                rec = {
                    "repo": src["repo"], "commit": src["commit"], "path": path, "root": root,
                    "source_sha256": h, "normalized_sha256": norm, "git_blob_sha1": meta["sha"],
                    "positions": n, "lane": lane, "rights": license_id,
                    "license_notice_path": lp, "license_notice_sha256": sha(notice),
                    "tree_manifest_sha256": tree_digest, "rights_status": "pending_review",
                    "verification": "source_only", "training_ready": False,
                }
                f.write(json.dumps(rec, sort_keys=True)+"\n")
                roots.add(root)
                blob_ids.add(meta["sha"])
                hashes.update((h, norm))
                local["positions"] += n
                local["files"] += 1
                lanes[lane] += n
            report = {"repo": src["repo"], "status": "candidate_only", "tree_eligible": len(options),
                      "counts": dict(local), "positions_by_lane": dict(lanes)}
            reports.append(report)
            counts.update(local)
            lane_totals.update(lanes)
            print(json.dumps(report), flush=True)
    return {"counts": dict(counts), "positions_by_lane": dict(lane_totals), "repositories": reports,
            "prior_packages": checked, "index_sha256": sha(idx.read_bytes())}


def parse_abs(raw, paper):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    authors = [m.get("content", "") for m in soup.select('meta[name="citation_author"]')]
    expected = paper.get("author")
    if expected and not any(expected.casefold() == a.casefold() or (
            expected == "Ben Goertzel" and a.casefold() == "benjamin goertzel") for a in authors):
        return None, "author_hold"
    # Only the paper's explicit license link, rather than licenses mentioned in its abstract.
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        label = a.get_text(" ", strip=True).casefold()
        if CC.fullmatch(href) and ("license" in label or "license" in a.get("title", "").casefold()
                                  or "license" in a.get("rel", []) or a.find("img")):
            links.append(href)
    if len(set(links)) != 1:
        return None, "license_hold"
    version = None
    pat = re.compile(r"(?:https://arxiv\.org)?/abs/"+re.escape(paper["id"])+r"v(\d+)$")
    versions = [int(m.group(1)) for a in soup.find_all("a", href=True) if (m := pat.fullmatch(a["href"]))]
    if versions:
        version = f"{paper['id']}v{max(versions)}"
    if not version:
        return None, "version_hold"
    return {"version": version, "license": links[0], "authors": authors}, None


def paper_text(raw):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    article = soup.find("article")
    if article is None:
        return None
    for node in article.select("nav, script, style, .ltx_abstract, .ltx_bibliography, .ltx_authors, .ltx_dates"):
        node.decompose()
    for math in article.find_all("math"):
        alt = math.get("alttext")
        if alt:
            math.replace_with(alt)
    text = "\n".join(s.strip() for s in article.get_text("\n").splitlines() if s.strip())
    return text if len(text) >= 3000 and not SECRET.search(text) and not PRIVATE_PATH.search(text) else None


def audit_papers(out):
    tok = tokenizer()
    seen_ids, seen_text, counts, cohorts = set(), set(), Counter(), Counter()
    idx = out/"selected-papers.jsonl"
    receipts = []
    with idx.open("w", encoding="utf-8") as f:
        for p in PLAN["papers"]:
            if not ARXIV_ID.fullmatch(p["id"]) or p["id"] in seen_ids:
                continue
            seen_ids.add(p["id"])
            counts["attempted"] += 1
            try:
                first = get("https://arxiv.org/abs/"+p["id"], 2_000_000, pause=3)
                info, reason = parse_abs(first, p)
                if reason:
                    counts[reason] += 1
                    receipts.append({"id": p["id"], "status": reason})
                    continue
                url = "https://arxiv.org/abs/"+info["version"]
                pinned = get(url, 2_000_000, pause=3)
                check, reason = parse_abs(pinned, p)
                if reason or check["license"] != info["license"] or check["version"] != info["version"]:
                    counts["version_license_hold"] += 1
                    receipts.append({"id": p["id"], "status": "version_license_hold"})
                    continue
                html_url = "https://arxiv.org/html/"+info["version"]
                html = get(html_url, 20_000_000, pause=3)
                text = paper_text(html)
                if not text:
                    counts["html_text_hold"] += 1
                    receipts.append({"id": p["id"], "status": "html_text_hold"})
                    continue
                norm = sha(normalize(text).encode())
                if norm in seen_text or repetitive(text):
                    counts["duplicate_or_repetitive"] += 1
                    continue
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if not 128 <= n <= 150_000:
                    counts["length_hold"] += 1
                    continue
                rec = {
                    **p, **info, "source_url": html_url, "license_evidence_url": url,
                    "license_evidence_sha256": sha(pinned), "html_sha256": sha(html),
                    "source_sha256": sha(text.encode()), "normalized_sha256": norm,
                    "root": "arxiv-fulltext:"+p["id"], "related_abstract_root": p["id"],
                    "positions": n, "lane": "research_taste", "rights_status": "pending_review",
                    "verification": "licensed_html_source_projection", "training_ready": False,
                }
                f.write(json.dumps(rec, sort_keys=True)+"\n")
                seen_text.add(norm)
                counts["positions"] += n
                counts["papers"] += 1
                cohorts[p["cohort"]] += n
                receipts.append({"id": p["id"], "status": "candidate_only", "positions": n,
                                 "license": info["license"]})
            except urllib.error.HTTPError as exc:
                receipts.append({"id": p["id"], "status": "http_hold", "code": exc.code})
                counts["http_hold"] += 1
                if exc.code in {403, 429}:
                    counts["provider_cooldown_stop"] += 1
                    break
            except (OSError, KeyError, ValueError) as exc:
                counts["source_hold"] += 1
                receipts.append({"id": p["id"], "status": "source_hold", "error": type(exc).__name__})
            print(json.dumps(receipts[-1]), flush=True)
    return {"counts": dict(counts), "positions_by_cohort": dict(cohorts), "paper_status": receipts,
            "index_sha256": sha(idx.read_bytes())}


def self_test():
    assert lane_for("src/logic.metta", 1000, []) == "metta_symbolic"
    assert lane_for("docs/architecture.md", 1000, []) == "research_taste"
    assert lane_for("src/solver.py", 1000, []) == "code_reserve"
    assert lane_for("docs/session-logs/research.md", 1000, []) is None
    assert lane_for("fixtures/answers.metta", 1000, []) is None
    assert lane_for("vendor/src/solver.py", 1000, []) is None
    assert lane_for("lib/foreign/readme.md", 1000, ["lib/foreign/"]) is None
    assert CC.fullmatch("https://creativecommons.org/licenses/by/4.0/")
    assert not CC.fullmatch("https://creativecommons.org/licenses/by-nc/4.0/")
    assert not CC.fullmatch("http://arxiv.org/licenses/nonexclusive-distrib/1.0/")
    print("PASS: source path, lane and license scope fixtures")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("goodfire", "goertzel", "papers"))
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    need(a.group and a.out and (a.group == "papers" or a.indexes), "missing arguments")
    a.out.mkdir(parents=True, exist_ok=False)
    result = audit_papers(a.out) if a.group == "papers" else audit_repos(a.group, a.indexes, a.out)
    report = {"schema": "aleph.verse-intake.receipt.v1", "group": a.group, **result,
              "plan_sha256": sha((HERE/"verse-intake-plan.json").read_bytes()),
              "tokenizer_sha256": PLAN["tokenizer_sha256"], "admitted_positions": 0,
              "training_ready": False,
              "boundary": "Source-pointer census only. Cross-cohort, private history, rights and eval checks pending."}
    (a.out/"receipt.json").write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
