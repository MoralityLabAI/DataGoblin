"""Audit pinned Levinverse transcripts and public Eurykosmotron article metadata.

All original text is transient; published artifacts contain pointers and counts.
Permission to store a transcript does not itself establish ML-training rights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from dedup import window_keys
from harvest_public_code import Blobs, PRIVATE_PATH, SECRET, git, sha, tokenizer, tree_entries
from prune_indexed_sources import normalize, repetitive

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "levinverse-eurykosmotron-plan.json").read_text())
UA = "AlephResearchAudit/1.0"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
TECH = re.compile(
    r"(?i)\b(?:neural|symbolic|tensor|logic|distinction|calculus|hyperseed|"
    r"self.improvement|curriculum|architecture|cognition|intelligence|"
    r"learning|reasoning|conjectur|theorem|mathematics|math|evidence|"
    r"quantum|morphogenesis|agency|conscious|attractor|simulation|"
    r"predictive|basic drives|goals?|physics|linguistic|origin of life|"
    r"transcension|omega)\b"
)
HOLD_TOPIC = re.compile(
    r"(?i)\b(?:fiction|regulatory capture|centibillionaires|epstein|"
    r"geopolitics|bioterrorism|cybersecurity|kernel flaw|jailbreak|"
    r"orchard bug|nationaliz|media.hacking|anthropic fable farce)\b"
)
CC = re.compile(r"^https://creativecommons\.org/(?:licenses/by/(?:3\.0|4\.0)|publicdomain/zero/1\.0)/?$")
POST = re.compile(r"^/p/[A-Za-z0-9_-]+/?$")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True)+"\n", encoding="utf-8")


def emit(f, row):
    f.write(json.dumps(row, sort_keys=True, ensure_ascii=True)+"\n")


def canonical_url(value):
    p = urllib.parse.urlsplit(value)
    if p.scheme not in {"https", "http"} or not p.hostname or p.username or p.password:
        return None
    host = p.hostname.casefold()
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com"} and p.path == "/watch":
        video = urllib.parse.parse_qs(p.query).get("v", [""])[0]
        if VIDEO_ID.fullmatch(video):
            return "https://www.youtube.com/watch?v="+video
    if host == "youtu.be" and VIDEO_ID.fullmatch(p.path.strip("/")):
        return "https://www.youtube.com/watch?v="+p.path.strip("/")
    # Preserve identifying query parameters; remove only known tracking parameters.
    query = [(k,v) for k,v in urllib.parse.parse_qsl(p.query) if not
             (k.casefold().startswith("utm_") or k.casefold() in {"fbclid","gclid"})]
    return urllib.parse.urlunsplit(("https", host, p.path.rstrip("/") or "/",
                                    urllib.parse.urlencode(sorted(query)), ""))


class Components:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a,b)] = min(a,b)


def identity_keys(row):
    keys = []
    url = canonical_url(row.get("source_url", ""))
    if url:
        keys.append("url:"+url)
    for v in row.get("video_ids") or []:
        if isinstance(v, str) and VIDEO_ID.fullmatch(v):
            keys.append("url:https://www.youtube.com/watch?v="+v)
    for k in ("text_sha256", "media_sha256"):
        value = row.get(k)
        if isinstance(value, str) and HEX64.fullmatch(value):
            keys.append(k+":"+value)
    if row.get("publisher_feed_url") and row.get("episode_guid"):
        keys.append("episode:"+row["publisher_feed_url"]+":"+str(row["episode_guid"]))
    return sorted(set(keys))


def quality_rank(row):
    q = str(row.get("transcript_quality", "")).casefold()
    kind = row.get("source_kind") or "publisher"
    # Prefer a human transcript when the source explicitly states it, otherwise
    # platform/publisher versions before unverified local ASR.
    if "human" in q and "not human" not in q and "human verified" in q:
        tier = 0
    elif kind in {"publisher", "publisher_hosted", "platform_caption"}:
        tier = 1
    elif kind == "local_whisper":
        tier = 2
    else:
        tier = 3
    return tier, -row["word_count"], row["text_sha256"]


def prior_hashes():
    """Source-level known hashes only; the private historical corpus is unavailable."""
    seen = set()
    receipts = []
    folder = HERE/"verse-intake-indexes"
    for receipt in sorted(folder.glob("*/receipt.json")):
        data = json.loads(receipt.read_text())
        index = receipt.parent/("selected-papers.jsonl" if data["group"] == "papers"
                                else "selected-files.jsonl")
        need(sha(index.read_bytes()) == data["index_sha256"], "prior Verse index mismatch")
        for line in index.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            for k in ("source_sha256", "normalized_sha256", "text_sha256"):
                if row.get(k):
                    seen.add(row[k])
        receipts.append({"group":data["group"],"index_sha256":data["index_sha256"]})
    need(len(receipts) == 3, "prior Verse receipts missing")
    return seen, receipts


def audit_levin(out):
    spec = PLAN["levinverse"]
    tok = tokenizer()
    known, prior = prior_hashes()
    counts, by_kind, dispositions = Counter(), defaultdict(Counter), []
    with tempfile.TemporaryDirectory(prefix="aleph-levinverse-") as td:
        repo = Path(td)
        git(repo, "init", "--bare")
        git(repo, "fetch", "--no-tags", "--depth=1",
            "https://github.com/"+spec["repo"]+".git", spec["commit"], timeout=900)
        need(git(repo,"rev-parse","FETCH_HEAD").decode().strip()==spec["commit"],"commit mismatch")
        need(git(repo,"rev-parse","FETCH_HEAD^{tree}").decode().strip()==spec["tree_sha"],"tree mismatch")
        entries = {p:(oid,n) for p,oid,n in tree_entries(
            git(repo,"ls-tree","-r","-l","-z",spec["commit"]))}
        blobs = Blobs(repo)

        def read(path, expected=None, cap=1_000_000):
            oid, n = entries[path]
            need(0<n<=cap and (expected is None or expected==oid),"blob pin/size mismatch")
            return blobs.read(oid,n)

        try:
            catalog = read(spec["catalog_path"],spec["catalog_blob"])
            rows = [json.loads(x) for x in catalog.splitlines() if x.strip()]
            need(len(rows)==spec["catalog_rows"],"catalog row count")
            permissions = json.loads(read(spec["permissions_path"],spec["permissions_blob"]))
            need(permissions["transcript_storage_authorized"] is True,"storage authorization absent")
            stored = [r for r in rows if r.get("status")=="stored" and r.get("relevance_confirmed") is True]
            need(len(stored)==spec["stored_relevant_rows"],"stored count")
            need(sum(r["word_count"] for r in stored)==spec["stored_words"],"catalog word count")
            need(sum(entries[r["text_path"]][1] for r in stored)==spec["stored_text_bytes"],
                 "catalog byte count")
            coverage = json.loads(read(spec["coverage_path"],spec["coverage_blob"]))
            need(coverage["unique_transcript_texts"]==len({r["text_sha256"] for r in stored}),
                 "unique transcript count")
            components = Components(len(stored))
            aliases = {}
            for i,r in enumerate(stored):
                need(r.get("authorization_basis") and HEX64.fullmatch(r["text_sha256"]),
                     "missing provenance")
                for key in identity_keys(r):
                    if key in aliases:
                        components.join(i,aliases[key])
                    aliases[key]=i
            grouped = defaultdict(list)
            for i,r in enumerate(stored):
                grouped[components.find(i)].append(r)
            counts["event_components"]=len(grouped)
            windows, exact = set(), set(known)
            inventory, selected = out/"transcript-index.jsonl", out/"selected-transcripts.jsonl"
            with inventory.open("w",encoding="utf-8") as inv, selected.open("w",encoding="utf-8") as sel:
                for component in sorted(grouped):
                    group=sorted(grouped[component],key=quality_rank)
                    component_id=sha(json.dumps(sorted({key for r in group for key in identity_keys(r)}),
                                                 separators=(",",":")).encode())
                    chosen=False
                    for r in group:
                        path=r["text_path"]
                        need(path.startswith("transcripts/permitted/") and path.endswith(".txt")
                             and ".." not in Path(path).parts,"unexpected transcript path")
                        raw=read(path,cap=spec["max_doc_bytes"])
                        need(sha(raw)==r["text_sha256"],"transcript SHA-256 mismatch")
                        text=raw.decode("utf-8")
                        kind=r.get("source_kind") or "publisher"
                        ids=np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype=np.uint32)
                        n=len(ids)
                        counts["gross_positions"]+=n
                        counts["gross_rows"]+=1
                        by_kind[kind]["gross_positions"]+=n
                        by_kind[kind]["gross_rows"]+=1
                        norm=sha(normalize(text).encode())
                        keys={int(v) for v in window_keys(ids)}
                        overlap=len(keys & windows)/len(keys) if keys else 0.0
                        if "\x00" in text or SECRET.search(text) or PRIVATE_PATH.search(text):
                            reason="sensitive_or_binary_hold"
                        elif n<128 or repetitive(text):
                            reason="length_or_repetition_hold"
                        elif r["text_sha256"] in exact or norm in exact:
                            reason="exact_hold"
                        elif chosen:
                            reason="same_event_component_hold"
                        elif overlap>=spec["near_overlap_threshold"]:
                            reason="passage_overlap_hold"
                        else:
                            reason="research_review_candidate"
                            chosen=True
                            exact.update((r["text_sha256"],norm))
                            windows.update(keys)
                        rec={
                            "repo":spec["repo"],"commit":spec["commit"],"tree_sha":spec["tree_sha"],
                            "path":path,"git_blob_sha1":entries[path][0],"source_sha256":r["text_sha256"],
                            "normalized_sha256":norm,"source_url":canonical_url(r["source_url"]),
                            "transcript_id":r["transcript_id"],"event_component":component_id,
                            "source_kind":kind,"transcript_quality":r.get("transcript_quality"),
                            "positions":n,"sampled_window_overlap":round(overlap,6),
                            "disposition":reason,"lane":"research_taste",
                            "rights_status":"storage_authorized_training_scope_pending",
                            "permission_config_git_blob":spec["permissions_blob"],
                            "verification":"source_hash_and_token_count_only","training_ready":False,
                        }
                        emit(inv,rec)
                        counts[reason+"_rows"]+=1
                        counts[reason+"_positions"]+=n
                        by_kind[kind][reason+"_positions"]+=n
                        if reason=="research_review_candidate":
                            emit(sel,rec)
                            counts["selected_rows"]+=1
                            counts["selected_positions"]+=n
                    dispositions.append({"component":component_id,"source_versions":len(group),"selected":chosen})
            need(counts["gross_rows"]==len(stored),"incomplete transcript audit")
            related=read(spec["related_documents_path"],spec["related_documents_blob"])
            with (out/"related-document-pointers.jsonl").open("w",encoding="utf-8") as f:
                for line in related.splitlines():
                    r=json.loads(line)
                    emit(f,{"source_url":r["source_url"],"discovery_source":r["discovery_source"],
                            "document_id":r["document_id"],"status":"rights_and_acquisition_pending"})
        finally:
            blobs.close()
    return {"counts":dict(counts),"by_kind":{k:dict(v) for k,v in by_kind.items()},
            "components":dispositions,"prior_verse_indexes":prior,
            "transcript_index_sha256":sha(inventory.read_bytes()),
            "selected_index_sha256":sha(selected.read_bytes()),
            "boundary":"Research-review candidates; storage authorization is recorded, but training rights, "
                       "semantic event identity, ASR accuracy and private historical dedup are unresolved."}


class ProviderHold(Exception):
    pass


class Site:
    def __init__(self, origin, delay):
        self.origin=origin
        self.host=urllib.parse.urlsplit(origin).hostname
        self.delay=delay
        self.last=0.0
        self.robots=urllib.robotparser.RobotFileParser()
        self.robots.set_url(origin+"/robots.txt")
        try:
            raw=self.fetch(origin+"/robots.txt",500_000,check=False)
            self.robots.parse(raw.decode("utf-8").splitlines())
        except urllib.error.HTTPError as exc:
            if exc.code==404:
                self.robots.parse([])
            else:
                raise ProviderHold("robots unavailable") from exc
        except (OSError, ValueError) as exc:
            raise ProviderHold("robots unavailable") from exc

    def fetch(self,url,cap,check=True):
        p=urllib.parse.urlsplit(url)
        need(p.scheme=="https" and p.hostname==self.host,"unexpected host")
        if check and not self.robots.can_fetch(UA,url):
            raise ProviderHold("robots disallowed")
        wait=self.delay-(time.monotonic()-self.last)
        if wait>0:
            time.sleep(wait)
        self.last=time.monotonic()
        req=urllib.request.Request(url,headers={"User-Agent":UA})
        try:
            with urllib.request.urlopen(req,timeout=40) as r:
                need(urllib.parse.urlsplit(r.geturl()).hostname==self.host,"unexpected redirect")
                raw=r.read(cap+1)
        except urllib.error.HTTPError as exc:
            if exc.code in {401,403,429}:
                raise ProviderHold("provider denial or rate limit") from exc
            raise
        need(len(raw)<=cap,"response byte cap")
        return raw


def post_url(origin,href):
    u=urllib.parse.urljoin(origin,href)
    p=urllib.parse.urlsplit(u)
    if p.scheme=="https" and p.hostname==urllib.parse.urlsplit(origin).hostname and POST.fullmatch(p.path):
        return origin+p.path.rstrip("/")
    return None


def classify(title):
    if HOLD_TOPIC.search(title):
        return "scope_hold"
    return "technical_candidate" if TECH.search(title) else "manual_topic_review"


def extract_post(raw, origin, url):
    from bs4 import BeautifulSoup

    soup=BeautifulSoup(raw,"html.parser")
    canon=soup.find("link",rel="canonical")
    if canon and post_url(origin,canon.get("href",""))!=url:
        return None,"canonical_hold"
    title_node=soup.find("meta",property="og:title")
    title=(title_node.get("content","").strip() if title_node else "")
    if not title and soup.h1:
        title=soup.h1.get_text(" ",strip=True)
    author=soup.find("meta",attrs={"name":"author"})
    author_name=author.get("content","") if author else ""
    # Author confirmation may also come from the publication's visible byline.
    byline=soup.select_one(".byline-names, .byline, .author-name")
    if "ben goertzel" not in (author_name+" "+(byline.get_text(" ",strip=True) if byline else "")).casefold():
        return None,"author_hold"
    if classify(title)=="scope_hold":
        return None,"scope_hold"
    body=soup.select_one(".body.markup, .available-content .body, article .post-content")
    if body is None:
        return None,"body_unavailable"
    if soup.select_one(".paywall, .paywall-cta, .paywall-banner, [data-testid='paywall']"):
        return None,"paywall_hold"
    # Only explicit article-level permissive license evidence is a candidate;
    # publication footer copyright and default public access confer no training approval.
    license_links=[]
    for a in body.find_all("a",href=True):
        href=a["href"]
        if CC.fullmatch(href) and "license" in a.get_text(" ",strip=True).casefold():
            license_links.append(href)
    declared=sorted(set(license_links))
    primary=[]
    for a in body.find_all("a",href=True):
        p=urllib.parse.urlsplit(urllib.parse.urljoin(url,a["href"]))
        if p.scheme=="https" and p.hostname in {"arxiv.org","github.com","drive.google.com",
                                                "zenodo.org","osf.io","doi.org"}:
            # Only source pointers; no linked content download or permission inference.
            primary.append(urllib.parse.urlunsplit(("https",p.netloc,p.path,p.query,"")))
    for el in body.select("script, style, nav, iframe, button, .subscribe-widget, .captioned-image-container"):
        el.decompose()
    text="\n".join(s.strip() for s in body.get_text("\n").splitlines() if s.strip())
    if len(text)<1000 or SECRET.search(text) or PRIVATE_PATH.search(text):
        return None,"text_hold"
    # Explicit licenses in prose are often references rather than the post's own
    # license. Always hold until a reviewer verifies scope.
    return {"title":title,"source_url":url,"author":"Ben Goertzel",
            "possible_license_links":declared,"linked_research_urls":sorted(set(primary)),
            "text_sha256":sha(text.encode()),"response_sha256":sha(raw),
            "rights_status":"training_rights_review_required"},text


def audit_substack(out):
    from bs4 import BeautifulSoup

    spec=PLAN["eurykosmotron"]
    origin=spec["origin"]
    counts, posts, issues=Counter(),{},[]
    for seed in spec["seeds"]:
        posts[seed["url"]]={"source_url":seed["url"],"topic":seed["topic"],"source":"verified_seed"}
    try:
        site=Site(origin,spec["minimum_delay_seconds"])
    except ProviderHold as exc:
        site=None
        issues.append({"source":origin,"status":"provider_hold","reason":str(exc)})
    # Sitemap is an official index; it is an inventory of links, not a body corpus.
    if site:
        for url in [spec["archive_url"],*spec["sitemap_urls"]]:
            try:
                raw=site.fetch(url,5_000_000)
                soup=BeautifulSoup(raw,"html.parser")
                n=0
                for a in soup.find_all("a",href=True):
                    target=post_url(origin,a["href"])
                    title=a.get_text(" ",strip=True)
                    if target and 3<=len(title)<=500:
                        old=posts.get(target,{})
                        posts[target]={**old,"source_url":target,"title":title,
                                       "classification":classify(title),"discovered_from":url}
                        n+=1
                issues.append({"source":url,"status":"ok","links":n,"sha256":sha(raw)})
            except ProviderHold as exc:
                issues.append({"source":url,"status":"provider_hold","reason":str(exc)})
                site=None
                break
            except (OSError,ValueError) as exc:
                issues.append({"source":url,"status":"source_hold","error":type(exc).__name__})
    tok=tokenizer()
    seen=set()
    indexed=out/"article-inventory.jsonl"
    measured=out/"measured-technical-posts.jsonl"
    with indexed.open("w",encoding="utf-8") as f, measured.open("w",encoding="utf-8") as m:
        for url,r in sorted(posts.items()):
            emit(f,{**r,"rights_status":"training_rights_review_required","training_ready":False})
        counts["discovered_unique_urls"]=len(posts)
        if site:
            ordered=sorted(posts.values(),key=lambda r:(
                0 if r.get("source")=="verified_seed" else 1 if r.get("classification")=="technical_candidate" else 2,
                r["source_url"]))
            for r in ordered:
                if counts["attempted"]>=spec["max_posts"]:
                    break
                if r.get("source")!="verified_seed" and r.get("classification")!="technical_candidate":
                    counts["scope_or_manual_review"]+=1
                    continue
                counts["attempted"]+=1
                try:
                    raw=site.fetch(r["source_url"],5_000_000)
                    record, text=extract_post(raw,origin,r["source_url"])
                    if record is None:
                        counts[text]+=1
                        continue
                    if record["text_sha256"] in seen:
                        counts["exact_hold"]+=1
                        continue
                    seen.add(record["text_sha256"])
                    n=len(tok.encode(text,add_special_tokens=False).ids)
                    counts["measured_rows"]+=1
                    counts["measured_research_only_positions"]+=n
                    emit(m,{**record,"positions":n,"lane":"research_taste",
                            "training_ready":False,"admitted_positions":0})
                except ProviderHold as exc:
                    issues.append({"source":r["source_url"],"status":"provider_hold","reason":str(exc)})
                    break
                except (OSError,ValueError,KeyError) as exc:
                    counts["source_hold"]+=1
                    issues.append({"source":r["source_url"],"status":"source_hold",
                                   "error":type(exc).__name__})
    return {"counts":dict(counts),"source_status":issues,
            "inventory_sha256":sha(indexed.read_bytes()),"measured_index_sha256":sha(measured.read_bytes()),
            "candidate_positions":0,"boundary":"Public accessible articles only; raw measured positions are "
            "research inventory, not training candidates. No comments, subscriber material or access workarounds."}


def self_test():
    assert canonical_url("https://youtu.be/7vsYIlukqn0?t=10")=="https://www.youtube.com/watch?v=7vsYIlukqn0"
    assert canonical_url("https://example.org/p?id=1&utm_source=x")=="https://example.org/p?id=1"
    c=Components(4)
    c.join(2,3)
    c.join(1,2)
    assert c.find(1)==c.find(3) and c.find(0)!=c.find(1)
    assert post_url(PLAN["eurykosmotron"]["origin"],"/p/hyperseed-v2")
    assert not post_url(PLAN["eurykosmotron"]["origin"],"https://elsewhere.example/p/hyperseed-v2")
    assert classify("Tensor Logic for Bridging Neural and Symbolic AI")=="technical_candidate"
    assert classify("Pwn.ai experiments with Omega, finds critical Linux kernel flaw")=="scope_hold"
    print("PASS: URL identity, event components and scope fixtures")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=("levinverse","eurykosmotron"))
    p.add_argument("--out",type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    need(a.source and a.out,"source/out required")
    a.out.mkdir(parents=True,exist_ok=False)
    result=audit_levin(a.out) if a.source=="levinverse" else audit_substack(a.out)
    receipt={"schema":"aleph.levinverse-eurykosmotron.receipt.v1","source":a.source,**result,
             "plan_sha256":sha((HERE/"levinverse-eurykosmotron-plan.json").read_bytes()),
             "tokenizer_sha256":PLAN["tokenizer_sha256"],"admitted_positions":0,"training_ready":False}
    dump(a.out/"receipt.json",receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in {"components","source_status"}}),flush=True)


if __name__=="__main__":
    main()
