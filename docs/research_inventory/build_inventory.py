"""Compile public PR metadata into a source-linked research inventory.

Raw provider responses and full document text are operator-local inputs. The
published output contains metadata, identifiers, and citation locators only.
This compiler never treats a successful retrieval as an experiment replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

REPOSITORY = "MoralityLabAI/DataGoblin"
SCHEMA = "datagoblin.research_inventory.v1"
IDENTIFIER = re.compile(r"(?<![A-Za-z0-9])([A-Z][A-Z0-9]*(?:-[A-Z][A-Z0-9]*)*-\d{1,3}[A-Z]?)(?![A-Za-z0-9])")
RANGE = re.compile(r"([A-Z][A-Z0-9]*(?:-[A-Z][A-Z0-9]*)*)-(\d{2,3})(?:[\u2013\u2212]|\.\.|-)(\d{2,3})")
ARXIV = re.compile(r"(?:arxiv(?:\s*:|\.org/(?:abs|html|pdf)/))\s*(\d{4}\.\d{4,5})(v\d+)?", re.I)
URL = re.compile(r"https?://[^\s<>\"`]+")
LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s]+?)\)")
SHA = re.compile(r"[0-9a-f]{40}")
PAPER_HOSTS = {
    "arxiv.org",
    "doi.org",
    "proceedings.mlr.press",
    "aclanthology.org",
    "openreview.net",
    "transformer-circuits.pub",
}


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def pinned_url(head: str, path: str) -> str:
    if not SHA.fullmatch(head) or path.startswith("/") or ".." in Path(path).parts:
        raise ValueError("invalid source locator")
    return f"https://github.com/{REPOSITORY}/blob/{head}/{quote(path, safe='/._-')}"


def ids(text: str) -> set[str]:
    text = re.sub(r"metta", "METTA", text, flags=re.I)
    found = set(IDENTIFIER.findall(text))
    found.update(re.findall(r"\bFG-X5(?:\.\d+)?\b", text))
    for prefix, start, end in RANGE.findall(text):
        low, high = int(start), int(end)
        if 0 <= high - low <= 99:
            found.update(f"{prefix}-{i:0{len(start)}d}" for i in range(low, high + 1))
    for match in re.finditer(r"([A-Z][A-Z0-9]*(?:-[A-Z][A-Z0-9]*)*)-(\d{2})(/\d{2})+", text):
        suffixes = re.findall(r"\d{2}", match.group(0).split("-", 1)[1])
        found.update(f"{match.group(1)}-{suffix}" for suffix in suffixes)
    return found - {"AVX-512", "SHA-256"}


def category(title: str, paths: list[str]) -> str:
    text = title.lower()
    if re.search(r"ruff|lint|newline|mascot|install datagoblin|remove local_research", text):
        return "maintenance"
    if re.search(
        r"corpus|intake|source registry|source audit|candidate tranche|pretraining source|"
        r"lean inventory|tokenizer|token.matched",
        text,
    ):
        return "corpus_and_provenance"
    if re.search(r"authority|approval|jinn|cais|privacy|attack.path", text):
        return "authority_and_control"
    if re.search(
        r"goblinbench|research.verifier|research desk|research policy|research.manager|godel|"
        r"allocation|goose|researcher|research handoff",
        text,
    ):
        return "research_operator"
    if re.search(r"causal|spectral|weight.audit|wa-\d|bpd|holonomy|adjoint|dom-rlt|sae|mechanism|mechanistic", text):
        return "mechanisms_and_geometry"
    if re.search(r"runtime|npu|xdna|cuda|floodgate|fg-|native.*inference|cpu.loop|memory|molt|mms|cache", text):
        return "runtime_and_memory"
    if re.search(
        r"lean|mathlib|proof|metamath|arithmetic|conjecture|horn|certificate|research taste|"
        r"induction|meTta|basal|storyworld|game",
        text,
        re.I,
    ):
        return "verified_problem_solving"
    if any(path.startswith(("training/", "pre-train/")) for path in paths):
        return "training_and_distillation"
    return "other_research_or_infrastructure"


def normalize_url(raw: str) -> str | None:
    raw = raw.rstrip(".,;:|")
    while raw.endswith(")") and raw.count(")") > raw.count("("):
        raw = raw[:-1]
    raw = raw.rstrip("]}")
    arxiv = ARXIV.search(raw)
    if arxiv:
        return "https://arxiv.org/abs/" + arxiv.group(1)
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if host not in PAPER_HOSTS or not parts.path.strip("/"):
        return None
    if host == "openreview.net" and parts.path not in {"/forum", "/pdf"} and not parts.path.startswith("/pdf/"):
        return None
    if host == "doi.org" and not parts.path.startswith("/10."):
        return None
    return urlunsplit(("https", host, parts.path, parts.query, ""))


def cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def build(pr_source: Path, doc_source: Path, out: Path, retry_source: Path | None) -> dict:
    source = json.loads(pr_source.read_text(encoding="utf-8"))
    rows = source["rows"]
    source_docs = json.loads(doc_source.read_text(encoding="utf-8"))
    documents = source_docs["documents"]
    failures = source_docs.get("failures", [])
    if retry_source:
        retry = json.loads(retry_source.read_text(encoding="utf-8"))
        documents = [d for d in documents if (d["number"], d["path"]) != (retry["number"], retry["path"])] + [retry]
        failures = [d for d in failures if (d["number"], d["path"]) != (retry["number"], retry["path"])]
    source_by_pr: dict[int, list[dict]] = defaultdict(list)
    by_stage: dict[str, list[dict]] = defaultdict(list)
    references: dict[str, dict] = {}
    for doc in documents:
        url = pinned_url(doc["head"], doc["path"])
        text = doc["content"]
        headings = [line.lstrip("# ").strip() for line in text.splitlines() if re.match(r"^#{1,3} ", line)]
        document_ids = sorted(set().union(*(ids(heading) for heading in headings)))
        source_by_pr[doc["number"]].append(
            {
                "path": doc["path"],
                "head_sha": doc["head"],
                "blob_sha": doc["sha"],
                "url": url,
                "document_stage_mentions": document_ids,
                "review": "retrieved_and_indexed",
            }
        )
        for stage in document_ids:
            by_stage[stage].append({"pr": doc["number"], "kind": "document_heading", "path": doc["path"], "url": url})
        titles = {}
        for title, raw in LINK.findall(text):
            canonical = normalize_url(raw)
            if canonical and title.lower() not in {"paper", "source", "pdf", "here", "link", "this", "source paper"}:
                titles.setdefault(canonical, title)
        candidates = set(filter(None, (normalize_url(raw) for raw in URL.findall(text))))
        candidates.update("https://arxiv.org/abs/" + match.group(1) for match in ARXIV.finditer(text))
        for canonical in sorted(candidates):
            record = references.setdefault(
                canonical,
                {
                    "canonical_url": canonical,
                    "repository_title_candidates": [],
                    "sources": [],
                    "title_status": "repository_mention_only",
                    "inference_status": "explicit_reference_mention",
                },
            )
            if canonical in titles and titles[canonical] not in record["repository_title_candidates"]:
                record["repository_title_candidates"].append(titles[canonical])
            record["sources"].append(
                {
                    "pr": doc["number"],
                    "path": doc["path"],
                    "url": url,
                    "relation": "bibliography_context"
                    if doc["path"].startswith("papers/")
                    else "experiment_document_reference",
                }
            )
    published = []
    for pr in sorted(rows, key=lambda row: row["number"]):
        number = pr["number"]
        title_ids = sorted(ids(pr["title"]))
        for stage in title_ids:
            by_stage[stage].append({"pr": number, "kind": "pr_title", "url": pr["url"]})
        published.append(
            {
                key: pr[key]
                for key in (
                    "number",
                    "title",
                    "url",
                    "state",
                    "draft",
                    "created_at",
                    "updated_at",
                    "merged_at",
                    "head_ref",
                    "head_sha",
                    "base_ref",
                    "base_sha",
                    "merge_commit_sha",
                )
            }
            | {
                "category": category(pr["title"], pr["changed_files"]),
                "title_stage_ids": title_ids,
                "changed_files": sorted(pr["changed_files"]),
                "file_list_complete": pr["file_list_complete"],
                "documents": sorted(source_by_pr[number], key=lambda d: d["path"]),
                "results_evidence": "original_report_or_pr_claim; experiments_not_replayed_by_inventory",
                "public_record_id": f"DG-PR-{number:03d}",
            }
        )
    summary = {
        "schema": SCHEMA,
        "snapshot_date": "2026-12-11",
        "repository": REPOSITORY,
        "base_commit": "f76c5ada1a2f85c92c60a29e611965652faa1c94",
        "scope": "All visible PRs since repository PR inception; requested recent window begins 2026-11-01",
        "pr_count": len(published),
        "open_count": sum(p["state"] == "open" for p in published),
        "merged_count": sum(bool(p["merged_at"]) for p in published),
        "changed_path_observations": sum(len(p["changed_files"]) for p in published),
        "retrieved_document_observations": len(documents),
        "unique_document_blobs": len({d["sha"] for d in documents}),
        "prs_with_retrieved_documents": sum(bool(docs) for docs in source_by_pr.values()),
        "identifier_count": len(by_stage),
        "paper_reference_count": len(references),
        "failed_document_reads": failures,
        "pagination": {
            "page_size": 100,
            "nonempty_pages": source["pages"],
            "empty_terminal_page": source["empty_terminal_page"],
        },
        "evidence_scope": (
            "Metadata and source-document audit. Training, CPU/GPU campaign fits and "
            "historical receipt replay were not run by this inventory."
        ),
        "sensitive_material": (
            "Raw PR bodies, full source documents, conversations, credentials, model weights "
            "and hidden split material are excluded."
        ),
        "categories": dict(
            sorted((name, sum(p["category"] == name for p in published)) for name in {p["category"] for p in published})
        ),
    }
    dump(out / "datagoblin_prs.json", {"summary": summary, "pull_requests": published})
    dump(
        out / "datagoblin_stages.json",
        {
            "schema": SCHEMA,
            "scope": (
                "Index of explicit identifiers in PR titles and document headings; "
                "a mention does not establish a completed experiment."
            ),
            "stages": [
                {"id": stage, "references": sorted(refs, key=lambda r: (r["pr"], r["kind"], r.get("path", "")))}
                for stage, refs in sorted(by_stage.items())
            ],
        },
    )
    dump(out / "coverage.json", summary)
    dump(
        out / "paper_references.json",
        {
            "schema": "datagoblin.experiment_papers.v1",
            "scope": (
                "Deduplicated scholarly links explicitly mentioned in audited documents. "
                "Bibliography presence is recorded separately from an experimental source relationship."
            ),
            "references": [references[url] for url in sorted(references)],
        },
    )
    lines = [
        "# DataGoblin PR inventory",
        "",
        "Snapshot: 11 December 2026. Every visible PR is listed, including open research branches "
        "and maintenance changes. Source documents are linked at the captured PR head. "
        "Results remain author-reported unless a focused audit says otherwise.",
        "",
        "| PR | Category | Declared stages | Title | State | Documents retrieved |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for pr in published:
        state = "merged" if pr["merged_at"] else pr["state"] + (" draft" if pr["draft"] else "")
        lines.append(
            f"| [#{pr['number']}]({pr['url']}) | {pr['category']} | "
            f"{', '.join(pr['title_stage_ids']) or 'See title and document index'} | "
            f"[{cell(pr['title'])}](https://github.com/{REPOSITORY}/tree/{pr['head_sha']}) | "
            f"{state} | {len(pr['documents'])} |"
        )
    (out / "DATAGOBLIN_PRS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stage_lines = [
        "# DataGoblin campaign and stage identifiers",
        "",
        "Identifiers come from PR titles and document headings. This is a navigation index; "
        "several entries can describe one campaign, a dependency, a proposed stage or a "
        "historical comparison. Consult the source before counting completed experiments.",
        "",
        "| Identifier | PRs | Pinned document example |",
        "| --- | --- | --- |",
    ]
    for stage, refs in sorted(by_stage.items()):
        prs = sorted({ref["pr"] for ref in refs})
        documents_for_stage = [ref for ref in refs if "path" in ref]
        example = documents_for_stage[0] if documents_for_stage else None
        source_link = f"[{cell(example['path'])}]({example['url']})" if example else "PR title"
        pr_links = ", ".join(f"[#{n}](https://github.com/{REPOSITORY}/pull/{n})" for n in prs)
        stage_lines.append(f"| {stage} | {pr_links} | {source_link} |")
    (out / "DATAGOBLIN_STAGES.md").write_text("\n".join(stage_lines) + "\n", encoding="utf-8")
    manifest = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.iterdir())
        if path.is_file()
        and path.name
        in {
            "datagoblin_prs.json",
            "datagoblin_stages.json",
            "coverage.json",
            "paper_references.json",
            "DATAGOBLIN_PRS.md",
            "DATAGOBLIN_STAGES.md",
        }
    }
    dump(out / "inventory_manifest.json", {"schema": "datagoblin.inventory_manifest.v1", "files": manifest})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prs", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--retried-document", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(build(args.prs, args.documents, args.out, args.retried_document), indent=2))


if __name__ == "__main__":
    main()
