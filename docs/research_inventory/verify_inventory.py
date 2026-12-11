"""Validate the published research inventory and optional local source snapshot.

This checks source custody and index consistency. It runs no experiment and
does not treat a source author's numerical result as independently reproduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from build_inventory import normalize_url, pinned_url


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def git_blob(content: str) -> str:
    data = content.encode("utf-8")
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def verify(root: Path, documents: Path | None, retry: Path | None, prs: Path | None) -> dict:
    manifest = read(root / "inventory_manifest.json")["files"]
    for name, digest in manifest.items():
        require(Path(name).name == name, f"Unsafe manifest path: {name}")
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, f"Digest mismatch: {name}")
    index = read(root / "datagoblin_prs.json")
    coverage = read(root / "coverage.json")
    rows = index["pull_requests"]
    require(index["summary"] == coverage, "Coverage differs from PR index")
    by_pr = {row["number"]: row for row in rows}
    require(len(by_pr) == len(rows) == coverage["pr_count"], "Duplicate or missing PR records")
    require(sum(row["state"] == "open" for row in rows) == coverage["open_count"], "Open PR count differs")
    require(sum(bool(row["merged_at"]) for row in rows) == coverage["merged_count"], "Merged PR count differs")
    require(
        coverage["pagination"]["empty_terminal_page"] > max(coverage["pagination"]["nonempty_pages"]),
        "PR pagination lacks an empty terminal page",
    )
    by_doc = {}
    for row in rows:
        require(re.fullmatch(r"[0-9a-f]{40}", row["head_sha"]) is not None, "Invalid PR head SHA")
        require(row["file_list_complete"], f"Incomplete path listing: PR {row['number']}")
        require(len(row["changed_files"]) == len(set(row["changed_files"])), "Duplicate changed path")
        for doc in row["documents"]:
            key = (row["number"], doc["path"])
            require(key not in by_doc, f"Duplicate document record: {key}")
            require(doc["head_sha"] == row["head_sha"], f"Document/PR source mismatch: {key}")
            require(doc["url"] == pinned_url(doc["head_sha"], doc["path"]), f"Unpinned document URL: {key}")
            require(doc["path"] in row["changed_files"], f"Document absent from changed paths: {key}")
            require(re.fullmatch(r"[0-9a-f]{40}", doc["blob_sha"]) is not None, "Invalid blob SHA")
            by_doc[key] = doc
    require(len(by_doc) == coverage["retrieved_document_observations"], "Document count differs")
    require(
        len({doc["blob_sha"] for doc in by_doc.values()}) == coverage["unique_document_blobs"],
        "Unique blob count differs",
    )
    require(
        sum(bool(row["documents"]) for row in rows) == coverage["prs_with_retrieved_documents"],
        "PR document coverage differs",
    )
    require(
        sum(len(row["changed_files"]) for row in rows) == coverage["changed_path_observations"],
        "Changed-path count differs",
    )

    stages = read(root / "datagoblin_stages.json")["stages"]
    require(
        len(stages) == len({row["id"] for row in stages}) == coverage["identifier_count"],
        "Duplicate or missing stage identifiers",
    )
    for stage in stages:
        require(bool(stage["references"]), f"Unsourced identifier: {stage['id']}")
        for ref in stage["references"]:
            require(ref["pr"] in by_pr, f"Unknown stage PR: {ref['pr']}")
            if ref["kind"] == "document_heading":
                doc = by_doc[(ref["pr"], ref["path"])]
                require(ref["url"] == doc["url"], "Stage document URL differs")
                require(stage["id"] in doc["document_stage_mentions"], "Unindexed heading identifier")
            else:
                require(ref["kind"] == "pr_title", "Unknown stage evidence kind")
                require(stage["id"] in by_pr[ref["pr"]]["title_stage_ids"], "Unindexed title identifier")

    papers = read(root / "paper_references.json")["references"]
    urls = {row["canonical_url"] for row in papers}
    require(len(urls) == len(papers) == coverage["paper_reference_count"], "Duplicate scholarly links")
    for paper in papers:
        require(normalize_url(paper["canonical_url"]) == paper["canonical_url"], "Noncanonical scholarly URL")
        for source in paper["sources"]:
            require(by_doc[(source["pr"], source["path"])]["url"] == source["url"], "Unpinned paper source")

    verified = 0
    source_by_doc = {}
    if documents:
        snapshot = read(documents)["documents"]
        if retry:
            retried = read(retry)
            snapshot = [
                row for row in snapshot if (row["number"], row["path"]) != (retried["number"], retried["path"])
            ] + [retried]
        for doc in snapshot:
            key = (doc["number"], doc["path"])
            require(key not in source_by_doc, f"Duplicate raw document: {key}")
            require(git_blob(doc["content"]) == by_doc[key]["blob_sha"], f"Raw Git blob hash mismatch: {key}")
            source_by_doc[key] = doc
            verified += 1
        require(set(source_by_doc) == set(by_doc), "Source document coverage differs from published index")
    if prs:
        raw_rows = read(prs)["rows"]
        require({row["number"] for row in raw_rows} == set(by_pr), "PR source has gaps or surplus records")
        for row in raw_rows:
            published = by_pr[row["number"]]
            require(row["head_sha"] == published["head_sha"], "Raw PR head differs")
            require(set(row["changed_files"]) == set(published["changed_files"]), "Raw path coverage differs")

    campaign_path = root / "native_campaigns.json"
    campaigns = read(campaign_path)["campaigns"] if campaign_path.is_file() else []
    command_checks = 0
    for campaign in campaigns:
        source = campaign["source"]
        require(source["url"] == pinned_url(source["head_sha"], source["path"]), "Unpinned campaign source")
        require(campaign["native_model_status"] == "native_pending", "Inventory contains an unaudited model claim")
        for command in campaign["commands"]:
            require(command["executed_by_this_audit"] is False, "Inventory contains an execution claim")
            if source_by_doc and source["pr"]:
                doc = source_by_doc[(source["pr"], source["path"])]
                require(command["text"] in doc["content"], "Campaign command differs from source")
                require(
                    hashlib.sha256(doc["content"].encode()).hexdigest() == source["source_sha256"],
                    "Campaign document SHA-256 differs",
                )
                command_checks += 1
    return {
        "schema": "datagoblin.inventory_validation.v1",
        "result": "passed",
        "manifest_files_checked": len(manifest),
        "pr_records_checked": len(rows),
        "changed_path_observations_checked": coverage["changed_path_observations"],
        "document_locators_checked": len(by_doc),
        "raw_document_git_blob_hashes_checked": verified,
        "identifier_records_checked": len(stages),
        "canonical_scholarly_links_checked": len(papers),
        "native_campaign_records_checked": len(campaigns),
        "verbatim_campaign_commands_checked": command_checks,
        "missing_pr_numbers_in_issue_sequence": sorted(set(range(1, max(by_pr) + 1)) - set(by_pr)),
        "numeric_gap_note": "GitHub issues and PRs share numbering; absence from an issue number is not a PR omission.",
        "experiment_replay_status": "No historical experiment or provider campaign was run by this validator.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--retried-document", type=Path)
    parser.add_argument("--prs", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.inventory, args.documents, args.retried_document, args.prs)
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
