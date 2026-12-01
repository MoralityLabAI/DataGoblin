"""Retokenize verified DG-TASTE releases and prepare review-cleared Aleph candidates.

This is not admission, packing, semantic deduplication, or training authorization.
The audit mode never writes admission-ready candidate parts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from collect_candidates import PartWriter
from verify_custody import PLAN

from datagoblin.training_gym import taste_corpus as corpus
from datagoblin.training_gym import taste_recover as recover
from datagoblin.training_gym import taste_segments as segments

SCHEMA = "aleph.dg-taste-candidate-audit.v1"
REVIEW_SCHEMA = "aleph.dg-taste-document-review.v1"
TOKENIZER_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TOKENIZER_REPO = "HuggingFaceTB/SmolLM2-135M"
TOKENIZER_SHA = PLAN["geometry"]["tokenizer_sha256"]
CONTEXT = PLAN["geometry"]["context"]
VIEW_CAP = PLAN["admission"]["max_views_per_root"]
MIN_TOKENS = 32
HEX32 = re.compile(r"^[0-9a-f]{32}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
KINDS = {"complete_request": 0, "action": 1, "proof_transport": 2, "certificate": 3}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_frozen(path):
    import tokenizers

    require(corpus.file_summary(path)["sha256"] == TOKENIZER_SHA, "wrong Aleph tokenizer bytes")
    require(tokenizers.__version__ == "0.22.2", "wrong tokenizer implementation")
    tok = tokenizers.Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    require(tok.get_vocab_size() == 49152, "wrong vocabulary")
    require(tok.encode("∀ x, x = x", add_special_tokens=False).ids == [
        22052, 218, 1792, 28, 1792, 446, 1792
    ], "wrong Unicode fixture")
    require(0 not in tok.encode("<|endoftext|>", add_special_tokens=False).ids, "control-token interpretation")
    return tok


def token_identity(tok, text):
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype="<u4")
    require(ids.ndim == 1 and ids.size > 0 and int(ids.max()) < 49152, "invalid production tokens")
    require(not np.any(ids == 0), "unexpected end-of-text control token")
    return int(ids.size), hashlib.sha256(ids.tobytes()).hexdigest()


def source_rows(source, meta, measure):
    """Read only manifest-attested shards and verify all recorded reference counts."""
    require(meta["schema"] == recover.VERSION and meta["split"] == "train", "not recovered train release")
    require(HEX40.fullmatch(meta["source_commit"]), "unpinned source commit")
    require(meta.get("admission") == "candidate_only", "unexpected admission claim")
    files, hashes = set(), set()
    totals = Counter()
    identities = {}
    for shard in sorted(meta["shards"], key=lambda x: x["file"]):
        name = shard["file"]
        require(name not in files, "duplicate shard")
        files.add(name)
        path = segments.validate_shard(source, shard)
        n, refs, size = 0, 0, 0
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                row = json.loads(line)
                require(row["schema"] == recover.VERSION and row["split"] == "train", "wrong row schema or split")
                stage, level = row["stage"], row["level"]
                require(stage in corpus.STAGES and level in corpus.STAGES[stage][1], "unknown context")
                require(HEX32.fullmatch(row["source_id"]), "invalid parent identity")
                require(HEX64.fullmatch(row["source_sha256"]), "invalid parent digest")
                require(row["lane"] in ("research_trace", "decision_supervision"), "unknown lane")
                require(row["disposition"] in ("candidate", "quarantine"), "unknown disposition")
                group = row["lane"]+"-"+row["disposition"]
                require(name == f"taste{stage:02d}-l{level}-{group}.jsonl", "wrong shard identity")
                text = row["text"]
                encoded = text.encode("utf-8")
                sha = corpus.digest(encoded)
                count = measure(text)
                require(sha == row["sha256"] and count == row["text_tokens"], "source text accounting mismatch")
                require(sha not in hashes, "duplicate source text")
                hashes.add(sha)
                root_key = (stage, row["source_id"], row["lane"])
                identity = (level, row["source_sha256"])
                require(identities.setdefault(root_key, identity) == identity, "inconsistent parent identity")
                n += 1
                refs += count
                size += len(encoded)
                totals.update({group+"_documents": 1, group+"_tokens": count, group+"_text_bytes": len(encoded)})
                yield name, line_number, row
        require((n, refs, size) == (shard["documents"], shard["tokens"], shard["text_bytes"]), "shard totals mismatch")
    expected = {k: v for k, v in meta["totals"].items() if k.startswith(("research_trace-", "decision_supervision-"))}
    require(dict(totals) == expected, "manifest totals mismatch")


def rank(rec):
    """Prefer self-contained decisions, then deterministic diverse receipt views."""
    return KINDS.get(rec["kind"], 0), rec["sha256"]


def select_views(records, cap=None, view_cap=VIEW_CAP):
    """Exact token dedup and deterministic <=4 views per original episode/stream.

    Partial root coverage is deliberately allowed here for next-token learning;
    these independent views are not advertised as complete interactive rollouts.
    """
    require(view_cap == VIEW_CAP, "campaign view cap differs")
    eligible = [r for r in records if r["lane"] == "research_trace" and r["disposition"] == "candidate"
                and r["aleph_tokens"] >= MIN_TOKENS and (cap is None or r["aleph_tokens"] <= cap)]
    groups = defaultdict(list)
    seen_tokens = set()
    duplicates = []
    for rec in sorted(eligible, key=lambda r: (rank(r), r["root"])):
        key = rec["token_sha256"]
        if key in seen_tokens:
            duplicates.append(rec)
            continue
        seen_tokens.add(key)
        groups[rec["root"]].append(rec)
    selected = []
    for root in sorted(groups):
        # One view per turn/step before filling unused slots. All selected
        # fragments retain the same canonical root, even across contexts.
        remaining = sorted(groups[root], key=rank)
        used_turns = set()
        deferred = []
        chosen = []
        for rec in remaining:
            turn = rec["turn"]
            if turn is None or turn not in used_turns:
                if len(chosen) < view_cap:
                    chosen.append(rec)
                    if turn is not None:
                        used_turns.add(turn)
                else:
                    deferred.append(rec)
            else:
                deferred.append(rec)
        chosen.extend(deferred[:view_cap-len(chosen)])
        selected.extend(chosen)
    chosen_ids = {r["sha256"] for r in selected}
    other = [r for items in groups.values() for r in items if r["sha256"] not in chosen_ids]
    return selected, {"eligible_documents": len(eligible),
                      "eligible_tokens": sum(r["aleph_tokens"] for r in eligible),
                      "exact_duplicate_documents": len(duplicates),
                      "exact_duplicate_tokens": sum(r["aleph_tokens"] for r in duplicates),
                      "view_cap_excluded_documents": len(other),
                      "view_cap_excluded_tokens": sum(r["aleph_tokens"] for r in other)}


def summarize(records):
    by_stage = defaultdict(Counter)
    groups = Counter()
    for r in records:
        group = r["lane"]+"-"+r["disposition"]
        n = r["aleph_tokens"]
        groups.update({group+"_documents": 1, group+"_aleph_tokens": n})
        by_stage[r["stage"]].update(documents=1, aleph_tokens=n)
    return {"documents": len(records), "aleph_tokens": sum(r["aleph_tokens"] for r in records),
            "roots": len({r["root"] for r in records}), "by_group": dict(groups),
            "by_stage": {str(k): dict(v) for k, v in sorted(by_stage.items())}}


def review_manifest(path, source_sha, meta, uri):
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(obj.get("schema") == REVIEW_SCHEMA, "wrong review schema")
    require(obj.get("release_manifest_sha256") == source_sha, "review bound to different release")
    require(obj.get("source_uri") == uri and obj.get("source_revision") == meta["source_commit"],
            "review source differs")
    require(obj.get("rights_status") == "cleared" and obj.get("custody") == "train", "rights/custody not approved")
    require(obj.get("semantic_lineage_reviewed") is True and obj.get("benchmark_exclusions_reviewed") is True,
            "operator semantic and benchmark review required")
    for k in ("rights", "reviewer", "review_date"):
        require(isinstance(obj.get(k), str) and obj[k].strip(), "missing review attestation")
    approved = obj.get("approved_text_sha256")
    require(isinstance(approved, list) and bool(approved) and all(
        isinstance(x, str) and HEX64.fullmatch(x) for x in approved
    ), "explicit reviewed document hashes required")
    require(len(approved) == len(set(approved)), "duplicate review hash")
    return obj, corpus.digest(raw)


def candidate(row, rec, meta, uri, review, review_sha):
    """Compatible with next-1150m intake.reject_reason and PartWriter."""
    verification = "dg_taste_procedural_reference"
    if row["origin"] == "segment":
        verification = "dg_taste_public_receipt_replay"
    elif row["origin"] == "quarantine_recovery":
        verification = "dg_taste_public_certificate_replay"
    elif row["origin"] == "compact_projection":
        verification = "dg_taste_verified_partial_request_projection"
    return {
        "doc_id": corpus.digest((rec["root"]+":"+rec["sha256"]).encode()),
        "root": rec["root"], "canonical_root": rec["root"], "lineage": rec["root"],
        "family": f'dg-taste-{rec["stage"]:02d}-l{rec["level"]:02d}',
        "lane": "research_taste", "parent_lane": "research_taste",
        "objective": "next_token", "view": rec["kind"], "verification": verification,
        "source_repo": "MoralityLabAI/DataGoblin", "source_uri": uri,
        "source_revision": meta["source_commit"], "source_path": f'{rec["file"]}:{rec["line"]}',
        "source_sha256": rec["sha256"], "parent_text_sha256": row["source_sha256"],
        "rights": review["rights"], "rights_status": "cleared", "review_receipt_sha256": review_sha,
        "custody": "train", "text": row["text"], "aleph_token_sha256": rec["token_sha256"],
        "aleph_tokens_audited": rec["aleph_tokens"],
    }


def export(source, dest, tok, reference_measure, reference_info, uri, expected_commit, review_path=None):
    require(not dest.exists() and bool(uri), "invalid destination or source URI")
    raw = (source/"manifest.json").read_bytes()
    meta = json.loads(raw)
    source_sha = corpus.digest(raw)
    require(meta["source_commit"] == expected_commit, "source commit differs")
    require(meta["tokenizer"] == reference_info, "reference tokenizer differs")
    require(CONTEXT == 2048 and VIEW_CAP == 4, "unexpected campaign geometry")
    records = []
    for file, line, row in source_rows(source, meta, reference_measure):
        count, token_sha = token_identity(tok, row["text"])
        records.append({
            "file": file, "line": line, "stage": row["stage"], "level": row["level"],
            "lane": row["lane"], "disposition": row["disposition"], "source_id": row["source_id"],
            "source_sha256": row["source_sha256"], "sha256": row["sha256"],
            "root": f'dg-taste:{row["stage"]:02d}:{row["source_id"]}',
            "kind": row.get("kind", "document"), "turn": row.get("turn", row.get("recovery_index")),
            "reference_tokens": row["text_tokens"], "aleph_tokens": count, "token_sha256": token_sha,
        })
    strict, strict_counts = select_views(records, CONTEXT)
    stream, stream_counts = select_views(records)
    strict_ids = {r["sha256"] for r in strict}
    stream_ids = {r["sha256"] for r in stream}
    per_stage = Counter()
    for r in strict:
        per_stage[r["stage"]] += r["aleph_tokens"]
    balance = recover.balanced_plan(per_stage) if len(per_stage) >= 5 else None
    approval, approval_sha = None, None
    if review_path is not None:
        approval, approval_sha = review_manifest(review_path, source_sha, meta, uri)
        approved = set(approval["approved_text_sha256"])
        require(approved <= strict_ids, "review contains hashes outside strict selected set")
    else:
        approved = set()
    emitted = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".taste-aleph-", dir=dest.parent) as tmp:
        out = Path(tmp)/"package"
        out.mkdir()
        with (out/"inventory.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(corpus.canonical({**rec, "strict_selected": rec["sha256"] in strict_ids,
                                          "stream_selected": rec["sha256"] in stream_ids})+"\n")
        if approval is not None:
            writer = PartWriter(out/"candidates"/"research_taste"/("dg-taste-"+source_sha[:16]))
            selected = {r["sha256"]: r for r in strict if r["sha256"] in approved}
            for _, _, row in source_rows(source, meta, reference_measure):
                rec = selected.get(row["sha256"])
                if rec is None:
                    continue
                require(token_identity(tok, row["text"]) == (rec["aleph_tokens"], rec["token_sha256"]),
                        "source changed between audit and export")
                writer.write(candidate(row, rec, meta, uri, approval, approval_sha))
                emitted.append(rec)
            writer.close()
            require(len(emitted) == len(approved), "approved row missing")
        report = {
            "schema": SCHEMA, "source_manifest_sha256": source_sha, "source_commit": meta["source_commit"],
            "source_uri": uri, "reference_tokenizer": reference_info,
            "aleph_tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV, "sha256": TOKENIZER_SHA,
                               "implementation": "tokenizers==0.22.2", "special_tokens": False,
                               "printed_control_tokens_as_text": True},
            "context": CONTEXT, "max_views_per_parent": VIEW_CAP, "minimum_tokens": MIN_TOKENS,
            "full_retokenized": summarize(records),
            "strict_context": {**strict_counts, "selected": summarize(strict)},
            "stream_sensitivity_only": {**stream_counts, "selected": summarize(stream)},
            "strict_stage_balance_expected_only": balance,
            "review_receipt_sha256": approval_sha, "emitted_review_cleared_candidates": summarize(emitted),
            "admitted_positions": 0, "training_ready": False,
            "status": "review_cleared_candidates_not_admitted" if approval else "audit_only_no_candidate_parts",
            "inventory": corpus.file_summary(out/"inventory.jsonl"),
            "limitations": ["No semantic or historical corpus clearance performed.",
                            "Stream sensitivity permits packer cuts and is never emitted here.",
                            "Decision supervision excluded from next-token candidate parts.",
                            "Selected partial parent views are not complete rollout sequences.",
                            "Actual admission must use verified custody and sampled token-window checks."],
        }
        (out/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        require(not dest.exists(), "destination appeared")
        out.rename(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--review", type=Path, help="operator-approved exact document review; omit to audit only")
    args = parser.parse_args(argv)
    source = args.input.resolve()
    info = json.loads((source/"manifest.json").read_text(encoding="utf-8"))["tokenizer"]
    require(info["kind"] == "reference_tiktoken", "adapter requires a reference-counted recovered release")
    measure, actual = corpus.tokenizer(encoding=info["encoding"])
    tok = load_frozen(args.tokenizer)
    result = export(source, args.output.resolve(), tok, measure, actual, args.source_uri,
                    args.expected_source_commit, args.review)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
