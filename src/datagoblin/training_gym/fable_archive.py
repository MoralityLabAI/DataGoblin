"""Phase 0: Research-only archival and forensic token audit of historical Fable campaigns.

Recovers complete raw response objects from Anthropic Message Batches endpoints
(zero additional API charges for GET /v1/messages/batches and results downloads),
cross-references local budget ledgers, deduplicates records, writes a compressed
research-only archive with SHA-256 manifests, and reports billed tokens, retained
visible tokens, retained returned thinking tokens, and unavailable content separately.

Strict custody: research_only, training_eligible=False. Never prints or stores secrets.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .dg_cotp_02.budget import (
    compute_actual_cost_micro_usd,
    load_anthropic_api_key,
)
from .dg_cotp_02.fable_client import (
    ANTHROPIC_BASE_URL,
    _anthropic_headers,
    extract_response_content,
)
from .dg_cotp_02.models import FABLE_PROVENANCE
from .lean_foundry_corpus import canonical, digest, sha_file

ARCHIVE_SCHEMA = "dg.fable_archive.v1"


def _load_aleph_counter(tokenizer_path: Path | None):
    if tokenizer_path is None or not tokenizer_path.is_file():
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    tok = Tokenizer.from_file(str(tokenizer_path))

    def count_tokens(text: str) -> int:
        if not text:
            return 0
        return len(tok.encode(text).ids)

    return count_tokens


def classify_campaign(custom_id: str, batch_wave: str = "") -> str:
    s = (custom_id + " " + batch_wave).lower()
    if "dglean01" in s or "dg_lean" in s:
        return "DG-LEAN-01"
    if "dg_rpg02" in s or "rpg02" in s:
        return "DG-RPG-02"
    if "dg_rpg01" in s or "gw-" in s or "rpg01" in s:
        return "DG-RPG-01"
    if "dg2-" in s or "wave1_pilot" in s or "wave1b_" in s or "wave2_explore" in s or "wave3_deep" in s or "wave4_cf" in s:
        return "DG-COTP-02"
    if "srs-" in s or "dg_srs" in s:
        return "DG-SRS-01"
    if "evalmath" in s or "pcb" in s or "proofcompact" in s:
        return "EvalMath-Synthetic-Foundry"
    return "Other-Fable-Campaign"


def parse_raw_batch_lines(
    *,
    batch_id: str,
    raw_lines: list[str],
    batch_meta: dict[str, Any] | None = None,
    ledger_meta: dict[str, Any] | None = None,
    raw_jsonl_sha256: str = "",
    token_counter=None,
) -> list[dict[str, Any]]:
    """Parse raw JSONL batch lines into normalized archival records while retaining full raw rows."""
    records: list[dict[str, Any]] = []
    b_created = (batch_meta or {}).get("created_at")
    b_ended = (batch_meta or {}).get("ended_at")
    l_wave = (ledger_meta or {}).get("wave", "")

    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        row = json.loads(line)
        cid = str(row.get("custom_id") or f"{batch_id}__row_{idx}")
        res = row.get("result") or {}
        rtype = str(res.get("type") or "unknown")
        if rtype == "succeeded":
            msg = res.get("message") or {}
            usage = dict(msg.get("usage") or {})
            ext = extract_response_content(msg)
            out_tok = int(usage.get("output_tokens", 0) or 0)
            in_tok = int(usage.get("input_tokens", 0) or 0)
            out_details = usage.get("output_tokens_details") or {}
            billed_thinking = int(out_details.get("thinking_tokens", 0) or 0)
            billed_non_thinking = max(0, out_tok - billed_thinking)
            vis_tok = token_counter(ext["visible_text"]) if token_counter else None
            ret_think_tok = token_counter(ext["returned_thinking_text"]) if token_counter else None
            cost_micro = compute_actual_cost_micro_usd(usage, mode="batch")
            rec = {
                "schema": ARCHIVE_SCHEMA,
                "custody": "research_only",
                "training_eligible": False,
                "campaign": classify_campaign(cid, l_wave),
                "batch_id": batch_id,
                "batch_created_at": b_created,
                "batch_ended_at": b_ended,
                "wave": l_wave or None,
                "custom_id": cid,
                "provider_message_id": msg.get("id"),
                "model": msg.get("model"),
                "result_type": rtype,
                "stop_reason": msg.get("stop_reason"),
                "stop_sequence": msg.get("stop_sequence"),
                "stop_details": msg.get("stop_details"),
                "truncated": ext["truncated"],
                "refused": ext["refused"],
                "usage": usage,
                "billed_input_tokens": in_tok,
                "billed_output_tokens": out_tok,
                "billed_thinking_tokens": billed_thinking,
                "billed_non_thinking_output_tokens": billed_non_thinking,
                "reconciled_batch_micro_usd": cost_micro,
                "visible_chars": ext["visible_chars"],
                "visible_words": len(ext["visible_text"].split()) if ext["visible_text"] else 0,
                "retained_visible_tokens_aleph": vis_tok,
                "returned_thinking_blocks_count": len(ext["thinking_blocks"]),
                "returned_thinking_chars": ext["returned_thinking_chars"],
                "retained_returned_thinking_tokens_aleph": ret_think_tok,
                "has_redacted_thinking": ext["has_redacted_thinking"],
                "thinking_content_unavailable": billed_thinking > 0 and ext["returned_thinking_chars"] == 0,
                "visible_text": ext["visible_text"],
                "thinking_blocks": ext["thinking_blocks"],
                "returned_thinking_text": ext["returned_thinking_text"],
                "raw_response": row,
                "raw_response_sha256": digest(row),
                "raw_batch_jsonl_sha256": raw_jsonl_sha256,
                "teacher_provenance": FABLE_PROVENANCE.to_dict(),
            }
        else:
            rec = {
                "schema": ARCHIVE_SCHEMA,
                "custody": "research_only",
                "training_eligible": False,
                "campaign": classify_campaign(cid, l_wave),
                "batch_id": batch_id,
                "batch_created_at": b_created,
                "batch_ended_at": b_ended,
                "wave": l_wave or None,
                "custom_id": cid,
                "provider_message_id": None,
                "model": None,
                "result_type": rtype,
                "stop_reason": None,
                "stop_sequence": None,
                "stop_details": None,
                "truncated": False,
                "refused": False,
                "error": res.get("error"),
                "usage": {},
                "billed_input_tokens": 0,
                "billed_output_tokens": 0,
                "billed_thinking_tokens": 0,
                "billed_non_thinking_output_tokens": 0,
                "reconciled_batch_micro_usd": 0,
                "visible_chars": 0,
                "visible_words": 0,
                "retained_visible_tokens_aleph": 0 if token_counter else None,
                "returned_thinking_blocks_count": 0,
                "returned_thinking_chars": 0,
                "retained_returned_thinking_tokens_aleph": 0 if token_counter else None,
                "has_redacted_thinking": False,
                "thinking_content_unavailable": False,
                "visible_text": "",
                "thinking_blocks": [],
                "returned_thinking_text": "",
                "raw_response": row,
                "raw_response_sha256": digest(row),
                "raw_batch_jsonl_sha256": raw_jsonl_sha256,
                "teacher_provenance": FABLE_PROVENANCE.to_dict(),
            }
        records.append(rec)
    return records


def build_deduplicated_archive(
    *,
    records: list[dict[str, Any]],
    batch_manifests: list[dict[str, Any]],
    ledger_audits: list[dict[str, Any]],
    out_dir: Path,
    tokenizer_sha256: str | None = None,
) -> dict[str, Any]:
    """Deduplicate archival records and write compressed research-only archive + SHA-256 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)

    deduped: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    duplicates_dropped = 0
    for rec in sorted(records, key=lambda r: (r.get("batch_created_at") or "", r["batch_id"], r["custom_id"])):
        dedup_key = (
            f"msg:{rec['provider_message_id']}"
            if rec.get("provider_message_id")
            else f"row:{rec['batch_id']}:{rec['custom_id']}:{rec['raw_response_sha256']}"
        )
        if dedup_key in seen_keys:
            duplicates_dropped += 1
            continue
        seen_keys.add(dedup_key)
        deduped.append(rec)

    archive_gz = out_dir / "fable_complete_archive.jsonl.gz"
    with gzip.open(archive_gz, "wt", encoding="utf-8", compresslevel=6) as gz:
        for rec in deduped:
            gz.write(canonical(rec) + "\n")

    # Separate accounting across all unique recovered records
    by_campaign: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "records": 0,
        "succeeded": 0,
        "non_succeeded": 0,
        "truncated_max_tokens": 0,
        "refused": 0,
        "billed_input_tokens": 0,
        "billed_output_tokens": 0,
        "billed_thinking_tokens": 0,
        "billed_non_thinking_output_tokens": 0,
        "reconciled_batch_micro_usd": 0,
        "retained_visible_chars": 0,
        "retained_visible_words": 0,
        "retained_visible_tokens_aleph": 0,
        "retained_returned_thinking_chars": 0,
        "retained_returned_thinking_tokens_aleph": 0,
        "records_with_thinking_content_unavailable": 0,
        "unavailable_thinking_tokens_billed": 0,
    })
    stop_reasons = Counter()
    result_types = Counter()
    models = Counter()

    totals = {
        "unique_records": len(deduped),
        "duplicates_dropped": duplicates_dropped,
        "succeeded_records": 0,
        "non_succeeded_records": 0,
        "truncated_max_tokens_records": 0,
        "refused_records": 0,
        "billed_input_tokens": 0,
        "billed_output_tokens": 0,
        "billed_thinking_tokens": 0,
        "billed_non_thinking_output_tokens": 0,
        "reconciled_batch_micro_usd": 0,
        "reconciled_batch_usd": 0.0,
        "retained_visible_chars": 0,
        "retained_visible_words": 0,
        "retained_visible_tokens_aleph": 0 if tokenizer_sha256 else None,
        "retained_returned_thinking_chars": 0,
        "retained_returned_thinking_tokens_aleph": 0 if tokenizer_sha256 else None,
        "records_with_thinking_content_unavailable": 0,
        "unavailable_thinking_tokens_billed": 0,
    }

    for rec in deduped:
        c = by_campaign[rec["campaign"]]
        c["records"] += 1
        result_types[rec["result_type"]] += 1
        if rec.get("stop_reason"):
            stop_reasons[rec["stop_reason"]] += 1
        if rec.get("model"):
            models[rec["model"]] += 1
        if rec["result_type"] == "succeeded":
            c["succeeded"] += 1
            totals["succeeded_records"] += 1
        else:
            c["non_succeeded"] += 1
            totals["non_succeeded_records"] += 1
        if rec.get("truncated"):
            c["truncated_max_tokens"] += 1
            totals["truncated_max_tokens_records"] += 1
        if rec.get("refused"):
            c["refused"] += 1
            totals["refused_records"] += 1

        for field in (
            "billed_input_tokens",
            "billed_output_tokens",
            "billed_thinking_tokens",
            "billed_non_thinking_output_tokens",
            "reconciled_batch_micro_usd",
        ):
            val = int(rec.get(field, 0) or 0)
            c[field] += val
            totals[field] += val

        c["retained_visible_chars"] += int(rec.get("visible_chars", 0) or 0)
        c["retained_visible_words"] += int(rec.get("visible_words", 0) or 0)
        totals["retained_visible_chars"] += int(rec.get("visible_chars", 0) or 0)
        totals["retained_visible_words"] += int(rec.get("visible_words", 0) or 0)

        c["retained_returned_thinking_chars"] += int(rec.get("returned_thinking_chars", 0) or 0)
        totals["retained_returned_thinking_chars"] += int(rec.get("returned_thinking_chars", 0) or 0)

        if tokenizer_sha256:
            vt = int(rec.get("retained_visible_tokens_aleph") or 0)
            tt = int(rec.get("retained_returned_thinking_tokens_aleph") or 0)
            c["retained_visible_tokens_aleph"] += vt
            c["retained_returned_thinking_tokens_aleph"] += tt
            totals["retained_visible_tokens_aleph"] += vt
            totals["retained_returned_thinking_tokens_aleph"] += tt

        if rec.get("thinking_content_unavailable"):
            c["records_with_thinking_content_unavailable"] += 1
            c["unavailable_thinking_tokens_billed"] += int(rec.get("billed_thinking_tokens", 0) or 0)
            totals["records_with_thinking_content_unavailable"] += 1
            totals["unavailable_thinking_tokens_billed"] += int(rec.get("billed_thinking_tokens", 0) or 0)

    totals["reconciled_batch_usd"] = round(totals["reconciled_batch_micro_usd"] / 1_000_000, 6)

    unavailable_batches = [b for b in batch_manifests if not b.get("recovered")]
    manifest = {
        "schema": ARCHIVE_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "custody": "research_only",
        "training_eligible": False,
        "archive_file": archive_gz.name,
        "archive_bytes": archive_gz.stat().st_size,
        "archive_sha256": sha_file(archive_gz),
        "aleph_tokenizer_sha256": tokenizer_sha256,
        "totals": totals,
        "result_types": dict(result_types),
        "stop_reasons": dict(stop_reasons),
        "models": dict(models),
        "by_campaign": {k: dict(v) for k, v in sorted(by_campaign.items())},
        "batches_total": len(batch_manifests),
        "batches_recovered": sum(1 for b in batch_manifests if b.get("recovered")),
        "batches_unavailable_or_in_progress": len(unavailable_batches),
        "batches": batch_manifests,
        "local_ledger_audits": ledger_audits,
        "accounting_notes": (
            "Billed output tokens (from provider usage.output_tokens) include billed thinking tokens "
            "(usage.output_tokens_details.thinking_tokens). Returned thinking blocks from Anthropic "
            "Message Batches may carry empty thinking text with cryptographic signatures when provider "
            "adaptive thinking is summarized/omitted; retained returned thinking tokens are measured "
            "strictly on non-empty returned thinking text and never conflated with billed thinking tokens."
        ),
    }
    manifest_path = out_dir / "archive_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def recover_all_historical_batches(
    *,
    out_dir: Path,
    ledger_paths: list[tuple[str, Path]] | None = None,
    aleph_tokenizer_path: Path | None = None,
    key_file: Path | None = None,
) -> dict[str, Any]:
    """Download every available historical Anthropic Message Batch raw payload and build the archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_batches"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Load local ledgers for cross-reference without storing absolute local paths in committed manifest
    ledger_batch_lookup: dict[str, dict[str, Any]] = {}
    ledger_audits: list[dict[str, Any]] = []
    for label, lp in (ledger_paths or []):
        if not lp.is_file():
            continue
        ldata = json.loads(lp.read_text(encoding="utf-8"))
        for bid, binfo in (ldata.get("batches") or {}).items():
            ledger_batch_lookup.setdefault(bid, binfo)
        reqs = (ldata.get("requests") or {}).values()
        billed_think_sum = sum(
            int((r.get("usage") or {}).get("output_tokens_details", {}).get("thinking_tokens", 0) or 0)
            for r in reqs
        )
        ledger_audits.append({
            "ledger_label": label,
            "ledger_sha256": sha_file(lp),
            "summary": ldata.get("summary"),
            "batches_recorded": len(ldata.get("batches") or {}),
            "billed_thinking_tokens_in_ledger": billed_think_sum,
        })

    api_key = load_anthropic_api_key(key_file)
    headers = _anthropic_headers(api_key)

    batches_api: list[dict[str, Any]] = []
    after_id = None
    with httpx.Client(timeout=60.0) as client:
        while True:
            params: dict[str, Any] = {"limit": 100}
            if after_id:
                params["after_id"] = after_id
            resp = client.get(f"{ANTHROPIC_BASE_URL}/v1/messages/batches", headers=headers, params=params)
            if resp.status_code != 200:
                raise RuntimeError(f"Failed to list batches ({resp.status_code}): {resp.text[:400]}")
            payload = resp.json()
            data = payload.get("data") or []
            batches_api.extend(data)
            if not payload.get("has_more") or not data:
                break
            after_id = payload.get("last_id") or data[-1]["id"]

        token_counter = _load_aleph_counter(aleph_tokenizer_path)
        tok_sha = sha_file(aleph_tokenizer_path) if (aleph_tokenizer_path and aleph_tokenizer_path.is_file() and token_counter) else None

        all_records: list[dict[str, Any]] = []
        batch_manifests: list[dict[str, Any]] = []

        for b in sorted(batches_api, key=lambda x: (x.get("created_at") or "", x["id"])):
            bid = str(b["id"])
            status = b.get("processing_status")
            results_url = b.get("results_url")
            lmeta = ledger_batch_lookup.get(bid)
            b_entry: dict[str, Any] = {
                "batch_id": bid,
                "processing_status": status,
                "created_at": b.get("created_at"),
                "ended_at": b.get("ended_at"),
                "expires_at": b.get("expires_at"),
                "request_counts": b.get("request_counts"),
                "ledger_wave": (lmeta or {}).get("wave"),
                "recovered": False,
                "raw_gz_file": None,
                "raw_jsonl_sha256": None,
                "raw_gz_sha256": None,
                "records_parsed": 0,
            }
            if status == "ended" and results_url:
                res_resp = client.get(results_url, headers=headers, timeout=180.0)
                if res_resp.status_code == 200:
                    raw_bytes = res_resp.content
                    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
                    gz_path = raw_dir / f"raw_{bid}.jsonl.gz"
                    with gzip.open(gz_path, "wb", compresslevel=6) as gz:
                        gz.write(raw_bytes)
                    (raw_dir / f"status_{bid}.json").write_text(
                        json.dumps(b, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    recs = parse_raw_batch_lines(
                        batch_id=bid,
                        raw_lines=res_resp.text.splitlines(),
                        batch_meta=b,
                        ledger_meta=lmeta,
                        raw_jsonl_sha256=raw_sha,
                        token_counter=token_counter,
                    )
                    all_records.extend(recs)
                    b_entry.update({
                        "recovered": True,
                        "raw_gz_file": f"raw_batches/{gz_path.name}",
                        "raw_jsonl_bytes": len(raw_bytes),
                        "raw_gz_bytes": gz_path.stat().st_size,
                        "raw_jsonl_sha256": raw_sha,
                        "raw_gz_sha256": sha_file(gz_path),
                        "records_parsed": len(recs),
                    })
                else:
                    b_entry["unavailable_reason"] = f"http_{res_resp.status_code}"
            else:
                b_entry["unavailable_reason"] = f"status_{status}"
            batch_manifests.append(b_entry)

    return build_deduplicated_archive(
        records=all_records,
        batch_manifests=batch_manifests,
        ledger_audits=ledger_audits,
        out_dir=out_dir,
        tokenizer_sha256=tok_sha,
    )
