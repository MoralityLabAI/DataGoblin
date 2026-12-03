"""Offline validation and deterministic export of ISP-01 editorial training records.

Evidence labels travel with every exported response.  An export never upgrades a
source assertion to a locally verified theorem.  The source family is train-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SOURCE_FAMILY = "isp01-invariant-subspaces"
SPLIT = "train_only"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "papers" / "2026" / "isp-hilbert-spaces"
_STATUSES = {
    "author_reported_provenance": "author_reported",
    "source_extraction": "source_statement_inspected",
    "mathematical_derivation": "derived_finite_model",
    "proposed_transfer": "proposal",
}
_RECORD_KEYS = {
    "record_id",
    "source_family",
    "split",
    "kind",
    "evidence_status",
    "prompt",
    "response",
    "source_refs",
    "assumptions",
    "transfer_scope",
}


class IntakeValidationError(ValueError):
    """A source record fails the train-only intake contract."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    if path.stat().st_size > 4 * 1024 * 1024:
        raise IntakeValidationError(f"Intake file exceeds 4 MiB: {path.name}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise IntakeValidationError(f"Expected an object: {path.name}")
    return obj


def validate_bundle(bundle: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate identities, evidence labels, citations, and the single source-family split."""
    if manifest.get("schema_version") != "isp01.sources.v1":
        raise IntakeValidationError("Unsupported source manifest schema")
    if bundle.get("schema_version") != "isp01.instruments.v1":
        raise IntakeValidationError("Unsupported record schema")
    if manifest.get("family_id") != SOURCE_FAMILY or bundle.get("source_family") != SOURCE_FAMILY:
        raise IntakeValidationError("Source family mismatch")
    if bundle.get("split") != SPLIT or manifest.get("reuse_policy", {}).get("split") != SPLIT:
        raise IntakeValidationError("ISP-01 editorial records are train-only")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise IntakeValidationError("Source list must be nonempty")
    source_ids: set[str] = set()
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("id"), str):
            raise IntakeValidationError("Invalid source entry")
        sid = source["id"]
        if sid in source_ids:
            raise IntakeValidationError(f"Duplicate source: {sid}")
        source_ids.add(sid)
        if not source.get("url", "").startswith("https://") or not source.get("license"):
            raise IntakeValidationError(f"Missing source URL or license: {sid}")
        if "repository" in source:
            if not re.fullmatch(r"[0-9a-f]{40}", source.get("commit", "")):
                raise IntakeValidationError(f"Unpinned repository source: {sid}")
            if not re.fullmatch(r"[0-9a-f]{40}", source.get("git_blob_sha1", "")):
                raise IntakeValidationError(f"Missing Git blob hash: {sid}")
            if not re.fullmatch(r"[0-9a-f]{64}", source.get("content_sha256", "")):
                raise IntakeValidationError(f"Missing source byte hash: {sid}")
        elif source.get("content_sha256") is None and not source.get("hash_scope"):
            raise IntakeValidationError(f"Missing explanation of byte-hash scope: {sid}")

    records = bundle.get("records")
    if not isinstance(records, list) or not records:
        raise IntakeValidationError("Record list must be nonempty")
    record_ids: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
            raise IntakeValidationError("Unexpected record fields")
        rid = record["record_id"]
        if not isinstance(rid, str) or not re.fullmatch(r"isp01-taste-\d{2}", rid) or rid in record_ids:
            raise IntakeValidationError("Invalid or duplicate record ID")
        record_ids.add(rid)
        if record["source_family"] != SOURCE_FAMILY or record["split"] != SPLIT:
            raise IntakeValidationError(f"Training source-family split changed: {rid}")
        if _STATUSES.get(record["kind"]) != record["evidence_status"]:
            raise IntakeValidationError(f"Evidence status does not match record kind: {rid}")
        for key in ("prompt", "response", "transfer_scope"):
            if not isinstance(record[key], str) or not record[key].strip():
                raise IntakeValidationError(f"Missing {key}: {rid}")
        assumptions = record["assumptions"]
        if (
            not isinstance(assumptions, list)
            or not assumptions
            or any(not isinstance(item, str) or not item.strip() for item in assumptions)
        ):
            raise IntakeValidationError(f"Missing explicit assumptions: {rid}")
        refs = record["source_refs"]
        if not isinstance(refs, list) or not refs:
            raise IntakeValidationError(f"Missing source references: {rid}")
        for ref in refs:
            if not isinstance(ref, dict) or set(ref) != {"source_id", "locator"}:
                raise IntakeValidationError(f"Malformed source reference: {rid}")
            if ref["source_id"] not in source_ids or not isinstance(ref["locator"], str) or not ref["locator"]:
                raise IntakeValidationError(f"Unresolved source reference: {rid}")
    return {
        "record_count": len(records),
        "source_count": len(sources),
        "split": SPLIT,
        "source_family": SOURCE_FAMILY,
        "bundle_sha256": hashlib.sha256(_canonical(bundle)).hexdigest(),
    }


def load_bundle(data_dir: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return validated editorial records and their source manifest."""
    directory = DEFAULT_DATA_DIR if data_dir is None else Path(data_dir)
    bundle = _read_json(directory / "instrument_records.json")
    manifest = _read_json(directory / "source_manifest.json")
    validate_bundle(bundle, manifest)
    return bundle, manifest


def audit_intake(data_dir: str | Path | None = None) -> dict[str, Any]:
    bundle, manifest = load_bundle(data_dir)
    return validate_bundle(bundle, manifest)


def training_jsonl(data_dir: str | Path | None = None, *, split: str = SPLIT) -> bytes:
    """Produce canonical SFT records whose metadata preserves provenance and evidence status."""
    if split != SPLIT:
        raise IntakeValidationError("Source-derived editorial examples cannot be exported as held-out evaluation")
    bundle, manifest = load_bundle(data_dir)
    source_map = {source["id"]: source for source in manifest["sources"]}
    lines: list[bytes] = []
    for record in sorted(bundle["records"], key=lambda item: item["record_id"]):
        source_refs = [{**ref, "url": source_map[ref["source_id"]]["url"]} for ref in record["source_refs"]]
        output = {
            "id": record["record_id"],
            "messages": [
                {"role": "user", "content": record["prompt"]},
                {"role": "assistant", "content": record["response"]},
            ],
            "metadata": {
                "source_family": SOURCE_FAMILY,
                "split": SPLIT,
                "kind": record["kind"],
                "evidence_status": record["evidence_status"],
                "source_refs": source_refs,
                "assumptions": record["assumptions"],
                "transfer_scope": record["transfer_scope"],
                "authorship": bundle["authorship"],
            },
        }
        lines.append(_canonical(output))
    return b"\n".join(lines) + b"\n"


def export_jsonl(output: str | Path, data_dir: str | Path | None = None, *, split: str = SPLIT) -> dict[str, Any]:
    """Write an immutable export; an identical existing export may be reused."""
    payload = training_jsonl(data_dir, split=split)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise FileExistsError(f"A different export already exists at {path}; choose a new filename") from None
    return {
        "record_count": payload.count(b"\n"),
        "split": SPLIT,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, help="Write canonical training JSONL to a new file")
    args = parser.parse_args()
    result = export_jsonl(args.output, args.data_dir) if args.output else audit_intake(args.data_dir)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
