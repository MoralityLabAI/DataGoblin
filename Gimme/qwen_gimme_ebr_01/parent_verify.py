"""SHA-256 and provenance verification for the frozen banked Qwen3.5-0.8B Gimme parent checkpoints.

Verifies the saved safetensors weights, checkpoint manifests, schedule fingerprints, and
cross-checks every hash against the committed QWEN-GIMME-02 R2 master receipt before any
offline trace extraction or energy-module prototyping begins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Pinned expectations from committed Gimme/qwen_gimme_02/receipts/colab_a100_r2/r2_master_summary.json
PINNED_BANKED_PARENTS: dict[str, dict[str, Any]] = {
    "60m_q2_ord": {
        "role": "primary_frozen_parent",
        "arm_name": "Q2_ord",
        "base_arm": "Q2",
        "stage_label": "100M",
        "cumulative_positions": 60004352,
        "steps_completed": 916,
        "lsa_word": "P4 ((A4)^2 B4 M4)^2 C8",
        "num_visits": 44,
        "schedule_fingerprint": "2d5b9a5cc3b89a973f445eec510cb29691ed0302c905f06ae2bc3b960d2b3029",
        "weights_bytes": 1504827520,
        "weights_sha256": "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73",
        "base_model_repo": "Qwen/Qwen3.5-0.8B",
        "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    },
    "10m_q0": {
        "role": "stock_anchor_control",
        "arm_name": "Q0",
        "base_arm": "Q0",
        "stage_label": "10M",
        "cumulative_positions": 10002432,
        "steps_completed": 305,
        "lsa_word": "P4 A4 B4 M4 C8",
        "num_visits": 24,
        "schedule_fingerprint": None,
        "weights_bytes": 1504827520,
        "weights_sha256": "ffdc4cc0ea845e14442947b8078b55d169e711b5882c7397c079f23981e4bd4b",
        "base_model_repo": "Qwen/Qwen3.5-0.8B",
        "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    },
    "60m_q1_ord": {
        "role": "flat_recurrence_reference",
        "arm_name": "Q1_ord",
        "base_arm": "Q1",
        "stage_label": "100M",
        "cumulative_positions": 60004352,
        "steps_completed": 916,
        "lsa_word": "P4 A4^4 B4^2 M4^2 C8",
        "num_visits": 44,
        "schedule_fingerprint": None,
        "weights_bytes": 1504827520,
        "weights_sha256": "8883a29dfbd05607702ab77e48a2b9adccc691cf83d7a37d0af0e6beae5073b8",
        "base_model_repo": "Qwen/Qwen3.5-0.8B",
        "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    },
    "30m_q2_ord": {
        "role": "pre_specialist_nested_reference",
        "arm_name": "Q2_ord",
        "base_arm": "Q2",
        "stage_label": "30M",
        "cumulative_positions": 30000000,
        "steps_completed": 610,
        "lsa_word": "P4 ((A4)^2 B4 M4)^2 C8",
        "num_visits": 44,
        "schedule_fingerprint": "2d5b9a5cc3b89a973f445eec510cb29691ed0302c905f06ae2bc3b960d2b3029",
        "weights_bytes": 1504827520,
        "weights_sha256": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
        "base_model_repo": "Qwen/Qwen3.5-0.8B",
        "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    },
}


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_r2_master_hashes(r2_summary_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Index (stage, arm) -> checkpoint_verification entry from r2_master_summary.json."""
    data = json.loads(r2_summary_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in data.get("checkpoint_verification", []):
        out[(str(row["stage"]), str(row["arm"]))] = row
    return out


def verify_single_parent(
    key: str,
    ckpt_dir: Path,
    r2_index: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if key not in PINNED_BANKED_PARENTS:
        raise KeyError(f"Unknown banked parent key: {key!r}")
    spec = PINNED_BANKED_PARENTS[key]
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    config_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "model.safetensors"

    if not manifest_path.is_file() or not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Incomplete banked checkpoint for {key}: expected checkpoint_manifest.json, "
            f"config.json, and model.safetensors inside {ckpt_dir.name}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    actual_bytes = int(weights_path.stat().st_size)
    actual_sha = sha256_file(weights_path)

    manifest_sha = str(manifest.get("weights_sha256", ""))
    expected_sha = str(spec["weights_sha256"])
    sched = manifest.get("schedule", {})
    meta = manifest.get("metadata", {})

    r2_match = None
    if r2_index is not None:
        r2_row = r2_index.get((str(spec["stage_label"]), str(spec["arm_name"])))
        r2_match = (
            r2_row is not None
            and str(r2_row.get("sha256")) == expected_sha
            and int(r2_row.get("bytes", -1)) == actual_bytes
            and bool(r2_row.get("verified", False))
        )

    checks = {
        "weights_bytes_match": actual_bytes == int(spec["weights_bytes"]) == int(manifest.get("weights_bytes", -1)),
        "weights_sha256_matches_pinned": actual_sha == expected_sha,
        "weights_sha256_matches_manifest": actual_sha == manifest_sha,
        "lsa_word_match": str(sched.get("lsa_word")) == str(spec["lsa_word"]),
        "num_visits_match": int(sched.get("num_visits", -1)) == int(spec["num_visits"]),
        "schedule_fingerprint_match": (
            True
            if spec["schedule_fingerprint"] is None
            else str(sched.get("fingerprint")) == str(spec["schedule_fingerprint"])
        ),
        "base_model_revision_match": (
            str(manifest.get("base_model_repo")) == str(spec["base_model_repo"])
            and str(manifest.get("base_model_revision")) == str(spec["base_model_revision"])
        ),
        "hybrid_24l_config_valid": (
            int(config.get("num_hidden_layers", -1)) == 24
            and int(config.get("hidden_size", -1)) == 1024
            and int(config.get("full_attention_interval", -1)) == 4
            and bool(config.get("tie_word_embeddings", False))
        ),
        "r2_master_receipt_cross_check": True if r2_match is None else bool(r2_match),
    }

    all_ok = all(checks.values())
    if not all_ok:
        failed = [k for k, v in checks.items() if not v]
        raise ValueError(f"Parent verification FAILED for {key}: failed checks={failed}")

    return {
        "parent_key": key,
        "role": spec["role"],
        "arm_name": spec["arm_name"],
        "base_arm": spec["base_arm"],
        "stage_label": spec["stage_label"],
        "steps_completed": int(meta.get("steps_completed", spec["steps_completed"])),
        "cumulative_positions": int(meta.get("cumulative_positions", spec["cumulative_positions"])),
        "lsa_word": str(sched["lsa_word"]),
        "num_physical_layers": int(sched["num_physical_layers"]),
        "num_visits": int(sched["num_visits"]),
        "linear_visits": int(sched["linear_visits"]),
        "full_visits": int(sched["full_visits"]),
        "metacoda_exit_visits": list(sched.get("metacoda_exit_visits", [])),
        "schedule_fingerprint": str(sched["fingerprint"]),
        "base_model_repo": str(manifest["base_model_repo"]),
        "base_model_revision": str(manifest["base_model_revision"]),
        "tied_word_embeddings": bool(manifest.get("tied_word_embeddings", True)),
        "num_tensors": int(manifest.get("num_tensors", 0)),
        "weights_bytes": actual_bytes,
        "weights_sha256": actual_sha,
        "manifest_sha256": sha256_file(manifest_path),
        "config_sha256": sha256_file(config_path),
        "checks": checks,
        "verified": all_ok,
    }


def verify_banked_parents(
    stage_root: Path,
    *,
    keys: tuple[str, ...] = ("60m_q2_ord", "10m_q0", "60m_q1_ord", "30m_q2_ord"),
    r2_summary_path: Path | None = None,
) -> dict[str, Any]:
    r2_index = None
    r2_sha = None
    if r2_summary_path is not None and r2_summary_path.is_file():
        r2_index = load_r2_master_hashes(r2_summary_path)
        r2_sha = sha256_file(r2_summary_path)

    entries: dict[str, Any] = {}
    for key in keys:
        entries[key] = verify_single_parent(key, stage_root / key, r2_index=r2_index)

    return {
        "schema": "QWEN-GIMME-EBR-01/parent_verification/v1",
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_frozen_parent": "60m_q2_ord",
        "r2_master_summary_relpath": "Gimme/qwen_gimme_02/receipts/colab_a100_r2/r2_master_summary.json",
        "r2_master_summary_sha256": r2_sha,
        "all_verified": all(e["verified"] for e in entries.values()),
        "parents": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify frozen banked Qwen3.5-0.8B Gimme parent checkpoints.")
    parser.add_argument("--stage-root", type=Path, required=True, help="Directory holding staged BF16 parent folders.")
    parser.add_argument(
        "--r2-summary",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "qwen_gimme_02"
        / "receipts"
        / "colab_a100_r2"
        / "r2_master_summary.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "receipts" / "PARENT_VERIFICATION_RECEIPT.json",
    )
    args = parser.parse_args()
    receipt = verify_banked_parents(args.stage_root, r2_summary_path=args.r2_summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
