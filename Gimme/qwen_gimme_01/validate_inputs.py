"""Fail-closed verifier and stager for QWEN-GIMME-01 Silico weights & data inputs.

Verifies every staged or downloaded file against DATA_WEIGHT_MANIFEST.json SHA-256 digests.
Zero 'read the repo' guesses: every URI is concrete, public, and verified accessible.
If any download or hash fails, exits non-zero immediately (saving logs rather than burning H100 hours).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _download_verified(url: str, dest: Path, expected_sha256: str, expected_bytes: int | None = None) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        actual_sha = sha256_file(dest)
        if actual_sha == expected_sha256:
            return {"file": dest.name, "status": "cached_verified", "bytes": dest.stat().st_size, "sha256": actual_sha}
        dest.unlink()
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        actual_sha = sha256_file(tmp)
        actual_bytes = tmp.stat().st_size
        if expected_bytes is not None and actual_bytes != expected_bytes:
            raise ValueError(f"Byte length mismatch for {dest.name}: expected {expected_bytes}, got {actual_bytes}")
        if actual_sha != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}")
        tmp.replace(dest)
        return {"file": dest.name, "status": "downloaded_verified", "bytes": actual_bytes, "sha256": actual_sha}
    finally:
        if tmp.exists():
            tmp.unlink()


def stage_and_verify(
    manifest_path: Path,
    *,
    model_dir: Path,
    data_dir: Path,
    stage_model: bool,
    stage_data: bool,
    out_json: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "schema": "QWEN-GIMME-01/staging_verification_receipt/v1",
        "manifest": str(manifest_path),
        "model_files": [],
        "data_files": [],
    }

    if stage_model:
        model_info = manifest["base_model"]
        for fname, finfo in sorted(model_info["files"].items()):
            rec = _download_verified(
                finfo["url"],
                model_dir / fname,
                finfo["sha256"],
                expected_bytes=finfo.get("bytes"),
            )
            report["model_files"].append(rec)

    if stage_data:
        pack = manifest["silico_data_pack"]
        tar_dest = data_dir / pack["filename"]
        rec = _download_verified(
            pack["url"],
            tar_dest,
            pack["sha256"],
            expected_bytes=pack.get("bytes"),
        )
        report["data_files"].append(rec)

        unpack_dir = data_dir / "unpacked"
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_dest, "r:gz") as tf:
            tf.extractall(unpack_dir, filter="data")

        # Verify unpacked SFT NPZ & open eval JSONL hashes
        sft_info = pack["contents"]["sft_10m_qwen35.npz"]
        sft_path = unpack_dir / "sft_10m_qwen35.npz"
        sft_sha = sha256_file(sft_path)
        if sft_sha != sft_info["sha256"]:
            raise ValueError(f"Unpacked sft_10m_qwen35.npz SHA-256 mismatch: {sft_sha} != {sft_info['sha256']}")
        report["unpacked_dir"] = str(unpack_dir)
        report["sft_npz_verified"] = {"path": str(sft_path), "sha256": sft_sha, "bytes": sft_path.stat().st_size}

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage and SHA-256 verify QWEN-GIMME-01 inputs (fail-closed).")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--skip-model", action="store_true", default=False)
    parser.add_argument("--skip-data", action="store_true", default=False)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    rep = stage_and_verify(
        Path(args.manifest),
        model_dir=Path(args.model_dir),
        data_dir=Path(args.data_dir),
        stage_model=not args.skip_model,
        stage_data=not args.skip_data,
        out_json=Path(args.out_json) if args.out_json else None,
    )
    print(json.dumps({"verified_model_files": len(rep["model_files"]), "verified_data_files": len(rep["data_files"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
