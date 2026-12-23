"""Fail-closed input staging and SHA-256 verifier for the NMC-100M Silico 60M/10M tournament.

Resolves the verified data pack (tokenizer, pre-packed 60M corpus or 10M zip, retention npz,
BLiMP/EWoK JSON, and 4-lane dev_panel) via one of three routes without ever leaking tokens:
  1. Pre-unpacked directory at `--data-dir` (or `/inputs/nmc_data`) -> verifies every file SHA-256.
  2. Pre-staged tarball (`--tarball`, `<data-dir>/<tarball>`, or `/inputs/<tarball>`) -> verifies
     tarball SHA-256, safely extracts into a writable directory, and verifies every unpacked file.
  3. `--auto-fetch` from private HF dataset pinned in `INPUTS.lock.json` using `HF_TOKEN` /
     `HUGGING_FACE_HUB_TOKEN` / `~/.cache/huggingface/token` -> verifies tarball & unpacked files.

Never substitutes synthetic data or skips hashes. Exits 0 on bit-exact verification, 2 on missing
inputs/auth, and 1 on any SHA-256 or archive safety failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_LOCK = HERE / "INPUTS.lock.json"


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 22)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def verify_unpacked_dir(data_dir: Path, lock: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    missing: list[str] = []
    mismatched: list[dict[str, Any]] = []
    verified: dict[str, str] = {}
    for rel, spec in sorted(lock["files"].items()):
        fp = data_dir / Path(*rel.split("/"))
        if not fp.is_file():
            missing.append(rel)
            continue
        nbytes, digest = sha256_file(fp)
        if nbytes != int(spec["bytes"]) or digest.lower() != str(spec["sha256"]).lower():
            mismatched.append({
                "file": rel,
                "expected_bytes": int(spec["bytes"]),
                "actual_bytes": nbytes,
                "expected_sha256": spec["sha256"],
                "actual_sha256": digest,
            })
        else:
            verified[rel] = digest
    ok = (not missing) and (not mismatched)
    return ok, {
        "ok": ok,
        "data_dir": str(data_dir.resolve()),
        "verified_count": len(verified),
        "expected_count": len(lock["files"]),
        "missing": missing,
        "mismatched": mismatched,
    }


def _safe_extract_tarball(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            name = m.name
            if "\\" in name or name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Unsafe tar member path rejected: {name!r}")
            if m.issym() or m.islnk():
                raise ValueError(f"Symlink/hardlink tar member rejected: {name!r}")
            target = (dest_resolved / Path(*name.split("/"))).resolve()
            if dest_resolved != target and dest_resolved not in target.parents:
                raise ValueError(f"Tar member escapes destination: {name!r}")
        for m in members:
            if m.isfile():
                out_path = dest_resolved / Path(*m.name.split("/"))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    raise ValueError(f"Could not extract regular file member: {m.name!r}")
                with src, out_path.open("wb") as dst:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        dst.write(buf)


def _resolve_hf_token() -> str | None:
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        val = token_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def _download_tarball_from_hf(repo_id: str, filename: str, dest_tar: Path) -> Path:
    tok = _resolve_hf_token()
    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                token=tok,
                local_dir=str(dest_tar.parent),
            )
        )
        return cached
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(
            f"HuggingFace download failed for dataset {repo_id!r} ({filename}): {type(exc).__name__}: {exc}. "
            "Ensure HF_TOKEN has read access to this private dataset or pre-mount the tarball at /inputs/nmc_data/."
        ) from exc

    # Pure-stdlib fallback when huggingface_hub is not installed in the container.
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "nmc-100m-silico-validator/1.0"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, dest_tar.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"HTTP {exc.code} downloading {repo_id}/{filename}. "
            f"Set HF_TOKEN with read access to {repo_id} or mount /inputs/nmc_data."
        ) from exc
    return dest_tar


def _find_existing_tarball(filename: str, explicit: Path | None, data_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend([
        data_dir / filename,
        Path("/inputs/nmc_data") / filename,
        Path("/inputs") / filename,
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--data-dir", type=Path, default=Path("/inputs/nmc_data"))
    p.add_argument("--unpack-dir", type=Path, default=None, help="Writable directory if --data-dir is read-only")
    p.add_argument("--tarball", type=Path, default=None)
    p.add_argument("--auto-fetch", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    tar_meta = lock["tarball"]
    tar_name = str(tar_meta["filename"])

    # Route 1: Already unpacked and bit-exact in --data-dir or --unpack-dir
    for check_dir in [d for d in (args.data_dir, args.unpack_dir) if d is not None]:
        if check_dir.is_dir():
            ok, report = verify_unpacked_dir(check_dir, lock)
            if ok:
                report["source"] = "pre_unpacked_dir"
                report["resolved_paths"] = _resolved_paths(check_dir)
                return _finish(report, args.json_out, rc=0)
            if report["mismatched"]:
                report["source"] = "pre_unpacked_dir"
                return _finish(report, args.json_out, rc=1)

    if args.verify_only:
        _, report = verify_unpacked_dir(args.data_dir, lock)
        report["source"] = "verify_only_missing"
        return _finish(report, args.json_out, rc=2)

    target_dir = args.unpack_dir if args.unpack_dir is not None else args.data_dir

    # Route 2: Pre-staged tarball
    tar_path = _find_existing_tarball(tar_name, args.tarball, args.data_dir)
    source = "pre_staged_tarball"

    # Route 3: Auto-fetch from HF
    if tar_path is None:
        if not args.auto_fetch:
            report = {
                "ok": False,
                "source": "missing_inputs",
                "error": (
                    f"Data pack not found in {args.data_dir} and --auto-fetch disabled. "
                    f"Mount {tar_name} at /inputs/nmc_data/ or enable --auto-fetch with HF_TOKEN "
                    f"for {lock['hf_dataset_repo']}."
                ),
            }
            return _finish(report, args.json_out, rc=2)
        dl_dest = target_dir.parent / "_tarball_cache" / tar_name
        try:
            tar_path = _download_tarball_from_hf(lock["hf_dataset_repo"], tar_name, dl_dest)
            source = f"hf_dataset:{lock['hf_dataset_repo']}"
        except RuntimeError as exc:
            report = {"ok": False, "source": "hf_fetch_failed", "error": str(exc)}
            return _finish(report, args.json_out, rc=2)

    # Fail-closed tarball SHA-256 verification before extraction
    t_bytes, t_sha = sha256_file(tar_path)
    if t_bytes != int(tar_meta["bytes"]) or t_sha.lower() != str(tar_meta["sha256"]).lower():
        report = {
            "ok": False,
            "source": source,
            "error": "tarball_sha256_mismatch",
            "tarball_path": str(tar_path),
            "expected_bytes": int(tar_meta["bytes"]),
            "actual_bytes": t_bytes,
            "expected_sha256": tar_meta["sha256"],
            "actual_sha256": t_sha,
        }
        return _finish(report, args.json_out, rc=1)

    _safe_extract_tarball(tar_path, target_dir)
    ok, report = verify_unpacked_dir(target_dir, lock)
    report["source"] = source
    report["tarball_sha256"] = t_sha
    report["tarball_bytes"] = t_bytes
    if ok:
        report["resolved_paths"] = _resolved_paths(target_dir)
    return _finish(report, args.json_out, rc=0 if ok else 1)


def _resolved_paths(data_dir: Path) -> dict[str, str]:
    base = data_dir.resolve()
    packed = base / "nmc_60m_packed.npz"
    zip10m = base / "Aleph-10M-replacement-v2.zip"
    out = {
        "tokenizer_path": str(base / "tokenizer.json"),
        "retention_npz": str(base / "exp1_retention_cooldown.npz"),
        "blimp_ewok_json": str(base / "babylm_blimp_ewok.json"),
        "dev_panel_dir": str(base / "dev_panel"),
    }
    if packed.is_file():
        out["corpus_mode"] = "packed_npz"
        out["packed_corpus_npz"] = str(packed)
        out["zip10m_path"] = ""
    else:
        out["corpus_mode"] = "zip10m"
        out["packed_corpus_npz"] = ""
        out["zip10m_path"] = str(zip10m)
    return out


def _finish(report: dict[str, Any], json_out: Path | None, rc: int) -> int:
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(text, encoding="utf-8")
    print(text, end="", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
