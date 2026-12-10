"""Package public synthetic receipts and verify their immutable SHA-256 index."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

RUN_DIRS = ("suite", "teacher", "selection", "student", "evalmath", "calibration32",
            "calibration_analysis", "verification")
ALLOWED_SUFFIXES = {".json", ".jsonl", ".log", ".txt"}


def build_bundle(run_root: Path, output: Path) -> dict:
    """Exclude checkpoints, activations, executables and arbitrary run paths."""
    files: dict[str, bytes] = {}
    for directory in RUN_DIRS:
        folder = run_root / directory
        if folder.exists():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix in ALLOWED_SUFFIXES:
                    if path.is_symlink() or path.stat().st_size > 30_000_000:
                        raise ValueError("bundle refuses symlinks and files above 30 MB")
                    files[path.relative_to(run_root).as_posix()] = path.read_bytes()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        files["source/" + path.name] = path.read_bytes()
    if not files:
        raise ValueError("no receipt files found")
    manifest = {"schema": "basil-dg01-public-bundle-v1", "contains_model_weights": False,
                "contains_full_activations": False, "population": "public synthetic development roots",
                "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                          for name, data in sorted(files.items())}}
    files["BUNDLE_MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("refusing to replace an existing research bundle")
    with (
        output.open("xb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    receipt = {"schema": manifest["schema"], "archive": output.name,
               "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
               "archive_bytes": output.stat().st_size, "member_count": len(files),
               "contains_model_weights": False, "contains_full_activations": False,
               "manifest": manifest}
    return receipt


def verify_bundle(path: Path) -> dict:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(set(names)) != len(names):
            raise ValueError("duplicate archive members")
        if any(not member.isfile() or member.name.startswith("/") or ".." in Path(member.name).parts
               for member in members):
            raise ValueError("unexpected archive member")
        manifest_stream = archive.extractfile("BUNDLE_MANIFEST.json")
        if manifest_stream is None:
            raise ValueError("missing bundle manifest")
        manifest = json.load(manifest_stream)
        if set(names) != {*manifest["files"], "BUNDLE_MANIFEST.json"}:
            raise ValueError("archive member set does not match manifest")
        for name, expected in manifest["files"].items():
            stream = archive.extractfile(name)
            if stream is None:
                raise ValueError("missing file content")
            data = stream.read()
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"archive hash mismatch: {name}")
    return {"passed": True, "verified_files": len(manifest["files"]),
            "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = verify_bundle(args.verify)
    elif args.run_root and args.out:
        result = build_bundle(args.run_root, args.out)
        args.out.with_suffix(args.out.suffix + ".manifest.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n")
        result = {"archive": args.out.name, **verify_bundle(args.out)}
    else:
        parser.error("use --verify ARCHIVE or --run-root DIR --out ARCHIVE")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
