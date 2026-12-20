"""Build an allowlisted, deterministic release from a committed DataGoblin checkout."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GYM = HERE.relative_to(ROOT).as_posix()
FILES = [
    "AGENTS.md",
    "pyproject.toml",
    "src/datagoblin/__init__.py",
    "src/datagoblin/hillclimb/__init__.py",
    "src/datagoblin/hillclimb/lanes.py",
    "src/datagoblin/hillclimb/paired.py",
    "configs/hillclimb/lanes.json",
    "gdk/skills/datagoblin-hillclimb/lanes/research_loop.md",
    "tests/unit/test_paired_eval.py",
    *(
        f"{GYM}/{f}"
        for f in (
            "README.md",
            "PROTOCOL.md",
            "INTERVENTION.md",
            "RESULTS.md",
            "archive.py",
            "study.py",
            "score_dev.py",
            "redecode.py",
            "repair.py",
            "loss.py",
            "audit.py",
            "verify.py",
            "package.py",
            "evidence/archive.json",
            "evidence/decomp.json",
            "evidence/study.json",
        )
    ),
]


def build():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    ref = git("rev-parse", "HEAD").decode().strip()
    payload = {p: git("show", f"{ref}:{p}") for p in sorted(FILES)}
    hashes = {p: hashlib.sha256(content).hexdigest() for p, content in payload.items()}
    payload["MANIFEST.json"] = (json.dumps({"source": ref, "sha256": hashes}, indent=2, sort_keys=True) + "\n").encode()
    target = HERE / "evidence" / "dg-eval-01.tar.gz"
    with (
        target.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for path, content in payload.items():
            info = tarfile.TarInfo(path)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".gz.sha256").write_bytes(f"{sha}  {target.name}\n".encode())
    print(ref, len(hashes), sha)


if __name__ == "__main__":
    build()
