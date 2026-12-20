"""Export only public study files from a pinned revision or verify an existing export."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GYM = HERE.relative_to(ROOT).as_posix()
EXPORT = HERE / "evidence" / "dg-eval-02.zip"
FILES = {
    "AGENTS.md",
    "pyproject.toml",
    "src/datagoblin/__init__.py",
    "configs/hillclimb/lanes.json",
    "gdk/skills/datagoblin-hillclimb/lanes/research_loop.md",
    "tests/unit/test_reader_qualification.py",
    *(f"src/datagoblin/hillclimb/{f}.py" for f in ("__init__", "lanes", "paired", "reader")),
    *(
        f"{GYM}/{f}"
        for f in (
            "README.md",
            "PROTOCOL.md",
            "RESULTS.md",
            "sources.py",
            "panel.py",
            "infer.py",
            "mask.py",
            "recheck.py",
            "verify.py",
            "package.py",
            "evidence/qualification.json",
        )
    ),
    *(f"{GYM[:-2]}01/{f}.py" for f in ("redecode", "score_dev")),
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build():
    commit = git("rev-parse", "HEAD").decode().strip()
    data = {p: git("show", f"{commit}:{p}") for p in sorted(FILES)}
    hashes = {p: digest(b) for p, b in data.items()}
    data["MANIFEST.json"] = json.dumps(dict(source=commit, sha256=hashes), sort_keys=True, indent=2).encode()
    with zipfile.ZipFile(EXPORT, "x") as z:
        for p, b in data.items():
            meta = zipfile.ZipInfo(p)
            meta.create_system = 3
            z.writestr(meta, b, compress_type=zipfile.ZIP_DEFLATED)
    with EXPORT.with_suffix(".zip.sha256").open("x", encoding="ascii", newline="\n") as f:
        f.write(f"{digest(EXPORT.read_bytes())}  {EXPORT.name}\n")


def verify():
    sha = digest(EXPORT.read_bytes())
    if EXPORT.with_suffix(".zip.sha256").read_text().split() != [sha, EXPORT.name]:
        raise ValueError("archive checksum")
    with zipfile.ZipFile(EXPORT) as z:
        m = json.loads(z.read("MANIFEST.json"))
        if sorted(z.namelist()) != sorted([*FILES, "MANIFEST.json"]) or set(m["sha256"]) != FILES:
            raise ValueError("archive scope")
        for name in FILES:
            b = z.read(name)
            if digest(b) != m["sha256"][name] or b != git("show", f"HEAD:{name}"):
                raise ValueError("mismatch " + name)
    print(m["source"], len(FILES), sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    if p.parse_args().build:
        build()
    verify()
