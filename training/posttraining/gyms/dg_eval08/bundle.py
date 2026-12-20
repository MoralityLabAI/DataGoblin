"""Export committed public files, then verify them against the checkout. Private runs stay local."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GYM = HERE.relative_to(ROOT).as_posix()
ZIP = HERE / "evidence/dg-eval-08.zip"
MANIFEST = ZIP.with_suffix(".manifest.json")
FILES = {
    "AGENTS.md",
    "pyproject.toml",
    "src/datagoblin/__init__.py",
    "configs/hillclimb/lanes.json",
    "gdk/skills/datagoblin-hillclimb/lanes/research_loop.md",
    "tests/unit/test_passage.py",
    *(
        f"src/datagoblin/hillclimb/{m}.py"
        for m in (
            "__init__",
            "lanes",
            "paired",
            "reader",
            "evidence",
            "sufficiency",
            "abstention",
            "attribution",
            "prose",
            "resolution",
            "passage",
            "passage_eval",
            "work_credit",
        )
    ),
    *(
        f"{GYM}/{name}"
        for name in (
            "README.md",
            "PROTOCOL.md",
            "RESULTS.md",
            "reserve08.py",
            "screen08.py",
            "fit08.py",
            "assemble08.py",
            "decode.py",
            "verify.py",
            "flow08.py",
            "bundle.py",
            "evidence/sources.json",
            "evidence/fit.json",
            "evidence/enrollment.json",
            "evidence/freeze.json",
            "evidence/flow.json",
            "evidence/qualification.json",
            "evidence/passage.json",
        )
    ),
    "training/posttraining/gyms/dg_eval05/reserve.py",
    "training/posttraining/gyms/dg_eval07/reserve07.py",
    *(f"training/posttraining/gyms/dg_eval04/{m}.py" for m in ("facts", "collect")),
    *(f"training/posttraining/gyms/dg_eval02/{m}.py" for m in ("sources", "recheck", "panel", "infer")),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    if p.parse_args().build:
        if ZIP.exists() or MANIFEST.exists():
            raise FileExistsError("immutable release")
        ref = git("rev-parse", "HEAD").decode().strip()
        data = {f: git("show", f"{ref}:{f}") for f in sorted(FILES)}
        with zipfile.ZipFile(ZIP, "x") as z:
            for f, b in data.items():
                entry = zipfile.ZipInfo(f)
                entry.create_system = 3
                z.writestr(entry, b, compress_type=zipfile.ZIP_DEFLATED)
        with MANIFEST.open("x", encoding="utf8") as stream:
            json.dump(
                dict(
                    source=ref, archive_sha256=digest(ZIP.read_bytes()), files={f: digest(b) for f, b in data.items()}
                ),
                stream,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
    m = json.loads(MANIFEST.read_bytes())
    if digest(ZIP.read_bytes()) != m["archive_sha256"] or set(m["files"]) != FILES:
        raise ValueError("digest or scope")
    with zipfile.ZipFile(ZIP) as z:
        if sorted(z.namelist()) != sorted(FILES):
            raise ValueError("archive scope")
        for f in FILES:
            b = z.read(f)
            if b != git("show", f"HEAD:{f}") or digest(b) != m["files"][f]:
                raise ValueError(f"changed {f}")
    print(m["source"], len(FILES), m["archive_sha256"])


if __name__ == "__main__":
    main()
