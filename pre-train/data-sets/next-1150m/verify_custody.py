"""Fetch and verify immutable prior custody before building any admission index.

Run on the authenticated corpus host. No writes to Hugging Face.
The pilot and additional sealed eval manifest must already exist locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "custody-pins.json").read_text())
PLAN = json.loads((HERE / "campaign.json").read_text())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path: Path, expected: str) -> None:
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"missing or mismatched artifact: {path}")


def inside(base: Path, relative: str) -> Path:
    p = (base / relative).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError(f"artifact escapes release: {relative}")
    return p


def verify_members(base: Path, expected: str | None = None) -> list[Path]:
    mp = base / "MEMBERS.json"
    if expected is not None:
        check(mp, expected)
    obj = json.loads(mp.read_text())
    files = obj["files"]
    seen = set()
    rows = []
    nbytes = 0
    for f in files:
        path = inside(base, f["path"])
        if path in seen:
            raise ValueError(f"duplicate member: {path}")
        seen.add(path)
        check(path, f["sha256"])
        if path.stat().st_size != f["bytes"]:
            raise ValueError(f"member size mismatch: {path}")
        nbytes += f["bytes"]
        if re.fullmatch(r"shard_.*\.jsonl", path.name):
            rows.append(path)
    if len(files) != obj["file_count"] or nbytes != obj["total_bytes"]:
        raise ValueError("member ledger totals mismatch")
    # Index only ledger-attested row files, never a recursive glob of arbitrary extras.
    if not rows:
        raise ValueError(f"no tokenized rows: {base}")
    return sorted(rows)


def verify_index(base: Path, name: str, expected: str, split: str) -> list[Path]:
    ip = base / name
    check(ip, expected)
    idx = json.loads(ip.read_text())
    if idx["split"] != split or idx["tokenizer_sha256"] != PLAN["geometry"]["tokenizer_sha256"]:
        raise ValueError(f"index split/tokenizer mismatch: {ip}")
    rows = []
    for lane in idx["lanes"].values():
        mp = inside(base, lane["manifest_path"])
        check(mp, lane["manifest_sha256"])
        man = json.loads(mp.read_text())
        if man["tokenizer"]["sha256"] != PLAN["geometry"]["tokenizer_sha256"]:
            raise ValueError("lane tokenizer mismatch")
        for part in [man["tokenizer"], man["registry"], *man["shards"]]:
            check(inside(mp.parent, part["path"]), part["sha256"])
        for part in man["shards"]:
            if part["split"] != split:
                raise ValueError("wrong lane split")
            rows.append(inside(mp.parent, part["path"]))
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("missing or duplicated row shards")
    return sorted(rows)


def resolve_historical(api, spec):
    from huggingface_hub import hf_hub_download

    repo = spec["repo"]
    # Do not accept an arbitrary HEAD: both historical index digests must match.
    candidates = api.list_repo_commits(repo, repo_type="dataset")
    for rev in candidates:
        try:
            train = Path(hf_hub_download(repo, spec["train"] + "/index.json",
                                         repo_type="dataset", revision=rev.commit_id))
            dev = Path(hf_hub_download(repo, spec["eval"] + "/dev_index.json",
                                       repo_type="dataset", revision=rev.commit_id))
            mem = Path(hf_hub_download(repo, spec["train"] + "/MEMBERS.json",
                                       repo_type="dataset", revision=rev.commit_id))
            if (digest(train), digest(dev), digest(mem)) == (
                spec["index_sha256"], spec["dev_index_sha256"], spec["members_sha256"]
            ):
                return rev.commit_id
        except Exception as e:
            # Missing historical paths are normal. Authentication/network failures must not
            # be silently converted to an unverified revision.
            if getattr(getattr(e, "response", None), "status_code", None) != 404:
                raise
    raise ValueError(f"no exact historical revision found: {repo}")


def sealed_rows(manifest: Path) -> list[Path]:
    obj = json.loads(manifest.read_text())
    if obj.get("schema") != "aleph.next1150m.sealed-eval.v1" or not obj.get("panels"):
        raise ValueError("sealed panel manifest missing; no empty default")
    rows = []
    for p in obj["panels"]:
        f = inside(manifest.parent, p["path"])
        check(f, p["sha256"])
        if p["split"] not in ("dev", "test", "ood") or not p.get("panel_id"):
            raise ValueError("invalid sealed panel custody")
        rows.append(f)
    if len(set(rows)) != len(rows):
        raise ValueError("duplicate sealed panel paths")
    return rows


def prepare(work: Path, pilot: Path, eval_manifest: Path) -> dict:
    from huggingface_hub import HfApi, get_token, snapshot_download

    if not get_token():
        raise RuntimeError("authenticate HF on corpus host before fetching private datasets")
    check(pilot, PINS["pilot_sha256"])
    extra = sealed_rows(eval_manifest)
    api = HfApi()
    base = work / "prior"
    base.mkdir(parents=True, exist_ok=True)
    train, evals, revisions = [], [], []
    for spec in PINS["historical"]:
        rev = resolve_historical(api, spec)
        dest = base / spec["repo"].split("/")[-1]
        snapshot_download(spec["repo"], repo_type="dataset", revision=rev, local_dir=dest,
                          allow_patterns=[spec["train"] + "/*", spec["eval"] + "/*"], max_workers=4)
        tbase, dbase = dest / spec["train"], dest / spec["eval"]
        mt = verify_members(tbase, spec["members_sha256"])
        it = verify_index(tbase, "index.json", spec["index_sha256"], "train")
        ed = verify_index(dbase, "dev_index.json", spec["dev_index_sha256"], "dev")
        if set(mt) != set(it) or len(it) != spec["expected_train_shards"] or len(ed) != spec["expected_eval_shards"]:
            raise ValueError("historical shard inventory mismatch")
        train.extend(it)
        evals.extend(ed)
        revisions.append({"repo": spec["repo"], "revision": rev})
    spec = PINS["next450m"]
    dest = base / spec["repo"].split("/")[-1]
    snapshot_download(spec["repo"], repo_type="dataset", revision=spec["revision"], local_dir=dest,
                      allow_patterns=[s["path"] + "/*" for s in spec["shards"]], max_workers=4)
    for shard in spec["shards"]:
        sb = dest / shard["path"]
        mt = verify_members(sb, shard["members_sha256"])
        it = verify_index(sb, "index.json", shard["index_sha256"], "train")
        check(sb / "ADMISSION_RECEIPT.json", shard["admission_sha256"])
        check(sb / "REPLAY.json", shard["replay_sha256"])
        if set(mt) != set(it):
            raise ValueError("next450m shard inventory mismatch")
        train.extend(it)
    revisions.append({"repo": spec["repo"], "revision": spec["revision"]})
    evals.extend(extra)
    if len(set(train + evals)) != len(train + evals):
        raise ValueError("custody row path duplicated")
    receipt = {
        "schema": "aleph.next1150m.verified-custody.v1",
        "pins_sha256": digest(HERE / "custody-pins.json"),
        "revisions": revisions, "next450m_shards_verified": len(spec["shards"]),
        "pilot_path": str(pilot.resolve()), "pilot_sha256": digest(pilot),
        "sealed_manifest_sha256": digest(eval_manifest),
        "train": [{"path": str(p), "sha256": digest(p)} for p in train],
        "eval": [{"path": str(p), "sha256": digest(p)} for p in evals],
    }
    out = base / "VERIFIED.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(tmp, out)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--sealed-eval-manifest", type=Path, required=True)
    a = p.parse_args()
    rec = prepare(a.work.resolve(), a.pilot.resolve(), a.sealed_eval_manifest.resolve())
    print(json.dumps({"verified_train_files": len(rec["train"]), "verified_eval_files": len(rec["eval"]),
                      "next450m_shards": rec["next450m_shards_verified"]}))


if __name__ == "__main__":
    main()
