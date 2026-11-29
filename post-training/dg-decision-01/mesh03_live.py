"""Local, CPU-only MESH-02/03 real-weight campaign driver.

Requires an explicit manifest of staged files and SHA-256 digests. Each
checkpoint is evaluated in its own fresh directory. No model downloads or
paid endpoints are used. The 352-root dyad policy is frozen before the fresh
confirmation collection starts.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from calls import Table
from runtime import LiquidAdapter, RssGuard, sha256

HERE = Path(__file__).resolve().parent
FIT_SPECS = ("train:2:0:0", "train:2:2:1", "train:2:4:2", "dev:2:0")
CONFIRM_SPEC = "confirm:32:1000"


def checked(entry):
    path = Path(entry["path"]).expanduser().resolve(strict=True)
    digest = entry["sha256"].lower()
    if len(digest) != 64 or sha256(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return str(path), digest


def run(script, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)],
                   cwd=HERE, env=env, check=True)


def common_args(cfg, checkpoint):
    dg, _ = checked(checkpoint)
    liquid, _ = checked(cfg["liquid"])
    tokenizer, _ = checked(cfg["tokenizer"])
    server, _ = checked(cfg["server"])
    engine = str(Path(cfg["engine_root"]).resolve(strict=True))
    return ["--server", server, "--liquid", liquid, "--dg", dg,
            "--tokenizer", tokenizer, "--engine-root", engine]


def verify_collect(directory, checkpoint, cfg, expected):
    rows = [json.loads(x) for x in (directory / "collect_meta.jsonl").read_text().splitlines() if x.strip()]
    if len(rows) != 1:
        raise ValueError("unexpected collection metadata count")
    row = rows[0]
    load = row["load"]
    if row["rss_cap_violated"] or row["tasks"] != expected:
        raise ValueError("collection cap or root count failure")
    if load["dg_sha256"] != checkpoint["sha256"].lower() or load["liquid_sha256"] != cfg["liquid"]["sha256"].lower():
        raise ValueError("collection checkpoint mismatch")


def dyad(cfg, checkpoint, directory):
    directory.mkdir(parents=True, exist_ok=False)
    args = common_args(cfg, checkpoint)
    run("qualify.py", *args, "--threads", 2, "--out", directory / "qualification.json")
    q = json.loads((directory / "qualification.json").read_text())
    if q["rss_cap_violated"] or not q["determinism"]["dg"] or not q["determinism"]["liquid"]:
        raise ValueError("runtime qualification failed")
    fit = directory / "fit"
    confirm = directory / "confirm"
    freeze = directory / "freeze.json"
    run("collect.py", *args, "--threads", 2, "--workers", 1, "--run", fit, "--specs", *FIT_SPECS)
    verify_collect(fit, checkpoint, cfg, 88)
    run("mesh02.py", "fit", "--fit-calls", fit / "calls.jsonl", "--freeze", freeze)
    run("collect.py", *args, "--threads", 2, "--workers", 1, "--run", confirm, "--specs", CONFIRM_SPEC)
    verify_collect(confirm, checkpoint, cfg, 352)
    run("mesh02.py", "score", "--fit-calls", fit / "calls.jsonl", "--confirm-calls", confirm / "calls.jsonl",
        "--freeze", freeze, "--out", directory / "report.json")


def liquid_for_basis(cfg, directory):
    from mesh03_bpd import root_sets

    directory.mkdir(parents=True, exist_ok=False)
    server, _ = checked(cfg["server"])
    liquid, digest = checked(cfg["liquid"])
    adapter = LiquidAdapter(Path(server), Path(liquid), 2, logdir=directory)
    with RssGuard() as guard:
        try:
            load = adapter.load()
            T = Table(directory / "liquid_calls.jsonl", {"liquid": adapter}, guard)
            for tasks in root_sets():
                for t in tasks:
                    T.call("liquid", t, 0)
            guard.check()
            (directory / "meta.json").write_text(json.dumps({
                "liquid_sha256": digest, "load": load, "calls": T.live_calls,
                "peak_combined_rss_bytes": guard.peak, "rss_cap_violated": guard.violated}, indent=2))
        finally:
            adapter.close()


def basis(cfg, checkpoint, directory):
    directory.mkdir(parents=True, exist_ok=False)
    dg, digest = checked(checkpoint)
    tokenizer, _ = checked(cfg["tokenizer"])
    engine = Path(cfg["engine_root"]).resolve(strict=True)
    liquid_for_basis(cfg, directory / "liquid")
    outputs = []
    for split in ("train", "dev", "confirm"):
        out = directory / split
        args = ["capture", "--engine-root", engine, "--weights", dg, "--sha256", digest,
                "--tokenizer", tokenizer, "--split", split, "--out", out, "--threads", 4,
                "--dtype", "bf16", "--block", 5]
        if split == "train":
            args += ["--export-vectors", "--vector-cap", 128]
        run("mesh03_bpd.py", *args)
        outputs.append(out / "dg_reference.jsonl")
    run("mesh03_bpd.py", "ablate", "--reference", *outputs,
        "--liquid-calls", directory / "liquid" / "liquid_calls.jsonl", "--out", directory / "report.json")


def triad(cfg, checkpoint, directory):
    if not cfg.get("third"):
        raise ValueError("no explicit third-model artifact in manifest")
    third, third_digest = checked(cfg["third"])
    args = common_args(cfg, checkpoint)
    run("mesh03_triad.py", *args, "--third", third, "--third-id", cfg["third"]["id"],
        "--dg-sha256", checkpoint["sha256"], "--liquid-sha256", cfg["liquid"]["sha256"],
        "--tokenizer-sha256", cfg["tokenizer"]["sha256"], "--third-sha256", third_digest,
        "--out", directory)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=("all", "dyad", "basis", "triad"), default="all")
    a = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="2")
    cfg = json.loads(a.manifest.read_text())
    checkpoints = cfg["checkpoints"]
    names = [c["id"] for c in checkpoints]
    if not names or len(names) != len(set(names)) or any(not n or Path(n).name != n or n in (".", "..") for n in names):
        raise ValueError("invalid checkpoint IDs")
    for name in ("server", "liquid", "tokenizer"):
        checked(cfg[name])
    by_name = dict(zip(names, checkpoints, strict=True))
    a.out.mkdir(parents=True, exist_ok=False)
    engine = Path(cfg["engine_root"]).resolve(strict=True)
    receipt = {"schema": "dg-mesh03.local.v1", "manifest_sha256": sha256(a.manifest),
               "engine_files": {n: sha256(engine / "Agonist" / "cpu_runner" / n)
                                for n in ("engine.py", "native_backend.py")}, "stages": {}}

    def execute(name, fn, *args):
        try:
            fn(*args)
        except Exception as exc:
            receipt["stages"][name] = {"status": "failed_or_blocked", "reason": str(exc)}
        else:
            receipt["stages"][name] = {"status": "completed"}
        (a.out / "campaign.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    if a.stage in ("all", "dyad"):
        for c in checkpoints:
            execute("dyad:" + c["id"], dyad, cfg, c, a.out / ("dyad_" + c["id"]))
    for name, fn in (("basis", basis), ("triad", triad)):
        if a.stage in ("all", name):
            checkpoint = cfg.get(name + "_checkpoint", names[-1])
            if checkpoint not in by_name:
                raise ValueError(f"unknown {name} checkpoint")
            execute(name, fn, cfg, by_name[checkpoint], a.out / name)
    print(json.dumps(receipt, indent=2))
    if any(x["status"] != "completed" for x in receipt["stages"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
