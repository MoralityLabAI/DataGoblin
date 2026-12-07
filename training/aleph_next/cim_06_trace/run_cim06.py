"""Offline CLI: load the exact historical direct-A kernels, trace local weights only."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from trace_direct_a import trace

PIN = "b078ab75274a2f95449b1daf99b80529049663e7"
SOURCES = {
    "training/aleph_rlt_placement/gym.py": (
        "3553cfc77a86ab6957816aaac82565c5da68275e", ("schedule", "Block", "Aleph")),
    "training/aleph_next/candidate01/colab10m.py": (
        "724728ccf7ed4d745fc61720aeadda392d518f3d", ("rotary",)),
    "training/aleph_next/candidate01/colab10m_xla.py": (
        "613665a0642e1f82b009fad8cbdc927457f73db2", ("dense", "norm", "block_forward", "logits")),
    "training/aleph_rlt_placement/packing.py": (
        "cd7b016d1899910a4ca50a16ed7e95cdae43e909", ("sdpa_mask",)),
}


def build_runner(sources):
    """Compile only the named definitions, not the historical training entrypoints."""
    ns = {"torch": torch, "nn": nn, "F": F, "math": math, "__name__": "cim06_pinned_runner"}
    for path, (_, names) in SOURCES.items():
        tree = ast.parse(sources[path], filename=path)
        selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        if tuple(n.name for n in selected) != names:
            raise ValueError(f"missing or reordered definitions in {path}")
        exec(compile(ast.Module(body=selected, type_ignores=[]), path, "exec"), ns)
    return SimpleNamespace(**ns)


def load_runner(repo):
    sources = {}
    for path, (blob, _) in SOURCES.items():
        data = subprocess.check_output(["git", "-C", str(repo), "show", f"{PIN}:{path}"])
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != blob:
            raise ValueError(f"pinned source blob mismatch: {path}")
        sources[path] = data.decode()
    return build_runner(sources)


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fixture(runner):
    torch.manual_seed(137)
    model = runner.Aleph(width=16, vocab=64, heads=4, kv=1, core_ff=70).eval()
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().numpy().tobytes())
    return model, h.hexdigest()


def native_model(runner, path, expected):
    from safetensors.torch import load_file

    if path.suffix != ".safetensors" or file_sha(path) != expected:
        raise ValueError("local native safetensors SHA-256 mismatch")
    with torch.device("meta"):
        model = runner.Aleph(width=2048, vocab=49152, heads=16, kv=4, core_ff=8960)
    if sum(p.numel() for p in model.parameters()) != 999352320:
        raise ValueError("unexpected native geometry")
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True, assign=True)
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-repo", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--prompt-ids", default="[1,2,3,4]")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--address-space-gib", type=int)
    p.add_argument("--cpu-seconds", type=int)
    a = p.parse_args()
    if a.checkpoint:
        if not a.checkpoint_sha256 or not a.address_space_gib or not a.cpu_seconds:
            p.error("native mode requires checkpoint hash and explicit POSIX address-space/CPU caps")
        import resource

        if a.address_space_gib < 1 or a.cpu_seconds < 1:
            p.error("positive resource caps required")
        limit = a.address_space_gib * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_seconds, a.cpu_seconds))
    if a.out.exists():
        p.error("refusing to overwrite existing trace")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = load_runner(a.source_repo)
    if a.fixture:
        model, identity = fixture(runner)
    else:
        identity = a.checkpoint_sha256
        model = native_model(runner, a.checkpoint, identity)
    prompt = json.loads(a.prompt_ids)
    doc = trace(model, runner, prompt, a.steps, identity)
    doc["metadata"].update(source_commit=PIN, fixture=a.fixture,
                           identity_kind="fixture_parameter_digest" if a.fixture else "checkpoint_file_sha256")
    with a.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(doc, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
