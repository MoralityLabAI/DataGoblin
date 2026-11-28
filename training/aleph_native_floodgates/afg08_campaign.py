"""AFG-08: checkpoint scaling campaign registry, strict registered loading and command plan.

The registry lists the five registered token counts. Only entries with
status "available" carry a SHA-256 and byte count; the loader accepts a
file only if both match its entry and its tensors match the native
Direct-A geometry exactly (same checks as the pinned 10M loader). The
plan prints, per available checkpoint, the vramorama-queued commands for
AFG-07, AFG-04 cells A and B, AFG-05 and AFG-06 in registered order. It
reads nothing from an active pretraining run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import native_cache as N
import torch

HERE = Path(__file__).resolve().parent
REGISTRY = HERE/"afg08_checkpoints.json"
TOKENS = (10_000_000, 100_000_000, 250_000_000, 500_000_000, 1_000_000_000)
LEASE = ["vramorama", "run", "--vram", "11G", "--owner", "afg08-scaling", "--guard-power", "300",
         "--pause-exit", "75", "--restart", "3", "--wait", "21600", "--"]


def load_registry(path=REGISTRY):
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    if reg.get("schema") != "aleph.afg08.checkpoints.v1":
        raise ValueError("registry schema")
    m = reg["model"]
    if (m["parameters"] != 999352320 or m["physical_blocks"] != 14 or m["target_word"] != list(N.TARGET_WORD)
            or m["tokenizer_sha256"] != "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"):
        raise ValueError("registry model identity")
    if tuple(c["tokens"] for c in reg["checkpoints"]) != TOKENS:
        raise ValueError("registry must list 10M, 100M, 250M, 500M and 1B tokens in order")
    for c in reg["checkpoints"]:
        if c["status"] == "available":
            if not (isinstance(c["sha256"], str) and len(c["sha256"]) == 64 and isinstance(c["bytes"], int)):
                raise ValueError("available checkpoint needs sha256 and bytes")
        elif c["status"] != "pending" or c["sha256"] is not None or c["bytes"] is not None:
            raise ValueError("pending checkpoint carries no identity")
    if reg["checkpoints"][0]["sha256"] != N.CHECKPOINT_SHA:
        raise ValueError("10M entry must be the AFG-03 checkpoint")
    return reg


def entry(reg, tokens):
    for c in reg["checkpoints"]:
        if c["tokens"] == tokens:
            return c
    raise KeyError(tokens)


def load_registered(path, item, device="cpu", factory=N.full_model, parameters=999352320):
    """Strict native load against a registry entry: size, SHA, key set, shapes, FP32, tied blocks."""
    from safetensors import safe_open

    if item["status"] != "available":
        raise ValueError("checkpoint not available")
    path = Path(path).resolve()
    if path.stat().st_size != item["bytes"] or N.file_sha(path) != item["sha256"]:
        raise ValueError("checkpoint does not match its registry entry")
    with torch.device("meta"):
        model = factory()
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    with safe_open(str(path), framework="pt", device=str(device)) as f:
        if set(f.keys()) != set(expected):
            raise ValueError("native state_dict key mismatch; no alias conversion")
        state = {}
        for k in expected:
            v = f.get_tensor(k)
            if tuple(v.shape) != expected[k] or v.dtype != torch.float32:
                raise ValueError(f"native tensor geometry/precision mismatch: {k}")
            state[k] = v
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if sum(p.numel() for p in model.parameters()) != parameters:
        raise ValueError("native parameter count")
    if any(model.blocks[N.TARGET_WORD[i]] is not model.blocks[N.TARGET_WORD[i+10]] for i in range(1, 11)):
        raise ValueError("physical weight tying changed")
    return model.eval().requires_grad_(False)


def load_for_run(checkpoint, tokens, device):
    """10M keeps the pinned AFG-01 loader; every other registered token count loads through its entry."""
    if tokens == TOKENS[0]:
        return N.load_native_checkpoint(checkpoint, device), N.CHECKPOINT_SHA
    item = entry(load_registry(), tokens)
    return load_registered(checkpoint, item, device), item["sha256"]


def plan(reg, local_dir, panel, python="python"):
    """Registered per-checkpoint order; AFG-04 cell B takes its learning rates from cell A's report."""
    steps = []
    folder = "training/aleph_native_floodgates"
    for c in reg["checkpoints"]:
        if c["status"] != "available":
            steps.append({"tokens": c["tokens"], "status": "pending", "commands": []})
            continue
        ckpt = str(Path(local_dir)/f"{c['tokens']}"/"model.safetensors")
        root = str(Path(local_dir)/f"{c['tokens']}"/"runs")
        common = ["--execute", "--checkpoint", ckpt, "--checkpoint-tokens", str(c["tokens"]),
                  "--data", panel, "--data-sha256", "<sha256 of panel>"]
        steps.append({"tokens": c["tokens"], "status": "available", "sha256": c["sha256"], "commands": [
            [*LEASE, python, f"{folder}/afg07_quality.py", *common, "--out", f"{root}/afg07"],
            [*LEASE, python, f"{folder}/afg04_local.py", "--checkpoint", ckpt,
             "--checkpoint-tokens", str(c["tokens"]), "--panel", panel, "--root", f"{root}/afg04"],
            [python, f"{folder}/afg05_router.py", "--offline",
             "--router-dataset", f"{root}/afg04/<cell a>/router_dataset.jsonl",
             "--report", f"{root}/afg04/<cell a>/report.json", "--out", f"{root}/afg05-offline"],
            [*LEASE, python, f"{folder}/afg05_router.py", *common,
             "--afg04-dir", f"{root}/afg04/<cell a>", "--out", f"{root}/afg05-online"],
            [*LEASE, python, f"{folder}/afg06_mtp.py", *common, "--out", f"{root}/afg06"],
        ]})
    return steps


def fixture():
    """Registered loading on a width-32 native model: exact file loads, tampered identity or keys refuse."""
    import tempfile

    from safetensors.torch import save_file

    reg = load_registry()
    src = N.mini_model()
    params = sum(p.numel() for p in src.parameters())
    with tempfile.TemporaryDirectory(prefix="afg08-") as folder:
        path = Path(folder)/"model.safetensors"
        save_file({k: v.contiguous() for k, v in src.state_dict().items()}, str(path))
        item = {"status": "available", "sha256": N.file_sha(path), "bytes": path.stat().st_size}
        model = load_registered(path, item, factory=N.mini_model, parameters=params)
        if N.tensor_hash(model) != N.tensor_hash(src):
            raise AssertionError("registered load changed weights")
        refused = 0
        for bad in ({**item, "sha256": "0"*64}, {**item, "bytes": item["bytes"]+1}, {**item, "status": "pending"}):
            try:
                load_registered(path, bad, factory=N.mini_model, parameters=params)
            except ValueError:
                refused += 1
        state = {k: v.contiguous() for k, v in src.state_dict().items()}
        state["renamed"] = state.pop(next(iter(state)))
        save_file(state, str(path))
        try:
            load_registered(path, {**item, "sha256": N.file_sha(path), "bytes": path.stat().st_size},
                            factory=N.mini_model, parameters=params)
        except ValueError:
            refused += 1
    if refused != 4:
        raise AssertionError("tampered checkpoint accepted")
    return {"registry": [c["status"] for c in reg["checkpoints"]], "loaded_exact": True, "refused": refused,
            "plan_available": [s["tokens"] for s in plan(reg, "D:/aleph-afg08", "panel.json") if s["commands"]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=REGISTRY)
    p.add_argument("--status", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--local-dir", default="D:/aleph-afg08")
    p.add_argument("--panel", default="D:/aleph-afg04/panel/afg04-panel.json")
    a = p.parse_args()
    if a.fixture:
        print(json.dumps(fixture(), sort_keys=True))
        return
    reg = load_registry(a.registry)
    if a.plan:
        print(json.dumps(plan(reg, a.local_dir, a.panel), indent=1))
    else:
        print(json.dumps([{k: c[k] for k in ("tokens", "status", "sha256")} for c in reg["checkpoints"]], indent=1))


if __name__ == "__main__":
    main()
