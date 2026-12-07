"""Physical optimizer placement for Aleph's frozen R=2, S=1 schedule."""
from __future__ import annotations

import hashlib
import json
import math
import re

ARMS = ("adamw", "muon", "muon_core", "muon_shell")
SITES = ("core", "input_shell", "answer", "output_shell", "embedding_norm")
_MATRIX = re.compile(r"blocks\.(0|[1-9][0-9]*)\.(q|kp|v|o|up|gate|down)\.weight")
_NORM = re.compile(r"blocks\.(0|[1-9][0-9]*)\.n[12]\.weight")


def parameter_site(name, shape):
    """Answer blocks count as fixed-depth only for the pinned S=1 schedule."""
    matrix = _MATRIX.fullmatch(name)
    norm = _NORM.fullmatch(name)
    if matrix and len(shape) == 2 and 0 <= int(matrix[1]) <= 13:
        block = int(matrix[1])
        if 1 <= block <= 10:
            return "core"
        if block == 0:
            return "input_shell"
        return "answer" if block in (11, 12) else "output_shell"
    if name == "embed.weight" and len(shape) == 2:
        return "embedding_norm"
    if len(shape) == 1 and (name == "norm.weight" or (norm and 0 <= int(norm[1]) <= 13)):
        return "embedding_norm"
    raise ValueError(f"unexpected parameter identity or shape: {name}")


def matrix_role(name, p):
    return parameter_site(name, p.shape) != "embedding_norm"


def uses_muon(arm, name, shape):
    if arm not in ARMS:
        raise ValueError(f"unknown optimizer placement: {arm}")
    site = parameter_site(name, shape)
    if site == "embedding_norm" or arm == "adamw":
        return False
    if arm == "muon":
        return True
    return (site == "core") == (arm == "muon_core")


def placement_summary(named_shapes, arm):
    """Count unique physical tensors, compute payload, and pin the full map."""
    if arm not in ARMS:
        raise ValueError(f"unknown optimizer placement: {arm}")
    groups = {site: {"tensors": 0, "parameters": 0, "muon_parameters": 0} for site in SITES}
    rows = []
    names = set()
    for name, shape in named_shapes:
        shape = tuple(shape)
        if name in names or not shape or any(n <= 0 for n in shape):
            raise ValueError(f"duplicate or invalid shape: {name}")
        names.add(name)
        site = parameter_site(name, shape)
        muon = uses_muon(arm, name, shape)
        count = math.prod(shape)
        group = groups[site]
        group["tensors"] += 1
        group["parameters"] += count
        group["muon_parameters"] += count if muon else 0
        rows.append((name, shape, site, "muon" if muon else "adamw"))
    if not rows:
        raise ValueError("empty placement")
    p = sum(g["parameters"] for g in groups.values())
    m = sum(g["muon_parameters"] for g in groups.values())
    state = 8 * p - 4 * m
    digest = hashlib.sha256(json.dumps(sorted(rows), separators=(",", ":")).encode()).hexdigest()
    return {"arm": arm, "parameters": p, "muon_parameters": m, "adamw_parameters": p - m,
            "muon_tensors": sum(row[3] == "muon" for row in rows),
            "adamw_tensors": sum(row[3] == "adamw" for row in rows),
            "optimizer_bytes": state, "host_payload_bytes": 4 * p + state,
            "groups": groups, "assignment_sha256": digest}


def aleph_shapes(width):
    """Independent shape ledger for the pinned native geometry; no tensor allocation."""
    ff = {1024: 4480, 2048: 8960}[width]
    yield "embed.weight", (49152, width)
    for i in range(14):
        inner = ff if 1 <= i <= 10 else 4 * width
        for norm in ("n1", "n2"):
            yield f"blocks.{i}.{norm}.weight", (width,)
        for name, shape in (("q", (width, width)), ("kp", (width // 4, width)),
                            ("v", (width // 4, width)), ("o", (width, width)),
                            ("up", (inner, width)), ("gate", (inner, width)),
                            ("down", (width, inner))):
            yield f"blocks.{i}.{name}.weight", shape
    yield "norm.weight", (width,)


def validate_native_placement(named_shapes, width, arm):
    actual = placement_summary(named_shapes, arm)
    expected = placement_summary(aleph_shapes(width), arm)
    if actual != expected:
        raise ValueError("native Aleph geometry or physical optimizer placement changed")
    return actual
