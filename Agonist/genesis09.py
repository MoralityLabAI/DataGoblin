"""GEN-09: offline paired analysis of operator-supplied recurrent activation traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from Agonist.tinker_gym import canonical, digest

VERSION = "genesis09.v1"
TRACE_SCHEMA = "genesis09.trace.v1"
MAX_BYTES = 64 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}")


def valid_hash(x):
    return isinstance(x, str) and HEX.fullmatch(x) is not None


def load_trace(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("trace file exceeds bounded size")
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError("trace file exceeds bounded size")
    obj = json.loads(raw)
    validate_trace(obj)
    return obj, hashlib.sha256(raw).hexdigest()


def validate_trace(obj):
    if not isinstance(obj, dict) or obj.get("schema") != TRACE_SCHEMA:
        raise ValueError("invalid trace schema")
    if obj.get("kind") not in {"fixture", "operator_capture"}:
        raise ValueError("invalid capture kind")
    for name in ("base_sha256", "tokenizer_sha256", "capture_code_sha256", "execution_config_sha256"):
        if not valid_hash(obj.get(name)):
            raise ValueError("missing or invalid identity: " + name)
    adapter = obj.get("adapter_sha256")
    if adapter is not None and not valid_hash(adapter):
        raise ValueError("invalid adapter identity")
    if type(obj.get("layer")) is not int or obj["layer"] < 0:
        raise ValueError("invalid physical layer")
    if obj.get("probe") != "post_recurrent_block_residual":
        raise ValueError("unsupported probe")
    rows = obj.get("rows")
    if not isinstance(rows, list) or not 4 <= len(rows) <= 256:
        raise ValueError("require 4..256 independent roots")
    keys = []
    shape = None
    vectors = []
    for row in rows:
        if not isinstance(row, dict) or not valid_hash(row.get("root")) or not valid_hash(row.get("prompt_sha256")):
            raise ValueError("invalid root or prompt identity")
        if type(row.get("token_index")) is not int or row["token_index"] < 0:
            raise ValueError("invalid token position")
        keys.append((row["root"], row["prompt_sha256"], row["token_index"]))
        states = row.get("states")
        if not isinstance(states, list) or not 2 <= len(states) <= 8:
            raise ValueError("require 2..8 ordered pass states")
        for state in states:
            if not isinstance(state, list) or not 2 <= len(state) <= 8192:
                raise ValueError("invalid feature width")
            if any(type(v) not in (int, float) or not -1e8 <= v <= 1e8 for v in state):
                raise ValueError("nonfinite or invalid feature")
        if len({len(state) for state in states}) != 1:
            raise ValueError("ragged pass states")
        current = (len(states), len(states[0]))
        if shape is None:
            shape = current
        elif current != shape:
            raise ValueError("mismatched pass or feature counts")
        vectors.append(states)
    if len({key[0] for key in keys}) != len(keys):
        raise ValueError("duplicate root")
    return keys, np.asarray(vectors, dtype=np.float64)


def cka(a, b):
    """Linear CKA across independent roots; undefined for constant features."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    aa, bb = a @ a.T, b @ b.T
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    return float(np.sum(aa * bb) / denom) if denom else None


def relative_steps(x):
    norms = np.linalg.norm(x[:, :-1, :], axis=-1)
    delta = np.linalg.norm(x[:, 1:, :] - x[:, :-1, :], axis=-1)
    if np.any(norms <= 1e-12):
        raise ValueError("degenerate state norm; relative step undefined")
    return delta / norms


def paired_interval(a, b):
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(20261130)
    indices = rng.integers(0, len(d), size=(1000, len(d)))
    means = d[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"mean_delta": float(d.mean()), "bootstrap_95": [float(low), float(high)]}


def analyze(base, adapted, source_hashes=None):
    base_keys, a = validate_trace(base)
    adapter_keys, b = validate_trace(adapted)
    for field in ("kind", "base_sha256", "tokenizer_sha256", "capture_code_sha256",
                  "execution_config_sha256", "layer", "probe"):
        if base[field] != adapted[field]:
            raise ValueError("unmatched trace metadata: " + field)
    if base.get("adapter_sha256") is not None or adapted.get("adapter_sha256") is None:
        raise ValueError("require base and adapter captures")
    if set(base_keys) != set(adapter_keys) or a.shape != b.shape:
        raise ValueError("unmatched roots, token positions or feature shapes")
    order = {key: i for i, key in enumerate(adapter_keys)}
    b = b[[order[key] for key in base_keys]]
    sa, sb = relative_steps(a), relative_steps(b)
    pass_records = []
    for i in range(a.shape[1]):
        norm = np.linalg.norm(a[:, i, :], axis=-1)
        if np.any(norm <= 1e-12):
            raise ValueError("degenerate base state norm")
        drift = np.linalg.norm(b[:, i, :] - a[:, i, :], axis=-1) / norm
        row = {"pass": i + 1, "linear_cka": cka(a[:, i, :], b[:, i, :]),
               "mean_relative_adapter_drift": float(drift.mean())}
        if i:
            row.update({"base_relative_step": float(sa[:, i - 1].mean()),
                        "adapter_relative_step": float(sb[:, i - 1].mean()),
                        "paired_step_change": paired_interval(sa[:, i - 1], sb[:, i - 1])})
        pass_records.append(row)
    return {"schema": VERSION, "capture_kind": base["kind"], "roots": len(base_keys),
            "passes": a.shape[1], "features": a.shape[2], "layer": base["layer"],
            "base_sha256": base["base_sha256"], "adapter_sha256": adapted["adapter_sha256"],
            "capture_code_sha256": base["capture_code_sha256"],
            "execution_config_sha256": base["execution_config_sha256"],
            "source_file_sha256": source_hashes, "pass_metrics": pass_records,
            "causal_claim": False, "provider_attestation": False}


def fixture_pair():
    meta = {"schema": TRACE_SCHEMA, "kind": "fixture", "base_sha256": digest("base"),
            "tokenizer_sha256": digest("tokenizer"), "capture_code_sha256": digest("capture"),
            "execution_config_sha256": digest("config"), "layer": 17,
            "probe": "post_recurrent_block_residual"}
    base, adapted = {**meta, "adapter_sha256": None, "rows": []}, {
        **meta, "adapter_sha256": digest("adapter"), "rows": []}
    for i in range(8):
        key = {"root": digest(["fixture", i]), "prompt_sha256": digest(["prompt", i]),
               "token_index": 10}
        v = np.array([i + 1.0, 2.0, 3.0])
        base["rows"].append({**key, "states": [v.tolist(), (v * 1.5).tolist(), (v * 1.8).tolist()]})
        adapted["rows"].append({**key, "states": [v.tolist(), (v * 1.2).tolist(), (v * 1.3).tolist()]})
    return base, adapted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "analyze"])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapted", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "fixture":
        base, adapted = fixture_pair()
        print(canonical(analyze(base, adapted)))
        return
    if not args.base or not args.adapted or not args.out:
        parser.error("analyze requires --base --adapted --out")
    if args.out.exists():
        parser.error("output path must be fresh")
    base, base_hash = load_trace(args.base)
    adapted, adapted_hash = load_trace(args.adapted)
    result = analyze(base, adapted, {"base": base_hash, "adapted": adapted_hash})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(canonical({"status": "complete", "kind": result["capture_kind"], "roots": result["roots"]}))


if __name__ == "__main__":
    main()
