"""DG-MEM-02: learned delta memory over frozen activation packets (CPU development)."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self, width, rank=32, values=8, gated=True, loops=1):
        super().__init__()
        if min(width, rank, values) < 1 or loops not in (1, 3):
            raise ValueError("invalid geometry")
        self.rank, self.values, self.gated, self.loops = rank, values, gated, loops
        self.key = nn.Linear(width, rank, bias=False)
        self.query = nn.Linear(width, rank, bias=False)
        self.value = nn.Linear(width, values, bias=False)
        self.gate = nn.Linear(width + 2, 1)
        self.refine = nn.Linear(values, rank, bias=False)
        self.head = nn.Linear(values, values + 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        nn.init.zeros_(self.refine.weight)

    def empty(self, batch):
        return self.key.weight.new_zeros(batch, self.rank, self.values)

    def write(self, state, x, valid):
        k = F.normalize(self.key(x), dim=-1)
        v = self.value(x)
        old = torch.einsum("bkv,bk->bv", state, k)
        residual = v - old
        eta = torch.sigmoid(self.gate(torch.cat((x, old.norm(dim=-1, keepdim=True),
                                                residual.norm(dim=-1, keepdim=True)), -1)))
        scale = eta if self.gated else torch.ones_like(eta)
        return state + torch.einsum("bk,bv->bkv", k, residual * scale * valid[:, None])

    def read(self, state, x):
        anchor = F.normalize(self.query(x), dim=-1)
        q = anchor
        for step in range(self.loops):
            r = torch.einsum("bkv,bqk->bqv", state, q)
            if step + 1 < self.loops:
                q = F.normalize(anchor + 0.25 * torch.tanh(self.refine(r)), dim=-1)
        return self.head(r)

    def forward(self, writes, valid, queries):
        state = self.empty(writes.shape[0])
        for t in range(writes.shape[1]):
            state = self.write(state, writes[:, t], valid[:, t])
        return self.read(state, queries), state


def digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fixture(seed, roots, load, width=48, values=8):
    """Fixed synthetic activation generator; no LM or checkpoint involved."""
    if load < 2 or width < 24 or roots < 1:
        raise ValueError("invalid fixture")
    rng = np.random.default_rng(seed)
    mix = np.random.default_rng(124).normal(size=(24 + values, width)).astype(np.float32)
    mix /= np.sqrt(width)
    writes = np.zeros((roots, load + 1, width), np.float32)
    valid = np.zeros((roots, load + 1), np.float32)
    queries = np.zeros((roots, 4, width), np.float32)
    targets = np.zeros((roots, 4), np.int64)
    for i in range(roots):
        p = rng.normal(size=(1, 24))
        keys = 0.55 * p + rng.normal(size=(load + 1, 24))
        vals = rng.integers(values, size=load)
        for j in range(load + 1):
            idx = j if j < load else 0
            val = vals[idx] if j < load else (vals[0] + 1) % values
            encoded = np.r_[keys[idx], np.eye(values)[val] * 4] @ mix
            writes[i, j] = np.tanh(encoded + rng.normal(0, 0.08, width))
            valid[i, j] = 1
        for j, idx in enumerate((0, 1, load - 1, load)):
            encoded = np.r_[keys[idx], np.zeros(values)] @ mix
            queries[i, j] = np.tanh(encoded + rng.normal(0, 0.15, width))
        targets[i] = ((vals[0] + 1) % values, vals[1], vals[-1], values)
    return tuple(torch.from_numpy(x) for x in (writes, valid, queries, targets))


def load_packet(path, identity, expected_sha):
    """Operator-exported activations; checksum binds the complete packet bytes."""
    path = Path(path)
    if path.stat().st_size > 128 << 20:
        raise ValueError("packet size")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("packet digest or size")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) != 6 or sum(e.file_size for e in entries) > 128 << 20:
            raise ValueError("packet expanded size")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if set(data.files) != {"identity", "roots", "writes", "valid", "queries", "targets"}:
            raise ValueError("packet fields")
        if data["identity"].item() != identity:
            raise ValueError("packet identity")
        roots = data["roots"]
        w, m, q, y = (data[k] for k in ("writes", "valid", "queries", "targets"))
    if (roots.ndim != 1 or roots.dtype.kind not in "iu" or len(set(roots.tolist())) != len(roots)
            or w.ndim != 3 or q.ndim != 3 or w.shape[0] != len(roots) or q.shape[0] != len(roots)
            or w.shape[-1] != q.shape[-1] or m.shape != w.shape[:2] or y.shape != q.shape[:2]
            or min(w.shape + q.shape) < 1 or w.shape[1] > 256 or q.shape[1] > 64
            or w.dtype != np.float32 or q.dtype != np.float32 or m.dtype != np.float32
            or y.dtype != np.int64 or not all(np.isfinite(a).all() for a in (w, m, q))
            or not np.isin(m, (0, 1)).all() or y.min() < 0 or y.max() > 8):
        raise ValueError("invalid activation packet")
    return set(roots.tolist()), tuple(torch.from_numpy(a.copy()) for a in (w, m, q, y))


def fit(train, dev, seed, gated, loops, steps=160, rank=32):
    torch.manual_seed(seed)
    model = Adapter(train[0].shape[-1], rank=rank, gated=gated, loops=loops)
    initial = digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    rng = torch.Generator().manual_seed(seed + 1000)
    for _ in range(steps):
        ids = torch.randint(len(train[0]), (32,), generator=rng)
        w, m, q, y = (x[ids] for x in train)
        logits, _ = model(w, m, q)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        w, m, q, y = dev
        logits, state = model(w, m, q)
        correct = logits.argmax(-1).eq(y)
        zero = model.read(torch.zeros_like(state), q).argmax(-1).eq(y)
    return model, {"seed": seed, "gated": gated, "loops": loops, "rank": rank,
                   "steps": steps, "initial_sha": initial, "final_sha": digest(model),
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "state_bytes_per_root": state[0].numel() * state.element_size(),
                   "correct": int(correct.sum()), "total": correct.numel(),
                   "root_exact": int(correct.all(-1).sum()), "roots": len(y),
                   "per_column": correct.sum(0).tolist(), "zero_correct": int(zero.sum()),
                   "root_scores": correct.int().tolist()}


def save_state(path, state, binding, secret):
    """Authenticated, atomic, single-state snapshot; caller owns secret and namespace."""
    if len(secret) < 32 or state.ndim != 2 or not torch.isfinite(state).all():
        raise ValueError("invalid state or authentication key")
    payload = state.detach().cpu().numpy().astype("<f4", copy=False).tobytes()
    header = json.dumps({"binding": binding, "shape": list(state.shape), "schema": 1},
                        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    body = len(header).to_bytes(4, "little") + header + payload
    tag = hmac.digest(secret, body, "sha256")
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(tag + body)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def load_state(path, binding, secret, shape):
    path = Path(path)
    if len(secret) < 32 or path.stat().st_size > 4 * shape[0] * shape[1] + 65536:
        raise ValueError("snapshot bound")
    raw = path.read_bytes()
    tag, body = raw[:32], raw[32:]
    if not hmac.compare_digest(tag, hmac.digest(secret, body, "sha256")):
        raise ValueError("snapshot authentication")
    n = int.from_bytes(body[:4], "little")
    if json.loads(body[4:4 + n]) != {"binding": binding, "shape": list(shape), "schema": 1}:
        raise ValueError("snapshot binding")
    x = np.frombuffer(body[4 + n:], dtype="<f4")
    if x.size != shape[0] * shape[1] or not np.isfinite(x).all():
        raise ValueError("snapshot payload")
    return torch.from_numpy(x.reshape(shape).copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seeds", type=int, nargs="+", default=[31, 37])
    parser.add_argument("--load", type=int, default=12)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--identity")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--train-packet", type=Path)
    parser.add_argument("--dev-packet", type=Path)
    parser.add_argument("--train-sha")
    parser.add_argument("--dev-sha")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not 1 <= args.steps <= 4096 or not 1 <= args.rank <= 256 or len(args.seeds) > 8:
        parser.error("invalid development envelope")
    fields = (args.identity, args.train_packet, args.dev_packet, args.train_sha, args.dev_sha)
    if any(fields):
        if not all(fields):
            parser.error("all packet binding fields required")
        tr, train = load_packet(args.train_packet, args.identity, args.train_sha)
        de, dev = load_packet(args.dev_packet, args.identity, args.dev_sha)
        if tr & de or train[0].shape[-1] != dev[0].shape[-1]:
            parser.error("overlapping roots or incompatible geometry")
        source = {"kind": "operator-activation-packet", "identity": args.identity,
                  "train_sha": args.train_sha, "dev_sha": args.dev_sha}
    else:
        train, dev = fixture(1041, 512, args.load), fixture(1042, 128, args.load)
        source = {"kind": "synthetic", "train_seed": 1041, "dev_seed": 1042, "load": args.load}
    rows = []
    for seed in args.seeds:
        for gated in (False, True):
            for loops in (1, 3):
                model, report = fit(train, dev, seed, gated, loops, args.steps, args.rank)
                if args.weights_dir is not None:
                    args.weights_dir.mkdir(parents=True, exist_ok=True)
                    path = args.weights_dir / f"seed{seed}-gate{int(gated)}-loop{loops}.npz"
                    np.savez(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
                    report["weights_file_sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append(report)
    args.out.write_text(json.dumps({"source": source, "train_roots": len(train[0]),
                                    "dev_roots": len(dev[0]), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
