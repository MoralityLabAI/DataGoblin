"""ATG-11B: autograd factors and shadow momentum on an offline tiny transformer."""

import json
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spanmuon import bypass_candidate, candidate, direction, relative_error


class Toy(nn.Module):
    def __init__(self, d=64, loops=3):
        super().__init__()
        self.d, self.loops = d, loops
        self.emb = nn.Embedding(32, d)
        self.pos = nn.Embedding(128, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * d, bias=False)
        self.down = nn.Linear(2 * d, d, bias=False)
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d) for _ in range(3))
        self.read = nn.Linear(d, 32, bias=False)

    def forward(self, tokens):
        b, t = tokens.shape
        x = self.emb(tokens) + self.pos(torch.arange(t))
        for _ in range(self.loops):
            q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
            q, k, v = [z.reshape(b, t, 4, self.d // 4).transpose(1, 2) for z in (q, k, v)]
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.out(a.transpose(1, 2).reshape(b, t, self.d))
            x = x + self.down(F.silu(self.up(self.n2(x))))
        return self.read(self.n3(x))


class Capture:
    def __init__(self, model):
        self.modules = {name: getattr(model, name) for name in ("qkv", "out", "up", "down")}
        self.rows = {}
        self.handles = [module.register_forward_hook(self.hook(name)) for name, module in self.modules.items()]

    def hook(self, name):
        def capture(_module, inputs, output):
            row = [inputs[0].detach().reshape(-1, inputs[0].shape[-1]).numpy(), None]
            self.rows.setdefault(name, []).append(row)

            def save(grad):
                row[1] = grad.detach().reshape(-1, grad.shape[-1]).numpy()

            output.register_hook(save)
        return capture

    def factors(self, name):
        rows = self.rows[name]
        return np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])

    def close(self):
        for h in self.handles:
            h.remove()


def batch(rng, b, t):
    x = np.empty((b, t + 1), dtype=np.int64)
    x[:, :2] = rng.integers(0, 32, size=(b, 2))
    for i in range(2, t + 1):
        x[:, i] = (x[:, i - 1] + x[:, i - 2] + 1) % 32
    return torch.from_numpy(x[:, :-1]), torch.from_numpy(x[:, 1:])


def ranks(x):
    s = np.linalg.svd(x, compute_uv=False)
    energy = np.cumsum(s**2)
    return [int(np.sum(s > 1e-10 * s[0])), int(np.searchsorted(energy, .99 * energy[-1]) + 1)] if s[0] else [0, 0]


def trace(seed, d, b, t, steps=12):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Toy(d).double()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    capture = Capture(model)
    momentum, prev, rows = {}, {}, []
    for step in range(steps):
        capture.rows.clear()
        opt.zero_grad(set_to_none=True)
        x, y = batch(rng, b, t)
        loss = F.cross_entropy(model(x).reshape(-1, 32), y.reshape(-1))
        loss.backward()
        for name, module in capture.modules.items():
            a, v = capture.factors(name)
            assert len(a) == b * t * model.loops
            g = module.weight.grad.detach().numpy().T
            factor_err = relative_error(a.T @ v, g)
            assert factor_err < 1e-12
            momentum[name] = .95 * momentum.get(name, np.zeros_like(g)) + g
            m = .95 * momentum[name] + g
            cap = min(m.shape) // 2
            rec = {"seed": seed, "shape": [d, b, t], "step": step, "layer": name,
                   "rows": len(a), "cap": cap, "a_rank": ranks(a), "b_rank": ranks(v),
                   "factor_error": factor_err, "loss": float(loss.detach())}
            eps = max(.25 * np.linalg.norm(m), 1e-12)
            arms = {"gradient": (g, a, v, 0), "current": (m, a, v, 0), "sketch": (m, a, v, cap)}
            arms["bypass_current"] = (m, a, v, 0)
            arms["bypass_sketch"] = (m, a, v, cap)
            old_a, old_v = prev.get(name, (a[:0], v[:0]))
            arms["history2"] = (m, np.concatenate((a, old_a)), np.concatenate((v, old_v)), 0)
            for arm, (mat, aa, vv, extra) in arms.items():
                damping = max(.25 * np.linalg.norm(mat), 1e-12) if arm == "gradient" else eps
                method = bypass_candidate if arm.startswith("bypass") else candidate
                info, out = method(mat, aa, vv, damping, cap, extra=extra, seed=seed + step)
                if out is not None:
                    actual = relative_error(out, direction(mat, "damped", damping))
                    assert actual <= info["bound"] + 1e-12
                    assert actual <= .01 + 1e-12
                    info["actual"] = actual
                rec[arm] = info
            prev[name] = (a, v)
            rows.append(rec)
        # AdamW drives the toy trajectory. Shadow momentum is diagnostic only.
        opt.step()
    capture.close()
    return rows


def summary(rows):
    result = []
    for shape in sorted({tuple(r["shape"]) for r in rows}):
        subset = [r for r in rows if tuple(r["shape"]) == shape]
        result.append({"shape": shape, "records": len(subset), "rows": subset[0]["rows"],
                       "factor_max": max(r["factor_error"] for r in subset),
                       "layer_ranks": {name: np.median([r["a_rank"] + r["b_rank"] for r in subset
                                                       if r["layer"] == name], axis=0).tolist()
                                       for name in ("qkv", "out", "up", "down")},
                       "arms": {arm: {"status": dict(Counter(r[arm]["status"] for r in subset)),
                                      "accept_post0": sum(r[arm]["status"] == "accept" and r["step"] > 0 for r in subset),
                                      "eligible_post0": sum(r[arm]["status"] != "rank" and r["step"] > 0 for r in subset),
                                      "median_residual_post0": float(np.median(values)) if (values := [
                                          r[arm]["residual"] for r in subset if r["step"] > 0 and r[arm]["residual"] is not None]) else None,
                                      "max_accepted_error": max((r[arm].get("actual", 0.) for r in subset), default=0.)}
                                for arm in ("gradient", "current", "sketch", "history2", "bypass_current", "bypass_sketch")}})
    return result


def test_trace():
    torch.set_num_threads(1)
    rows = trace(30, 32, 1, 3, steps=3)
    assert len(rows) == 12
    assert all(r["gradient"]["status"] == "accept" for r in rows)
    assert all(r["current"]["status"] == "accept" for r in rows if r["step"] == 0)
    assert all(r["factor_error"] < 1e-12 for r in rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records = [r for seed in (1700, 1701, 1702) for d, b, t in ((64, 1, 4), (64, 1, 8), (64, 2, 8),
                                                               (64, 4, 16), (128, 1, 4), (128, 2, 8))
               for r in trace(seed, d, b, t)]
    print(json.dumps(summary(records), indent=2))
