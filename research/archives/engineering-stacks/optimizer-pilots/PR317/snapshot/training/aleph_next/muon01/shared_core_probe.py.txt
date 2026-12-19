"""DG-MUON-02C: synthetic shared-core and larger matrix CPU qualification."""
import copy
import json
import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from precision_probe import exact_direction, measures
from schedule_probe import SCHEDULES

ARMS = {
    "native": ("incumbent", torch.bfloat16),
    "inc_fp16": ("incumbent", torch.float16),
    "default_fp16": ("default", torch.float16),
    "default_bf16": ("default", torch.bfloat16),
    "polar_fp16": ("polar_express", torch.float16),
    "default_fp32": ("default", torch.float32),
}
MATRIX_SEEDS = (617, 719, 823)
SHAPES = ((128, 128), (64, 256), (256, 64), (128, 576), (576, 128),
          (256, 1152), (1152, 256))
SPECTRA = ("flat", "decay", "rank4", "rankhalf")
FIT_SEEDS = (911, 1013, 1103, 1213)
STEPS = 64
LR = 0.003


def native(g):
    """Eager replay of the pinned streamed CUDA incumbent's formula."""
    z = g.bfloat16()
    tall = z.shape[0] > z.shape[1]
    if tall:
        z = z.T
    z = z / z.norm().clamp(min=1e-7)
    for _ in range(5):
        gram = z @ z.T
        poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        z = torch.addmm(z, poly, z, beta=3.4445)
    return z.T if tall else z


def prepare(g, arm):
    """Normalize on host before casting; transfer one matrix."""
    if g.dtype != torch.float32 or g.ndim != 2:
        raise ValueError("expected FP32 matrix")
    schedule, dtype = ARMS[arm]
    if arm == "native":
        return g.bfloat16()
    _, safety, _ = SCHEDULES[schedule]
    n = g.norm()
    denom = n.clamp_min(1e-7) if schedule == "incumbent" else safety*n + 1e-8
    return (g / denom).to(dtype)


def polynomial(x, arm):
    """No second normalization for challenger; preserve received dtype."""
    if arm == "native":
        return native(x)
    tall = x.shape[0] > x.shape[1]
    for a, b, c in SCHEDULES[ARMS[arm][0]][0]:
        gram = x.T @ x if tall else x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, x, poly, beta=a) if tall else torch.addmm(x, poly, x, beta=a)
    return x


def direction(g, arm):
    return polynomial(prepare(g, arm), arm).float()


def self_test():
    from precision_probe import normalized, iterate

    rng = torch.Generator().manual_seed(1511)
    for m, n in ((16, 64), (64, 16), (32, 32)):
        g = torch.randn(m, n, generator=rng)
        for arm, (schedule, dtype) in ARMS.items():
            z = direction(g, arm)
            assert z.shape == g.shape and torch.isfinite(z).all()
            assert not direction(torch.zeros_like(g), arm).count_nonzero()
            assert prepare(g, arm).element_size() == (4 if dtype == torch.float32 else 2)
            ref = iterate(normalized(g[None], schedule, "bf16" if arm == "native" else "fp32"),
                          schedule, "native", dtype_override=dtype)[0].float()
            assert float((ref-z).norm()/ref.norm()) < 0.15
        torch.testing.assert_close(direction(g, "native"), native(g).float(), rtol=0, atol=0)
    try:
        prepare(g.bfloat16(), "default_fp16")
    except ValueError:
        pass
    else:
        raise AssertionError("premature cast accepted")


def matrix_screen():
    rows = {arm: [] for arm in ARMS}
    for seed in MATRIX_SEEDS:
        rng = torch.Generator().manual_seed(seed)
        for m, n in SHAPES:
            k = min(m, n)
            u = torch.linalg.qr(torch.randn(m, k, generator=rng, dtype=torch.float64)).Q
            v = torch.linalg.qr(torch.randn(n, k, generator=rng, dtype=torch.float64)).Q
            for spec in SPECTRA:
                rank = {"rank4": 4, "rankhalf": k//2}.get(spec, k)
                a, b = u[:, :rank], v[:, :rank]
                s = (torch.ones(rank, dtype=torch.float64) if spec == "flat" else
                     torch.logspace(0, -3, rank, dtype=torch.float64))
                g = ((a*s) @ b.T).float()
                for arm, (schedule, _) in ARMS.items():
                    ref = exact_direction(schedule, a, b, s)
                    z = direction(g, arm).double()
                    err, cos, leak = measures(z, ref, a @ b.T, a, b)
                    assert all(math.isfinite(t) for t in (err, cos, leak))
                    rows[arm].append((spec, err, cos, leak))
    out = {}
    for arm, vals in rows.items():
        out[arm] = {}
        for label, selected in (("low_rank", [r for r in vals if r[0].startswith("rank")]),
                                ("full_rank", [r for r in vals if not r[0].startswith("rank")])):
            out[arm][label] = dict(n=len(selected), error=statistics.mean(r[1] for r in selected),
                                   max_error=max(r[1] for r in selected),
                                   cosine=statistics.mean(r[2] for r in selected),
                                   leakage=statistics.mean(r[3] for r in selected))
    return out


class Block(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.n1 = nn.RMSNorm(width)
        self.n2 = nn.RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width//2, bias=False)
        self.v = nn.Linear(width, width//2, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 4*width, bias=False)
        self.gate = nn.Linear(width, 4*width, bias=False)
        self.down = nn.Linear(4*width, width, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        h = self.n1(x)
        q = self.q(h).reshape(b, t, 4, d//4).transpose(1, 2)
        k = self.k(h).reshape(b, t, 2, d//4).transpose(1, 2).repeat_interleave(2, dim=1)
        v = self.v(h).reshape(b, t, 2, d//4).transpose(1, 2).repeat_interleave(2, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h))*self.up(h))


class TinyAleph(nn.Module):
    """Tied embeddings, learned positions, grouped attention and a shared block."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 32)
        nn.init.normal_(self.embed.weight, std=0.1)
        self.pos = nn.Parameter(torch.randn(12, 32)*0.1)
        self.blocks = nn.ModuleList([Block() for _ in range(3)])
        self.norm = nn.RMSNorm(32)

    def forward(self, ids):
        x = self.blocks[0](self.embed(ids) + self.pos[:ids.shape[1]])
        for _ in range(2):
            x = self.blocks[1](x)
        x = self.norm(self.blocks[2](x))
        return F.linear(x, self.embed.weight)


def data(seed, train):
    """Disjoint initial-pair roots; modular recurrence, not a language corpus."""
    rng = torch.Generator().manual_seed(seed)
    roots = torch.randperm(32*32, generator=rng)
    pool = roots[:768] if train else roots[768:]
    # Disjoint train/dev roots within each fit seed, matched across arms.
    n = STEPS*8 if train else 256
    chosen = pool[torch.randperm(len(pool), generator=rng)[:n]]
    tokens = [chosen//32, chosen % 32]
    for _ in range(11):
        tokens.append((tokens[-1] + 2*tokens[-2] + 3) % 32)
    t = torch.stack(tokens, dim=-1).reshape(-1, 8, 13)
    # First token alone cannot identify the recurrence; omit that target.
    return t[..., :-1], t[..., 1:]


def loss(model, x, y):
    return F.cross_entropy(model(x)[:, 1:].reshape(-1, 32), y[:, 1:].reshape(-1))


def eval_loss(model, dev):
    with torch.no_grad():
        return statistics.mean(float(loss(model, x, y)) for x, y in zip(*dev, strict=True))


def diagnostics(directions, arm):
    result = []
    schedule = ARMS[arm][0]
    for name, g in directions:
        a, s, vh = torch.linalg.svd(g.double(), full_matrices=False)
        if float(s[0]) == 0:
            continue
        ref = exact_direction(schedule, a, vh.T, s)
        z = direction(g, arm).double()
        relative = float((z-ref).norm()/ref.norm().clamp_min(1e-30))
        result.append(dict(site="core" if name.startswith("blocks.1.") else "shell",
                           stable_rank=float((s/s[0]).square().sum()),
                           rank_fraction=float((s/s[0]>1e-3).double().mean()),
                           rel_error=relative, rms=float(z.square().mean().sqrt()),
                           update_rms=LR*0.2*math.sqrt(max(g.shape))*float(z.square().mean().sqrt())))
    assert len(result) == 21
    return result


def fit(base, train, dev, arm):
    model = copy.deepcopy(base)
    named = list(model.named_parameters())
    hidden = [(n, p) for n, p in named if n.startswith("blocks.") and p.ndim == 2]
    other = [(n, p) for n, p in named if not (n.startswith("blocks.") and p.ndim == 2)]
    assert len(hidden) == 21 and len({p.data_ptr() for _, p in named}) == len(named)
    moms = {n: torch.zeros_like(p) for n, p in hidden}
    opt = torch.optim.AdamW([{"params": [p for _, p in other if p.ndim == 2], "weight_decay": 0.1},
                             {"params": [p for _, p in other if p.ndim == 1], "weight_decay": 0}],
                            lr=LR, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    d0 = eval_loss(model, dev)
    diag = []
    for i, (x, y) in enumerate(zip(*train, strict=True)):
        model.zero_grad(set_to_none=True)
        l = loss(model, x, y)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        with torch.no_grad():
            inputs = []
            for n, p in hidden:
                g = p.grad
                m = moms[n]
                m.lerp_(g, 0.05)
                h = g.lerp(m, 0.95)
                u = direction(h, arm)
                p.mul_(1-LR*0.1).add_(u, alpha=-LR*0.2*math.sqrt(max(p.shape)))
                assert torch.isfinite(p).all()
                if i in (0, STEPS-1):
                    inputs.append((n, h))
            if inputs:
                diag.extend(diagnostics(inputs, arm))
            opt.step()
    return dict(initial=d0, final=eval_loss(model, dev),
                diagnostic={k: statistics.mean(r[k] for r in diag) for k in (
                    "stable_rank", "rank_fraction", "rel_error", "rms", "update_rms")},
                core_diagnostic={k: statistics.mean(r[k] for r in diag if r["site"] == "core")
                                 for k in ("stable_rank", "rank_fraction", "rel_error", "update_rms")})


def training_screen():
    out = {arm: [] for arm in ARMS}
    for seed in FIT_SEEDS:
        torch.manual_seed(seed)
        base = TinyAleph()
        train, dev = data(seed+100000, True), data(seed+100000, False)
        tr = set((train[0][..., 0]*32 + train[0][..., 1]).flatten().tolist())
        de = set((dev[0][..., 0]*32 + dev[0][..., 1]).flatten().tolist())
        assert len(tr) == 512 and len(de) == 256 and not tr & de
        for arm in ARMS:
            result = fit(base, train, dev, arm)
            assert math.isfinite(result["final"])
            out[arm].append(result)
        print(json.dumps({"stage": "seed", "seed": seed, "final": {a: out[a][-1]["final"] for a in ARMS}}), flush=True)
    return out


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    self_test()
    matrix = matrix_screen()
    print(json.dumps({"stage": "matrix", "matrix": matrix}, allow_nan=False), flush=True)
    fit_result = training_screen()
    print(json.dumps({"stage": "complete", "torch": torch.__version__, "self_test": "PASS",
                      "matrix": matrix, "fits": fit_result,
                      "wall_seconds": time.monotonic()-start}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
