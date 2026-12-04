"""CAD-01: CPU float64 adjoint correctness pilot; no model weights or API."""
import json
import math
import time

import torch


def step(h, x, w):
    q, k, v = [h @ wi for wi in w]
    p = (q @ k.T / math.sqrt(h.shape[-1])).softmax(-1)
    t = (x + p @ v).tanh()
    return 0.25 * h + 0.5 * t, (h, q, k, v, p, t)


def pull(cache, w, a):
    h, q, k, v, p, t = cache
    z = 0.5 * (1 - t.square()) * a
    dp = z @ v.T
    dv = p.T @ z
    ds = p * (dp - (dp * p).sum(-1, keepdim=True))
    dq = ds @ k / math.sqrt(h.shape[-1])
    dk = ds.T @ q / math.sqrt(h.shape[-1])
    parts = (dq, dk, dv)
    dh = 0.25 * a + sum(d @ wi.T for d, wi in zip(parts, w, strict=True))
    dw = torch.stack([h.T @ d for d in parts])
    return dh, dw


def matrices(cache, w):
    h = cache[0]
    eye = torch.eye(h.numel(), dtype=h.dtype).reshape(-1, *h.shape)
    pairs = [pull(cache, w, a) for a in eye]
    # Rows are cotangents of individual output coordinates.
    a = torch.stack([u.flatten() for u, _ in pairs])
    b = torch.stack([v.flatten() for _, v in pairs])
    return a, b


def trial(seed, depth):
    g = torch.Generator().manual_seed(seed)
    x, h0, target = [torch.randn(3, 4, generator=g, dtype=torch.float64) for _ in range(3)]
    w = 0.2 * torch.randn(3, 4, 4, generator=g, dtype=torch.float64)
    wr = w.clone().requires_grad_()
    h = h0
    for _ in range(depth):
        h, _ = step(h, x, wr)
    loss = 0.5 * (h - target).square().sum()
    ref, = torch.autograd.grad(loss, wr)
    h = h0
    caches = []
    for _ in range(depth):
        h, c = step(h, x, w)
        caches.append(c)
    terminal = h - target
    a = terminal
    exact = torch.zeros_like(w)
    for c in reversed(caches):
        a, dw = pull(c, w, a)
        exact += dw
    rows = [(c, *matrices(c, w)) for c in caches]
    results = {}
    for rank in (1, 3, 6, 12):
        a = terminal
        grad = torch.zeros_like(w)
        e = bound = 0.0
        for c, A, B in reversed(rows):
            bound += torch.linalg.matrix_norm(B, ord=2).item() * e
            dh, dw = pull(c, w, a)
            grad += dw
            u, s, vh = torch.linalg.svd(A, full_matrices=False)
            next_a = (vh[:rank].T @ (s[:rank] * (u[:, :rank].T @ a.flatten()))).reshape_as(a)
            e = s[0].item() * e + (dh - next_a).norm().item()
            a = next_a
        err = (grad - exact).norm().item()
        assert err <= bound + 1e-12, (seed, depth, rank, err, bound)
        results[str(rank)] = {"error": err, "relative": err / max(exact.norm().item(), 1e-30), "bound": bound}
    error = (ref - exact).abs().max().item()
    assert error < 1e-11, (seed, depth, error)
    # Equilibrium adjoint, evaluated only on an observed convergent fixture.
    h = h0
    for _ in range(256):
        h, _ = step(h, x, w)
    nxt, cache = step(h, x, w)
    A, B = matrices(cache, w)
    lam = torch.linalg.solve(torch.eye(h.numel(), dtype=h.dtype) - A.T, (h - target).flatten())
    implicit = (B.T @ lam).reshape_as(w)
    return {"seed": seed, "depth": depth, "exact_max_abs": error,
            "spectral": results, "fixed_point_residual": (nxt-h).norm().item(),
            "local_state_norm": torch.linalg.matrix_norm(A, ord=2).item(),
            "implicit_vs_finite": (implicit-exact).norm().item()}


def main():
    torch.set_num_threads(1)
    start = time.perf_counter()
    rows = [trial(s, d) for s in (11, 23, 37) for d in (1, 2, 4, 8, 16, 32, 64)]
    print(json.dumps({"torch": torch.__version__, "rows": rows,
                      "seconds": time.perf_counter() - start}, indent=2))


if __name__ == "__main__":
    main()
