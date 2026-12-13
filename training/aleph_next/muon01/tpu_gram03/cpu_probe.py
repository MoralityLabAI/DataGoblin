"""Offline Prime v0.12 Gram schedule probe. No TPU timing or production data."""

import json
from statistics import median

import torch

COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
SCHEDULES = ((5,), (2, 3), (1, 2, 2), (1, 1, 1, 2))
SHAPES = ((64, 256), (128, 512), (128, 560))


def direct(x, coeffs=COEFFS):
    for a, b, c in coeffs:
        agram = x @ x.T
        poly = torch.addmm(agram, agram, agram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    return x


def direct_batch(x):
    for a, b, c in COEFFS:
        agram = torch.bmm(x, x.transpose(-1, -2))
        poly = torch.baddbmm(agram, agram, agram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return x


def gram_segment(x, coeffs, mixed):
    if len(coeffs) == 1:
        return direct(x, coeffs)
    dtype = x.dtype
    if mixed:
        x = x.float()

    def mm(a, b):
        if mixed:
            # Emulate BF16 operands with FP32 output, not native MXU timing.
            return a.bfloat16().float() @ b.bfloat16().float()
        return a @ b

    agram = mm(x, x.T)
    eye = torch.eye(x.shape[0], dtype=agram.dtype)
    p = None
    for i, (a, b, c) in enumerate(coeffs):
        q = a * eye + b * agram + c * mm(agram, agram)
        p = q if p is None else mm(q, p)
        if i + 1 < len(coeffs):
            agram = mm(mm(q, agram), q)
    return mm(p, x).to(dtype)


def gram(x, schedule, mixed=True):
    offset = 0
    for length in schedule:
        x = gram_segment(x, COEFFS[offset:offset + length], mixed)
        offset += length
    assert offset == len(COEFFS)
    return x


def fixture(kind, r, c, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "dense":
        x = torch.randn((r, c), generator=g)
    elif kind == "rank8":
        x = torch.randn((r, 8), generator=g) @ torch.randn((8, c), generator=g)
    elif kind == "illcond":
        u = torch.linalg.qr(torch.randn((r, r), generator=g))[0]
        v = torch.linalg.qr(torch.randn((c, r), generator=g))[0]
        x = (u * torch.logspace(0, -5, r)) @ v.T
    else:
        raise ValueError(kind)
    x = x.bfloat16()
    return x / (x.reshape(-1).norm() + 1e-8)


def rel(x, y):
    return float((x.double() - y.double()).norm() / y.double().norm())


def probe():
    torch.set_num_threads(2)
    result = {"torch": str(torch.__version__), "fixtures": 45, "errors": {}}
    exact_max = 0.0
    for kind in ("dense", "rank8", "illcond"):
        errors = {s: [] for s in SCHEDULES}
        batch_max = 0.0
        for r, c in SHAPES:
            xs = torch.stack([fixture(kind, r, c, seed) for seed in range(5)])
            batched = direct_batch(xs)
            for i, x in enumerate(xs):
                ref = direct(x)
                exact = direct(x.double())
                exact_max = max(exact_max, rel(gram(x.double(), (5,), False), exact))
                batch_max = max(batch_max, rel(batched[i], ref))
                for s in SCHEDULES:
                    errors[s].append(rel(gram(x, s), ref))
        result["errors"][kind] = {
            "batch_max_rel_l2": batch_max,
            "schedules": {
                "+".join(map(str, s)): {"median": median(e), "max": max(e)}
                for s, e in errors.items()
            },
        }
    result["fp64_identity_max_rel_l2"] = exact_max
    return result


def test_probe():
    result = probe()
    assert result["fp64_identity_max_rel_l2"] < 1e-10
    for errors in result["errors"].values():
        assert errors["batch_max_rel_l2"] <= 0.05
        assert errors["schedules"]["1+2+2"]["max"] <= 0.05
        assert errors["schedules"]["1+1+1+2"]["max"] <= 0.05
    assert result["errors"]["rank8"]["schedules"]["5"]["max"] > 1
    assert result["errors"]["illcond"]["schedules"]["5"]["max"] > 1
    assert torch.count_nonzero(direct_batch(torch.zeros(2, 64, 256, dtype=torch.bfloat16))) == 0


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, sort_keys=True))
