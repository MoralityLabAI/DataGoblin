"""SE13 frozen trace qualification for I-k(b*k)^T recurrence; CPU NumPy only."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

WARM = 64
MAX_HORIZON = 65536
MAX_BYTES = 256 * 1024**2
ARMS = ("asym", "symmetric", "scalar")
DTYPES = (np.float32, np.float64)


def stable_norm(s):
    scale = np.max(np.abs(s))
    if scale == 0:
        return 0.0
    return float(scale) * float(np.linalg.norm(s.astype(np.float64) / float(scale)))


def factors(k, b, arm):
    if arm == "asym":
        return k, b * k
    if arm == "symmetric":
        u = np.sqrt(b) * k
        return u, u
    if arm == "scalar":
        return np.sum(b * k * k, axis=-1)[..., None] * k, k
    raise ValueError(arm)


def gain(left_vec, right_vec):
    norm_l = np.linalg.norm(left_vec, axis=-1)
    dot = np.sum(left_vec * right_vec, axis=-1)
    if left_vec.shape[-1] == 1:
        return np.abs(1 - dot)
    norm_safe = np.where(norm_l > 0, norm_l, 1)
    perp = right_vec - (dot / norm_safe**2)[..., None] * left_vec
    off = norm_l * np.linalg.norm(perp, axis=-1)
    return (np.hypot(2 - dot, off) + np.hypot(dot, off)) / 2


def step(s, left_vec, right_vec, w_l=None, w_r=None):
    s = s - np.outer(left_vec, right_vec @ s)
    if w_l is not None:
        s += np.outer(w_l, w_r)
    return s


def fixture(horizon, seed=1000):
    rng = np.random.default_rng(seed)
    d, v = 16, 8
    k = rng.normal(size=(WARM + horizon, d))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    b = rng.uniform(0, 1, k.shape)
    k[WARM:] = 0
    b[WARM:] = 0
    k[WARM::2, :2] = [0.6, 0.8]
    k[WARM + 1 :: 2, :2] = [0.8, 0.6]
    b[WARM::2, 0] = 1
    b[WARM + 1 :: 2, 1] = 1
    k, b = k.astype(np.float32), b.astype(np.float32)
    n = min(WARM + horizon, WARM + 16)
    wl = k[:n].copy()
    wr = rng.normal(size=(n, v)).astype(np.float32)
    ref = [np.zeros((d, v), dtype=np.float32)]
    for i in range(n):
        # Deliberately explicit matrix reference, independent of step().
        a = np.eye(d, dtype=np.float32) - np.outer(k[i], b[i] * k[i])
        ref.append(a @ ref[-1] + np.outer(wl[i], wr[i]))
    return dict(keys=k, gates=b, write_left=wl, write_right=wr, reference_states=np.stack(ref))


def load_trace(path):
    with zipfile.ZipFile(path) as z:
        if sum(x.file_size for x in z.infolist()) > MAX_BYTES:
            raise ValueError("trace exceeds uncompressed byte cap")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("keys", "gates", "write_left", "write_right", "reference_states")}


def qualify(data):
    k, b, wl, wr, ref = (data[x] for x in ("keys", "gates", "write_left", "write_right", "reference_states"))
    if k.ndim != 2 or k.shape != b.shape or not WARM + 16 <= len(k) <= WARM + MAX_HORIZON:
        raise ValueError("trace must contain 64 warm writes and 16-65536 post-warm steps")
    n, d = wl.shape
    if d != k.shape[1] or not WARM + 16 <= n <= len(k) or wr.ndim != 2 or wr.shape[0] != n:
        raise ValueError("invalid parity write factors; include >=16 post-warm steps")
    if not 1 <= d <= 512 or not 1 <= wr.shape[1] <= 512 or n > 256:
        raise ValueError("parity or state dimension exceeds cap")
    if ref.shape != (n + 1, d, wr.shape[1]) or ref.dtype not in (np.float32, np.float64):
        raise ValueError("reference states must be native float32/64, including initial state")
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("nonfinite input trace")
    unit_keys = np.allclose(np.linalg.norm(k.astype(np.float64), axis=-1), 1, atol=1e-6, rtol=0)
    if np.any((b < 0) | (b > 1)) or not unit_keys:
        raise ValueError("unit key / channel gate assumption failed; derive native operator before proceeding")
    dt = ref.dtype
    kt, bt, wt, vt = (x.astype(dt) for x in (k, b, wl, wr))
    left_all, right_all = factors(kt, bt, "asym")
    # Teacher-forced one-step parity and a free accumulation check over the parity prefix.
    s = ref[0].copy()
    one, chain = [], []
    for i in range(n):
        pred = step(ref[i], left_all[i], right_all[i], wt[i], vt[i])
        s = step(s, left_all[i], right_all[i], wt[i], vt[i])
        scale = max(1.0, stable_norm(ref[i + 1]))
        one.append(stable_norm(pred - ref[i + 1]) / scale)
        chain.append(stable_norm(s - ref[i + 1]) / scale)
    tol = 2e-5 if dt == np.float32 else 1e-10
    parity = dict(
        dtype=str(dt),
        steps=n,
        one_step_max=max(one),
        chained_max=max(chain),
        tolerance=tol,
        passed=max(one + chain) <= tol,
    )
    if not parity["passed"]:
        return dict(status="BLOCKED_NATIVE_PARITY", parity=parity, arms=[])
    warm = ref[WARM].astype(np.float64)
    base = stable_norm(warm)
    if base == 0:
        return dict(status="BLOCKED_ZERO_WARM_STATE", parity=parity, arms=[])
    rows = []
    for arm in ARMS:
        left_arm, right_arm = factors(k[WARM:].astype(np.float64), b[WARM:].astype(np.float64), arm)
        gs = gain(left_arm, right_arm)
        # Rescaled propagation is conditional on frozen traces, not raw dtype execution.
        s = warm / base
        log_ratio = 0.0
        high = 0.0
        checkpoints = []
        zero = False
        for i, (li, ri) in enumerate(zip(left_arm, right_arm, strict=True), 1):
            if not zero:
                s = step(s, li, ri)
                nrm = stable_norm(s)
                if nrm == 0:
                    zero = True
                else:
                    log_ratio += float(np.log10(nrm))
                    high = max(high, log_ratio)
                    s /= nrm
            if i in (256, 1024, 4096, 8192, 16384, 32768, 65536, len(left_arm)):
                checkpoints.append(dict(post_warm_steps=i, log10_ratio=None if zero else log_ratio))
        raw = []
        for dtype in DTYPES:
            s = warm.astype(dtype)
            ll, rr = factors(k[WARM:].astype(dtype), b[WARM:].astype(dtype), arm)
            first = None
            maxnorm = stable_norm(s)
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                for i, (li, ri) in enumerate(zip(ll, rr, strict=True), 1):
                    s = step(s, li, ri)
                    if not np.isfinite(s).all():
                        first = WARM + i
                        break
                    if i % 256 == 0 or i == len(ll):
                        maxnorm = max(maxnorm, stable_norm(s))
            end = stable_norm(s) if first is None else None
            raw.append(
                dict(
                    dtype=np.dtype(dtype).name,
                    first_nonfinite_absolute_step=first,
                    final_norm=end if end is None or np.isfinite(end) else None,
                    max_sampled_norm=maxnorm if np.isfinite(maxnorm) else None,
                )
            )
        rows.append(
            dict(
                arm=arm,
                steps=len(left_arm),
                max_gain=float(gs.max()),
                expansive_steps=int((gs > 1 + 1e-6).sum()),
                max_log10_ratio=high,
                final_log10_ratio=None if zero else log_ratio,
                checkpoints=checkpoints,
                raw=raw,
            )
        )
    return dict(status="PASS_REPLAY", parity=parity, initial_warm_norm=base, arms=rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true")
    source.add_argument("--trace", type=Path)
    p.add_argument("--horizon", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    start = time.perf_counter()
    if not 16 <= a.horizon <= MAX_HORIZON:
        p.error("horizon out of range")
    data = fixture(a.horizon, a.seed) if a.fixture else load_trace(a.trace)
    result = qualify(data)
    result.update(
        evidence="synthetic_fixture" if a.fixture else "caller_supplied_frozen_trace",
        trace_sha256=None if a.fixture else sha256(a.trace),
        seed=a.seed if a.fixture else None,
        wall_seconds=time.perf_counter() - start,
        numpy_version=np.__version__,
        warm_writes=WARM,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["status"], result["parity"])
    for x in result["arms"]:
        print(x["arm"], x["final_log10_ratio"], [q["first_nonfinite_absolute_step"] for q in x["raw"]])
    raise SystemExit(0 if result["status"] == "PASS_REPLAY" else 2)


if __name__ == "__main__":
    main()
