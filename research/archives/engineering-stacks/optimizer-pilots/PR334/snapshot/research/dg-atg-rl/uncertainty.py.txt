"""ATG-07: offline noise-radius audit with public synthetic roots."""

import json
import time

import numpy as np
from scipy.stats import chi2

from pilot import polar

N = 32
PROBES = 8
Q01 = float(chi2.ppf(.01, PROBES))
REGIMES = ("gaussian", "anisotropic", "student3", "outlier", "shared", "bias")
METHODS = ("svd", "fro", "gram", "probe", "iid95")


def radii(e, omega):
    """Probe radius covers ||e||op with 99% probability over independent probes."""
    a = e @ omega
    a = e @ (e.T @ a)
    probe = (np.linalg.norm(a) / np.sqrt(Q01)) ** (1 / 3)
    m, n = e.shape
    # Union bound: 2.5% failure in sigma upper estimate, 2.5% in target norm.
    iid = (np.linalg.norm(e) / np.sqrt(chi2.ppf(.025, m * n))
           * (np.sqrt(m) + np.sqrt(n) + np.sqrt(2 * np.log(40))))
    small = e if m >= n else e.T
    gram = small.T @ small
    return np.array([np.linalg.norm(e, ord=2), np.linalg.norm(e),
                     np.sqrt(np.max(np.abs(gram).sum(axis=1))), probe, iid])


def sample(seed, regime):
    rng = np.random.default_rng(seed)
    u, v = [np.linalg.qr(rng.normal(size=(N, 4)))[0] for _ in range(2)]
    truth = (u * np.geomspace(1., .1, 4)) @ v.T
    shape = (N, N)
    noise = .25 / np.sqrt(N)
    a, b = rng.normal(size=(2, *shape)) * noise
    if regime == "anisotropic":
        scales = np.geomspace(.15, 3., N)[:, None]
        a, b = a * scales, b * scales
    elif regime == "student3":
        a, b = rng.standard_t(3, size=(2, *shape)) * noise / np.sqrt(3)
    elif regime == "outlier":
        for e in (a, b):
            if rng.random() < .15:
                e[rng.integers(N), rng.integers(N)] += rng.choice([-2., 2.])
    elif regime == "shared":
        common = rng.normal(size=shape) * noise * 2
        a, b = a + common, b + common
    elif regime == "bias":
        a, b = a + truth, b + truth
    m = truth + (a + b) / 2
    e = (a - b) / 2
    return truth, m, e, rng.normal(size=(N, PROBES))


def quantile(scores, coverage=.95):
    k = int(np.ceil((len(scores) + 1) * coverage))
    if k > len(scores):
        return np.full(scores.shape[1], np.inf)
    return np.sort(scores, axis=0)[k - 1]


def gain(truth, direction):
    return float(np.sum(truth * direction) / max(np.linalg.norm(direction), 1e-15) / np.linalg.norm(truth))


def experiment(ncal=128, ntest=256):
    calibration = {}
    for regime in REGIMES:
        scores = []
        for seed in range(3000, 3000 + ncal):
            truth, m, e, omega = sample(seed, regime)
            scores.append(np.linalg.norm(m - truth, ord=2) / radii(e, omega))
        calibration[regime] = quantile(np.array(scores))
    result = {}
    for regime in REGIMES:
        rows, gains, ratios, probe_hits = [], [], [], []
        for seed in range(4000, 4000 + ntest):
            truth, m, e, omega = sample(seed, regime)
            r = radii(e, omega)
            target = np.linalg.norm(m - truth, ord=2)
            in_domain = r * calibration[regime]
            transferred = r * calibration["gaussian"]
            rows.append([r >= target, in_domain >= target, transferred >= target])
            ratios.append(r / r[0])
            probe_hits.append(r[3] >= r[0])
            gains.append([gain(truth, polar(m)), gain(truth, m), gain(truth, polar(m, r[0])),
                          gain(truth, polar(m, r[-1])), gain(truth, polar(m, in_domain[3]))])
        result[regime] = {"calibration": calibration[regime].tolist(),
                          "coverage_raw_in_domain_transfer": np.mean(rows, axis=0).tolist(),
                          "radius_ratio_to_svd": np.mean(ratios, axis=0).tolist(),
                          "probe_covers_split": float(np.mean(probe_hits)),
                          "gain_polar_raw_split_iid_calprobe": np.mean(gains, axis=0).tolist()}
    return result


def test_bounds():
    rng = np.random.default_rng(73)
    for shape in ((5, 9), (9, 5), (32, 32)):
        for _ in range(30):
            e = rng.normal(size=shape)
            r = radii(e, rng.normal(size=(shape[1], PROBES)))
            assert r[1] >= r[0] and r[2] >= r[0] - 1e-12
    np.testing.assert_array_equal(quantile(np.arange(20).reshape(10, 2), .8), [16, 17])
    assert np.isinf(quantile(np.ones((2, 3)))).all()


def timing():
    rng = np.random.default_rng(33)
    e, omega = rng.normal(size=(512, 256)), rng.normal(size=(256, PROBES))
    funcs = [lambda: np.linalg.norm(e, ord=2), lambda: np.linalg.norm(e),
             lambda: np.sqrt(np.max(np.abs(e.T @ e).sum(axis=1))),
             lambda: (np.linalg.norm(e @ (e.T @ (e @ omega))) / np.sqrt(Q01)) ** (1 / 3)]
    out = []
    for f in funcs:
        f()
        t = time.perf_counter()
        for _ in range(30):
            f()
        out.append((time.perf_counter() - t) / 30)
    return out


if __name__ == "__main__":
    test_bounds()
    print(json.dumps({"regimes": experiment(), "seconds_svd_fro_gram_probe": timing()}, indent=2))
