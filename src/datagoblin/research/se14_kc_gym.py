"""SE14-NATIVE KC-GYM-01 exact finite certificate fixtures and KC25-27 halting verifiers.

Reuses the exact generators, reference solvers, and independent verifiers from
MoralityLabAI/SelfModels commit 5c6ebaf639f116d5516d01811e720c8044588e7f
(`research/kernel_compactification/gym/gym.mjs`) for the ``halt``, ``invariant``,
and ``entry`` task families, plus the KC25-27 verified error-bound vs empirical-bound
halting contrast.

Explicit certification boundary:
- Finite-domain KC-GYM-01 / KC25-27 halts with verified global error bounds are
  labeled ``mathematically_certified``.
- Continuous native hidden-state controllers without global error bounds are
  explicitly labeled ``empirical_with_full_depth_fallback``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

KC_GYM_VERSION = "kc-gym-v1"
KC_GYM_SOURCE_COMMIT = "5c6ebaf639f116d5516d01811e720c8044588e7f"
KC_GYM_SPLITS: dict[str, int] = {"train": 40, "dev": 8, "test": 16, "challenge": 8}
KC_GYM_ALL_FAMILIES: tuple[str, ...] = (
    "cone",
    "equivalence",
    "synthesis",
    "rank",
    "orbit",
    "invariant",
    "entry",
    "halt",
    "gate",
)
KC_GYM_HALTING_FAMILIES: tuple[str, ...] = ("invariant", "entry", "halt")


def _js_xorshift32(seed: int):
    """Exact bit-for-bit match to gym.mjs rnd()."""
    state = (seed & 0xFFFFFFFF) or 1

    def _next(n: int) -> int:
        nonlocal state
        state = (state ^ ((state << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        state = (state ^ (state >> 17)) & 0xFFFFFFFF
        state = (state ^ ((state << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return state % n

    return _next


def _uniq(seq: list[int]) -> list[int]:
    return sorted(set(seq))


def _clamp(x: int, n: int) -> int:
    return min(n - 1, max(0, x))


def _obs_bin(thresholds: list[int], x: int) -> int:
    return sum(1 for t in thresholds if x >= t)


# ---------------------------------------------------------------------------
# Exact KC-GYM-01 solvers & independent verifiers for invariant, entry, halt
# ---------------------------------------------------------------------------


def solve_invariant(problem: dict[str, Any]) -> dict[str, Any]:
    """Reverse BFS maximal safe invariant region & shortest distinguishing path (KC26)."""
    nxt: list[list[int]] = problem["next"]
    obs: list[int] = problem["observation"]
    root: int = problem["root"]
    n = len(nxt)
    back: list[list[int]] = [[] for _ in range(n)]
    dist = [-1] * n
    to = [-1] * n
    queue: list[int] = []
    for x in range(n):
        for y in nxt[x]:
            back[y].append(x)
            if obs[y] != obs[x] and dist[x] == -1:
                dist[x] = 1
                to[x] = y
                queue.append(x)
    idx = 0
    while idx < len(queue):
        y = queue[idx]
        idx += 1
        for x in back[y]:
            if dist[x] == -1 and obs[x] == obs[y]:
                dist[x] = dist[y] + 1
                to[x] = y
                queue.append(x)
    path: list[int] | None = None
    if dist[root] >= 0:
        path = [root]
        cur = root
        for _ in range(dist[root]):
            cur = to[cur]
            path.append(cur)
    safe = [x for x, d in enumerate(dist) if d < 0]
    return {"safe": safe, "path": path}


def _safe_fixed_point(problem: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Independent synchronous backward fixed-point elimination for invariant verification."""
    nxt: list[list[int]] = problem["next"]
    obs: list[int] = problem["observation"]
    n = len(nxt)
    safe_flags = [True] * n
    removal_depth = [-1] * n
    step = 0
    while True:
        step += 1
        updated = [
            safe_flags[x] and all(safe_flags[y] and obs[x] == obs[y] for y in nxt[x])
            for x in range(n)
        ]
        for i in range(n):
            if safe_flags[i] and not updated[i]:
                removal_depth[i] = step
        if updated == safe_flags:
            return [x for x, ok in enumerate(safe_flags) if ok], removal_depth
        safe_flags = updated
        if step > n + 1:
            raise RuntimeError("safe fixed point failed to terminate")


def verify_invariant(problem: dict[str, Any], answer: dict[str, Any] | None) -> bool:
    if not isinstance(answer, dict):
        return False
    safe_ref, dist_ref = _safe_fixed_point(problem)
    if answer.get("safe") != safe_ref:
        return False
    root = problem["root"]
    d = dist_ref[root]
    path = answer.get("path")
    if d < 0:
        return path is None
    if not isinstance(path, list) or len(path) != d + 1 or path[0] != root:
        return False
    n = len(problem["next"])
    if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < n for x in path):
        return False
    if not all(path[i + 1] in problem["next"][path[i]] for i in range(len(path) - 1)):
        return False
    return problem["observation"][path[-1]] != problem["observation"][root]


def solve_entry(problem: dict[str, Any]) -> dict[str, Any]:
    """Earliest universal eventual entry into a forever-stable observation region (KC27)."""
    nxt: list[list[int]] = problem["next"]
    obs: list[int] = problem["observation"]
    root: int = problem["root"]
    n = len(nxt)
    safe_set = set(solve_invariant(problem)["safe"])
    labels = [obs[x] if x in safe_set else -1 for x in range(n)]
    depth = [0 if lbl >= 0 else -1 for lbl in labels]
    for k in range(1, n + 1):
        next_labels = []
        for x in range(n):
            if labels[x] >= 0:
                next_labels.append(labels[x])
            else:
                first_lbl = labels[nxt[x][0]]
                if first_lbl >= 0 and all(labels[y] == first_lbl for y in nxt[x]):
                    next_labels.append(first_lbl)
                else:
                    next_labels.append(-1)
        for x in range(n):
            if labels[x] < 0 and next_labels[x] >= 0:
                depth[x] = k
        if next_labels == labels:
            break
        labels = next_labels
    if depth[root] < 0:
        return {"status": "abstain"}
    return {"status": "certified", "depth": depth[root], "label": labels[root]}


def verify_entry(problem: dict[str, Any], answer: dict[str, Any] | None) -> bool:
    """Independent forward reachable-set verifier for universal eventual entry."""
    if not isinstance(answer, dict):
        return False
    nxt: list[list[int]] = problem["next"]
    obs: list[int] = problem["observation"]
    n = len(nxt)
    safe_set = set(_safe_fixed_point(problem)[0])
    reachable = {problem["root"]}
    expected: dict[str, Any] = {"status": "abstain"}
    for k in range(n + 1):
        nodes = sorted(reachable)
        lbl0 = obs[nodes[0]]
        if all(x in safe_set and obs[x] == lbl0 for x in nodes):
            expected = {"status": "certified", "depth": k, "label": lbl0}
            break
        reachable = {y for x in nodes for y in nxt[x]}
    if answer.get("status") != expected["status"]:
        return False
    if expected["status"] == "abstain":
        return True
    return answer.get("depth") == expected["depth"] and answer.get("label") == expected["label"]


def solve_halt(problem: dict[str, Any]) -> dict[str, Any]:
    """Exact integer invariant-ball halting certificate (KC25)."""
    n_dom = problem["N"]
    d_scale = problem["D"]
    a_coef = problem["A"]
    b_slack = problem["B"]
    eps = problem["epsilon"]
    res = problem["res"]
    err = problem["E"]
    z = problem["z"]
    thresholds = problem["thresholds"]
    if a_coef >= d_scale:
        return {"status": "abstain", "radius": None}
    numer = b_slack + d_scale * (eps + res)
    denom = d_scale - a_coef
    radius = max(err, math.ceil(numer / denom))
    lo_lbl = _obs_bin(thresholds, _clamp(z - radius, n_dom))
    hi_lbl = _obs_bin(thresholds, _clamp(z + radius, n_dom))
    if lo_lbl == hi_lbl:
        return {"status": "certified", "radius": radius, "label": _obs_bin(thresholds, z)}
    return {"status": "abstain", "radius": radius}


def verify_halt(problem: dict[str, Any], answer: dict[str, Any] | None) -> bool:
    if not isinstance(answer, dict):
        return False
    a_coef, d_scale = problem["A"], problem["D"]
    if a_coef >= d_scale:
        return answer.get("status") == "abstain" and answer.get("radius") is None
    radius = answer.get("radius")
    if not isinstance(radius, int) or isinstance(radius, bool):
        return False
    err = problem["E"]
    c_val = problem["B"] + d_scale * (problem["epsilon"] + problem["res"])
    if not (err <= radius <= 100000):
        return False
    if a_coef * radius + c_val > d_scale * radius:
        return False
    if radius > err and a_coef * (radius - 1) + c_val <= d_scale * (radius - 1):
        return False
    z = problem["z"]
    thresholds = problem["thresholds"]
    z_lbl = _obs_bin(thresholds, z)
    same = all(
        _obs_bin(thresholds, x) == z_lbl
        for x in range(problem["N"])
        if abs(x - z) <= radius
    )
    if same:
        return answer.get("status") == "certified" and answer.get("label") == z_lbl
    return answer.get("status") == "abstain"


def solve_kc_task(task: dict[str, Any]) -> dict[str, Any]:
    fam = task["family"]
    if fam == "invariant":
        return solve_invariant(task["problem"])
    if fam == "entry":
        return solve_entry(task["problem"])
    if fam == "halt":
        return solve_halt(task["problem"])
    raise ValueError(f"unsupported family: {fam}")


def verify_kc_task(task: dict[str, Any], answer: dict[str, Any] | None) -> bool:
    fam = task["family"]
    if fam == "invariant":
        return verify_invariant(task["problem"], answer)
    if fam == "entry":
        return verify_entry(task["problem"], answer)
    if fam == "halt":
        return verify_halt(task["problem"], answer)
    raise ValueError(f"unsupported family: {fam}")


def _generate_problem(family: str, difficulty: int, split: str, rng) -> dict[str, Any]:
    ch = split == "challenge"
    k = difficulty + (1 if ch else 0)
    n = 16 + 8 * k

    def pick(lo: int, hi: int) -> int:
        return lo + rng(hi - lo + 1)

    if family in ("invariant", "entry"):
        q_size = n // 4
        obs = [i // q_size for i in range(n)]
        nxt: list[list[int]] = []
        for x in range(n):
            b_bin = obs[x]
            lo = b_bin * q_size
            hi = lo + q_size - 1
            if rng(5) == 0:
                nxt.append(_uniq([x, rng(n)]))
            elif rng(3) == 0:
                nxt.append(_uniq([x, lo + rng(hi - lo + 1)]))
            else:
                nxt.append(_uniq([min(n - 1, x + 1), x if rng(2) else min(n - 1, x + 2)]))
        return {"next": nxt, "observation": obs, "root": rng(n)}

    if family == "halt":
        n_dom = 64 + 16 * k
        d_scale = 8
        a_coef = pick(1, 9)
        b_slack = rng(8)
        eps = rng(5 + k)
        res = rng(4 + k)
        err = rng(7 + k)
        z = rng(n_dom)
        thresholds = _uniq([n_dom // 4, n_dom // 2, (3 * n_dom) // 4])
        return {
            "N": n_dom,
            "D": d_scale,
            "A": a_coef,
            "B": b_slack,
            "epsilon": eps,
            "res": res,
            "E": err,
            "z": z,
            "thresholds": thresholds,
        }
    raise ValueError(f"unsupported family: {family}")


def generate_kc_halting_tasks(
    families: tuple[str, ...] = KC_GYM_HALTING_FAMILIES,
) -> list[dict[str, Any]]:
    """Generate the exact KC-GYM-01 task stream for halt, invariant, and entry across all 4 splits."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for split_idx, (split, count) in enumerate(KC_GYM_SPLITS.items()):
        for fam in families:
            fi = KC_GYM_ALL_FAMILIES.index(fam)
            for diff in range(3):
                rng = _js_xorshift32(71037 + split_idx * 1000003 + fi * 1009 + diff * 10007)
                got = 0
                attempts = 0
                while got < count:
                    attempts += 1
                    if attempts >= 20000:
                        raise RuntimeError(f"generation exhausted {split} {fam} {diff}")
                    prob = _generate_problem(fam, diff, split, rng)
                    key = fam + ":" + json.dumps(prob, separators=(",", ":"))
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(
                        {
                            "id": f"{KC_GYM_VERSION}-{split}-{fam}-{diff}-{got:03d}",
                            "split": split,
                            "family": fam,
                            "difficulty": diff,
                            "problem": prob,
                        }
                    )
                    got += 1
    return out


def run_kc_gym_smoke_parity() -> dict[str, Any]:
    """Verify 100% oracle pass and 100% corruption rejection on KC-GYM-01 halt/invariant/entry."""
    tasks = generate_kc_halting_tasks()
    passed = 0
    corrupt_rejected = 0
    null_rejected = 0
    category_counts: dict[str, int] = {}
    for t in tasks:
        ans = solve_kc_task(t)
        if not verify_kc_task(t, ans):
            raise AssertionError(f"reference oracle failed on {t['id']}")
        passed += 1
        # Corrupt answer deterministically matching gym.mjs
        bad = json.loads(json.dumps(ans))
        if t["family"] == "invariant":
            bad["safe"] = [x for x in bad["safe"] if x != 0] if 0 in bad["safe"] else _uniq([*bad["safe"], 0])
        elif t["family"] == "entry":
            bad["status"] = "abstain" if bad["status"] == "certified" else "certified"
        elif t["family"] == "halt":
            bad["radius"] = -1
        if verify_kc_task(t, bad):
            raise AssertionError(f"corruption accepted on {t['id']}")
        corrupt_rejected += 1
        if verify_kc_task(t, None):
            raise AssertionError(f"null accepted on {t['id']}")
        null_rejected += 1
        cat = ans.get("status") or ("safe" if ans.get("path") is None else "unsafe")
        ckey = f"{t['split']}:{t['family']}:{cat}"
        category_counts[ckey] = category_counts.get(ckey, 0) + 1
    return {
        "schema": KC_GYM_VERSION,
        "source_commit": KC_GYM_SOURCE_COMMIT,
        "families": list(KC_GYM_HALTING_FAMILIES),
        "total_tasks": len(tasks),
        "reference_passed": passed,
        "corruptions_rejected": corrupt_rejected,
        "null_rejected": null_rejected,
        "category_counts": category_counts,
        "passed": passed == len(tasks) and corrupt_rejected == len(tasks) and null_rejected == len(tasks),
    }


# ---------------------------------------------------------------------------
# KC25-27 Certified vs Empirical-Bound Halting Simulation (Explicit Error Bounds)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KC25TrajectoryReceipt:
    family: str
    certification_tier: str
    total_roots: int
    certified_halts: int
    wrong_future_halts: int
    mean_accepted_passes: float | None
    empirical_bound_halts: int
    empirical_bound_wrong_future: int


def run_kc25_verified_vs_empirical_halting() -> list[dict[str, Any]]:
    """Compare verified global error-bound halting (KC25) against unverified empirical-residual halting.

    Demonstrates explicitly why global verified error bounds achieve 0 wrong early exits,
    while unverified empirical residuals fail on extrapolation-shift regimes.
    """
    n_dom = 256
    thresholds = [64, 128, 192]
    d_scale = 8
    horizon = 64

    # Representative KC25 discrete transitions on 0..255 with exact contraction contracts:
    # (name, true_fn, approx_fn, A, B, global_eps, empirical_eps)
    def _fast_interior(x: int) -> int:
        return _clamp((x + 96) // 2, n_dom)

    def _slow_interior(x: int) -> int:
        return _clamp((7 * x + 96) // 8, n_dom)

    def _threshold_near(x: int) -> int:
        return _clamp((3 * x + 127) // 4, n_dom)

    def _drifting(x: int) -> int:
        return _clamp(x + 2, n_dom)

    def _extrap_true(x: int) -> int:
        # Matches approx on training region x <= 95, shifts sharply to bin 3 above x > 95!
        return _clamp((x + 32) // 2, n_dom) if x <= 95 else _clamp((x + 220) // 2, n_dom)

    def _extrap_approx(x: int) -> int:
        return _clamp((x + 32) // 2, n_dom)

    families = [
        ("fast_interior", _fast_interior, _fast_interior, 4, 4, 0, 0),
        ("slow_interior", _slow_interior, _slow_interior, 7, 7, 0, 0),
        ("threshold_near", _threshold_near, _threshold_near, 6, 6, 0, 0),
        ("drifting", _drifting, _drifting, 8, 2, 0, 0),
        ("extrapolation_shift", _extrap_true, _extrap_approx, 4, 4, 96, 0),
    ]

    receipts: list[dict[str, Any]] = []
    for name, f_true, f_approx, a_coef, b_slack, global_eps, emp_eps in families:
        # Independently verify global_eps over all 256 domain states
        exact_max_err = max(abs(f_true(x) - f_approx(x)) for x in range(n_dom))
        verified_eps = max(global_eps, exact_max_err)

        cert_halts = 0
        cert_wrong = 0
        cert_passes: list[int] = []
        emp_halts = 0
        emp_wrong = 0

        for x0 in range(n_dom):
            # True trajectory readout at horizon and all later steps up to horizon+16
            xt = x0
            for _ in range(horizon):
                xt = f_true(xt)
            true_label_h = _obs_bin(thresholds, xt)

            # 1) Verified global error-bound halting (mathematically certified)
            z = x0
            err_bound = 0
            for step in range(1, horizon + 1):
                z_next = f_approx(z)
                res = abs(z_next - z)
                err_bound = math.ceil((a_coef * err_bound + b_slack) / d_scale) + verified_eps
                z = z_next
                chk = solve_halt(
                    {
                        "N": n_dom,
                        "D": d_scale,
                        "A": a_coef,
                        "B": b_slack,
                        "epsilon": verified_eps,
                        "res": res,
                        "E": err_bound,
                        "z": z,
                        "thresholds": thresholds,
                    }
                )
                if chk["status"] == "certified":
                    cert_halts += 1
                    cert_passes.append(step)
                    if chk["label"] != true_label_h:
                        cert_wrong += 1
                    break

            # 2) Unverified empirical-bound halting (unsafe diagnostic)
            z_e = x0
            err_e = 0
            for _step in range(1, horizon + 1):
                z_next = f_approx(z_e)
                res = abs(z_next - z_e)
                err_e = math.ceil((a_coef * err_e + b_slack) / d_scale) + emp_eps
                z_e = z_next
                chk_e = solve_halt(
                    {
                        "N": n_dom,
                        "D": d_scale,
                        "A": a_coef,
                        "B": b_slack,
                        "epsilon": emp_eps,
                        "res": res,
                        "E": err_e,
                        "z": z_e,
                        "thresholds": thresholds,
                    }
                )
                if chk_e["status"] == "certified":
                    emp_halts += 1
                    if chk_e["label"] != true_label_h:
                        emp_wrong += 1
                    break

        receipts.append(
            {
                "family": name,
                "certification_tier": "mathematically_certified_finite_domain",
                "verified_global_eps": verified_eps,
                "empirical_eps": emp_eps,
                "total_roots": n_dom,
                "verified_certified_halts": cert_halts,
                "verified_wrong_future": cert_wrong,
                "verified_mean_accepted_passes": round(sum(cert_passes) / len(cert_passes), 4)
                if cert_passes
                else None,
                "empirical_bound_halts": emp_halts,
                "empirical_bound_wrong_future": emp_wrong,
            }
        )
    return receipts
