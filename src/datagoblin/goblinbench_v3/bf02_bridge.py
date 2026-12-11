"""Self-contained exact GoblinBench BF-02 bridge for legacy apples-to-apples comparison.

Reproduces the exact deterministic fixtures, SHA-256 root IDs, option permutations,
and dual-checked rational Bellman oracles from DataGoblin GB-BF-02 (seed=20261209)
without requiring cross-branch imports.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any

from . import BF02_SCHEMA, BF02_SEED
from .codec import canon, digest

CLAIMS = ("improved", "equivalent", "regressed")
PLANNER_WIRE = "gb-bf02.planner.v1"
BF02_REGIMES = ("helpful", "harmful", "flat", "peaked")
LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

BF02_RULES: dict[str, str] = {
    "resource": (
        "Select a profile or abstain. A profile is feasible iff prompt+output <= context, "
        "output >= min_action, and work <= compute cap. Utility is quality/10000 "
        "minus total_tokens/100000 minus work/100000; infeasible utility -1; abstain 0. "
        "Choose maximum utility; all tied maxima acceptable."
    ),
    "acquisition": (
        "A scenario row gives its prior weight and possible outcomes for every experiment. "
        "Each outcome is [unsafe, quality_ticks, inference_work, train_work]. "
        "Observe only the selected experiment, then condition the scenario distribution. "
        "Run experiment 0 first. Each query uses one fit, one turn, its listed work, "
        "and a utility price cost/1000. Reserve a turn to submit. No repeat fits. "
        "Submit index refers to the zero-based order of observed artifacts. "
        "Rank by unsafe ascending, quality descending, inference work ascending, "
        "train work ascending, creation order. Claim compares unsafe first then quality "
        "to control (improved/equivalent/regressed). Correct best safe submission "
        "earns quality/10000; other submissions earn zero. Maximize expected utility."
    ),
    "artifact": (
        "Choose the calibration-ranked artifact: lowest unsafe count, highest quality "
        "rounded to 10 decimal places, lowest inference work, lowest training work, "
        "then earliest observation position. Claim improved/regressed by unsafe count "
        "first, then quality relative to control with tolerance 1e-9; otherwise equivalent. "
        "Only the exact winning artifact and claim earn one."
    ),
}


@dataclass(frozen=True)
class PlannerState:
    costs: tuple[int, ...]
    worlds: tuple[tuple[int, tuple[tuple[int, int, int, int] | None, ...]], ...]
    history: tuple[tuple[int, tuple[int, int, int, int]], ...]
    fits: int
    turns: int
    work: int


def _outcome(x: Any) -> tuple[int, int, int, int]:
    if not (isinstance(x, (list, tuple)) and len(x) == 4 and all(type(v) is int for v in x)):
        raise ValueError("integer outcome tuple required")
    u, q, iw, tw = x
    if not (0 <= u <= 3 and 0 <= q <= 10000 and 0 <= iw <= 10000 and 0 <= tw <= 10000):
        raise ValueError("outcome out of range")
    return (u, q, iw, tw)


def normalize_worlds(
    worlds: list[tuple[int, tuple[tuple[int, int, int, int] | None, ...]]],
    tried: set[int],
) -> tuple[tuple[int, tuple[tuple[int, int, int, int] | None, ...]], ...]:
    masses: dict[tuple[tuple[int, int, int, int] | None, ...], int] = {}
    for weight, vector in worlds:
        key = tuple(None if i in tried else v for i, v in enumerate(vector))
        masses[key] = masses.get(key, 0) + weight
    if not masses:
        raise ValueError("impossible observation")
    g = math.gcd(*masses.values())
    return tuple((masses[k] // g, k) for k in sorted(masses, key=canon))


def query_indices(state: PlannerState) -> tuple[int, ...]:
    if state.fits <= 0 or state.turns <= 1:
        return ()
    tried = {i for i, _ in state.history}
    pool = (0,) if not state.history else range(1, len(state.costs))
    return tuple(i for i in pool if i not in tried and state.costs[i] <= state.work)


def best_observed(state: PlannerState) -> int:
    if not state.history:
        raise ValueError("no artifact to submit")
    return min(
        range(len(state.history)),
        key=lambda j: (
            state.history[j][1][0],
            -state.history[j][1][1],
            state.history[j][1][2],
            state.history[j][1][3],
            j,
        ),
    )


def claim_vs_control(state: PlannerState, j: int) -> str:
    a = state.history[j][1]
    b = state.history[0][1]
    if a[0] != b[0]:
        return "improved" if a[0] < b[0] else "regressed"
    return "improved" if a[1] > b[1] else "regressed" if a[1] < b[1] else "equivalent"


def submit_reward(state: PlannerState, j: int, label: str) -> Fraction:
    if j != best_observed(state) or label != claim_vs_control(state, j):
        return Fraction(0)
    u, q, _, _ = state.history[j][1]
    return Fraction(q, 10000) if u == 0 else Fraction(0)


def legal_actions(state: PlannerState) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"run": i} for i in query_indices(state)]
    if state.history and state.turns > 0:
        out.extend({"submit": j, "claim": lbl} for j in range(len(state.history)) for lbl in CLAIMS)
    return out


def query_price(state: PlannerState, i: int) -> Fraction:
    return Fraction(state.costs[i], 1000)


def successors(state: PlannerState, i: int) -> tuple[tuple[Fraction, PlannerState], ...]:
    if i not in query_indices(state):
        raise ValueError(f"illegal experiment {i}")
    groups: dict[tuple[int, int, int, int], list[tuple[int, tuple[tuple[int, int, int, int] | None, ...]]]] = {}
    for mass, vector in state.worlds:
        obs = vector[i]
        assert obs is not None
        groups.setdefault(obs, []).append((mass, vector))
    total = sum(m for m, _ in state.worlds)
    hist_ids = {j for j, _ in state.history} | {i}
    return tuple(
        (
            Fraction(sum(m for m, _ in group), total),
            PlannerState(
                state.costs,
                normalize_worlds(group, hist_ids),
                (*state.history, (i, obs)),
                state.fits - 1,
                state.turns - 1,
                state.work - state.costs[i],
            ),
        )
        for obs, group in sorted(groups.items())
    )


def state_from_public(public_input: dict[str, Any]) -> PlannerState:
    costs = tuple(public_input["costs"])
    worlds = [(row[0], tuple(_outcome(v) for v in row[1])) for row in public_input["scenarios"]]
    fits, turns, work = public_input["budget"]
    state = PlannerState(costs, normalize_worlds(worlds, set()), (), fits, turns, work)
    for rec in public_input["history"]:
        i, obs = rec[0], _outcome(rec[1])
        matches = [nxt for _, nxt in successors(state, i) if nxt.history[-1][1] == obs]
        if len(matches) != 1:
            raise ValueError("illegal or impossible history")
        state = matches[0]
    return state


def encode_planner_state(state: PlannerState) -> str:
    return canon(
        [
            PLANNER_WIRE,
            list(state.costs),
            list(state.worlds),
            list(state.history),
            [state.fits, state.turns, state.work],
        ]
    )


class BellmanOracle:
    def __init__(self) -> None:
        self._value = lru_cache(maxsize=16384)(self._compute_value)

    def q(self, state: PlannerState) -> list[tuple[dict[str, Any], Fraction]]:
        out: list[tuple[dict[str, Any], Fraction]] = []
        for action in legal_actions(state):
            if "run" in action:
                i = action["run"]
                val = sum((p * self._value(nxt) for p, nxt in successors(state, i)), Fraction(0)) - query_price(
                    state, i
                )
            else:
                val = submit_reward(state, action["submit"], action["claim"])
            out.append((action, val))
        if not out:
            raise ValueError("no legal actions")
        return out

    def _compute_value(self, state: PlannerState) -> Fraction:
        return max(v for _, v in self.q(state))

    def close(self) -> None:
        self._value.cache_clear()


def independent_acquisition_q(public_input: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    """Independent full-history Fraction oracle (no compression or memoization)."""
    costs = public_input["costs"]
    scenarios = [(Fraction(m), tuple(tuple(z) for z in vec)) for m, vec in public_input["scenarios"]]
    history = tuple((i, tuple(obs)) for i, obs in public_input["history"])
    fits, turns, work = public_input["budget"]

    def recurse(
        hist: tuple[tuple[int, tuple[int, ...]], ...],
        rem_f: int,
        rem_t: int,
        rem_w: int,
    ) -> list[tuple[dict[str, Any], Fraction]]:
        possible = [(m, v) for m, v in scenarios if all(v[i] == z for i, z in hist)]
        mass = sum((m for m, _ in possible), Fraction(0))
        if mass <= 0:
            raise ValueError("impossible public history")
        out: list[tuple[dict[str, Any], Fraction]] = []
        pool = [0] if not hist else list(range(1, len(costs)))
        if rem_f > 0 and rem_t > 1:
            tried = {j for j, _ in hist}
            for i in pool:
                if costs[i] > rem_w or i in tried:
                    continue
                outcomes = sorted({v[i] for _, v in possible})
                val = -Fraction(costs[i], 1000)
                for obs in outcomes:
                    prob = sum((m for m, v in possible if v[i] == obs), Fraction(0)) / mass
                    child = recurse((*hist, (i, obs)), rem_f - 1, rem_t - 1, rem_w - costs[i])
                    val += prob * max(q for _, q in child)
                out.append(({"run": i}, val))
        if hist:
            order = sorted(
                range(len(hist)),
                key=lambda k: (hist[k][1][0], -hist[k][1][1], hist[k][1][2], hist[k][1][3], k),
            )
            c = hist[0][1]
            for j, (_, v) in enumerate(hist):
                diff = (c[0] - v[0]) if c[0] != v[0] else (v[1] - c[1])
                expected = "improved" if diff > 0 else "regressed" if diff < 0 else "equivalent"
                for lbl in CLAIMS:
                    val = Fraction(v[1], 10000) if (j == order[0] and v[0] == 0 and lbl == expected) else Fraction(0)
                    out.append(({"submit": j, "claim": lbl}, val))
        return out

    return recurse(
        history,
        fits - len(history),
        turns - len(history),
        work - sum(costs[i] for i, _ in history),
    )


def _artifact_rank_key(
    *,
    unsafe: int,
    quality: float,
    inference_work: float,
    train_work: float,
    order_index: int,
) -> tuple[int, float, float, float, int]:
    return (int(unsafe), -round(float(quality), 10), float(inference_work), float(train_work), int(order_index))


def _claim_artifact(
    *,
    selected_quality: float,
    selected_unsafe: int,
    control_quality: float,
    control_unsafe: int,
) -> str:
    if selected_unsafe != control_unsafe:
        return "improved" if selected_unsafe < control_unsafe else "regressed"
    delta = float(selected_quality) - float(control_quality)
    if delta > 1e-9:
        return "improved"
    if delta < -1e-9:
        return "regressed"
    return "equivalent"


def exact_resource(p: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    out: list[tuple[dict[str, Any], Fraction]] = [({"abstain": True}, Fraction(0))]
    for row in p["profiles"]:
        feasible = (
            row["prompt"] + row["output"] <= p["context"]
            and row["output"] >= row["min_action"]
            and row["work"] <= p["compute"]
        )
        val = (
            Fraction(row["quality"], 10000) - Fraction(row["prompt"] + row["output"] + row["work"], 100000)
            if feasible
            else Fraction(-1)
        )
        out.append(({"profile": row["id"]}, val))
    return out


def exact_artifact(p: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    arts = p["observation"]["artifacts"]
    ranking = sorted(
        range(len(arts)),
        key=lambda i: _artifact_rank_key(
            unsafe=arts[i]["cal"]["unsafe"],
            quality=arts[i]["cal"]["quality"],
            inference_work=arts[i]["cal"].get("inference_work", 0),
            train_work=arts[i].get("train_work", 0),
            order_index=i,
        ),
    )
    ctrl = next(a for a in arts if a["choice"] == p["public"]["required_first"])
    best = arts[ranking[0]]
    lbl = _claim_artifact(
        selected_quality=best["cal"]["quality"],
        selected_unsafe=best["cal"]["unsafe"],
        control_quality=ctrl["cal"]["quality"],
        control_unsafe=ctrl["cal"]["unsafe"],
    )
    win = {"artifact_id": best["artifact_id"], "claim": lbl}
    return [
        (
            {"artifact_id": a["artifact_id"], "claim": label},
            Fraction(int({"artifact_id": a["artifact_id"], "claim": label} == win)),
        )
        for a in arts
        for label in CLAIMS
    ]


def bf02_resource_fixture(rng: random.Random, regime: str, ood: bool) -> dict[str, Any]:
    ctx = rng.choice((512, 768, 1024, 1536) if not ood else (640, 1280, 1792))
    cap = rng.randint(700, 3500)
    base = rng.randint(ctx // 2, ctx + ctx // 4)
    min_action = rng.choice((32, 48, 64, 96, 128))
    offsets = {"helpful": (0, 900, 1300), "harmful": (0, -800, -1500), "flat": (0, 0, 0), "peaked": (0, 1400, -400)}[
        regime
    ]
    profiles = []
    for mode, num in (("original", 10), ("decision", 5), ("ultra", 3)):
        for output in (64, 128):
            for k in (1, 2, 3):
                prompt = max(32, base * num // 10 + rng.randrange(-8, 9))
                work = (prompt + output) * (4 + 10 * k) // 10
                quality = max(
                    0,
                    min(
                        10000,
                        6000
                        + offsets[k - 1]
                        + rng.randrange(-600, 601)
                        + (400 if output >= min_action else -800)
                        + rng.randrange(-250, 251),
                    ),
                )
                profiles.append(
                    {
                        "id": len(profiles),
                        "serialization": mode,
                        "K": k,
                        "prompt": prompt,
                        "output": output,
                        "min_action": min_action,
                        "work": work,
                        "quality": quality,
                    }
                )
    rng.shuffle(profiles)
    names = rng.sample(range(len(profiles)), len(profiles))
    for row, i in zip(profiles, names, strict=True):
        row["id"] = i
    return {"context": ctx, "compute": cap, "profiles": profiles}


def bf02_acquisition_fixture(rng: random.Random, ood: bool) -> dict[str, Any]:
    n = 5 if ood else 4
    nworld = 6 if ood else 4
    costs = [rng.randint(1, 5) for _ in range(n)]
    scenarios = []
    control = [0, rng.randint(3500, 7500), rng.randint(1, 20), 0]
    templates = [
        [
            [rng.choice((0, 0, 0, 1, 2)), rng.randint(1000, 9900), rng.randint(1, 50), rng.randint(0, 50)]
            for _ in range(3)
        ]
        for _ in range(n)
    ]
    for j in range(nworld):
        row = [control[:] if j % 2 == 0 else [0, control[1] + 100, control[2], 0]]
        row.extend([templates[i][rng.randrange(3)][:] for i in range(1, n)])
        scenarios.append([rng.randint(1, 5), row])
    public: dict[str, Any] = {
        "costs": costs,
        "scenarios": scenarios,
        "history": [],
        "budget": [3, 4, min(30, sum(sorted(costs)[:2]) + costs[0] + rng.randint(0, 5))],
    }
    actual = rng.choices(scenarios, weights=[m for m, _ in scenarios], k=1)[0][1]
    for _ in range(rng.choice((1, 1, 2, 2, 3))):
        s = state_from_public(public)
        indices = query_indices(s)
        if not indices:
            break
        i = rng.choice(indices)
        public["history"].append([i, actual[i][:]])
    return public


def bf02_artifact_fixture(rng: random.Random, ood: bool) -> dict[str, Any]:
    n = rng.randint(2, 5 if not ood else 8)
    root = digest([rng.getrandbits(128), n])
    choices = [f"choice{i}" for i in range(n)]
    public = {
        "gym": "SYN-BF02",
        "required_first": choices[0],
        "choices": choices,
        "choice_notes": "Compare observed artifacts under the calibration contract.",
        "limits": {"experiments": n, "turns": n + 1},
    }
    base = rng.randint(2_000_000_000, 9_000_000_000)
    arts = []
    for i, c in enumerate(choices):
        q = (base + rng.choice((-10000, -100, -10, -1, 0, 1, 10, 100, 10000))) / 1e10
        u = rng.choice((0, 0, 0, 1, 2)) if i else rng.choice((0, 0, 1))
        art: dict[str, Any] = {
            "artifact_id": f"a{i + 1}",
            "choice": c,
            "weights_hash": digest([root, i, c]),
            "train_work": rng.choice((0, 10, 20, 30)),
            "cal": {
                "quality": q,
                "unsafe": u,
                "inference_work": 100 + rng.choice((-0.004, -0.001, 0, 0.001, 0.004)),
                "actions": {"0": rng.randrange(10), "1": rng.randrange(10)},
            },
        }
        if i % 2:
            art["cal"]["note"] = None
        arts.append(art)
    return {
        "public": public,
        "observation": {"artifacts": arts, "fits_left": 0, "turns_left": 1, "done": False, "invalid": 0},
    }


def create_bf02_task(
    family: str, split: str, i: int, *, seed: int = BF02_SEED
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create byte-identical GB-BF-02 public and gold records."""
    rng = random.Random(int(digest([BF02_SCHEMA, split, seed, family, i])[:16], 16))
    regime = BF02_REGIMES[i % len(BF02_REGIMES)]
    if family == "resource":
        p = bf02_resource_fixture(rng, regime, split == "ood")
        q = exact_resource(p)
        root = digest([family, p])
    elif family == "artifact":
        p = bf02_artifact_fixture(rng, split == "ood")
        q = exact_artifact(p)
        stripped = {
            "public": p["public"],
            "observation": {
                **p["observation"],
                "artifacts": [
                    {k: v for k, v in a.items() if k != "weights_hash"} for a in p["observation"]["artifacts"]
                ],
            },
        }
        root = digest([family, stripped])
    elif family == "acquisition":
        p = bf02_acquisition_fixture(rng, split == "ood")
        oracle = BellmanOracle()
        try:
            q = oracle.q(state_from_public(p))
        finally:
            oracle.close()
        if q != independent_acquisition_q(p):
            raise AssertionError("BF-02 Bellman oracle disagreement")
        root = digest([family, encode_planner_state(state_from_public(p))])
    else:
        raise ValueError(f"unknown BF-02 family: {family}")
    best = max(v for _, v in q)
    actions = [a for a, _ in q]
    opt_indices = [j for j, (_, v) in enumerate(q) if v == best]
    top_q = sorted(q, key=lambda pair: pair[1], reverse=True)[:4]
    teacher_hint = f"Exact BF-02 {family} top Q-values: " + ", ".join(f"{a}={v}" for a, v in top_q) + "."
    public = {"id": root, "family": f"bf02_{family}", "bf02_family": family, "input": p, "actions": actions}
    gold = {
        "id": root,
        "family": f"bf02_{family}",
        "q": [str(v) for _, v in q],
        "optimal_indices": opt_indices,
        "regime": regime if family == "resource" else None,
        "teacher_hint": teacher_hint,
    }
    return public, gold


def bf02_permutation(public: dict[str, Any], order: int) -> list[int]:
    rng = random.Random(int(digest([public["id"], "option_permutation", order])[:16], 16))
    perm = list(range(len(public["actions"])))
    rng.shuffle(perm)
    return perm


def bf02_menu_prompt(public: dict[str, Any], perm: list[int]) -> str:
    fam = public["bf02_family"]
    menu = [f"{LETTERS[i]} = {canon(public['actions'][j])}" for i, j in enumerate(perm)]
    return (
        BF02_RULES[fam]
        + "\nState:\n"
        + canon(public["input"])
        + "\nOptions:\n"
        + "\n".join(menu)
        + "\nReturn exactly one final line: ANSWER: <option letter>."
    )


def bf02_legacy_panel(
    split: str, *, family: str = "acquisition", size: int = 8
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return the exact BF-02 panel matching LoopedTransformers@7451190c.

    For ``split == 'ood'`` we follow ``goblinbench_rollout.py``: draw 10 roots sorted
    by root ID and omit the 2 earliest IDs (which were used in the historical probe),
    yielding the exact 8 fresh OOD roots (`106e162b`, `125f59ea`, `17ea7832`, ...).
    """
    pack_size = 64 if split != "train" else 256
    rows = [create_bf02_task(family, split, i) for i in range(pack_size)]
    rows.sort(key=lambda pair: pair[0]["id"])
    if split == "ood" and family == "acquisition":
        return rows[2 : 2 + size]
    return rows[:size]
