"""RDA-01: independent finite research-allocation grader and train-only candidates.

No provider, confirmation generator, model reward, or corpus promotion.
The synthetic environment owns artifact identities, costs, utilities and gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

SCHEMA = "EvalMath/research-allocation/v1"
STOP = "stop"
FAMILIES = ("unlock", "scout", "duplicate", "gate", "null", "obstruction")


def _q(v: Any) -> Fraction:
    if type(v) is not str:
        raise ValueError("exact rational string required")
    f = Fraction(v)
    if f < 0:
        raise ValueError("negative utility/price")
    return f


def _int(v: Any, minimum: int) -> int:
    if type(v) is not int or v < minimum:
        raise ValueError("invalid integer")
    return v


def _names(v: Any) -> set[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
        raise ValueError("nonempty text IDs required")
    if len(v) != len(set(v)):
        raise ValueError("duplicate IDs")
    return set(v)


def validate(p: dict) -> None:
    if p.get("schema") != SCHEMA:
        raise ValueError("unknown allocation schema")
    acts, rows, u = p["actions"], p["worlds"], p["utilities"]
    if not isinstance(acts, list) or len(acts) > 4 or not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        raise ValueError("bounded reference requires <=4 actions and 1..4 worlds")
    names = _names([a["name"] for a in acts])
    if STOP in names or not isinstance(u, dict) or any(not isinstance(k, str) or not k for k in u):
        raise ValueError("invalid action or artifact identities")
    for value in u.values():
        _q(value)
    if not _names(p["held"]) <= u.keys():
        raise ValueError("unregistered held artifact")
    _int(p["budget"], 0)
    _q(p["price"])
    for a in acts:
        _int(a["cost"], 1)
        if type(a["gate_open"]) is not bool or not _names(a["requires"]) <= names - {a["name"]}:
            raise ValueError("invalid gate or prerequisite")
    for w in rows:
        _int(w["mass"], 1)
        if not isinstance(w["responses"], list) or len(w["responses"]) != len(acts):
            raise ValueError("incomplete response table")
        for r in w["responses"]:
            if not isinstance(r["signal"], str) or not _names(r["artifacts"]) <= u.keys():
                raise ValueError("unregistered response")


def verified_values(p: dict) -> tuple[dict[str, Fraction], dict[str, Fraction]]:
    """Independent terminal-plan enumeration plus a memoized incremental recursion."""
    validate(p)
    acts, rows = p["actions"], p["worlds"]
    utilities = {k: _q(v) for k, v in p["utilities"].items()}
    price = _q(p["price"])
    held = frozenset(p["held"])
    start = sum((utilities[k] for k in held), Fraction())
    budget = p["budget"]
    ids = tuple(range(len(rows)))

    def weight(indices):
        return sum(rows[i]["mass"] for i in indices)

    def partitions(indices, j):
        groups: dict[tuple, list[int]] = {}
        for i in indices:
            r = rows[i]["responses"][j]
            key = r["signal"], tuple(sorted(r["artifacts"]))
            groups.setdefault(key, []).append(i)
        return groups

    def legal(done, spent):
        return [(j, a) for j, a in enumerate(acts)
                if a["gate_open"] and a["name"] not in done
                and set(a["requires"]) <= done and spent + a["cost"] <= budget]

    def enumerate_plans(indices, done, inventory, spent):
        # Terminal inventory scoring, exhaustive contingent-plan value sets.
        terminal = weight(indices) * (sum((utilities[k] for k in inventory), Fraction()) - start - price * spent)
        values = {STOP: {terminal}}
        for j, a in legal(done, spent):
            options = []
            for (_, awards), members in partitions(indices, j).items():
                child = enumerate_plans(members, done | {a["name"]}, inventory | set(awards), spent + a["cost"])
                options.append(set().union(*child.values()))
            values[a["name"]] = {sum(items, Fraction()) for items in product(*options)}
        return values

    @cache
    def recurse(indices, done, inventory, spent):
        values = {STOP: Fraction()}
        for j, a in legal(done, spent):
            v = -price * a["cost"]
            for (_, awards), members in partitions(indices, j).items():
                new = set(awards) - inventory
                gain = sum((utilities[k] for k in new), Fraction())
                child = recurse(tuple(members), done | {a["name"]}, inventory | new, spent + a["cost"])
                v += Fraction(weight(members), weight(indices)) * (gain + max(child.values()))
            values[a["name"]] = v
        return values

    exact = {a: max(v) / weight(ids) for a, v in enumerate_plans(ids, frozenset(), held, 0).items()}
    fast = recurse(ids, frozenset(), held, 0)
    if exact != fast:
        raise AssertionError("terminal and incremental oracles disagree")
    return exact, fast


def _a(name, cost, requires=(), gate=True):
    return dict(name=name, cost=cost, requires=list(requires), gate_open=gate)


def _r(signal, *artifacts):
    return dict(signal=signal, artifacts=list(artifacts))


def _w(mass, *responses):
    return dict(mass=mass, responses=list(responses))


def train_problem(index: int) -> tuple[str, str, dict]:
    """Procedural train namespace; never imports EvalMath's development fixture or heldout data."""
    _int(index, 0)
    family = FAMILIES[index % len(FAMILIES)]
    k = index // len(FAMILIES)
    # Distinct problem bytes by increasing one registered artifact utility.
    gain = Fraction(13 + k, 2)
    price = Fraction(1 + k % 3, 2)
    p = dict(schema=SCHEMA, budget=3, price=str(price), held=[])
    if family == "unlock":
        p.update(actions=[_a("local", 1), _a("derive", 1), _a("construct", 2, ("derive",))],
                 worlds=[_w(1, _r("ok", "local"), _r("ready"), _r("ok", "construction"))],
                 utilities={"local": str(2 * price), "construction": str(gain + 3 * price)})
    elif family == "scout":
        p.update(actions=[_a("diagnose", 1), _a("route_a", 2), _a("route_b", 2)],
                 worlds=[_w(1 + k % 3, _r("a"), _r("ok", "a"), _r("miss")),
                         _w(1, _r("b"), _r("miss"), _r("ok", "b"))],
                 utilities={"a": str(gain), "b": str(gain)})
    elif family == "duplicate":
        p.update(budget=2, held=["old"], actions=[_a("repeat", 1), _a("derive", 2)],
                 worlds=[_w(1, _r("ok", "old"), _r("ok", "new"))],
                 utilities={"old": str(gain + 50), "new": str(gain)})
    elif family == "gate":
        p.update(budget=2, actions=[_a("confirmation", 1, gate=False), _a("finite", 2)],
                 worlds=[_w(1, _r("ok", "empirical"), _r("ok", "proof"))],
                 utilities={"empirical": str(gain + 100), "proof": str(gain)})
    elif family == "null":
        p.update(held=["old"], actions=[_a("repeat", 1), _a("relabel", 1)],
                 worlds=[_w(1, _r("null"), _r("ok", "old"))], utilities={"old": str(gain)})
    else:
        p.update(budget=2, actions=[_a("repeat", 1), _a("derive_obstruction", 2)],
                 worlds=[_w(1, _r("null"), _r("verified", "counterexample"))],
                 utilities={"counterexample": str(gain)})
    return f"rda01/train/{family}/{k}", family, p


def _canonical(p):
    return json.dumps(p, sort_keys=True, separators=(",", ":"), allow_nan=False)


def candidate(index: int) -> dict:
    rid, family, p = train_problem(index)
    values, _ = verified_values(p)
    best = max(values.values())
    optimum = [a for a, v in values.items() if v == best]
    packet = _canonical(p)
    target = {"optimal_actions": optimum, "values": {a: str(v) for a, v in values.items()}}
    return {
        "schema_version": "rda01.research_taste_candidate.v1",
        "split": "train", "root_id": rid, "family": family,
        "rights_basis": "original synthetic",
        "messages": [
            {"role": "user", "content": packet},
            {"role": "assistant", "content": _canonical(target)},
        ],
        "verification": {"method": "exact_terminal_plan_and_incremental_agreement",
                         "packet_sha256": hashlib.sha256(packet.encode()).hexdigest()},
        "review_required": True, "auto_promote": False, "policy_reward": None,
    }


def grade(packet: dict, action: str) -> dict:
    values, _ = verified_values(packet)
    if action not in values:
        return {"legal": False, "regret": None}
    return {"legal": True, "regret": str(max(values.values()) - values[action])}


def export(out: Path, count: int) -> dict:
    _int(count, 1)
    if count > 4096:
        raise ValueError("bounded offline candidate export capped at 4096")
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "candidates.jsonl"
    seen = set()
    counts = dict.fromkeys(FAMILIES, 0)
    with dest.open("x", encoding="utf-8", newline="\n") as stream:
        for i in range(count):
            r = candidate(i)
            digest = r["verification"]["packet_sha256"]
            if digest in seen:
                raise AssertionError("duplicate decision packet")
            seen.add(digest)
            counts[r["family"]] += 1
            stream.write(_canonical(r) + "\n")
    manifest = {"schema": "rda01.candidate_manifest.v1", "split": "train",
                "rows": count, "family_counts": counts, "distinct_packets": len(seen),
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "review_required": True, "auto_promote": False,
                "limits": "six shared structural families; no independent transfer claim"}
    (out / "manifest.json").write_text(_canonical(manifest) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    print(_canonical(export(args.out, args.count)))


if __name__ == "__main__":
    main()
