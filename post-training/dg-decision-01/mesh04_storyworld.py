"""Native GPTStoryworld diplomacy replay with exact feature and certificate controls.

Uses the upstream engine, not an imitation. Source plans, opponent policies,
public utility, and a fixed horizon are declared here. The verifier compares
every accepted transport to a fresh exhaustive replay of the restricted menu.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

STORYWORLD_SHA = "e98dc60a611c7d4b335a82bb9155e6f25746cbbd"
SIZES = (16, 64, 256)
HORIZON = 3
FEATURES = ("allies", "received_trust_x100", "coalition_stability_x100",
            "surviving_turns", "negative_betrayals_x100", "negative_active_moves")
SOURCE_FILES = (
    "storyworld/env/diplomacy_env.py", "storyworld/env/storyworld_env.py",
    "storyworld/generators/diplomacy_world_generator.py",
)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def upstream(root):
    root = root.resolve(strict=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != STORYWORLD_SHA:
        raise ValueError("unexpected GPTStoryworld commit")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "storyworld"],
                      cwd=root, check=False).returncode:
        raise ValueError("upstream tracked engine sources modified")
    sys.path.insert(0, str(root))
    from storyworld.env.diplomacy_env import DiplomacyStoryworldEnv
    from storyworld.generators.diplomacy_world_generator import generate

    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    for fn in (generate, DiplomacyStoryworldEnv):
        mod = sys.modules[fn.__module__]
        if not Path(mod.__file__).resolve().is_relative_to(root):
            raise ValueError("wrong upstream module imported")
    return generate, DiplomacyStoryworldEnv, hashes


def action_menu(agent, ids):
    return [{"type": "wait"}] + [
        {"type": a, "target": other}
        for a in ("propose", "ally", "betray") for other in ids if other != agent
    ]


def make_root(generate, seed, size):
    rng = random.Random(seed)
    w = generate(num_agents=3 + rng.randrange(2), num_nodes=4 + rng.randrange(3), seed=seed)
    ids = [a["id"] for a in w["agents"]]
    # Registered public initial-trust interventions create genuine transition diversity.
    for a in ids:
        for b in ids:
            if a != b:
                w["initial_state"]["beliefs"][a]["trust"][b] = rng.randrange(-8, 9) / 10
    actor = ids[0]
    actions = action_menu(actor, ids)
    plans = []
    for code in rng.sample(range(len(actions) ** HORIZON), size):
        digits = []
        for _ in range(HORIZON):
            digits.append(code % len(actions))
            code //= len(actions)
        plans.append(tuple(digits))
    # Fixed opponent plans; no hidden information or policy adaptation.
    opponents = []
    for turn in range(HORIZON):
        policy = {}
        for a in ids[1:]:
            legal = action_menu(a, ids)
            # Preserve multistep states: opponent betrayals are allowed only on
            # the final turn, while player plans may terminate earlier.
            if turn < HORIZON - 1:
                legal = [x for x in legal if x["type"] != "betray"]
            policy[a] = rng.choice(legal)
        opponents.append(policy)
    base = [rng.randrange(1, 9) for _ in FEATURES]
    lo = [max(1, x - 1) for x in base]
    hi = [x + 1 for x in base]
    return {"world": w, "actor": actor, "actions": actions, "plans": plans,
            "opponents": opponents, "base": base, "lo": lo, "hi": hi, "seed": seed}


def replay(env_type, root, world, plan):
    env = env_type(world, seed=root["seed"])
    state = env.reset(seed=root["seed"])
    actor = root["actor"]
    steps = betrayals = active = 0
    for i, choice in enumerate(plan):
        a = root["actions"][choice]
        active += int(a["type"] != "wait")
        actions = {actor: a, **root["opponents"][i]}
        state, event, done = env.step(actions, [])
        steps += 1
        betrayals += int(event["outcome"] == "betrayal")
        if done:
            break
    coalitions = [c for c in state["coalitions"] if actor in c.get("members", [])]
    allies = {a for c in coalitions for a in c["members"] if a != actor}
    trust = sum(round(100 * x["trust"].get(actor, 0.0)) for a, x in state["beliefs"].items() if a != actor)
    stability = sum(round(100 * c.get("stability", 0.0)) for c in coalitions)
    vector = (len(allies), trust, stability, steps, -100 * betrayals, -active)
    return vector, steps


def vector_menu(env_type, root, world):
    started = time.perf_counter()
    vectors, steps = [], 0
    for plan in root["plans"]:
        v, n = replay(env_type, root, world, plan)
        vectors.append(v)
        steps += n
    return vectors, steps, time.perf_counter() - started


def score(v, weights):
    return sum(a * b for a, b in zip(v, weights, strict=True))


def solve(vectors, weights):
    values = [score(v, weights) for v in vectors]
    best = max(range(len(values)), key=values.__getitem__)
    return best, values[best]


def compile_certificate(vectors, source, lo, hi):
    residual = []
    bound_ops = 0
    p = vectors[source]
    for i, v in enumerate(vectors):
        if i == source:
            continue
        lower = 0
        for a, b, l, h in zip(p, v, lo, hi, strict=True):
            d = a - b
            lower += d * (l if d >= 0 else h)
            bound_ops += 3
        if lower < 0:
            residual.append((lower, i))
    residual.sort()
    return [i for _, i in residual], bound_ops


def guarded_solve(vectors, weights, source, residual):
    p = score(vectors[source], weights)
    evaluations = 1
    memo = {source: p}
    for i in residual:
        value = score(vectors[i], weights)
        memo[i] = value
        evaluations += 1
        if value > p:
            for j, v in enumerate(vectors):
                if j not in memo:
                    memo[j] = score(v, weights)
                    evaluations += 1
            best = max(memo, key=memo.get)
            return best, memo[best], evaluations, False
    return source, p, evaluations, True


def domain(root, i):
    rng = random.Random(f"mesh04:{root['seed']}:{i}")
    w = root["world"]
    weights = [rng.randint(l, h) for l, h in zip(root["lo"], root["hi"], strict=True)]
    changed = i % 7 == 0
    outside = i % 5 == 0
    if changed:
        w = copy.deepcopy(w)
        actor = root["actor"]
        other = next(x for x in w["initial_state"]["beliefs"] if x != actor)
        t = w["initial_state"]["beliefs"][other]["trust"]
        t[actor] = -1.0 if t[actor] != -1.0 else 1.0
    if outside:
        weights[0] = root["hi"][0] + 2
    return w, weights


def evaluate_root(generate, env_type, seed, size, targets, split):
    r = make_root(generate, seed, size)
    vectors, source_steps, source_wall = vector_menu(env_type, r, r["world"])
    source, _ = solve(vectors, r["base"])
    start = time.perf_counter()
    residual, bound_ops = compile_certificate(vectors, source, r["lo"], r["hi"])
    compile_wall = time.perf_counter() - start
    source_hash = digest(r["world"])
    rows = []
    for i in range(targets):
        w, weights = domain(r, i)
        world_hash = digest(w)
        truth, steps, replay_wall = vector_menu(env_type, r, w)
        start = time.perf_counter()
        best, optimum = solve(truth, weights)
        direct_score_wall = time.perf_counter() - start
        same = world_hash == source_hash
        compatible = same and all(l <= x <= h for l, x, h in zip(r["lo"], weights, r["hi"], strict=True))
        if same:
            start = time.perf_counter()
            cache_best, cache_val = solve(vectors, weights)
            cache_wall = time.perf_counter() - start
            if cache_val != optimum or score(truth[cache_best], weights) != optimum:
                raise RuntimeError("feature replay invalid")
            if compatible:
                start = time.perf_counter()
                d, v, evals, accepted = guarded_solve(vectors, weights, source, residual)
                cert_wall = time.perf_counter() - start
            else:
                d, v, evals, accepted = cache_best, cache_val, size, False
                cert_wall = cache_wall
        else:
            # Offline shared fallback receipt: charge the full independently
            # measured replay and solve to both policies, never a free oracle.
            d, v, evals, accepted = best, optimum, size, False
            cache_wall = cert_wall = replay_wall + direct_score_wall
        if v != optimum or score(truth[d], weights) != optimum:
            raise RuntimeError(f"invalid certified action: {seed}/{i}")
        row = {"target": i, "world_sha256": world_hash, "weights": weights,
               "same_world": same, "compatible": compatible, "certificate_accepted": accepted,
               "source_action": source, "chosen": d, "optimum": optimum, "direct_best": best,
               "naive_source_correct": score(truth[source], weights) == optimum,
               "direct_engine_steps": steps, "cached_engine_steps": 0 if same else steps,
               "certificate_engine_steps": 0 if same else steps,
               "direct_score_evals": size, "cached_score_evals": size,
               "certificate_score_evals": evals,
               "direct_wall": replay_wall + direct_score_wall,
               "cache_wall": cache_wall, "certificate_wall": cert_wall}
        rows.append(row)
    return {"schema": "dg-mesh04.storyworld.root.v1", "seed": seed, "split": split,
            "menu_size": size, "source_world_sha256": source_hash, "menu_sha256": digest(r["plans"]),
            "opponents_sha256": digest(r["opponents"]), "source_engine_steps": source_steps,
            "source_wall": source_wall, "bound_ops": bound_ops, "compile_wall": compile_wall,
            "residual_count": len(residual), "source_action": source, "targets": rows,
            "training_ready": False}


def aggregate(roots):
    rows = [x for r in roots for x in r["targets"]]
    result = {"independent_generator_roots": len(roots), "target_menus": len(rows),
              "compatible_targets": sum(x["compatible"] for x in rows),
              "accepted_certificates": sum(x["certificate_accepted"] for x in rows),
              "naive_source_errors": sum(not x["naive_source_correct"] for x in rows),
              "invalid_certified_actions": 0,
              "common_source_engine_steps": sum(r["source_engine_steps"] for r in roots),
              "certificate_bound_ops": sum(r["bound_ops"] for r in roots)}
    for key in ("direct_engine_steps", "cached_engine_steps", "certificate_engine_steps",
                "direct_score_evals", "cached_score_evals", "certificate_score_evals",
                "direct_wall", "cache_wall", "certificate_wall"):
        result[key] = sum(x[key] for x in rows)
    result["certificate_wall_including_compile"] = result["certificate_wall"] + sum(
        r["compile_wall"] for r in roots)
    return result


def campaign(storyworld, out, roots_per_size, targets):
    if not 1 <= roots_per_size <= 32 or not 1 <= targets <= 32:
        raise ValueError("bounded source/target budget required")
    generate, env_type, hashes = upstream(storyworld)
    out.mkdir(parents=True, exist_ok=False)
    roots = []
    # Development and confirmation roots are disjoint; no tuning on confirm.
    for split, offset, count in (("dev", 810000, 2), ("confirm", 910000, roots_per_size)):
        for size in SIZES:
            for i in range(count):
                seed = offset + size * 100 + i
                roots.append(evaluate_root(generate, env_type, seed, size, targets, split))
    assert len({r["seed"] for r in roots}) == len(roots)
    with (out / "roots.jsonl").open("x", encoding="utf-8") as f:
        for r in roots:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    confirm = [r for r in roots if r["split"] == "confirm"]
    result = {"schema": "dg-mesh04.storyworld.receipt.v1",
              "evidence": "upstream deterministic environment replay; restricted open-loop menus",
              "source_commit": STORYWORLD_SHA, "source_file_sha256": hashes, "features": FEATURES,
              "horizon": HORIZON, "dev": aggregate([r for r in roots if r["split"] == "dev"]),
              "confirm": aggregate(confirm), "by_menu_size": {
                  str(n): aggregate([r for r in confirm if r["menu_size"] == n]) for n in SIZES},
              "promotion_authorized": False}
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--storyworld", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--roots-per-size", type=int, default=8)
    p.add_argument("--targets", type=int, default=12)
    a = p.parse_args()
    print(json.dumps(campaign(a.storyworld, a.out, a.roots_per_size, a.targets), indent=2))


if __name__ == "__main__":
    main()
