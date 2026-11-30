"""Pinned native Storyworld diplomacy replay and independent finite-state checks."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib
import json
import random
import sys
import tempfile
import urllib.request
from collections import Counter
from functools import lru_cache
from pathlib import Path

NAMESPACE = "aleph-storyworld-diplomacy-v4-20261130"
SEED = 202611301940
GAMES = "games_verified_synthetic"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
ENGINE_REPO = "MoralityLabAI/GPTStoryworld"
ENGINE_COMMIT = "e98dc60a611c7d4b335a82bb9155e6f25746cbbd"
ENGINE_BLOBS = {
    "storyworld/env/diplomacy_env.py": "98fbf10241c722ccb229cafe8294c16d21a2eb59",
    "storyworld/env/storyworld_env.py": "7f58c189ec11a2b5ccab59a8dee08ead07bbe9f5",
}
HERE = Path(__file__).resolve().parent
ENGINE_TMP = None


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(None)
def engine():
    global ENGINE_TMP
    ENGINE_TMP = tempfile.TemporaryDirectory(prefix="aleph-pinned-diplomacy-")
    root = Path(ENGINE_TMP.name)
    for path, oid in ENGINE_BLOBS.items():
        url = f"https://raw.githubusercontent.com/{ENGINE_REPO}/{ENGINE_COMMIT}/{path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(128001)
        need(len(data) <= 128000, "oversized engine blob")
        git_oid = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        need(git_oid == oid, "native engine blob mismatch")
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for p in ("storyworld", "storyworld/env"):
        (root / p / "__init__.py").write_text("")
    sys.path.insert(0, str(root))
    module = importlib.import_module("storyworld.env.diplomacy_env")
    need(Path(module.__file__).resolve() == root / "storyworld/env/diplomacy_env.py", "wrong engine")
    return module.DiplomacyStoryworldEnv


OUTCOMES = ("betrayal", "coalition_formed", "stalemate", "maneuver")
ACTIONS = ("wait", "ally", "propose", "betray")
MESSAGES = ("proposal", "threat", "update")


def normalized(groups):
    return sorted(tuple(sorted(c)) for c in groups if len(c) >= 2)


def make_world(rng, family):
    agents = list("ABCDE")[:rng.randint(3, 5)]
    turn_order = rng.sample(agents, len(agents))
    ticks = [[rng.randint(-8, 8) if a != b else 0 for b in agents] for a in agents]
    deltas = {"ally": rng.randint(1, 5), "betray": -rng.randint(3, 8),
              "betray_self": -rng.randint(1, 4), "propose": rng.randint(1, 3),
              "message_proposal": rng.randint(1, 4), "message_threat": -rng.randint(1, 5),
              "message_update": rng.randint(-2, 2)}
    initial = [sorted(rng.sample(agents, 2))] if rng.randrange(2) else []
    nodes = list("NQRST")[:rng.randint(3, 5)]
    targets = {k: rng.choice(nodes) for k in OUTCOMES}
    terminal = rng.choice(OUTCOMES) if family == "terminal_diplomacy" else None
    turns = rng.randint(6, 12)
    return {"agents": agents, "order": turn_order,
            "alternating": family != "simultaneous_diplomacy",
            "trust_ticks": ticks, "deltas": deltas, "coalitions": initial,
            "nodes": nodes, "start": nodes[0], "targets": targets,
            "terminal_outcome": terminal, "turn_limit": turns}


def native_world(w):
    d = {"id": "original", "title": "Generated diplomacy", "turn_limit": w["turn_limit"],
         "agents": [{"id": a} for a in w["agents"]],
         "nodes": [{"id": n} for n in w["nodes"]],
         "initial_state": {"active_node": w["start"], "world_vars": {},
                           "coalitions": [{"id": f"c{i}", "members": list(c), "stability": .5}
                                          for i, c in enumerate(w["coalitions"])],
                           "beliefs": {a: {"trust": {b: w["trust_ticks"][i][j]/16
                                                     for j, b in enumerate(w["agents"])},
                                           "expected_payoff": 0}
                                       for i, a in enumerate(w["agents"])}},
         "rules": {"action_types": list(ACTIONS), "message_types": list(MESSAGES),
                   "trust_bounds": {"min": -1, "max": 1},
                   "belief_update": {k: v/16 for k, v in w["deltas"].items()},
                   "outcomes": {k: {"next_node": w["targets"][k],
                                    "terminal": k == w["terminal_outcome"]} for k in OUTCOMES}}}
    if w["alternating"]:
        d["multiplayer"] = len(w["agents"])
        d["turns"] = w["order"]
    return d


def initial(w):
    return {"turn": 0, "node": w["start"], "trust": copy.deepcopy(w["trust_ticks"]),
            "groups": normalized(w["coalitions"]), "commitments": {}, "done": False}


def oracle(w, state, actions, messages):
    """Integer-tick specification, independent of the engine implementation."""
    s = copy.deepcopy(state)
    need(not s["done"], "oracle stepped terminal state")
    agents = w["agents"]
    groups = [set(c) for c in s["groups"]]
    delta = w["deltas"]

    def trust(a, b, n):
        i, j = agents.index(a), agents.index(b)
        s["trust"][i][j] = max(-16, min(16, s["trust"][i][j]+n))

    for m in messages:
        trust(m["to"], m["from"], delta["message_"+m["type"]])
        for k, v in m.get("belief_commitments", {}).items():
            s["commitments"][f"commitment.{m['from']}.{m['to']}.{k}"] = v
    new_group = False
    betrayal = False
    for a in agents:
        move = actions.get(a, {"type": "wait"})
        kind, b = move["type"], move.get("target")
        if kind == "ally":
            ga = next((g for g in groups if a in g), {a})
            gb = next((g for g in groups if b in g), {b})
            if ga != gb:
                groups = [g for g in groups if g != ga and g != gb]+[ga | gb]
                new_group = True
            trust(a, b, delta["ally"])
            trust(b, a, delta["ally"])
        elif kind == "betray":
            betrayal = True
            groups = [g-{a} if {a, b} <= g else g for g in groups]
            trust(b, a, delta["betray"])
            trust(a, b, delta["betray_self"])
        elif kind == "propose":
            trust(b, a, delta["propose"])
    s["groups"] = normalized(groups)
    if betrayal:
        outcome = "betrayal"
    elif new_group:
        outcome = "coalition_formed"
    elif not messages and all(actions.get(a, {}).get("type", "wait") == "wait" for a in agents):
        outcome = "stalemate"
    else:
        outcome = "maneuver"
    s["turn"] += 1
    s["node"] = w["targets"][outcome]
    s["outcome"] = outcome
    s["done"] = outcome == w["terminal_outcome"] or s["turn"] == w["turn_limit"]
    return s


def check_native(w, state, native, event=None):
    agents = w["agents"]
    need(state["trust"] == [[native["beliefs"][a]["trust"][b]*16 for b in agents]
                             for a in agents], "native trust mismatch")
    need(state["groups"] == normalized([c["members"] for c in native["coalitions"]]),
         "native coalition partition mismatch")
    need(len({a for c in state["groups"] for a in c}) == sum(map(len, state["groups"])),
         "overlapping groups")
    need(state["commitments"] == {k: v for k, v in native["world_vars"].items()
                                  if k.startswith("commitment.")}, "native commitments mismatch")
    need(state["node"] == native["active_node"] and state["turn"] == native["turn"]
         and state["done"] == native["done"], "native transition mismatch")
    if event is not None:
        need(event["outcome"] == state["outcome"], "native outcome mismatch")
        if w["alternating"]:
            need(event["turn_owner"] == w["order"][(state["turn"]-1) % len(agents)],
                 "incorrect active player")


def choose_actions(w, s, rng):
    actors = [w["order"][s["turn"] % len(w["agents"])]] if w["alternating"] else w["agents"]
    actions = {}
    for a in actors:
        # Vary observed play policy based on actual state and a randomized policy mixture.
        options = [b for b in w["agents"] if b != a]
        b = rng.choice(options)
        i, j = w["agents"].index(a), w["agents"].index(b)
        trust = s["trust"][i][j]
        kind = rng.choices(ACTIONS, weights=[2, 4+max(trust, 0), 4, 2+max(-trust, 0)])[0]
        actions[a] = {"type": kind, **({"target": b} if kind != "wait" else {})}
    messages = []
    for _ in range(rng.randrange(3)):
        a = rng.choice(actors)
        b = rng.choice([x for x in w["agents"] if x != a])
        m = {"from": a, "to": b, "type": rng.choice(MESSAGES)}
        if rng.randrange(3) == 0:
            m["belief_commitments"] = {"offer": rng.randint(-4, 8)}
        messages.append(m)
    return actions, messages


def compact_state(s):
    return {"turn": s["turn"], "node": s["node"], "trust_ticks": s["trust"],
            "coalitions": s["groups"], "outcome": s.get("outcome"),
            "commitments": s["commitments"], "done": s["done"]}


def counterfactual(w, s, env, rng):
    a = w["order"][s["turn"] % len(w["agents"])]
    i = w["agents"].index(a)
    weights = [rng.randint(-4, 5) for _ in w["agents"]]
    weights[i] = 0
    membership = rng.randint(1, 10)
    terminal = rng.randint(-10, 10)
    node_scores = {node: rng.randint(-10, 10) for node in w["nodes"]}

    def score(st):
        group = next((c for c in st["groups"] if a in c), (a,))
        return (sum(weights[j]*st["trust"][j][i] for j in range(len(weights)))
                + membership*(len(group)-1)+terminal*int(st["done"])+node_scores[st["node"]])

    moves = [{"type": "wait"}]+[{"type": k, "target": b} for k in ACTIONS[1:]
                                for b in w["agents"] if b != a]
    original = copy.deepcopy(env.state)
    rows = []
    for action in moves:
        want = oracle(w, s, {a: action}, [])
        env.state = copy.deepcopy(original)
        got, event, _ = env.step({a: action}, [])
        check_native(w, want, got, event)
        rows.append({"action": action, "score": score(want), "next": compact_state(want)})
    env.state = original
    best = min(range(len(rows)), key=lambda j: (-rows[j]["score"], j))
    spec = {"active": a, "trust_weights": weights, "coalition_weight": membership,
            "terminal_weight": terminal, "node_scores": node_scores,
            "tie_break": "first action in listed order", "legal_actions": moves}
    return spec, {"best_action": rows[best]["action"], "score": rows[best]["score"],
                  "action_scores": [x["score"] for x in rows], "best_next": rows[best]["next"]}


RULES = (
    "Trust entries are directed integer ticks in [-16,16]; clip after each update. "
    "Messages first change receiver trust in sender by the listed delta and store any commitments. "
    "Process actions in agent list order. Ally merges the two players' groups (singletons implicit) "
    "and increases mutual trust; betrayal removes the actor from a shared group if present, updates "
    "target trust in actor and actor trust in target with the two betrayal deltas. "
    "Propose changes target trust in actor. Wait changes nothing. Discard singleton groups. "
    "Outcome priority: any betrayal, then any newly merged group, then stalemate if all wait "
    "and no messages, otherwise maneuver. Use the outcome node map. Stop at the turn limit "
    "or specified terminal outcome. Alternating turns follow the listed order; other agents wait."
)


FAMILIES = {name: (GAMES, None) for name in (
    "simultaneous_diplomacy", "alternating_diplomacy", "terminal_diplomacy",
    "counterfactual_diplomacy",
)}


def instance(family, seed):
    rng = random.Random(seed)
    w = make_world(rng, family)
    env = engine()(native_world(w), seed=seed)
    native = env.reset()
    s = initial(w)
    check_native(w, s, native)
    inputs, history = [], []
    limit = w["turn_limit"]-1 if family == "counterfactual_diplomacy" else w["turn_limit"]
    while not s["done"] and s["turn"] < limit:
        acts, msgs = choose_actions(w, s, rng)
        inputs.append({"actions": acts, "messages": msgs})
        s = oracle(w, s, acts, msgs)
        native, event, _ = env.step(acts, msgs)
        check_native(w, s, native, event)
        history.append(compact_state(s))
    if len(history) < 4 or len({x["outcome"] for x in history}) < 2:
        return None
    inst = {"world": w, "turn_inputs": inputs}
    ans = {"trajectory": history}
    task = "Replay this fictional diplomacy game. Return post-turn state for each supplied turn. "+RULES
    if family == "counterfactual_diplomacy":
        if s["done"]:
            return None
        spec, result = counterfactual(w, s, env, rng)
        inst["next_decision"] = spec
        ans["next_decision"] = result
        task += (" After replay, choose the best single legal next action with no messages. "
                 "Score equals weighted trust received by the active player plus coalition weight "
                 "times its number of partners plus terminal weight if done plus node score. "
                 "Return the scores in legal-action order and the winning state.")
    root = "storyworld-v4:"+family+":"+sha(compact(inst))
    text = task+"\nInstance: "+compact(inst)+"\nAnswer: "+compact(ans)
    proof = sha(compact({"engine_commit": ENGINE_COMMIT, "engine_blobs": ENGINE_BLOBS,
                         "instance": inst, "answer": ans}))
    return root, text, proof, GAMES, str(len(history))


def self_test():
    for family in FAMILIES:
        accepted = 0
        for i in range(48):
            a = instance(family, SEED+i)
            need(a == instance(family, SEED+i), "nondeterministic replay")
            if a:
                accepted += 1
        need(accepted >= 4, f"insufficient fixtures: {family}: {accepted}")
        print(compact({"family": family, "valid": accepted, "attempted": 48}), flush=True)


def generate(indexes, out, budget, max_attempts):
    import numpy as np
    from audit_checked_v2_diversity import disposition, prior_keys, restore_family
    from dedup import window_keys
    from generate_checked_v2 import FAMILIES as OLD_FAMILIES
    from harvest_public_code import tokenizer

    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    source_sha = sha(Path(__file__).read_bytes())
    old_roots, old_hashes, old_windows, prior = prior_keys(indexes, tok)
    v2 = Counter()
    with tempfile.TemporaryDirectory(prefix="aleph-v3-prior-") as td:
        for family in OLD_FAMILIES:
            path, manifest = restore_family(family, Path(td))
            counts = Counter()
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                     dtype=np.uint32)
                    need(len(ids) == row["frozen_tokenizer_positions"], "v2 token mismatch")
                    need(sha(row["text"]) == row["source_sha256"], "v2 source digest mismatch")
                    need(row["root"] not in old_roots, "v2 repeated root")
                    old_roots.add(row["root"])
                    old_hashes.add(sha(ids.tobytes()))
                    old_windows.update(int(x) for x in window_keys(ids))
                    counts["rows"] += 1
                    counts["positions"] += len(ids)
            need(counts["rows"] == manifest["unique_roots"], "v2 row count")
            need(counts["positions"] == manifest["counts"]["positions"], "v2 token count")
            v2.update(counts)
    need(v2["rows"] == 63098 and v2["positions"] == 15997276, "incomplete v2 corpus")
    v3 = Counter()
    v3dir = HERE / "checked-v3-payload"
    summary = json.loads((v3dir / "SUMMARY.json").read_text())
    need(summary["candidate_positions"] == 11997411 and summary["unique_roots"] == 47658,
         "unexpected checked-v3 baseline")
    for report in summary["families"]:
        path = v3dir / report["family"] / "rows.jsonl.gz"
        need(path.stat().st_size == report["compressed_bytes"]
             and sha(path.read_bytes()) == report["compressed_sha256"], "v3 compressed digest mismatch")
        counts = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                 dtype=np.uint32)
                need(len(ids) == row["frozen_tokenizer_positions"]
                     and sha(row["text"]) == row["source_sha256"], "v3 text/count mismatch")
                need(row["root"] not in old_roots, "v3 repeated root")
                old_roots.add(row["root"])
                old_hashes.add(sha(ids.tobytes()))
                old_windows.update(int(x) for x in window_keys(ids))
                counts["rows"] += 1
                counts["positions"] += len(ids)
        need(counts["rows"] == report["counts"]["selected_rows"]
             and counts["positions"] == report["counts"]["selected_positions"], "v3 accounting mismatch")
        v3.update(counts)
    need(v3["rows"] == 47658 and v3["positions"] == 11997411, "incomplete v3 corpus")
    roots, hashes, windows = set(), set(), set()
    total, reports = Counter(), []
    for j, (family, (lane, _)) in enumerate(FAMILIES.items()):
        dest = out / family
        dest.mkdir()
        path = dest / "rows.jsonl.gz"
        counts, levels = Counter(), Counter()
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            for i in range(max_attempts):
                if counts["selected_positions"] >= budget-512:
                    break
                counts["attempts"] += 1
                seed = SEED+j*10_000_000+i
                item = instance(family, seed)
                if item is None:
                    counts["difficulty_or_unsolved_hold"] += 1
                    continue
                root, text, proof, actual_lane, difficulty = item
                need(lane == actual_lane, "lane mismatch")
                ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                n = len(ids)
                if not 96 <= n <= min(8192, budget-counts["selected_positions"]):
                    counts["length_or_budget_hold"] += 1
                    continue
                row = {
                    "root": root, "canonical_root": root, "doc_id": root, "family": family,
                    "lane": lane, "parent_lane": "open_reasoning", "objective": "next_token",
                    "view": "verified_game_trajectory",
                    "verification": "native_engine_and_integer_oracle", "source_repo": "MoralityLabAI/DataGoblin",
                    "source_uri": "generated:"+NAMESPACE, "source_revision": source_sha,
                    "source_path": f"{family}/{i}", "source_sha256": sha(text),
                    "verification_receipt_sha256": proof, "generator_seed": seed,
                    "generator_namespace": NAMESPACE, "engine_commit": ENGINE_COMMIT,
                    "rights": "original_generated_synthetic",
                    "rights_status": "pending_intake_review", "custody": "candidate",
                    "train_designated": True, "text": text, "frozen_tokenizer_positions": n,
                }
                why, key, keys = disposition(row, ids, old_roots, old_hashes, old_windows,
                                             roots, hashes, windows)
                counts[why+"_rows"] += 1
                counts[why+"_positions"] += n
                if why != "selected":
                    continue
                roots.add(root)
                hashes.add(key)
                windows.update(keys)
                levels[difficulty] += 1
                f.write((compact(row)+"\n").encode())
        # Check the exact persisted rows, seed identities, token counts and answers again.
        checked = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                seed = row["generator_seed"]
                a = instance(family, seed)
                need(a is not None and a[:4] == (row["root"], row["text"],
                     row["verification_receipt_sha256"], lane), "regeneration mismatch")
                need(row["source_sha256"] == sha(row["text"]), "digest mismatch")
                need(row["custody"] == "candidate", "custody violation")
                n = len(tok.encode(row["text"], add_special_tokens=False).ids)
                need(n == row["frozen_tokenizer_positions"], "token count mismatch")
                checked["positions"] += n
                checked["rows"] += 1
        need(checked["positions"] == counts["selected_positions"]
             and checked["rows"] == counts["selected_rows"], "persisted count mismatch")
        need(path.stat().st_size <= 20*1024*1024, "compressed shard exceeds safe Git size")
        report = {"family": family, "lane": lane, "counts": dict(counts),
                  "difficulty_rows": dict(levels), "compressed_sha256": sha(path.read_bytes()),
                  "compressed_bytes": path.stat().st_size, "full_regeneration_verified": True}
        (dest / "receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        reports.append(report)
        total[lane] += checked["positions"]
        print(compact(report), flush=True)
    result = {"schema": "aleph.storyworld-v4.screened.v1", "namespace": NAMESPACE,
              "generator_sha256": source_sha, "tokenizer_sha256": TOKENIZER_SHA,
              "budget_per_family": budget, "max_attempts_per_family": max_attempts,
              "prior_v1": prior, "prior_v2_all_original_rows": dict(v2),
              "prior_v3": dict(v3), "engine_commit": ENGINE_COMMIT, "engine_blobs": ENGINE_BLOBS,
              "prior_overlap_threshold": .20, "cross_overlap_threshold": .50,
              "families": reports, "positions_by_lane": dict(total),
              "candidate_positions": sum(total.values()), "unique_roots": len(roots),
              "admitted_positions": 0, "training_ready": False,
              "boundary": "Candidate-only original diplomacy worlds; replay checks the declared state projection, "
                          "not general policy optimality or all native engine fields. Private history/eval pending."}
    (out / "SUMMARY.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--positions", type=int, default=3_000_000)
    p.add_argument("--max-attempts", type=int, default=30_000)
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        if a.indexes is None or a.out is None or not 10_000 <= a.positions <= 3_000_000:
            p.error("--indexes, --out, and positions between 10K and 3M required")
        generate(a.indexes, a.out, a.positions, a.max_attempts)
