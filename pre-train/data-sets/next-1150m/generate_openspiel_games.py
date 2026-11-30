"""OpenSpiel original native trajectories and exact bounded-horizon adversarial decisions."""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from harvest_public_code import tokenizer
from replay_games_prior import Screen, need, sha, synthetic_prior

VERSION = "1.6"
NAMESPACE = "aleph-openspiel-games-v1-20261130"
SEED = 202611301754
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
GAMES = ("connect_four", "othello", "breakthrough", "hex", "dots_and_boxes",
         "pentago", "mancala", "clobber")
LANE = "games_verified_synthetic"
MAX_PLIES = 160


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


@lru_cache(None)
def game_for(name):
    import pyspiel

    if name not in pyspiel.registered_names():
        return None
    # Use small documented defaults where no explicit board parameters are required.
    g = pyspiel.load_game(name)
    need(g.num_players() == 2, "expected two-player game")
    return g


def legal(s):
    need(not s.is_chance_node() and not s.is_simultaneous_node()
         and s.current_player() in (0, 1), "not a deterministic sequential state")
    actions = sorted(s.legal_actions())
    need(actions and len(actions) == len(set(actions)), "invalid legal action set")
    return actions


def state_at(game, actions):
    state = game.new_initial_state()
    for a in actions:
        need(not state.is_terminal() and a in legal(state), "illegal prefix")
        state.apply_action(a)
    return state


def utility(state, player):
    return float(state.returns()[player]) if state.is_terminal() else 0.0


class SearchLimit(Exception):
    pass


def horizon_values(state, depth, max_nodes=24000):
    """Two search procedures, common engine transitions; zero cutoff is explicit."""
    player = state.current_player()
    visited = 0
    nodes_ab = 0

    def exact(s, d):
        nonlocal visited
        visited += 1
        if visited > max_nodes:
            raise SearchLimit
        if d == 0 or s.is_terminal():
            return utility(s, player)
        xs = [exact(s.child(a), d-1) for a in legal(s)]
        return max(xs) if s.current_player() == player else min(xs)

    def alphabeta(s, d, alpha, beta):
        nonlocal nodes_ab
        nodes_ab += 1
        if nodes_ab > max_nodes:
            raise SearchLimit
        if d == 0 or s.is_terminal():
            return utility(s, player)
        maximize = s.current_player() == player
        val = -float("inf") if maximize else float("inf")
        for a in reversed(legal(s)):
            child = alphabeta(s.child(a), d-1, alpha, beta)
            if maximize:
                val = max(val, child)
                alpha = max(alpha, val)
            else:
                val = min(val, child)
                beta = min(beta, val)
            if alpha >= beta:
                break
        return val

    actions = legal(state)
    first = [exact(state.child(a), depth-1) for a in actions]
    other = [alphabeta(state.child(a), depth-1, -float("inf"), float("inf")) for a in actions]
    need(first == other, "independent bounded search disagreement")
    return actions, first, visited, nodes_ab


def sample_trajectory(game, rng):
    s = game.new_initial_state()
    actions, history = [], []
    strategy = rng.randrange(3)
    while not s.is_terminal() and len(actions) < MAX_PLIES:
        options = legal(s)
        p = s.current_player()
        chosen = rng.choice(options)
        if strategy and len(options) <= 25 and rng.random() < (0.5 if strategy == 2 else 0.2):
            wins = [a for a in options if (c := s.child(a)).is_terminal() and utility(c, p) > 0]
            if wins:
                chosen = rng.choice(wins)
        history.append(s.clone())
        actions.append(chosen)
        s.apply_action(chosen)
    return actions, history, s


def instance(name, seed):
    rng = random.Random(seed)
    game = game_for(name)
    if game is None:
        return None
    actions, history, end = sample_trajectory(game, rng)
    if len(actions) < 10:
        return None
    # Prefer genuine tactical decisions near the end of completed games.
    decision = end.is_terminal() and rng.random() < .65
    start = rng.randint(max(3, len(actions)-10), max(3, len(actions)-3)) if decision \
        else rng.randint(3, max(3, len(actions)-6))
    s = history[start]
    prefix = actions[:start]
    recovered = state_at(game, prefix)
    need(str(recovered) == str(s) and recovered.current_player() == s.current_player(),
         "native prefix replay mismatch")
    restored = game.deserialize_state(s.serialize())
    need(str(restored) == str(s) and legal(restored) == legal(s), "native serialization mismatch")
    state_id = sha(compact({"game": name, "board": str(s), "player": s.current_player(),
                            "legal": legal(s)}))
    root = "openspiel-v1:"+name+":"+state_id
    inst = {"game": name, "starting_board": str(s), "prefix_action_ids": prefix,
            "current_player": s.current_player()}
    if decision and len(legal(s)) <= 28:
        depth = rng.choice((2, 3, 4))
        try:
            acts, vals, nodes, ab = horizon_values(s, depth)
        except SearchLimit:
            vals = []
        if vals and len(set(vals)) > 1:
            labels = [s.action_to_string(s.current_player(), a) for a in acts]
            inst.update({"horizon": depth, "legal_actions": [{"id": a, "move": m}
                         for a,m in zip(acts, labels, strict=True)]})
            best = max(vals)
            answer = {"action_values": vals, "best_action_ids": [a for a,v in zip(acts, vals, strict=True)
                       if v == best], "best_value": best}
            task = ("Using the specified OpenSpiel game rules, compute exact minimax values "
                    "for the listed legal actions within the stated ply horizon. The starting "
                    "player maximizes its terminal return; the other minimizes it. Every "
                    "nonterminal cutoff has value zero. Include all tied best action IDs.")
            check = f"Exhaustive recursion visited {nodes} nodes; alpha-beta checked {ab} nodes."
            text = task+"\nInstance: "+compact(inst)+"\nCheck: "+check+"\nAnswer: "+compact(answer)
            proof = sha(compact({"instance": inst, "answer": answer, "runtime": VERSION}))
            return root, text, proof, "bounded_minimax", str(depth)
    # Replay a bounded segment from the same underlying game root.
    count = min(rng.randint(6, 18), len(actions)-start)
    if count < 6:
        return None
    line = actions[start:start+count]
    replay = s.clone()
    moves, checkpoints = [], []
    for j, a in enumerate(line):
        need(not replay.is_terminal() and a in legal(replay), "invalid sampled continuation")
        p = replay.current_player()
        moves.append({"player": p, "id": a, "move": replay.action_to_string(p, a)})
        replay.apply_action(a)
        if j == count-1 or j == (count//2)-1:
            checkpoints.append({"ply": j+1, "board": str(replay),
                                "terminal": replay.is_terminal()})
    independent = state_at(game, [*prefix, *line])
    need(str(independent) == str(replay) and independent.is_terminal() == replay.is_terminal()
         and independent.returns() == replay.returns(), "full trajectory replay mismatch")
    inst["continuation"] = moves
    answer = {"checkpoints": checkpoints, "terminal": replay.is_terminal(),
              "terminal_returns": replay.returns() if replay.is_terminal() else None,
              "next_legal_action_ids": [] if replay.is_terminal() else legal(replay)}
    task = ("Replay the listed continuation in the specified OpenSpiel game. Return the board "
            "at the midpoint and final ply, whether the last state is terminal, its returns "
            "if terminal, and legal action IDs otherwise.")
    text = task+"\nInstance: "+compact(inst)+"\nAnswer: "+compact(answer)
    proof = sha(compact({"instance": inst, "answer": answer, "runtime": VERSION}))
    return root, text, proof, "native_legal_replay", str(count)


def self_test():
    need(version("open-spiel") == VERSION, "runtime version mismatch")
    for name in GAMES:
        if game_for(name) is None:
            print(compact({"game": name, "status": "unregistered_hold"}), flush=True)
            continue
        counts = Counter()
        for i in range(12):
            a = instance(name, SEED+i)
            need(a == instance(name, SEED+i), "nondeterministic game replay")
            counts[a[3] if a else "held"] += 1
        print(compact({"game": name, "smoke": dict(counts)}), flush=True)


def generate(indexes, out, budget, max_attempts):
    need(version("open-spiel") == VERSION, "runtime version mismatch")
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    prior = synthetic_prior(indexes, tok)
    screen = Screen(prior)
    source_sha = sha(Path(__file__).read_bytes())
    totals, reports = Counter(), []
    for j, name in enumerate(GAMES):
        counts, modes = Counter(), Counter()
        if game_for(name) is None:
            reports.append({"game": name, "status": "unregistered_hold"})
            continue
        dest = out/name
        dest.mkdir()
        path = dest/"rows.jsonl.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            for i in range(max_attempts):
                if counts["selected_positions"] >= budget-512:
                    break
                counts["attempts"] += 1
                seed = SEED+j*10_000_000+i
                a = instance(name, seed)
                if a is None:
                    counts["short_or_unsolved_hold"] += 1
                    continue
                root, text, proof, mode, difficulty = a
                ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                n = len(ids)
                if not 96 <= n <= min(8192, budget-counts["selected_positions"]):
                    counts["length_hold"] += 1
                    continue
                # One view per canonical position; retain measured decision vs replay mix.
                reason = screen.evaluate(root, ids)
                counts[reason+"_rows"] += 1
                counts[reason+"_positions"] += n
                if reason != "selected":
                    continue
                modes[mode+"_positions"] += n
                modes[mode+"_rows"] += 1
                row = {"root": root, "canonical_root": root, "doc_id": root, "family": name,
                       "lane": LANE, "parent_lane": "open_reasoning", "objective": "next_token",
                       "view": mode, "verification": mode, "source_repo": "MoralityLabAI/DataGoblin",
                       "source_uri": "generated:"+NAMESPACE, "source_revision": source_sha,
                       "source_path": f"{name}/{i}", "source_sha256": sha(text),
                       "verification_receipt_sha256": proof, "runtime": "open-spiel=="+VERSION,
                       "generator_seed": seed, "generator_namespace": NAMESPACE, "difficulty": difficulty,
                       "rights": "original_generated_synthetic", "rights_status": "pending_intake_review",
                       "custody": "candidate", "train_designated": True, "text": text,
                       "frozen_tokenizer_positions": n}
                f.write((compact(row)+"\n").encode())
        checked = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                a = instance(name, row["generator_seed"])
                need(a is not None and a[:4] == (row["root"], row["text"],
                     row["verification_receipt_sha256"], row["verification"]), "regeneration mismatch")
                n = len(tok.encode(row["text"], add_special_tokens=False).ids)
                need(n == row["frozen_tokenizer_positions"], "token count mismatch")
                checked["positions"] += n
                checked["rows"] += 1
        need(checked["positions"] == counts["selected_positions"]
             and checked["rows"] == counts["selected_rows"], "payload count mismatch")
        need(path.stat().st_size < 20*1024*1024, "oversized payload")
        r = {"game": name, "status": "candidate_only", "counts": dict(counts),
             "mode_counts": dict(modes), "compressed_sha256": sha(path.read_bytes()),
             "compressed_bytes": path.stat().st_size, "full_regeneration_verified": True}
        reports.append(r)
        totals.update(checked)
        (dest/"receipt.json").write_text(json.dumps(r, indent=2, sort_keys=True)+"\n")
        print(compact(r), flush=True)
    result = {"schema": "aleph.openspiel-games.v1", "namespace": NAMESPACE,
              "runtime": "open-spiel=="+VERSION, "generator_sha256": source_sha,
              "tokenizer_sha256": TOKENIZER_SHA, "prior_synthetic": prior[3],
              "budget_per_game": budget, "counts": dict(totals), "games": reports,
              "admitted_positions": 0, "training_ready": False,
              "boundary": "Native legality and replay; minimax is exact for a specified finite "
              "horizon and zero cutoff only. Shared native game rules, no full-game optimality."}
    (out/"SUMMARY.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--positions", type=int, default=3_000_000)
    p.add_argument("--max-attempts", type=int, default=15000)
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        need(a.indexes is not None and a.out is not None and 10000 <= a.positions <= 3000000,
             "invalid workload")
        generate(a.indexes, a.out, a.positions, a.max_attempts)
