"""Replay bounded Dory/DataGoblin gym archives without running a model."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from Agonist import agn02
from datagoblin.training_gym import collatz_corpus, collatz_verifier, molt_goblin, rlt_revision
from datagoblin.training_gym.rlt_gym import tasks as rlt_tasks

PREFIXES = ("datagoblin_gym", "dg_gym_round2")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _index(rows, key):
    result = {key(row): row for row in rows}
    _require(len(result) == len(rows), "Duplicate archive record")
    return result


def _same(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _parse(reply, *, object_only):
    cleaned = re.sub(r"\A\s*```(?:json)?\s*|\s*```\s*\Z", "", reply.strip(), flags=re.I)
    try:
        candidate = json.loads(cleaned)
    except ValueError:
        return None
    return None if object_only and not isinstance(candidate, dict) else candidate


def _collatz_answer(world):
    cert = collatz_corpus.make_certificate(world["d"], world["n"], max_edges=24)
    collatz_verifier.verify_certificate(cert, max_edges=24)
    return {
        "states": cert["odd_states"],
        "halvings": [edge["halvings"] for edge in cert["edges"]],
        "triples": [edge["triple"] for edge in cert["edges"]],
        "cycle_start": cert["cycle_start"],
        "minimum": cert["claim"]["cycle_minimum"],
    }


def _passes(case, candidate, variant=None):
    gym = case["gym"]
    if gym == "RLT rollout gym":
        return rlt_tasks.verify(case["verifier_input"], candidate)["passed"]
    if gym == "COL-DG-01":
        return _same(candidate, _collatz_answer(case["public_world"]))
    world = case["world"]
    if gym == "AGN-02":
        before, after, check = agn02.exact_actions(world)
        expected = {"action": before} if variant is None else {"action": after, "check": check}
    elif gym == "MOLT-GOBLIN-01":
        expected = molt_goblin.verify(world)
    elif gym == "RLT rule revision":
        links = dict(world["links"])
        if variant is not None:
            patch = variant["task"]["patch"]
            links[patch["source"]] = patch["destination"]
        path = [rlt_revision.follow(links, world["start"], count) for count in range(world["steps"] + 1)]
        expected = {"path": path, "end": path[-1]}
    else:
        raise ValueError(f"Unknown gym {gym}")
    return _same(candidate, expected)


def _check_turn(archive, case, variant, turn, native, *, first_round):
    request_key, reply_key = ("request_id", "reply") if first_round else ("request", "response_text")
    request = turn[request_key]
    raw = native[turn["trace_id"]]
    contract = json.loads(archive.read(f"audit/requests/{request}.json"))
    _require(raw["phase"] == request and raw["messages"] == contract["messages"], f"Request mismatch for {request}")
    _require(raw["text"] == turn[reply_key], f"Reply mismatch for {request}")
    candidate = _parse(raw["text"], object_only=first_round)
    _require(_same(candidate, turn["candidate"]), f"Parsed reply mismatch for {request}")
    _require(turn["passed"] is _passes(case, candidate, variant), f"Verifier result mismatch for {request}")
    return request, raw


def audit(path):
    """Verify trace joins and exact grades for either recorded archive format."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        _require(len(names) == len(set(names)), "Duplicate ZIP member")
        formats = [prefix for prefix in PREFIXES if f"{prefix}_episodes.jsonl" in names]
        _require(len(formats) == 1, "Unrecognized or ambiguous gym archive format")
        prefix = formats[0]
        first_round = prefix == PREFIXES[0]

        def rows(suffix):
            return [json.loads(line) for line in archive.read(f"{prefix}_{suffix}.jsonl").splitlines()]

        cases = _index(json.loads(archive.read("audit/roster.json"))["cases"], lambda row: row["root"])
        native = _index(rows("dory_native"), lambda row: row["id"])
        decisions = _index(rows("decisions"), lambda row: (row["phase"], row["request_id"]))
        candidates = _index(rows("train_candidates"), lambda row: row["source"]["dory_followup_trace_id"])
        episodes = rows("episodes")
        probes = {}
        used_followups = set()
        seen_variants = set()
        counts = Counter()
        for episode in episodes:
            root = episode["root"]
            case = cases[root]
            label = episode.get("variant")
            _require((root, label) not in seen_variants, f"Duplicate bout for {root}")
            seen_variants.add((root, label))
            variant = None if first_round else next(row for row in case["variants"] if row["name"] == label)
            initial, final = episode["initial"], episode["followup"]
            probe, initial_raw = _check_turn(archive, case, None, initial, native, first_round=first_round)
            followup, final_raw = _check_turn(archive, case, variant, final, native, first_round=first_round)
            _require(probe == case["request_id" if first_round else "probe"], f"Probe mismatch for {root}")
            _require(probes.setdefault(root, initial["trace_id"]) == initial["trace_id"], f"Unmatched probe for {root}")
            _require(initial_raw["messages"][-1]["content"] == case["prompt"], f"Public task mismatch for {root}")
            compact = decisions.get(("compact_history", followup))
            challenge_id = compact["supersedes_request"] if compact else followup
            challenge = decisions["choose_challenge", challenge_id]
            closed = decisions["close", followup]
            candidate = candidates[final["trace_id"]]
            _require(variant is None or variant["request"] == challenge_id, f"Variant request mismatch for {root}")
            _require(final["trace_id"] not in used_followups, f"Reused follow-up for {root}")
            used_followups.add(final["trace_id"])
            _require(all(row["root"] == root and row["split"] == "train" and row["gym"] == case["gym"] for row in (
                episode, candidate, decisions["choose_probe", probe], challenge, closed,
            )), f"Root, gym or split mismatch for {root}")
            _require(candidate["training_ready"] is False, f"Unexpected training admission for {root}")
            _require(challenge["prior_trace_id"] == candidate["source"]["dory_initial_trace_id"] == initial["trace_id"],
                     f"Challenge links to the wrong probe for {root}")
            _require(closed["final_trace_id"] == final["trace_id"] and closed["final_passed"] is final["passed"]
                     and closed["outcome"] == episode["outcome"], f"Closure mismatch for {root}")
            target = {"public_rationale": challenge["public_rationale"], "challenge": challenge["challenge"],
                      "decision_type": challenge["intervention"]}
            _require(candidate["target"] == target and target["challenge"] == final_raw["messages"][-1]["content"],
                     f"Public challenge mismatch for {root}")
            counts[episode["outcome"]] += 1

    expected = {(root, label) for root, case in cases.items()
                for label in ([None] if first_round else [row["name"] for row in case["variants"]])}
    _require(seen_variants == expected, "Incomplete roster coverage")
    _require(used_followups == candidates.keys(), "Orphaned training candidate")
    _require(len(probes.values()) == len(set(probes.values())), "A probe was reused across roots")
    _require(set(probes.values()) | used_followups == native.keys(), "Orphaned native receipt")
    return {"roots": len(cases), "bouts": len(episodes), "public_decisions": len(decisions),
            "native_replies": len(native), "candidate_rows": len(candidates), "outcomes": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.archive:
        result = audit(path)
        with path.open("rb") as stream:
            digest = sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        print(json.dumps({"archive": str(path), "sha256": digest.hexdigest(), **result}, sort_keys=True))


if __name__ == "__main__":
    main()
