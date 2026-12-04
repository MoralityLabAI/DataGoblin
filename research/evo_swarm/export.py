"""Replay EVO-SWARM group trajectories into train-only LoopedTransformers frames."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory():
    return {1000000 + 2000 * size_id + 1000 * int(shift) + i: (size, shift)
            for size_id, size in enumerate((32, 128)) for shift in (False, True) for i in range(128)}


def replay(row, weights, expected):
    root = row["root"]
    size, shift = expected[root]
    if (row["split"], row["n"], row["shifted"]) != ("train", size, shift):
        raise ValueError("training root metadata mismatch")
    groups = size // 8
    rng = np.random.default_rng(root)
    roles = rng.integers(0, 2, groups)
    common = rng.random(groups) < (.35 if shift else .20)
    warnings = rng.random(groups) < np.where(common, .82, .15)
    if shift:
        warnings &= rng.random(groups) > .6
    auth = rng.random((groups, 8)) > .10
    faults = (rng.random((groups, 8)) < (.004 if shift else .002)) & roles[:, None].astype(bool)
    priorities = []
    for i, role in enumerate(roles):
        bias, peer, mass = weights[3*role:3*role+3]
        priorities.append(bias + peer * bool(warnings[i]) + mass * int(sum(auth[i])) / 8)
    witnesses = set(sorted(range(groups), key=lambda i: (-priorities[i], i))[:groups//2])
    budget = 50
    transcripts = row["stages"]
    if len(transcripts) != 4 or any(len(stage) != groups for stage in transcripts):
        raise ValueError("incomplete trajectory")
    for i in range(groups):
        cert = int(not common[i]) if i in witnesses else -1
        wanted = cert == 1
        cost = 4*int(roles[i])*int(sum(auth[i])) if wanted else 1000
        affordable = cost <= budget
        acted = wanted and affordable
        mask = sum(1 << j for j in range(8) if auth[i, j])
        executed = mask if acted else 0
        if [stage[i] for stage in transcripts] != [cert, wanted, acted, executed]:
            raise ValueError("trajectory disagrees with independent replay")
        invalid = sum(1 << j for j in range(8) if common[i] or faults[i, j])
        cf_mask = mask if affordable else 0
        alternate = {"release": {"executed": cf_mask, "good": (cf_mask & ~invalid).bit_count(),
                                 "invalid": (cf_mask & invalid).bit_count()},
                     "defer": {"executed": 0, "good": 0, "invalid": 0}}
        observation = dict(fragile=int(roles[i]), warning=int(warnings[i]), certificate=cert,
                           authorized_mask=mask, remaining_thousandths=budget)
        action = "release" if wanted else "defer"
        yield {"instruction": "Using the available witness, request release or defer for this synthetic group.",
               "input": canon(observation), "output": canon({"request": action}),
               "metadata": {"id": f"{root}/{i}", "root": root, "split": "train", "group": i,
                            "family": "evo_swarm_group_witness", "source": "EVO-SWARM",
                            "soundness_type": "synthetic_world_replay", "shifted": shift,
                            "audit_round": {"selected": i in witnesses, "certificate": cert},
                            "realized": alternate[action], "counterfactual_one_step": alternate,
                            "failure": bool(executed & invalid), "teacher_request": action}}
        if acted:
            budget -= cost


def export(source, frozen, destination):
    expected = inventory()
    weights = json.loads(frozen.read_text())["arms"]["cooperative"]
    if len(weights) != 6 or not np.isfinite(weights).all():
        raise ValueError("invalid frozen specialist parameters")
    seen = set()
    totals = Counter()
    votes = np.zeros((2, 2, 3, 2), dtype=int)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        frames = stage / "train.jsonl"
        failures = stage / "failures.jsonl"
        with source.open() as stream, frames.open("w") as train, failures.open("w") as negative:
            for line in stream:
                episode = json.loads(line)
                root = episode["root"]
                if root not in expected or root in seen:
                    raise ValueError("reserved, unrelated or duplicate root")
                seen.add(root)
                for frame in replay(episode, weights, expected):
                    data = canon(frame) + "\n"
                    train.write(data)
                    meta = frame["metadata"]
                    obs = json.loads(frame["input"])
                    action = int(meta["teacher_request"] == "release")
                    votes[obs["fragile"], obs["warning"], obs["certificate"]+1, action] += 1
                    totals["frames"] += 1
                    if meta["failure"]:
                        negative.write(data)
                        totals["realized_failures"] += 1
        if seen != expected.keys():
            raise ValueError("incomplete training root inventory")
        student = stage / "student.json"
        student.write_text(canon({"request_table": (votes[..., 1] > votes[..., 0]).tolist(),
                                  "votes": votes.tolist(), "unseen_default": "defer"}) + "\n")
        receipt = dict(roots=len(seen), **totals, frames_sha256=file_digest(frames),
                       failures_sha256=file_digest(failures), student_sha256=file_digest(student),
                       source_sha256=file_digest(source), frozen_sha256=file_digest(frozen),
                       verifier_sha256=file_digest(Path(__file__)), split="train",
                       counterfactual_horizon="one group from identical pre-request state")
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "frozen", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.frozen, args.destination), indent=2))
