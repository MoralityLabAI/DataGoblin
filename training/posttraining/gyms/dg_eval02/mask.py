"""Operator-only presentation and sealing. The audit key stays with the operator."""

import argparse
import secrets
from pathlib import Path

from sources import checked, load, save

from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.reader import ARMS, NOTES, PANEL, SIZE, target


def schedule():
    rng = secrets.SystemRandom()
    others = list(NOTES[:-1]) * (SIZE // 6)
    rng.shuffle(others)
    a = [[i, k, rng.choice([False, True])] for i, c in enumerate(others) for k in ("plain", c)]
    b = [[i, k, not r] for i, k, r in a]
    rng.shuffle(a)
    rng.shuffle(b)
    return [a, b]


def answers(private):
    return {arm: {k: load(private / f"{arm}-{k}.json") for k in NOTES} for arm in ARMS}


def present(panel, data, order):
    out = []
    for i, k, rev in order:
        target_names = target(panel["rows"][i], k, panel["plain_supported"][i])
        pair = [data[a][k][i]["text"] for a in ARMS[1:]]
        out.append({"acceptable": target_names, "responses": pair[::-1] if rev else pair})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("step", choices=["schedule", "present", "seal"])
    args = parser.parse_args()
    d = args.private
    panel = load(checked(d / "panel.json", PANEL))
    if args.step == "schedule":
        key = schedule()
        save(d / "key.json", key)
        print(sha(key))
        return
    key = load(d / "key.json")
    data = answers(d)
    digest = sha(data)
    if args.step == "present":
        save(d / "locked.json", dict(key=sha(key), answers=digest))
        for j, order in enumerate(key):
            save(d / f"round{j}.json", present(panel, data, order))
        return
    check(load(d / "locked.json") == dict(key=sha(key), answers=digest), "changed after masking")
    audit = []
    for j, order in enumerate(key):
        labels = (d / f"votes{j}.txt").read_text(encoding="utf8").split()
        check(load(d / f"round{j}.json") == present(panel, data, order), "stale presentation")
        audit.append(
            [
                dict(index=i, condition=k, reverse=rev, votes=vote)
                for (i, k, rev), vote in zip(order, labels, strict=True)
            ]
        )
    save(d / "trial.json", dict(answers=data, audit=audit))


if __name__ == "__main__":
    main()
