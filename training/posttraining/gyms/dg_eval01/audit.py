"""Create local, randomized double presentations. Do not publish prompts, linkage or votes."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from archive import BASE, FINAL, norm, read, write
from score_dev import rows

from datagoblin.hillclimb.paired import check


def strict(gold, answer):
    return norm(answer).strip(" .,:;\"'") == norm(gold).strip(" .,:;\"'")


def blind(data, answers, out):
    rng = random.SystemRandom()
    cards = []
    for i, (r, pair) in enumerate(zip(data, answers, strict=True)):
        reverse = rng.randrange(2)
        for flip in (reverse, 1 - reverse):
            x, y = pair[flip], pair[1 - flip]
            cards.append(
                (
                    {"question": r["question"], "reference": r["answer"], "left": x["text"], "right": y["text"]},
                    [i, flip, x["ok"], y["ok"]],
                )
            )
    rng.shuffle(cards)
    out.mkdir()
    write(out / "cards.json", [c for c, _ in cards])
    write(out / "linkage.json", [k for _, k in cards])


def tally(out):
    cards = read(out / "cards.json")
    link = read(out / "linkage.json")
    votes = read(out / "votes.json")
    check(len(cards) == len(link) == len(votes) > 0, "incomplete votes")
    by_item = {}
    for card, (i, flip, x, y), vote in zip(cards, link, votes, strict=True):
        check(isinstance(vote, str) and len(vote) == 2 and set(vote) <= set("10?"), "bad vote")
        pair = [card["left"], card["right"]]
        alt = [strict(card["reference"], p) for p in pair]
        aligned = [(t, h, s, v) for t, h, s, v in zip(pair, [x, y], alt, vote, strict=True)]
        key = i, flip
        check(key not in by_item, "duplicate presentation")
        by_item[key] = aligned[::-1] if flip else aligned
    counter = Counter()
    for i in range(len(cards) // 2):
        check((i, 0) in by_item and (i, 1) in by_item, "missing order")
        for left, right in zip(by_item[i, 0], by_item[i, 1], strict=True):
            check(left[:3] == right[:3], "changed swap")
            _, historical, alt, vote = left
            counter["order_disagreements"] += vote != right[3]
            counter["unresolved"] += "?" in (vote, right[3]) or vote != right[3]
            counter["original_vs_exact"] += historical != alt
            counter["original_passes"] += historical
            if vote == right[3] and vote != "?":
                counter["adjudicated_passes"] += vote == "1"
                counter["original_vs_adjudicated"] += historical != (vote == "1")
    return {"pairs": len(cards) // 2, "presentations": len(cards), **counter}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    data = rows(args.root, "wiki")
    answers = [[read(args.folder / f"read-{a}-{BASE}-{i}.json") for a in (BASE, FINAL)] for i in range(len(data))]
    blind(data, answers, args.out)


if __name__ == "__main__":
    main()
