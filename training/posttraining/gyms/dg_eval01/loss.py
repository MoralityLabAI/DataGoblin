"""Exclusive span masks and frozen-predictability test on scored dev positions."""

from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from archive import BASE, read, write
from score_dev import ARMS, SPLITS, rows, verify
from tokenizers import Tokenizer

from datagoblin.hillclimb.paired import check, interval, loss_summary

TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def classify(tok, r):
    spans = []
    # Match each assistant body separately. The builder tokenized bodies independently.
    for bit, values in groupby(zip(r["loss_mask"], r["input_ids"], strict=True), key=lambda p: p[0]):
        if bit == 0:
            continue
        ids = [p[1] for p in values]
        check(ids[-1] == tok.token_to_id("<|im_end|>"), "no assistant stop")
        body = tok.decode(ids[:-1], skip_special_tokens=False)
        enc = tok.encode(body, add_special_tokens=False)
        check(enc.ids == ids[:-1], "loss offsets changed")
        ans = str(r["answer"]).strip()
        matches = [m.span() for m in re.finditer(re.escape(ans), body, re.I) if ans]
        wiki = r["lane"] == "wiki"
        command = [m.span(1) for m in re.finditer(r'"command":\s*"((?:[^"\\]|\\.)*)"', body)]
        template = [m.span() for m in re.finditer(r'</?tool_call>|"(?:name|bash|arguments|command)"|Citations:', body)]
        for lo, hi in enc.offsets:

            def within(ranges, left=lo, right=hi):
                return any(left < b and right > a for a, b in ranges)

            if within(command):
                kind = "query"
            elif within(matches) and (wiki or "<tool_call>" not in body):
                kind = "answer"
            elif within(template) or not re.search(r"\w", body[lo:hi]):
                kind = "format"
            else:
                kind = "other" if wiki else "reasoning"
            spans.append(kind)
        spans.append("termination")
    check(len(spans) == sum(r["loss_mask"][1:]), "mask length")
    return spans


def group(spans, values):
    parts = defaultdict(list)
    for k, v in zip(spans, values, strict=True):
        parts[k].append(v)
    return {k: [len(v), sum(v)] for k, v in parts.items()}


def token_data(root, folder, tok, domain):
    data = rows(root, domain)
    labels = [classify(tok, r) for r in data]
    arms = {}
    for a in ARMS:
        arms[a] = [read(folder / f"{domain}-{a}-{i}.json") for i in range(len(data))]
    return data, labels, arms


def analyze(root, folder, tok, domain):
    data, labels, arms = token_data(root, folder, tok, domain)
    sources = [r.get("page_id", r.get("kaggle_dataset")) for r in data]
    ns = list(map(len, labels))
    result = {}
    for arm, obs in arms.items():
        cells = [group(k, o["nll"]) for k, o in zip(labels, obs, strict=True)]
        result[arm] = row = {"loss": loss_summary(cells), "answer_rows": sum("answer" in v for v in cells)}
        if arm == BASE:
            continue
        total = []
        targeted = []
        easy = []
        proxy = []
        counts = [0, 0, 0]
        for mask, b, c in zip(labels, arms[BASE], obs, strict=True):
            diff = [x - y for x, y in zip(b["nll"], c["nll"], strict=True)]
            total.append(sum(diff))
            for j, out in enumerate((proxy, easy, targeted)):
                subset = []
                for k, x, gain in zip(mask, b["nll"], diff, strict=True):
                    predict = x <= -math.log(0.9)
                    surface = k in ("format", "termination")
                    if (surface, predict, surface and predict)[j]:
                        subset.append(gain)
                counts[j] += len(subset)
                out.append(sum(subset))
        row["gain_per_scored_token"] = interval(total, ns, sources)
        row["gain_shares"] = {
            k: {"tokens": n, "net_share": sum(v) / sum(total) if sum(total) > 0 else None}
            for k, n, v in zip(
                ("format_and_stop", "predictable", "intersection"), counts, (proxy, easy, targeted), strict=True
            )
        }
        row["excess_over_half"] = interval([v - t / 2 for v, t in zip(targeted, total, strict=True)], ns, sources)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dev", "tokenizer", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(verify(a.tokenizer, TOKENIZER)))
    write(a.out, {domain: analyze(a.root, a.dev, tok, domain) for domain in SPLITS})


if __name__ == "__main__":
    main()
