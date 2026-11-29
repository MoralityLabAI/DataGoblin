"""Fixed research/engineering text roots, bound to the original tokenizer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TEXTS = {
    "fit": [
        "A research experiment compares two recurrent depths. The calibration set selects a policy.",
        "The verifier checks each candidate proof against a fixed specification. A failed step",
        "Let a sequence satisfy a recurrence a(n+1) = a(n) + 2. Starting from a(0) = 1,",
        "The harbor was still when the courier arrived carrying a sealed letter. The guard",
        "A token cache contains a sequence of keys and values. When a draft is rejected,",
        "The control condition uses ordinary gradient descent with the same token budget.",
        "def mean(values):\n    total = sum(values)\n    return",
        '{"name":"alpha","status":"pending"}\n{"name":"beta","status":',
        "A scientist proposes two hypotheses for the observation. The first predicts",
        "For each integer n, define f(n) to be its remainder after division by three.",
        "The player can choose to open a door or retain a key for later use.",
        "The memory budget is fixed at eight slots, so a new entry requires",
    ],
    "cal": [
        "The stopping rule should compare the expected benefit of a further step with its cost.",
        "If the function is differentiable, then a local maximum in the interior satisfies",
        "The following JSON object records the outcome of the experiment: {\"run\":",
        "A robot moves along a narrow bridge. Before the next step, it checks",
        "def count_matches(xs, ys):\n    count = 0\n    for x, y in zip(xs, ys):",
        "A theorem and its proof certificate must be stored with separate identifiers.",
    ],
    "test": [
        "In a blinded trial the assignment is hidden until the evaluation is complete. The investigator",
        "Prove that the sum of the first n odd positive integers equals n squared. Begin with",
        "The scholar in the archive found a second copy of the manuscript. Comparing the pages,",
        "class Cache:\n    def __init__(self):\n        self.items = {}\n    def get(self, key):",
        "Experiment: compare fixed recurrence with adaptive recurrence. Metric: verified decisions per second. Result:",
        "The policy receives a public observation but the true state remains hidden. It must decide",
        "item 1: ready\nitem 2: ready\nitem 3: ready\nitem 4:",
        "The proof assistant rejects a theorem when its assumptions do not imply the conclusion.",
    ],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    digest = hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
    if digest != TOKENIZER_SHA:
        raise ValueError("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(a.tokenizer))
    if tok.get_vocab_size(with_added_tokens=True) != 49152:
        raise ValueError("tokenizer geometry mismatch")
    rows = [{"root": f"fgx5-{split}-{i:02}", "split": split, "ids": tok.encode(t, add_special_tokens=False).ids,
             "tokenizer_sha256": digest, "text_sha256": hashlib.sha256(t.encode()).hexdigest()}
            for split, texts in TEXTS.items() for i, t in enumerate(texts)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True)+"\n")
    print(hashlib.sha256(a.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
