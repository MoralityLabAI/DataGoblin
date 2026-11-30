"""FG-X6 confirmation roots, disjoint from the FG-X5.10 held set."""
from __future__ import annotations

import hashlib
from pathlib import Path

from tokenizers import Tokenizer

from .fg_x5_10_panel import TEXTS, TOKENIZER_SHA, validate_panel

CONFIRM = {
    "research": [
        "A matched intervention changes the duration of an iterative solver. Record the control:",
        "An inference benchmark reports higher tokens per second but a different generated sequence. Explain the first checks needed to interpret the result.",  # noqa: E501
        "A team compares a learned stopping rule with a deterministic baseline. The calibration prompts were drawn from a different source than the confirmation prompts. Discuss how to report a paired estimate of saved execution time when some requests take longer and a few fail verification.",  # noqa: E501
    ],
    "lean": [
        "theorem one_mul_example (n : Nat) : 1 * n = n := by",
        "Write a Lean statement for the fact that a natural number is less than its successor, using an explicit binder.",  # noqa: E501
        "A verification harness receives a proof trace with a local variable introduced by induction. Explain how to distinguish an invalid tactic, a timeout and a checked final theorem when preserving the complete record for subsequent independent replay.",  # noqa: E501
    ],
    "mathematics": [
        "Let b(0)=1 and b(n+1)=2*b(n). Find b(5):",
        "Show how to express the number of length-four binary strings having exactly two ones as a binomial coefficient.",  # noqa: E501
        "A finite Markov chain has two transient states and one absorbing state. Derive a recurrence for the expected number of remaining transitions from each transient state and state the condition under which those expectations are finite.",  # noqa: E501
    ],
    "procedural": [
        "Register B holds 7. Add 3 and divide by 2. Result:",
        "Begin with slots [4, 1, 8]. Swap the first and third slots, add 2 to the middle slot, then clear the last slot.",  # noqa: E501
        "A machine receives the instructions LOAD A 3, LOAD B 5, ADD A B, STORE C A, INC B, SWAP A C, and ADD C B. Track the registers after each instruction. At the end return their values using a fixed JSON schema.",  # noqa: E501
    ],
    "storyworld": [
        "The archive closes in two turns. The clerk has the pass. Action:",
        "A traveler has a map and one coin. The bridge costs two coins, but a guide will trade directions for the map. Choose a feasible next move.",  # noqa: E501
        "In a cooperative game, a courier and a navigator share a single ferry ticket. The navigator must inspect the dock before the courier can cross. Each inspection takes a turn and the deadline is four turns away. List a legal sequence of actions and indicate which information is still missing.",  # noqa: E501
    ],
    "prose": [
        "The rain stopped just as the doors opened.",
        "The workshop was colder than usual. A mechanic placed the unfinished instrument on the bench and examined a small crack.",  # noqa: E501
        "An afternoon ferry reached the island after an unexpectedly long crossing. The passengers stepped onto a wooden pier where a narrow road led toward the village. A group of children watched from the hillside as the crew began unloading boxes, and the driver waited beside a small truck.",  # noqa: E501
    ],
    "structured": [
        'Record: {"step":1,"verified":',
        "entry 001 | open | 7\nentry 002 | open | 7\nentry 003 | open | 7\nentry 004 |",
        'Generate successive JSON records with fields "index", "family", and "status". The first record is {"index":1,"family":"proof","status":"ready"}, the second is {"index":2,"family":"proof","status":"ready"}. Continue the sequence using the same family and status.\n{"index":3,',  # noqa: E501
    ],
}
COUNTS = {"smoke": 1, "standard": 2, "full": 3}


def make_confirmation(tokenizer: Path, preset: str):
    sha = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    if sha != TOKENIZER_SHA:
        raise ValueError("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(tokenizer))
    if tok.get_vocab_size(with_added_tokens=True) != 49152:
        raise ValueError("tokenizer geometry mismatch")
    rows = []
    old_test = {tuple(tok.encode(t, add_special_tokens=False).ids)
                for groups in TEXTS.values() for t in groups["test"]}
    for family, groups in TEXTS.items():
        # Reuse the already disclosed fit and calibration roots, never old test roots.
        for split in ("fit", "cal", "test"):
            prompts = CONFIRM[family] if split == "test" else groups[split]
            # More teacher data even for smoke, but bound held operation size.
            count = COUNTS[preset] if split == "test" else max(2, COUNTS[preset])
            for i, prompt in enumerate(prompts[:count]):
                ids = tok.encode(prompt, add_special_tokens=False).ids
                if tuple(ids) in old_test:
                    raise ValueError("old held-root reuse")
                rows.append({"root": f"x6-{family}-{split}-{i}", "family": family, "split": split,
                             "ids": ids, "tokenizer_sha256": sha,
                             "text_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    validate_panel(rows, 49152)
    return rows
