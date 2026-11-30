"""Predeclared independent text roots for FG-X5.10, bound to the native tokenizer.

These are engineering workloads, not capability or pretraining-contamination tests.
Each split has distinct authored roots; no reference continuation enters any prompt.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
# Three entries per split, per family. First is short, second medium, third long.
TEXTS = {
    "research": {
        "fit": [
            "Experiment: compare two recurrent depths. Primary metric:",
            "A control model receives the same training examples and optimizer updates as the experimental model. Describe the measurement protocol.",  # noqa: E501
            "We want to determine whether calibration on recurrent activations transfers to a held-out task family. The proposed intervention is fitted on one root group, the stopping threshold on a second, and a blinded evaluator receives the frozen policy. Record any negative outcomes as well as latency and memory. The experiment plan begins:",  # noqa: E501
        ],
        "cal": [
            "Hypothesis: a shared parameter block improves delayed memory. Test:",
            "An investigator measures the effect of changing a verifier budget while keeping the candidate pool fixed. Which comparison would distinguish the effect?",  # noqa: E501
            "A laboratory has two inference engines with the same model weights but different accumulation orders. Each must be tested on identical prompts with equal output budgets. The engineering group needs an independent check of the resulting token sequences, then a matched performance comparison over several seeds and task families. Proposed audit:",  # noqa: E501
        ],
        "test": [
            "Research note: expected repair utility per unit compute.",
            "The validation loss improved while the independently measured completion rate fell. Propose an experiment to determine whether the two measures disagree systematically.",  # noqa: E501
            "A small model chooses among possible experiments with a fixed monetary budget. Each experiment returns a noisy observation and updates the research state. The baseline chooses by immediate information gain, while an alternative plans over future repair costs. Design a prospective evaluation with disjoint roots and a conservative criterion for preferring the planner. The protocol begins:",  # noqa: E501
        ],
    },
    "lean": {
        "fit": [
            "theorem add_zero_example (n : Nat) : n + 0 = n := by",
            "In Lean, prove that a list remains unchanged when concatenated with the empty list. Explain the induction cases before giving the proof.",  # noqa: E501
            "A proof search engine receives a local context, a theorem statement, and a finite menu of candidate tactics. The verifier checks that every accepted tactic changes the goal in the intended way. A candidate which closes a different goal must be rejected. Outline how a certificate can record the original statement and the actual kernel result.",  # noqa: E501
        ],
        "cal": [
            "theorem zero_add_example (n : Nat) : 0 + n = n := by",
            "For a natural number n, use Lean's existing lemmas to reason about the successor of n and its order relation to n.",  # noqa: E501
            "We have a theorem about a bounded finite set and a proof that invokes a helper lemma. The helper is stored separately with its assumptions. Before accepting the final proof, describe the dependency and axiom checks needed to make the certificate independently replayable in the same Lean version. A proof sketch follows:",  # noqa: E501
        ],
        "test": [
            "theorem mul_one_example (n : Nat) : n * 1 = n := by",
            "Let xs and ys be lists of natural numbers. State a Lean theorem relating the length of their concatenation to the lengths of the original lists.",  # noqa: E501
            "A formal proof pipeline attempts a rewrite that succeeds locally but introduces a side condition. The next tactic can close the side condition only under a hypothesis that may be absent in another root. Explain how to construct a regression pair, check the resulting goals in the kernel, and avoid admitting an unproved statement. Begin with the theorem context:",  # noqa: E501
        ],
    },
    "mathematics": {
        "fit": [
            "Let a(n+1) = a(n) + 3 and a(0) = 2. Then",
            "Suppose a graph is a tree with n vertices. Derive the number of edges using induction and removal of a leaf.",  # noqa: E501
            "Consider a finite deterministic transition system with an observation map. Two states agree at the present observation but produce different observations after repeated applications of the transition. Explain how one could define a quotient preserving all observations through a fixed horizon and when such a quotient supports autonomous dynamics.",  # noqa: E501
        ],
        "cal": [
            "The sum of the first n even positive integers is",
            "Let f be continuous on a closed interval with opposite signs at the two endpoints. Explain which theorem gives a root.",  # noqa: E501
            "Let a linear recurrence evolve by a fixed matrix, and let a measurement be given by a linear functional. Construct an observability matrix using consecutive powers of the transition matrix. Discuss what its rank says about the information needed to predict several future measurements and how the finite horizon differs from invariant closure.",  # noqa: E501
        ],
        "test": [
            "If x+y=12 and x-y=4, then x equals",
            "A directed acyclic graph has costs on its vertices. Describe a dynamic programming recurrence for the maximum weighted path ending at a vertex.",  # noqa: E501
            "Suppose a sequence of nested approximations has a cost that depends on the number of refinements and the probability of an error at each refinement. Define the expected reward for a stopping rule with a fixed horizon. Show how the recurrence changes when the observations affect both the stopping probability and the cost of another observation.",  # noqa: E501
        ],
    },
    "procedural": {
        "fit": [
            "Register A = 2. Add 5, multiply by 3. Result:",
            "Starting with a stack containing 4 and 7, push 2, pop the top, then swap the remaining two entries. Give the final stack.",  # noqa: E501
            "A deterministic interpreter has three registers, a stack of capacity four, and a bounded loop. Begin with registers A=1, B=2, C=0. In each of three rounds add B to A, replace B with its old value plus one, and append A to the stack. After the final round remove the oldest stack entry. Write the final state.",  # noqa: E501
        ],
        "cal": [
            "Start at 9. Subtract 4, double, add 1. Result:",
            "A pointer moves on a ring of seven positions. Begin at position 2, advance by 3, reverse direction, then move by 4.",  # noqa: E501
            "An instruction sequence uses a two-slot memory. Initially slot 0 contains 6 and slot 1 contains 1. Read slot 0 into R, overwrite slot 0 with slot 1, increment R, store R in slot 1, and then perform a swap. Trace the state after every operation and provide a final JSON object.",  # noqa: E501
        ],
        "test": [
            "Compute XOR of 5 and 3, then add 2. Answer:",
            "A queue initially holds the values 3, 8, 2. Remove one value, append 6, rotate the queue left once, then remove the new front.",  # noqa: E501
            "A small register machine has instructions COPY, ADD, SWAP, and JUMPIFZERO. Register X starts at 2, Y at 5, and Z at 0. Copy Y into Z, add X into Z, swap X and Y, then add Z into X. If X is zero jump to the end; otherwise overwrite Y with Z. Trace the executed instructions and give the final registers.",  # noqa: E501
        ],
    },
    "storyworld": {
        "fit": [
            "The courier holds a key. The north gate is locked. Action:",
            "The guard accepts either a silver seal or a signed permit. The courier has a signed permit and an unsigned letter. Choose the legal route.",  # noqa: E501
            "In a fictional town, a traveler must deliver a package before sunset. The bridge requires a toll, the ferry requires a valid ticket, and the long road is free but takes three turns. The traveler has two coins, one ticket, and four turns remaining. A shop can exchange the ticket for a map. Reason about the reachable delivery states before choosing an action.",  # noqa: E501
        ],
        "cal": [
            "The lantern has no fuel. A flask sits beside it. Next action:",
            "A character can open a blue door only after reading the correct note. The note is inside a box which can be opened with a brass key.",  # noqa: E501
            "A research agent explores a fictional archive where a certificate must be returned to its owner. Each room has prerequisites for entry. The clerk can grant access after reviewing a valid receipt, the stairwell is blocked, and the librarian knows a shorter route but charges one action to consult. The agent has three actions and already possesses the receipt. Plan a valid path.",  # noqa: E501
        ],
        "test": [
            "The boat requires a permit. The dock clerk has one. Action:",
            "The traveler has one meal, one coin and two turns. The southern road costs a meal and the northern road costs a coin. The northern road is closed.",  # noqa: E501
            "A village game has two players, each with private objectives and a shared inventory. The first player needs a map to reach the tower, while the second needs a rope to cross a ravine. They can exchange items once. Each knows the other player's public location but not the private objective. Describe a decision policy that preserves the public rules and handles uncertainty about the next move.",  # noqa: E501
        ],
    },
    "prose": {
        "fit": [
            "The train arrived at the station just before dawn.",
            "The old library smelled of paper and rain. A visitor stopped at the desk to ask about a missing volume.",
            "The coastal village had been preparing for the storm since the previous evening. Fishing boats were pulled onto the beach and the shutters of the market were secured. By noon the wind had turned inland, bringing with it the sound of waves striking the harbor wall. An elderly resident sat near the window and watched the street.",  # noqa: E501
        ],
        "cal": [
            "A small light flickered in the empty corridor.",
            "The garden was quiet in the late afternoon. Under a tree, a notebook lay open beside a cup of tea.",
            "The mountain road followed the river through several narrow valleys. Travelers stopped at a stone shelter where the path divided. The shorter track climbed steeply toward the ridge, while the longer path passed through a forest. A guide unfolded a weathered map and pointed out a stream that would be difficult to cross after heavy rain.",  # noqa: E501
        ],
        "test": [
            "The first page of the letter was missing.",
            "At the museum entrance, a group of students gathered around an unfamiliar device. Their teacher asked them to examine its moving parts.",  # noqa: E501
            "The city had changed since the engineer last visited. A railway line now crossed the former industrial district, and the warehouse where the old workshop had stood was surrounded by new apartments. She walked along the street looking for familiar landmarks, then noticed a narrow passage between two buildings that still led to the river.",  # noqa: E501
        ],
    },
    "structured": {
        "fit": [
            'Output JSON: {"id":1,"status":"',
            "item 1: pending\nitem 2: pending\nitem 3: pending\nitem 4:",
            'Record each experiment using a JSON object with fields "id", "seed", "status", and "verified". The first entries are {"id":1,"seed":11,"status":"done","verified":true} and {"id":2,"seed":12,"status":"done","verified":true}. Continue the same record format for the remaining experiments with sequential IDs and seeds.\n{"id":3,',  # noqa: E501
        ],
        "cal": [
            'Return {"decision":"accept","reason":',
            "row 01 | ready | 0\nrow 02 | ready | 0\nrow 03 | ready | 0\nrow 04 |",
            'A test report is a table with columns test_id, elapsed_ms, expected, actual, and pass. Each row represents one independently checked result. The first row is T01, 12, 7, 7, true. The second row is T02, 15, 8, 8, true. Continue with additional rows using the same schema and sequential IDs.\nT03,',  # noqa: E501
        ],
        "test": [
            'Return {"action":"continue","confidence":',
            "task A | verified | true\ntask B | verified | true\ntask C | verified | true\ntask D |",
            'The following records contain a fixed schema: run_id, checkpoint, precision, threads, parity, and elapsed. Use one JSON line per run, increment run_id, and retain the same checkpoint and precision fields. Example: {"run_id":1,"checkpoint":"A","precision":"q4","threads":2,"parity":true,"elapsed":0.4}. Next record: {"run_id":2,',  # noqa: E501
        ],
    },
}
PRESET_ROOTS = {"smoke": 1, "standard": 2, "full": 3}


def make_panel(tokenizer: Path, preset: str):
    sha = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    if sha != TOKENIZER_SHA:
        raise ValueError("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(tokenizer))
    if tok.get_vocab_size(with_added_tokens=True) != 49152:
        raise ValueError("tokenizer geometry mismatch")
    rows = []
    for family, groups in TEXTS.items():
        for split, texts in groups.items():
            for i, prompt in enumerate(texts[:PRESET_ROOTS[preset]]):
                ids = tok.encode(prompt, add_special_tokens=False).ids
                rows.append({"root": f"x510-{family}-{split}-{i}", "family": family, "split": split,
                             "ids": ids, "tokenizer_sha256": sha,
                             "text_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    validate_panel(rows, 49152)
    return rows


def validate_panel(rows, vocab):
    if not rows or len({r["root"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate roots")
    if len({tuple(r["ids"]) for r in rows}) != len(rows):
        raise ValueError("duplicate tokenized roots")
    for row in rows:
        if row["split"] not in ("fit", "cal", "test") or not row["ids"]:
            raise ValueError("invalid split or empty prompt")
        if any(type(t) is not int or not 0 <= t < vocab for t in row["ids"]):
            raise ValueError("invalid token ID")
    if any(sum(r["split"] == s for r in rows) < 2 for s in ("fit", "cal", "test")):
        raise ValueError("insufficient root support")


def panel_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
