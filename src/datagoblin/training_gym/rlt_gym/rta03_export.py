"""Train-only RTA-03 exports with independently replayed action labels."""
from __future__ import annotations

import gzip
import io
import json
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from random import Random
from typing import TextIO

from datagoblin.hashing import sha256_file, sha256_json

from .rta03 import (
    ABSTAIN,
    CLAIM_0,
    CLAIM_1,
    DEN,
    OPERATORS,
    PAY,
    certified_stop,
    factor_valid,
    generate,
    options,
    pair_scores,
    purchase,
)
from .rta03_verify import public_packet, sampled_targets, verified_actions

TERMINAL = (ABSTAIN, CLAIM_0, CLAIM_1)


def emit(stream: TextIO, packet: dict) -> int:
    text = json.dumps(packet, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    stream.write(text)
    return len(text.encode())


def pack_messages(packet: dict, expert: dict) -> list[dict]:
    return [
        {"role": "user", "content": json.dumps(packet, separators=(",", ":"), sort_keys=True)},
        {"role": "assistant", "content": json.dumps(expert, separators=(",", ":"), sort_keys=True)},
    ]


def gzip_writer(stack: ExitStack, path: Path) -> TextIO:
    raw = stack.enter_context(path.open("xb"))
    zipped = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3))
    return stack.enter_context(io.TextIOWrapper(zipped, encoding="utf-8"))


def decisions(target: int) -> Iterable[tuple]:
    emitted: set[str] = set()
    count = 0
    for index in range(target):
        model, root, _ = generate("train", index, namespace="verified-export")
        frontier = [root]
        while frontier:
            state = frontier.pop()
            packet = public_packet(model, state)
            state_id = sha256_json(packet)
            if state_id in emitted:
                continue
            available = options(model, state)
            if not available:
                continue
            emitted.add(state_id)
            yield index, model, state, packet, state_id
            count += 1
            if count >= target:
                return
            if len(state.history) < 2:
                for i in available:
                    for y in (0, 1):
                        child = purchase(model, state, i, y)
                        if sum(child.weights):
                            frontier.append(child)


def export(out: Path, target: int) -> dict:
    if target < 1:
        raise ValueError("the target must be positive")
    out.mkdir(parents=True, exist_ok=False)
    names = ("states", "values", "sft", "preferences", "observations", "repairs")
    paths = {name: out / f"{name}.jsonl.gz" for name in names}
    counts = dict.fromkeys(names, 0)
    byte_tokens = dict.fromkeys(names, 0)
    roots = set()
    rng = Random("rta03-verified-train-targets")
    with ExitStack() as stack:
        writers = {name: gzip_writer(stack, path) for name, path in paths.items()}

        def write(name: str, record: dict) -> None:
            counts[name] += 1
            byte_tokens[name] += emit(writers[name], record)

        for index, model, state, packet, state_id in decisions(target):
            roots.add(index)
            scores, receipt = verified_actions(model, state)
            scale = receipt["denominator"]
            best = max(scores, key=scores.__getitem__)
            cert = certified_stop(model, state)
            valid = factor_valid(model, state)
            stop = max(scores[a] for a in TERMINAL)
            shallow = max(pair_scores(model, state).values()) / (sum(state.weights) * DEN**2 * PAY)
            deeper_gain = scores[best] / scale - shallow
            evidence_gain = (scores[best] - stop) / scale
            deepen = deeper_gain > (OPERATORS["full"].charge - OPERATORS["pair"].charge) / 1000
            allocation = "stop" if best in TERMINAL else ("deepen" if deepen else "continue")
            expert = {
                "action": best, "allocation": allocation,
                "certificate": "signature_upper_bound" if cert else "verified_bounded_search",
                "claim_factorization_valid": valid,
            }
            write("states", {"state_id": state_id, "problem": packet})
            write("sft", {"schema_version": "rta03.sft.v1", "kind": "verified_sft",
                          "split": "train", "state_id": state_id, "messages": pack_messages(packet, expert),
                          "verification": receipt})
            for action, realized, outcome in sampled_targets(model, state, scores, rng):
                write("values", {"state_id": state_id, "action": action, "expected_numerator": scores[action],
                                 "denominator": scale, "expected_gain": (scores[action] - stop) / scale,
                                 "expected_deeper_gain": deeper_gain, "expected_evidence_gain": evidence_gain,
                                 "realized_return": realized, "outcome": outcome, "verification": receipt})
                if scores[best] > scores[action]:
                    write("preferences", {"kind": "verified_preference", "split": "train", "state_id": state_id,
                                          "chosen": best, "rejected": action, "verification": receipt,
                                          "margin": (scores[best] - scores[action]) / scale})
            for i in options(model, state):
                e = model.experiments[i]
                outcomes = []
                for y in (0, 1):
                    after = purchase(model, state, i, y)
                    mass = sum(after.weights)
                    positive = sum(w for w, r in zip(after.weights, model.rows, strict=True) if r.claim)
                    outcomes.append({"outcome": y, "probability": mass / (DEN * sum(state.weights)),
                                     "posterior_claim_1": positive / mass if mass else None})
                write("observations", {"state_id": state_id, "action": e.name, "outcomes": outcomes})
            if not valid:
                write("repairs", {"state_id": state_id, "failed_operator": "factor",
                                  "violated_condition": "claim does not determine remaining likelihoods",
                                  "replacement": "augmented", "action": best, "verification": receipt})
    manifest = {
        "schema_version": "rta03.distillation.v1", "source": "synthetic", "split": "train",
        "record_unit": "independently replayed state-action value in values; streams can share decision states",
        "states": counts["states"], "root_count": len(roots), "target_states": target,
        "tokenizer": "UTF-8 byte identity over serialized JSONL", "streams": {
            name: {"file": path.name, "sha256": sha256_file(path), "rows": counts[name],
                   "byte_tokens": byte_tokens[name], "compressed_bytes": path.stat().st_size}
            for name, path in paths.items()
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
