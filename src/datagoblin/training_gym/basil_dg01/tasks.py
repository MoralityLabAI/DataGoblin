"""Fresh procedural roots, public teacher requests and independent exact checks.

All seeds in this module describe exposed development populations. No sealed
confirmation population is generated. Teacher requests never contain labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any

FAMILIES = ("modular", "arithmetic", "pointer", "bitwise", "graph", "recurrence")
VERSION = "basil-dg01-tasks-v1"
ANSWER_FORMAT = re.compile(r"(?:The answer is\s+)?(-?(?:0|[1-9][0-9]*))\s*\.?", re.ASCII)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("JSONL rows must be objects")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


def root_id(family: str, spec: dict[str, Any]) -> str:
    """Group equivalent commutative operands and undirected edge orderings."""
    normalized = dict(spec)
    if family == "modular":
        normalized["a"], normalized["b"] = sorted((spec["a"], spec["b"]))
    if family == "graph":
        normalized["edges"] = sorted(sorted(edge) for edge in spec["edges"])
        normalized["start"], normalized["target"] = sorted((spec["start"], spec["target"]))
    return digest({"family": family, "spec": normalized})


def solve(family: str, spec: dict[str, Any]) -> int:
    """Exact task oracle, independent of all generated text and model outputs."""
    if family == "modular":
        return (spec["a"] * spec["b"]) % spec["modulus"]
    if family == "arithmetic":
        state = spec["start"]
        for operation, operand in spec["operations"]:
            if operation == "add":
                state += operand
            elif operation == "subtract":
                state -= operand
            else:
                raise ValueError("unknown arithmetic operation")
        return state
    if family == "pointer":
        state = spec["start"]
        for _ in range(spec["steps"]):
            state = spec["mapping"][state]
        return state
    if family == "bitwise":
        state = spec["start"]
        for operation, operand in spec["operations"]:
            if operation == "XOR":
                state ^= operand
            elif operation == "AND":
                state &= operand
            elif operation == "OR":
                state |= operand
            else:
                raise ValueError("unknown bit operation")
        return state
    if family == "graph":
        adjacency: dict[int, list[int]] = {i: [] for i in range(spec["nodes"])}
        for left, right in spec["edges"]:
            adjacency[left].append(right)
            adjacency[right].append(left)
        queue = deque([(spec["start"], 0)])
        visited = {spec["start"]}
        while queue:
            node, distance = queue.popleft()
            if node == spec["target"]:
                return distance
            for other in adjacency[node]:
                if other not in visited:
                    visited.add(other)
                    queue.append((other, distance + 1))
        return 99
    if family == "recurrence":
        state = spec["start"]
        for _ in range(spec["steps"]):
            state = (spec["a"] * state + spec["b"]) % spec["modulus"]
        return state
    raise ValueError(f"unknown task family: {family}")


def parse_answer(text: str) -> int | None:
    """Require a whole integer answer; never search for a correct substring."""
    if not isinstance(text, str) or len(text) > 160:
        return None
    match = ANSWER_FORMAT.fullmatch(text.strip())
    return int(match.group(1)) if match else None


def verify_answer(family: str, spec: dict[str, Any], text: str) -> bool:
    value = parse_answer(text)
    return value is not None and value == solve(family, spec)


def _make(rng: random.Random, family: str, *, extrapolate: bool) -> tuple[dict[str, Any], str, int]:
    depth = rng.randint(6, 8) if extrapolate else rng.randint(2, 4)
    if family == "modular":
        lower, upper = (31, 99) if extrapolate else (3, 29)
        a, b = sorted((rng.randint(lower, upper), rng.randint(lower, upper)))
        modulus = rng.choice((7, 11, 13, 17, 19))
        spec = {"a": a, "b": b, "modulus": modulus}
        prompt = f"What is the remainder when {a} times {b} is divided by {modulus}?"
        depth = 2
    elif family == "arithmetic":
        start = rng.randint(30, 60)
        operations = [[rng.choice(("add", "subtract")), rng.randint(1, 9)] for _ in range(depth)]
        spec = {"start": start, "operations": operations}
        actions = ". Then ".join(f"{op} {arg}" for op, arg in operations)
        prompt = f"Start at {start}. {actions}. What is the result?"
    elif family == "pointer":
        nodes = 10 if extrapolate else 6
        mapping = list(range(nodes))
        rng.shuffle(mapping)
        start = rng.randrange(nodes)
        spec = {"mapping": mapping, "start": start, "steps": depth}
        edges = ", ".join(f"{i}->{j}" for i, j in enumerate(mapping))
        prompt = f"Pointers are {edges}. Starting at {start}, follow exactly {depth} pointers. Which node do you reach?"
    elif family == "bitwise":
        start = rng.randrange(16)
        operations = [[rng.choice(("XOR", "AND", "OR")), rng.randrange(16)] for _ in range(depth)]
        spec = {"start": start, "operations": operations}
        ops = ", then ".join(f"{op} {arg}" for op, arg in operations)
        prompt = f"Use bitwise operations on integers. Start with {start}; apply {ops}. Give the final integer."
    elif family == "graph":
        nodes = 10 if extrapolate else rng.randint(5, 7)
        edges = [[i, j] for i in range(nodes) for j in range(i + 1, nodes) if rng.random() < 0.28]
        start, target = sorted(rng.sample(range(nodes), 2))
        spec = {"nodes": nodes, "edges": edges, "start": start, "target": target}
        edge_text = ", ".join(f"{i}-{j}" for i, j in edges) or "none"
        prompt = (
            f"An undirected graph has nodes 0 through {nodes - 1}. Its edges are {edge_text}. "
            f"How many edges are on a shortest path from {start} to {target}? Answer 99 if no path exists."
        )
        depth = nodes
    elif family == "recurrence":
        modulus = rng.choice((7, 11, 13, 17))
        start = rng.randrange(modulus)
        a, b = rng.randint(2, 5), rng.randint(1, 5)
        spec = {"start": start, "a": a, "b": b, "modulus": modulus, "steps": depth}
        prompt = (
            f"Set s={start}. Repeat exactly {depth} times: s=({a}*s+{b}) mod {modulus}. "
            "What is the final s?"
        )
    else:
        raise ValueError(f"unknown family: {family}")
    return spec, prompt + " Return only the integer answer.", depth


def generate_suite(
    output: Path, *, seed: int = 6121001, train: int = 1536, dev: int = 256, transfer: int = 256,
    teacher_train_per_family: int = 24, teacher_dev_per_family: int = 8,
) -> dict[str, Any]:
    if any(n < 0 for n in (seed, train, dev, transfer, teacher_train_per_family, teacher_dev_per_family)):
        raise ValueError("counts and seed must be nonnegative")
    if train + dev + transfer > 100_000:
        raise ValueError("suite is capped at 100,000 roots")
    rng = random.Random(seed)
    public: list[dict[str, Any]] = []
    private: list[dict[str, Any]] = []
    seen: set[str] = set()
    for split, count in (("train", train), ("dev", dev), ("transfer", transfer)):
        for index in range(count):
            family = FAMILIES[index % len(FAMILIES)]
            for _ in range(10000):
                spec, prompt, depth = _make(rng, family, extrapolate=split == "transfer")
                root = root_id(family, spec)
                if root not in seen:
                    break
            else:
                raise ValueError(f"could not sample a fresh {family} root")
            seen.add(root)
            row = {"root_id": root, "split": split, "family": family, "family_id": family + ":v1",
                   "prompt": prompt, "depth": depth, "generator": VERSION}
            public.append(row)
            private.append({**row, "spec": spec, "answer_text": str(solve(family, spec)),
                            "teacher_kind": "exact_oracle", "verification_scope": "final_answer_only"})
    teacher_rows = []
    counts: Counter[tuple[str, str]] = Counter()
    for row in public:
        quota = {"train": teacher_train_per_family, "dev": teacher_dev_per_family}.get(row["split"], 0)
        key = row["split"], row["family"]
        if counts[key] < quota:
            teacher_rows.append({key: row[key] for key in ("root_id", "split", "family", "prompt", "depth")})
            counts[key] += 1
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "tasks.jsonl", public)
    write_jsonl(output / "oracle.jsonl", private)
    write_jsonl(output / "teacher_requests.jsonl", teacher_rows)
    manifest = {
        "schema": VERSION, "seed": seed, "roots": len(public), "unique_roots": len(seen),
        "split_counts": dict(Counter(row["split"] for row in public)),
        "family_counts": dict(Counter(row["family"] for row in public)),
        "teacher_requests": len(teacher_rows), "teacher_requests_have_gold": False,
        "teacher_split_family_counts": {"/".join(k): v for k, v in sorted(counts.items())},
        "root_definition": "SHA256 of canonical family and problem specification; seed and split excluded",
        "evidence_class": "exposed_development", "confirmation_generated": False,
        "transfer_scope": "same generator families at larger numeric ranges or longer computations",
        "files": {name: file_sha(output / name) for name in ("tasks.jsonl", "oracle.jsonl", "teacher_requests.jsonl")},
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def load_suite(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest = json.loads((path / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if file_sha(path / name) != expected:
            raise ValueError(f"suite file hash mismatch: {name}")
    rows = read_jsonl(path / "oracle.jsonl")
    roots = {}
    for row in rows:
        root = root_id(row["family"], row["spec"])
        if row["root_id"] != root or root in roots:
            raise ValueError("root identity mismatch or duplicate")
        if str(solve(row["family"], row["spec"])) != row["answer_text"]:
            raise ValueError("oracle answer mismatch")
        roots[root] = row
    return manifest, roots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6121001)
    parser.add_argument("--train", type=int, default=1536)
    parser.add_argument("--dev", type=int, default=256)
    parser.add_argument("--transfer", type=int, default=256)
    parser.add_argument("--teacher-train-per-family", type=int, default=24)
    parser.add_argument("--teacher-dev-per-family", type=int, default=8)
    args = parser.parse_args(argv)
    receipt = generate_suite(args.out, seed=args.seed, train=args.train, dev=args.dev, transfer=args.transfer,
                             teacher_train_per_family=args.teacher_train_per_family,
                             teacher_dev_per_family=args.teacher_dev_per_family)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
