"""Public synthetic tasks and an independent, deterministic verifier."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

CATALYSTS = {
    "evidence": "Reopen the exact active evidence after workspace compaction; archive presence is insufficient.",
    "world_pair": "Build a small environment with a negative control and a one-change action flip.",
    "novel_graphs": "Produce structurally distinct verified examples, not rewordings or relabelings.",
    "allocation": "Bank useful checkpoints before the deadline under explicit capacity and dependency limits.",
}
_SPLITS = {"train": range(0, 4), "dev": range(4, 6), "confirm": range(6, 10)}
_PERMUTATIONS = tuple(itertools.permutations(range(6)))


@dataclass(frozen=True)
class Root:
    id: str
    project: str
    family: str
    public: dict[str, Any]


@dataclass(frozen=True)
class Score:
    accepted: float
    maximum: float
    valid: bool
    signatures: tuple[int, ...] = ()

    @property
    def fraction(self) -> float:
        return self.accepted / self.maximum


def _canonical(edges: tuple[tuple[int, int], ...]) -> int:
    return min(sum(1 << (min(p[u], p[v]) * 6 + max(p[u], p[v])) for u, v in edges) for p in _PERMUTATIONS)


def graph_signature(edges: Any) -> int | None:
    """Six vertices; connected, simple, bipartite, 5-8 edges; ignore vertex names."""
    if not isinstance(edges, list) or not 5 <= len(edges) <= 8:
        return None
    if any(
        not isinstance(e, list) or len(e) != 2 or any(type(x) is not int or not 0 <= x < 6 for x in e)
        for e in edges
    ):
        return None
    pairs = tuple(tuple(sorted(e)) for e in edges)
    if len(set(pairs)) != len(pairs) or any(u == v for u, v in pairs):
        return None
    adj = [set() for _ in range(6)]
    for u, v in pairs:
        adj[u].add(v)
        adj[v].add(u)
    color = {0: 0}
    queue = [0]
    for u in queue:
        for v in adj[u]:
            if v not in color:
                color[v] = 1 - color[u]
                queue.append(v)
            elif color[v] == color[u]:
                return None
    return _canonical(pairs) if len(queue) == 6 else None


def _subsets(jobs: list[dict[str, Any]]) -> Iterator[tuple[int, ...]]:
    for k in range(len(jobs) + 1):
        yield from itertools.combinations(range(len(jobs)), k)


def _utility(data: dict[str, Any], selection: tuple[int, ...]) -> int | None:
    jobs = data["jobs"]
    if (
        any(type(i) is not int or not 0 <= i < len(jobs) for i in selection)
        or len(selection) != len(set(selection))
    ):
        return None
    chosen = set(selection)
    costs = [jobs[i] for i in selection]
    if sum(j["gpu"] for j in costs) > data["gpu"] or sum(j["wall"] for j in costs) > data["wall"]:
        return None
    if any(j["requires"] is not None and j["requires"] not in chosen for j in costs):
        return None
    return sum(j["value"] for j in costs)


def _gold_schedule(data: dict[str, Any]) -> tuple[int, ...]:
    return max(_subsets(data["jobs"]), key=lambda s: _utility(data, s) or 0)


def make_roots(split: str, episodes_per_project: int, seed: str) -> list[Root]:
    if split not in _SPLITS or type(episodes_per_project) is not int or not 1 <= episodes_per_project <= 1000:
        raise ValueError("invalid split or episode count")
    if split == "confirm" and (len(seed) < 16 or seed == "public-smoke"):
        raise ValueError("confirmation requires a private seed (16+ characters)")
    roots = []
    for project in _SPLITS[split]:
        for family in CATALYSTS:
            for n in range(episodes_per_project):
                label = f"{split}:{project}:{family}:{n}"
                digest = hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()
                rng = random.Random(int(digest, 16))
                if family == "evidence":
                    project_id = f"project-{project}"
                    turn = rng.randrange(9, 40)
                    rows = [
                        {
                            "id": f"R{rng.randrange(1000, 9999)}-{i}",
                            "project": p,
                            "turn": t,
                            "units": rng.randrange(10, 99),
                        }
                        for i, (p, t) in enumerate(
                            [(project_id, turn), (project_id, turn - 4), (f"neighbor-{project}", turn + 4)]
                        )
                    ]
                    rng.shuffle(rows)
                    data = {"project": project_id, "records": rows}
                elif family == "world_pair":
                    data = {
                        "setting": f"fictional observatory {project}",
                        "required": rng.randrange(5, 40),
                        "changed_axis": ("available", "approved", "fresh")[(project + n) % 3],
                    }
                elif family == "novel_graphs":
                    # The example is a topology exclusion, not a label exclusion.
                    path = [[a, b] for a, b in itertools.pairwise(rng.sample(range(6), 6))]
                    star = [[0, i] for i in range(1, 6)]
                    data = {"blocked_graphs": [path, star], "max_examples": 4}
                else:
                    jobs = [
                        {
                            "id": i,
                            "gpu": rng.randrange(1, 6),
                            "wall": rng.randrange(1, 6),
                            "value": rng.randrange(2, 15),
                            "requires": rng.randrange(i) if i and rng.random() < 0.4 else None,
                        }
                        for i in range(5 + project % 3)
                    ]
                    data = {"gpu": rng.randrange(9, 16), "wall": rng.randrange(9, 16), "jobs": jobs}
                roots.append(Root(digest[:20], f"p{project}", family, data))
    return roots


_RULES = {
    "evidence": (
        'Return {"id":string,"turn":int,"units":int} from the highest-turn record in the exact project. '
        "Ignore newer records from neighboring projects."
    ),
    "world_pair": (
        'Return {"before":{"available":int,"approved":bool,"fresh":bool},'
        '"after":{"available":int,"approved":bool,"fresh":bool}}. '
        "Build a boundary HOLD->DEPLOY regression by changing only changed_axis. "
        "Deploy iff available >= required and approved and fresh. "
        "Keep available at required unless it is the changed axis; then start at required - 1."
    ),
    "novel_graphs": (
        'Return {"graphs":[[[u,v],...],...]}. Give up to four pairwise non-isomorphic connected '
        "simple bipartite graphs on vertices 0..5, with 5-8 edges each. "
        "No relabeling of either blocked example."
    ),
    "allocation": (
        'Return {"jobs":[id,...]}. Maximize verified value subject to total GPU and wall limits '
        "and include every prerequisite of a selected job. Jobs run serially; the order of the ID list is immaterial."
    ),
}


def mission(root: Root) -> str:
    return f"{CATALYSTS[root.family]}\n{_RULES[root.family]}\nInput: {json.dumps(root.public, sort_keys=True)}"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_final(reply: str) -> dict[str, Any] | None:
    if not isinstance(reply, str) or len(reply.encode("utf-8", errors="replace")) > 8192:
        return None
    try:
        envelope = json.loads(reply, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(envelope, dict) or set(envelope) != {"stop", "artifact"} or envelope["stop"] is not True:
        return None
    return envelope["artifact"] if isinstance(envelope["artifact"], dict) else None


def score(root: Root, reply: str) -> Score:
    artifact = parse_final(reply)
    maximum = float(root.public["max_examples"] if root.family == "novel_graphs" else 1)
    if artifact is None:
        return Score(0, maximum, False)
    data = root.public
    if root.family == "evidence":
        row = max((r for r in data["records"] if r["project"] == data["project"]), key=lambda r: r["turn"])
        valid = set(artifact) == {"id", "turn", "units"} and all(type(artifact[k]) is type(row[k]) for k in artifact)
        return Score(float(valid and all(artifact[k] == row[k] for k in artifact)), maximum, valid)
    if root.family == "world_pair":
        valid = set(artifact) == {"before", "after"} and all(
            isinstance(w, dict) and set(w) == {"available", "approved", "fresh"}
            and type(w["available"]) is int and type(w["approved"]) is bool and type(w["fresh"]) is bool
            for w in artifact.values()
        )
        after = {"available": data["required"], "approved": True, "fresh": True}
        axis = data["changed_axis"]
        before = {**after, axis: data["required"] - 1 if axis == "available" else False}
        flips = valid and artifact["before"] == before and artifact["after"] == after
        return Score(float(flips), maximum, valid)
    if root.family == "novel_graphs":
        examples = artifact.get("graphs")
        if set(artifact) != {"graphs"} or not isinstance(examples, list) or not 1 <= len(examples) <= maximum:
            return Score(0, maximum, False)
        blocked = {graph_signature(e) for e in data["blocked_graphs"]}
        found = {graph_signature(e) for e in examples} - blocked - {None}
        return Score(float(len(found)), maximum, True, tuple(sorted(found)))
    chosen = artifact.get("jobs")
    if set(artifact) != {"jobs"} or not isinstance(chosen, list) or len(chosen) > len(data["jobs"]):
        return Score(0, maximum, False)
    value = _utility(data, tuple(chosen))
    best = _utility(data, _gold_schedule(data)) or 1
    return Score(0 if value is None else value / best, maximum, value is not None)


def entropy_bits(signatures: list[int]) -> float:
    """Empirical topology entropy, descriptive only; never a reward."""
    return -sum((n / len(signatures)) * math.log2(n / len(signatures)) for n in Counter(signatures).values())


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep different resource currencies and families separate."""
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    return {
        family: {
            "roots": len(group),
            "mean_fraction": sum(row["fraction"] for row in group) / len(group),
            "accepted_units": sum(row["accepted"] for row in group),
            "worker_tokens": sum(row["worker_tokens"] for row in group),
            "worker_calls": sum(row["worker_calls"] for row in group),
        }
        for family, group in sorted(by_family.items())
    }


def row(root: Root, result: Score, worker_calls: int, worker_tokens: int) -> dict[str, Any]:
    return {
        "root": root.id, "project": root.project, "family": root.family, **asdict(result),
        "fraction": result.fraction, "worker_calls": worker_calls, "worker_tokens": worker_tokens,
    }
