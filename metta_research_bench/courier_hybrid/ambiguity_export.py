"""Public courier observations and independently checked labels for the curation experiment."""

import hashlib
import itertools
import json
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass

from hyperon import Environment, MeTTa

from .controller import Observation
from .native import STOP, NativeCourier, State, digest, load_storyworld, state_digest
from .oracle import continuations, objective_weights, state_graph
from .split import HERE, TOPOLOGIES, load_manifest, plan, worlds

VIEWS = ("original", "sensors_menu", "sensors")


@dataclass
class Frame:
    root: str
    family: str
    part: str
    state: State
    moves: int
    calls: int
    legal: tuple
    views: dict


class Export:
    def __init__(self, archive, storyworld):
        from .learning import tokenize

        receipt = json.loads((HERE / "CONFIRMATION_RECEIPT.json").read_bytes())
        self.archive = archive
        self.identity = receipt["archive_sha256"]
        if hashlib.sha256(archive.read_bytes()).hexdigest() != self.identity:
            raise ValueError("Unexpected courier archive")
        self.hashes = receipt["verified_training"]
        self.upstream, _ = load_storyworld(storyworld)
        protocol = plan("confirmation")
        manifest = load_manifest(HERE / "confirmation_split.json", protocol)
        sources = list(worlds(self.upstream, protocol, manifest, "train"))
        self.worlds = {root.world_sha256: world for root, world in sources}
        self.partition, self.families = {}, {}
        for family in TOPOLOGIES:
            roots = sorted(root.world_sha256 for root, _ in sources if root.family == family)
            if len(roots) != 16:
                raise ValueError("Unexpected world allocation")
            for i, root in enumerate(roots):
                self.partition[root] = "fit" if i < 10 else "test"
                self.families[root] = family
        self.frames = {}
        for row in self.read("frames.jsonl", "frames_sha256"):
            key, root, state = self.identify(row)
            if key in self.frames:
                raise ValueError("Duplicate physical frame")
            legal = tuple(row["legal"])
            moves, calls = row["moves_left"], row["calls_left"]
            obs = Observation(self.worlds[root], state, legal, moves, calls)
            code, mask = tokenize(obs)
            mask = tuple(map(int, mask.tolist()))
            sensors = (state.place, int(state.permit), state.cargo, state.evidence & 1, int(bool(state.evidence & 2)))
            views = {"original": (*code.flatten().tolist(), *mask), "sensors_menu": (*sensors, *mask),
                     "sensors": sensors}
            self.frames[key] = Frame(root, self.families[root], self.partition[root], state, moves, calls, legal, views)
        if len(self.frames) != self.hashes["native_frames"]:
            raise ValueError("Incomplete frame population")

    def read(self, name, key):
        with zipfile.ZipFile(self.archive) as handle:
            raw = handle.read(name)
        if hashlib.sha256(raw).hexdigest() != self.hashes[key]:
            raise ValueError(f"Corrupt archive member {name}")
        return map(json.loads, raw.splitlines())

    @staticmethod
    def identify(row):
        state = State(**row["state"])
        return state_digest_key(row["root"], state), row["root"], state

    def labels(self, part):
        selected = {k: f for k, f in self.frames.items() if f.part == part}
        roots = {f.root for f in selected.values()}
        graphs = {root: state_graph(self.worlds[root]) for root in roots}
        result, prefixes = {}, {}
        for row in self.read("frames.jsonl", "frames_sha256"):
            if row["root"] not in roots:
                continue
            key, root, state = self.identify(row)
            frame = selected[key]
            graph, distances = graphs[root]
            outcomes = continuations(state, graph, distances, frame.moves, frame.calls)
            weights = objective_weights(self.worlds[root], state, outcomes)
            stored = {name: {int(a): w for a, w in values.items()} for name, values in row["weights"].items()}
            if (weights != stored or sorted((*graph[state], STOP)) != list(frame.legal)
                    or state.complete != row["complete"]):
                raise ValueError("Independent courier graph disagrees with archived frame")
            result[key] = tuple(sorted(weights["shortest"]))
        chains = defaultdict(int)
        for item in self.read("train_receipts.jsonl", "train_receipts_sha256"):
            root = item["root"]
            if root not in roots:
                continue
            world = self.worlds[root]
            macro, stop = item["receipts"]
            path = macro["actions"]
            state = world.initial
            if (macro["before_sha256"] != state_digest(world, state) or macro["kind"] != "macro"
                    or stop["kind"] != "stop" or not all(r["accepted"] and r["native_answers"] for r in (macro, stop))):
                raise ValueError("Invalid archived proof")
            for j, action in enumerate([*path, STOP]):
                key = state_digest_key(root, state)
                if (action not in result[key] or (selected[key].moves, selected[key].calls) != (12 - j, 13 - j)):
                    raise ValueError("Archived route and frame disagree")
                prefixes.setdefault(key, tuple(path[:j]))
                if action != STOP:
                    state = graphs[root][0][state][action]
                    proof = digest([macro["query_sha256"], j, action, state_digest(world, state)])
                    if macro["step_sha256"][j] != proof:
                        raise ValueError("Invalid primitive proof")
            endpoints = {macro["after_sha256"], stop["before_sha256"], stop["after_sha256"]}
            if (not state.complete or len(macro["step_sha256"]) != len(path)
                    or endpoints != {state_digest(world, state)}):
                raise ValueError("Invalid terminal receipt")
            chains[root] += 1
        if set(result) != set(prefixes) or set(chains) != roots or set(chains.values()) != {2}:
            raise ValueError("Unreconciled archived frame or route")
        return result, prefixes


def state_digest_key(root, state):
    return digest([root, asdict(state)])


def common(sets):
    first, *rest = sets
    return tuple(sorted(set(first).intersection(*rest)))


def analyze_groups(frames, labels, view):
    groups = defaultdict(list)
    for key in labels:
        groups[frames[key].views[view]].append(key)
    runtime = MeTTa(env_builder=Environment.custom_env(create_config=False, is_test=True))
    result = {}
    for visible, members in groups.items():
        variants = {}
        for key in members:
            variants.setdefault(labels[key], key)
        terms = ["(superpose (" + " ".join(map(str, opt)) + "))" for opt in variants]
        expr = terms[0]
        for term in terms[1:]:
            expr = f"(intersection {expr} {term})"
        [[atom]] = runtime.run(f"!(collapse {expr})")
        actual = tuple(sorted(int(str(a)) for a in atom.get_children()))
        if actual != common(variants):
            raise ValueError("Native action intersection disagrees with set operations")
        witness = []
        pairless = False
        if not actual:
            pair = next((p for p in itertools.combinations(variants, 2) if not common(p)), None)
            if pair:
                witness = [variants[v] for v in pair]
            else:
                pairless = True
                kept = list(variants)
                for item in tuple(kept):
                    remaining = [v for v in kept if v != item]
                    if remaining and not common(remaining):
                        kept = remaining
                witness = [variants[v] for v in kept]
        result[visible] = {"common": actual, "members": members, "witness": witness,
                           "roots": len({frames[k].root for k in members}), "pairless_conflict": pairless}
    return result


def certify_witness(export, witness, labels, prefixes):
    engine = NativeCourier(export.upstream)
    proofs = []
    for key in witness:
        frame = export.frames[key]
        world = export.worlds[frame.root]
        # Native transition enumeration also checks excluded first actions and their shortest distances.
        graph, distances = state_graph(world, engine.checked_successors)
        outcomes = continuations(frame.state, graph, distances, frame.moves, frame.calls)
        if tuple(sorted(objective_weights(world, frame.state, outcomes)["shortest"])) != labels[key]:
            raise ValueError("Live native successor graph disagrees on witness")
        for first in labels[key]:
            state, route = frame.state, list(prefixes[key])
            if first != STOP:
                route.append(first)
                state = graph[state][first]
            while not state.complete:
                action = min(a for a, after in graph[state].items() if distances.get(after) == distances[state] - 1)
                route.append(action)
                state = graph[state][action]
            session = engine.session(world, 2, 12)
            macro = session.certify(tuple(route), macro=True)
            stop = session.stop()
            if not macro.accepted or not stop.accepted:
                raise ValueError("Live native witness replay failed")
            proofs.append({"member": key, "first": first, "macro": asdict(macro), "stop": asdict(stop)})
    return {"native_calls": engine.calls, "proofs": proofs}
