"""Typed, first-order programs over explicitly finite value sets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product

from datagoblin.hashing import sha256_json

VALUES = {
    "bit": (0, 1), "field": tuple(range(5)), "graph": tuple(range(64)),
    "node": (0, 1, 2), "pointer": tuple(range(27)), "machine": tuple(range(16)),
    "word": tuple(range(8)), "mask": tuple(range(8)), "story": tuple(range(8)),
}
EDGES = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))


@dataclass(frozen=True)
class Expr:
    name: str | int
    args: tuple[Expr, ...] = ()

    def json(self):
        if isinstance(self.name, int):
            return {"var": self.name}
        return {"op": self.name, "args": [arg.json() for arg in self.args]}

    @property
    def size(self):
        return 1 + sum(arg.size for arg in self.args)


def parse(value, *, limit=128):
    """Parse external JSON with a structural budget before type checking."""
    left = limit

    def visit(node, depth):
        nonlocal left
        left -= 1
        if left < 0 or depth > 24 or not isinstance(node, dict):
            raise ValueError("AST shape or bound")
        if node.keys() == {"var"} and type(node["var"]) is int and node["var"] >= 0:
            return Expr(node["var"])
        if (node.keys() != {"op", "args"} or not isinstance(node["op"], str)
                or len(node["op"]) > 80 or not isinstance(node["args"], list) or len(node["args"]) > 4):
            raise ValueError("AST node")
        return Expr(node["op"], tuple(visit(child, depth + 1) for child in node["args"]))

    return visit(value, 0)


@dataclass(frozen=True)
class Signature:
    inputs: tuple[str, ...]
    output: str

    def json(self):
        return {"inputs": list(self.inputs), "output": self.output}


@dataclass(frozen=True)
class Operation:
    signature: Signature
    implementation: Callable[..., int] | Expr


def primitive(inputs, output, fn):
    return Operation(Signature(tuple(inputs.split()), output), fn)


def graph_reverse(graph):
    return sum(((graph >> EDGES.index((v, u))) & 1) << i for i, (u, v) in enumerate(EDGES))


def graph_square(graph):
    edges = {(u, v) for i, (u, v) in enumerate(EDGES) if graph & (1 << i)}
    return sum(1 << i for i, (u, v) in enumerate(EDGES)
               if any((u, k) in edges and (k, v) in edges for k in range(3)))


def transduce(machine, word):
    state, output = 0, 0
    for position in range(3):
        state = (machine >> (state * 2 + ((word >> position) & 1))) & 1
        output |= state << position
    return output


DOMAINS = {
    "boolean": {
        "not": primitive("bit", "bit", lambda x: 1 - x),
        "and": primitive("bit bit", "bit", lambda x, y: x & y),
        "xor": primitive("bit bit", "bit", lambda x, y: x ^ y),
        "one": primitive("", "bit", lambda: 1),
    },
    "field": {
        "add": primitive("field field", "field", lambda x, y: (x + y) % 5),
        "mul": primitive("field field", "field", lambda x, y: (x * y) % 5),
        "neg": primitive("field", "field", lambda x: (-x) % 5),
        "two": primitive("", "field", lambda: 2),
    },
    "graph": {
        "reverse": primitive("graph", "graph", graph_reverse),
        "square": primitive("graph", "graph", graph_square),
        "union": primitive("graph graph", "graph", lambda x, y: x | y),
        "intersect": primitive("graph graph", "graph", lambda x, y: x & y),
    },
    "pointer": {
        "follow": primitive("pointer node", "node", lambda p, i: p // (3 ** i) % 3),
        "rotate": primitive("node", "node", lambda i: (i + 1) % 3),
        "zero_node": primitive("", "node", lambda: 0),
    },
    "transducer": {
        "run": primitive("machine word", "word", transduce),
        "invert": primitive("word", "word", lambda w: w ^ 7),
        "shift": primitive("word", "word", lambda w: ((w << 1) & 7) | (w >> 2)),
    },
    "boundary": {
        "cut": primitive("mask mask", "mask", lambda state, separator: state & separator),
        "parity": primitive("mask", "bit", lambda x: x.bit_count() % 2),
        "flip": primitive("mask", "mask", lambda x: x ^ 7),
        "join": primitive("mask mask", "mask", lambda x, y: x ^ y),
    },
    "storyworld": {
        "collect": primitive("story", "story", lambda x: x | 1),
        "unlock": primitive("story", "story", lambda x: x | 2 if x & 1 else x),
        "pass": primitive("story", "story", lambda x: x | 4 if x & 2 else x),
        "visited": primitive("story", "bit", lambda x: (x >> 2) & 1),
    },
}


def type_of(expr: Expr, params: tuple[str, ...], library: Mapping[str, Operation]) -> str:
    if isinstance(expr.name, int):
        if expr.args or not 0 <= expr.name < len(params):
            raise ValueError("unbound variable")
        return params[expr.name]
    if expr.name not in library:
        raise ValueError(f"unknown operator {expr.name}")
    sig = library[expr.name].signature
    if tuple(type_of(arg, params, library) for arg in expr.args) != sig.inputs:
        raise ValueError(f"incorrect argument types for {expr.name}")
    return sig.output


def run(expr, values, library, *, fuel=512):
    """Evaluate with fuel shared across arguments and all abstraction calls."""
    def visit(node, env):
        nonlocal fuel
        fuel -= 1
        if fuel < 0:
            raise ValueError("execution fuel exhausted")
        if isinstance(node.name, int):
            return env[node.name]
        implementation = library[node.name].implementation
        items = tuple(visit(arg, env) for arg in node.args)
        if isinstance(implementation, Expr):
            return visit(implementation, items)
        return implementation(*items)

    return visit(expr, values)


def checked_run(expr, signature, arguments, library, *, fuel=512):
    if (len(arguments) != len(signature.inputs)
            or any(type(v) is not int or v not in VALUES[t] for t, v in zip(signature.inputs, arguments, strict=True))
            or type_of(expr, signature.inputs, library) != signature.output):
        raise ValueError("signature or value mismatch")
    return run(expr, arguments, library, fuel=fuel)


def inputs(signature, *, cap=16_384):
    universe = []
    for row in product(*(VALUES[t] for t in signature.inputs)):
        if len(universe) >= cap:
            raise ValueError("finite input universe exceeds cap")
        universe.append(row)
    return tuple(universe)


def semantic_id(domain, signature, outputs):
    return sha256_json([domain, signature.json(), list(outputs)])


def substitute(expr, args):
    if isinstance(expr.name, int):
        return args[expr.name]
    return Expr(expr.name, tuple(substitute(child, args) for child in expr.args))


def operators(expr):
    if isinstance(expr.name, str):
        yield expr.name
    for child in expr.args:
        yield from operators(child)
