"""Independent semantics and replayable finite-domain certificates."""

from __future__ import annotations

from datagoblin.hashing import sha256_json

from .language import Expr, inputs, semantic_id


def _edges(graph):
    bits = f"{graph:06b}"[::-1]
    return {(index // 2, index % 2 + (index % 2 >= index // 2))
            for index, bit in enumerate(bits) if bit == "1"}


def _graph(edges):
    return sum(2 ** (2 * u + v - (v > u)) for u, v in edges if u != v)


def _step(machine, word):
    table = [int(bit) for bit in f"{machine:04b}"[::-1]]
    state = "0"
    digits = []
    for digit in f"{word:03b}"[::-1]:
        state = str(table[int(state + digit, 2)])
        digits.append(state)
    return int("".join(reversed(digits)), 2)


def _lookup(pointer, index):
    first, rest = pointer % 3, pointer // 3
    return [first, rest % 3, rest // 3][index]


def _mask(x):
    return {i for i in range(3) if x & (2 ** i)}


def _bits(items):
    return sum(2 ** i for i in items)


def _reverse(graph):
    return _graph({(v, u) for u, v in _edges(graph)})


def _square(graph):
    edges = _edges(graph)
    return _graph({(u, v) for u, k in edges for j, v in edges if k == j})


_REFERENCE = {
    "not": lambda x: int(x == 0), "and": lambda x, y: min(x, y), "xor": lambda x, y: int(x != y),
    "one": lambda: 1,
    "add": lambda x, y: divmod(x + y, 5)[1], "mul": lambda x, y: sum([x] * y) % 5,
    "neg": lambda x: [0, 4, 3, 2, 1][x], "two": lambda: 2,
    "reverse": _reverse, "square": _square,
    "union": lambda x, y: _graph(_edges(x) | _edges(y)),
    "intersect": lambda x, y: _graph(_edges(x) & _edges(y)),
    "follow": _lookup, "rotate": lambda i: [1, 2, 0][i], "zero_node": lambda: 0,
    "run": _step, "invert": lambda w: 7 - w, "shift": lambda w: (w * 2) % 7 if w != 7 else 7,
    "cut": lambda x, y: _bits(_mask(x) & _mask(y)), "parity": lambda x: len(_mask(x)) % 2,
    "flip": lambda x: 7 - x, "join": lambda x, y: _bits(_mask(x) ^ _mask(y)),
    "collect": lambda x: x + (x % 2 == 0),
    "unlock": lambda x: x + (2 if x in (1, 5) else 0),
    "pass": lambda x: x + (4 if x in (2, 3) else 0),
    "visited": lambda x: int(x >= 4),
}


def reference(expr, environment, definitions, *, fuel=512):
    """Use an explicit stack and a separately implemented primitive table."""
    todo = [(expr, environment, False)]
    stack = []
    while todo:
        node, env, ready = todo.pop()
        if ready:
            n = len(node.args)
            items = tuple(stack[-n:]) if n else ()
            if n:
                del stack[-n:]
            definition = definitions.get(node.name)
            if isinstance(definition, Expr):
                todo.append((definition, items, False))
            else:
                stack.append(_REFERENCE[node.name](*items))
        else:
            fuel -= 1
            if fuel < 0:
                raise ValueError("independent evaluator fuel exhausted")
            if isinstance(node.name, int):
                stack.append(env[node.name])
            else:
                todo.append((node, env, True))
                todo.extend((child, env, False) for child in reversed(node.args))
    return stack[0]


def verify(domain, signature, candidate, target, definitions=None, *, cases=None):
    exhaustive = cases is None
    rows = inputs(signature) if exhaustive else tuple(cases)
    if not rows:
        raise ValueError("verification requires at least one case")
    definitions = definitions or {}
    expected = [reference(target, row, {}) for row in rows]
    actual = [reference(candidate, row, definitions) for row in rows]
    witness = next(({"input": list(row), "expected": y, "actual": z}
                    for row, y, z in zip(rows, expected, actual, strict=True) if y != z), None)
    result = {"checker": "independent-stack-v1", "domain": domain, "signature": signature.json(),
              "candidate_digest": sha256_json(candidate.json()), "target_digest": sha256_json(target.json()),
              "definitions_digest": sha256_json({key: expr.json() for key, expr in definitions.items()}),
              "cases_digest": sha256_json(rows), "cases": len(rows), "evaluations": 2 * len(rows),
              "status": "refuted" if witness else ("finite_exhaustive" if exhaustive else "empirical"),
              "semantic_id": semantic_id(domain, signature, actual) if exhaustive else None,
              "counterexample": witness}
    return {**result, "receipt_id": sha256_json(result)}


def replay(receipt, *args, **kwargs):
    if verify(*args, **kwargs) != receipt:
        raise ValueError("verification receipt does not replay")
