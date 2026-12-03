"""Parameterize solution fragments and admit only independently checked operators."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from datagoblin.hashing import sha256_json
from datagoblin.serialization import canonical_json

from .language import DOMAINS, Expr, Operation, Signature, inputs, operators, parse, run, substitute, type_of
from .verify import reference, verify


def subtrees(expr):
    yield expr
    for child in expr.args:
        yield from subtrees(child)


def parameterize(expr, types):
    """Preserve variable sharing while renaming free variables in traversal order."""
    free = {}

    def visit(term):
        if isinstance(term.name, int):
            return Expr(free.setdefault(term.name, len(free)))
        return Expr(term.name, tuple(map(visit, term.args)))

    body = visit(expr)
    return body, tuple(types[i] for i in free)


def anti_unify(first, second, types, library):
    """Typed least-general generalization with shared mismatch variables."""
    holes = {}

    def visit(a, b):
        if isinstance(a.name, str) and a.name == b.name:
            return Expr(a.name, tuple(visit(x, y) for x, y in zip(a.args, b.args, strict=True)))
        key = (a, b, type_of(a, types, library))
        if key[2] != type_of(b, types, library):
            raise ValueError("cannot generalize different types")
        return Expr(holes.setdefault(key, len(holes)))

    body = visit(first, second)
    return body, tuple(key[2] for key in holes), tuple(key[0] for key in holes), tuple(key[1] for key in holes)


@dataclass(frozen=True)
class Proposal:
    definition: Expr
    types: tuple[str, ...]
    support: int
    provenance: tuple[str, ...]
    work: int
    instances: tuple[tuple[Expr, tuple[Expr, ...], tuple[str, ...]], ...] = ()

    @property
    def compression(self):
        return self.support * max(0, self.definition.size - len(self.types) - 1) - self.definition.size


def discover(domain, examples, *, generalize=True, limit=320):
    library = DOMAINS[domain]
    provenance = {}
    frequencies = Counter()
    fragments = []
    for expr, signature, source in examples:
        for term in subtrees(expr):
            if len(fragments) >= limit:
                break
            if term.size < 3:
                continue
            body, types = parameterize(term, signature.inputs)
            frequencies[body, types] += 1
            provenance.setdefault((body, types), set()).add(source)
            fragments.append((term, signature.inputs, source))
    cases = {}
    comparisons = 0
    if generalize:
        for (a, types, source_a), (b, other, source_b) in combinations(fragments, 2):
            if types != other or a.name != b.name or a == b:
                continue
            comparisons += 1
            body, args, left, right = anti_unify(a, b, types, library)
            if len(args) > 4 or body.size <= len(args) + 1:
                continue
            key = body, args
            frequencies[key] += 1
            provenance.setdefault(key, set()).update((source_a, source_b))
            cases.setdefault(key, {}).update({a: (a, left, types), b: (b, right, types)})
    work = len(fragments) + comparisons
    return [Proposal(body, types, len(provenance[body, types]), tuple(sorted(provenance[body, types])),
                     work, tuple(cases.get((body, types), {}).values()))
            for body, types in frequencies]


def make_operator(domain, proposal, *, parents=(), prior_library=None, counterexamples=(), future_value=None):
    library = {**DOMAINS[domain], **(prior_library or {})}
    body = proposal.definition
    sig = Signature(proposal.types, type_of(body, proposal.types, library))
    parent_ids = tuple(sorted(set(operators(body)) - DOMAINS[domain].keys()))
    if tuple(sorted(parents)) != parent_ids:
        raise ValueError("parent list must match executable dependencies")
    definition = body.json()
    operator_id = "op_" + sha256_json([domain, sig.json(), definition])[:24]
    wrapper = Expr(operator_id, tuple(Expr(i) for i in range(len(sig.inputs))))
    prior_defs = {}

    def collect(name):
        if name in DOMAINS[domain] or name in prior_defs:
            return
        definition = library[name].implementation
        if not isinstance(definition, Expr):
            raise ValueError("abstraction dependency must have a typed definition")
        for child in operators(definition):
            collect(child)
        prior_defs[name] = definition

    for name in parent_ids:
        collect(name)

    def inline(expr):
        if isinstance(expr.name, int):
            return expr
        children = tuple(inline(child) for child in expr.args)
        if expr.name in prior_defs:
            return inline(substitute(prior_defs[expr.name], children))
        return Expr(expr.name, children)

    expanded = inline(body)
    definitions = {**prior_defs, operator_id: body}
    universe = inputs(sig)
    if any(run(body, row, library) != reference(expanded, row, {}) for row in universe):
        raise ValueError("interpreter disagreement on abstraction")
    receipts = [verify(domain, sig, wrapper, expanded, definitions)]
    for original, args, arg_types in proposal.instances:
        instance = Expr(operator_id, args)
        receipts.append(verify(domain, Signature(arg_types, sig.output), instance, original, definitions))
    if any(receipt["status"] != "finite_exhaustive" for receipt in receipts):
        raise ValueError("abstraction was refuted")
    return {"operator_id": operator_id, "domain": domain, "typed_signature": sig.json(),
            "definition_ast": definition, "parent_operators": list(parent_ids),
            "discovery_provenance": list(proposal.provenance),
            "applicability_conditions": [{"domain": domain, "arguments": list(sig.inputs)}],
            "verification_receipts": receipts, "known_counterexamples": list(counterexamples),
            "discovery_cost": {"induction_work": proposal.work, "independent_evaluations":
                               sum(r["evaluations"] for r in receipts) + 2 * len(universe)},
            "execution_cost": {"body_ast_nodes": body.size, "inlined_ast_nodes": expanded.size},
            "estimated_future_value": float(proposal.compression if future_value is None else future_value)}


class Archive:
    """One writer per run. The exclusive file creation preserves previous entries."""

    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def add(self, record):
        if (not record["verification_receipts"]
                or any(r["status"] != "finite_exhaustive" for r in record["verification_receipts"])):
            raise ValueError("archive requires exhaustive verification")
        contents = canonical_json(record) + "\n"
        digest = sha256_json(record)
        path = self.root / f"{record['operator_id']}-{digest}.json"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            temporary.write_text(contents, encoding="utf-8")
            temporary.replace(path)

    def load(self, domain):
        library = {}
        pending = {}
        for path in sorted(self.root.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if path.stem != f"{record['operator_id']}-{sha256_json(record)}":
                raise ValueError("archive record digest mismatch")
            if record["domain"] == domain:
                pending[record["operator_id"]] = record
        while pending:
            ready = [name for name, record in pending.items() if set(record["parent_operators"]) <= library.keys()]
            if not ready:
                raise ValueError("unknown or cyclic archive dependency")
            for name in ready:
                record = pending.pop(name)
                sig = record["typed_signature"]
                expr = parse(record["definition_ast"])
                regenerated = make_operator(domain, Proposal(expr, tuple(sig["inputs"]), 0, (), 0),
                                            parents=record["parent_operators"], prior_library=library)
                if (name != regenerated["operator_id"] or regenerated["typed_signature"] != sig
                        or regenerated["verification_receipts"][0] != record["verification_receipts"][0]):
                    raise ValueError("archive certificate failed replay")
                library[name] = Operation(Signature(tuple(sig["inputs"]), sig["output"]), expr)
        return library


def as_operations(records):
    return {r["operator_id"]: Operation(Signature(tuple(r["typed_signature"]["inputs"]),
                                                  r["typed_signature"]["output"]),
                                       parse(r["definition_ast"])) for r in records}
