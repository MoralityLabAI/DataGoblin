"""Fresh creative-induction tasks built on the CI finite program language."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import cycle, permutations, product
from random import Random

from datagoblin.hashing import sha256_json
from datagoblin.hillclimb.agonist_worker import first_json_object
from datagoblin.serialization import canonical_json

from .archive import subtrees
from .language import DOMAINS, Expr, Operation, Signature, inputs, operators, parse, semantic_id, substitute, type_of
from .verify import reference, verify

KINDS = ("synthesis", "repair", "abstraction")
SIGNATURES = {
    "boolean": Signature(("bit",) * 3, "bit"),
    "field": Signature(("field",) * 2, "field"),
    "boundary": Signature(("mask",) * 2, "bit"),
    "pointer": Signature(("pointer", "node"), "node"),
    "transducer": Signature(("machine", "word"), "word"),
}
MEANINGS = {
    "not": "1 minus its bit", "and": "bit AND", "xor": "exclusive OR", "one": "constant 1",
    "add": "addition mod 5", "mul": "multiplication mod 5", "neg": "additive inverse mod 5", "two": "constant 2",
    "cut": "bitwise AND of 3-bit masks", "join": "bitwise XOR", "flip": "invert all 3 bits",
    "parity": "number of set bits mod 2", "rotate": "add 1 mod 3", "zero_node": "constant node 0",
    "follow": "read digit i of the base-3 pointer table p, counting from the least significant digit",
    "run": "start at state 0 and process the 3 word bits from least to most significant. "
           "Next state is machine bit (2*state+input); append it at the current output bit position.",
    "invert": "invert all 3 word bits", "shift": "rotate the 3 word bits left by one",
}
SYNTAX = 'Use {"var":0} for argument 0 and {"op":"name","args":[...]} for a primitive call (empty args for constants).'
MACRO = "macro"


def _grow(rng, signature, library, output, depth):
    leaves = [Expr(i) for i, typ in enumerate(signature.inputs) if typ == output]
    ops = [(name, op.signature.inputs) for name, op in library.items() if op.signature.output == output]
    if leaves and (depth <= 0 or not ops or rng.random() < 0.18):
        return rng.choice(leaves)
    if depth <= 0:
        nilary = [Expr(name) for name, args in ops if not args]
        if nilary:
            return rng.choice(nilary)
    # In the boundary grammar the bit output needs exactly one extra parity call.
    name, args = rng.choice(ops)
    return Expr(name, tuple(_grow(rng, signature, library, typ, depth - 1) for typ in args))


def _table(expr, sig):
    return tuple(reference(expr, row, {}) for row in inputs(sig))


def _identity(domain, sig, expr):
    return semantic_id(domain, sig, _table(expr, sig))


def _bank(rng, domain, signature, size, depth):
    library = DOMAINS[domain]
    found = {}
    for _ in range(size * 220):
        expr = _grow(rng, signature, library, signature.output, rng.randint(2, depth))
        if expr.size > 23:
            continue
        outputs = _table(expr, signature)
        if outputs not in found or expr.size < found[outputs].size:
            found[outputs] = expr
    return found


def _disambiguate(rng, table, bank, universe):
    """Choose a public teaching set that separates sampled, typed hypotheses."""
    possible = [key for key in bank if key != table]
    remaining = list(range(len(universe)))
    rng.shuffle(remaining)
    picked = []
    while remaining and (possible or len(picked) < min(4, len(universe) - 1)):
        index = max(remaining, key=lambda i: sum(p[i] != table[i] for p in possible))
        possible = [p for p in possible if p[index] == table[index]]
        remaining.remove(index)
        picked.append(index)
    return [[list(universe[i]), table[i]] for i in picked], len(possible)


def _fixable(domain, sig, target):
    original = _table(target, sig)
    library = DOMAINS[domain]
    candidates = [Expr(i) for i, typ in enumerate(sig.inputs) if typ == sig.output]
    candidates.extend(arg for arg in target.args if type_of(arg, sig.inputs, library) == sig.output)
    for name, op in library.items():
        if op.signature.output != sig.output:
            continue
        matching_inputs = [[Expr(i) for i, t in enumerate(sig.inputs) if t == typ] for typ in op.signature.inputs]
        candidates.extend(Expr(name, args) for args in product(*matching_inputs))
    if isinstance(target.name, str):
        signature = library[target.name].signature
        candidates.extend(Expr(k, target.args) for k, op in library.items() if op.signature == signature)
    alternatives = [(expr, _table(expr, sig)) for expr in candidates]
    different = [(expr, table) for expr, table in alternatives if table != original]
    if not different:
        return None
    return min(different, key=lambda p: sum(a != b for a, b in zip(original, p[1], strict=True)))[0]


def _synthesis(rng, domain, kind, bank, used, forbidden):
    sig = SIGNATURES[domain]
    universe = inputs(sig)
    candidates = list(bank.items())
    rng.shuffle(candidates)
    for outputs, term in candidates:
        identity = semantic_id(domain, sig, outputs)
        if identity in used or term.size < 3 or len(set(outputs)) <= 1:
            continue
        if any(_identity(domain, sig, sub) in forbidden for sub in _subprograms(domain, sig, term)):
            continue
        wrong = _fixable(domain, sig, term) if kind == "repair" else None
        if kind == "repair" and wrong is None:
            continue
        observations, remaining = _disambiguate(rng, outputs, bank, universe)
        if len(observations) >= len(universe):
            continue
        public = {"observations": observations}
        if wrong is not None:
            counterexample = verify(domain, sig, wrong, term)["counterexample"]
            public.update({"draft": wrong.json(), "counterexample": counterexample})
        used.add(identity)
        return {"kind": kind, "domain": domain, "signature": sig.json(), "public": public,
                "target": term.json(), "answer": {"program": term.json()},
                "semantics": [identity], "bank_ambiguity": remaining}
    raise ValueError(f"not enough distinct {domain} {kind} roots")


def _subprograms(domain, sig, term):
    library = DOMAINS[domain]
    return (sub for sub in subtrees(term) if sub.size > 1 and type_of(sub, sig.inputs, library) == sig.output)


def _abstraction(rng, domain, used, forbidden, depth):
    sig = SIGNATURES[domain]
    library = DOMAINS[domain]
    variables = tuple(Expr(i) for i in range(len(sig.inputs)))
    arrangements = list(permutations(variables)) if len(variables) >= 3 else [
        variables, tuple(reversed(variables)), (variables[0], variables[0]), (variables[1], variables[1]),
    ]
    for _ in range(1500):
        macro = _grow(rng, sig, library, sig.output, depth)
        if not 6 <= macro.size <= 20:
            continue
        roots = [(args, substitute(macro, args)) for args in rng.sample(arrangements, 4)]
        ids = [_identity(domain, sig, term) for _, term in roots]
        if len(set(ids)) != len(roots) or set(ids) & used:
            continue
        if any(_identity(domain, sig, sub) in forbidden
               for _, term in roots for sub in _subprograms(domain, sig, term)):
            continue
        if any(len(set(_table(term, sig))) <= 1 for _, term in roots):
            continue
        definition = macro.json()
        rewritten = [Expr(MACRO, args).json() for args, _ in roots]
        used.update(ids)
        return {"kind": "abstraction", "domain": domain, "signature": sig.json(),
                "public": {"programs": [term.json() for _, term in roots], "definition_signature": sig.json()},
                "target": None, "answer": {"definition": definition, "rewrites": rewritten}, "semantics": ids}
    raise ValueError(f"not enough distinct {domain} abstraction groups")


def generate(seed, per_kind=(16, 3, 4)):
    """Reserve evaluation identities first, with a whole mechanism domain held out."""
    rng = Random(seed)
    used = set()
    results = {}
    for split, count in zip(("confirmation", "development", "train"), reversed(per_kind), strict=True):
        depth = 4
        induction = ["field", "boundary", "pointer", "boolean"]
        if split == "confirmation":
            induction[-1] = "transducer"
        domain_order = ("boolean", "field")
        banks = {d: _bank(rng, d, SIGNATURES[d], max(count, 12), depth) for d in induction}
        forbidden = used.copy() if split == "train" else set()
        rows = []
        for kind in KINDS:
            domains = cycle(domain_order if kind == "abstraction" else induction)
            for domain in (next(domains) for _ in range(count)):
                item = (_abstraction(rng, domain, used, forbidden, depth) if kind == "abstraction"
                        else _synthesis(rng, domain, kind, banks[domain], used, forbidden))
                item["split"] = split
                item["id"] = sha256_json([kind, domain, item["public"]])
                if not score(item, item["answer"])["pass"]:
                    raise ValueError("generator failed independent checking")
                rows.append(item)
        results[split] = rows
    validate_splits(results)
    return results


def validate_splits(suite):
    identities, documents = set(), set()
    for split in ("train", "development", "confirmation"):
        for item in suite[split]:
            if (item["split"] != split or item["id"] in documents
                    or set(item["semantics"]) & identities
                    or (split != "confirmation" and item["domain"] == "transducer")):
                raise ValueError("creative-induction split integrity")
            identities.update(item["semantics"])
            documents.add(item["id"])


def prompt(item):
    if item["kind"] == "conceptarc":
        return ("Infer one grid transformation from the examples. Return only a JSON object with key 'outputs' "
                "containing one output grid per test input, in order.\n" + canonical_json(item["public"]))
    domain = item["domain"]
    primitives = {name: {**op.signature.json(), "meaning": MEANINGS[name]} for name, op in DOMAINS[domain].items()}
    context = {"task": item["kind"], "domain": domain, "signature": item["signature"],
               "primitive_operations": primitives, **item["public"]}
    if item["kind"] == "abstraction":
        instructions = (
            'Invent one function named macro and use it in all four programs. Return {"definition":AST,'
            '"rewrites":[AST,AST,AST,AST]}. The definition uses the given signature and only existing primitives. '
            'A rewrite may call {"op":"macro","args":[...]}. Preserve the outputs of every program. The definition '
            "plus rewrites must have fewer total AST nodes than the original programs. "
            "Each variable or call is one node."
        )
    else:
        instructions = (
            'Return {"program":AST} solving the complete rule. Use only the supplied primitives. '
            "The repaired program must satisfy the supplied observations and counterexample."
            if item["kind"] == "repair" else
            'Infer the rule from the input and output examples. Return {"program":AST} using the supplied primitives.'
        )
    return f"{instructions} {SYNTAX} Reply with only the JSON object.\n{canonical_json(context)}"


def score(item, answer):
    if not isinstance(answer, dict):
        return {"pass": False, "status": "malformed", "cases": 0}
    if item["kind"] == "conceptarc":
        predictions = answer.get("outputs")
        actual = item["target"]
        good = isinstance(predictions, list) and len(predictions) == len(actual)
        # Canonical JSON equality rules out floating-point or boolean colours.
        correct = 0
        if good:
            correct = sum(canonical_json(x) == canonical_json(y) for x, y in zip(predictions, actual, strict=True))
        return {"pass": correct == len(actual), "status": "scored" if good else "malformed",
                "cases": len(actual), "correct_cases": correct}
    domain = item["domain"]
    sig = Signature(tuple(item["signature"]["inputs"]), item["signature"]["output"])
    library = DOMAINS[domain]
    try:
        if item["kind"] != "abstraction":
            if set(answer) != {"program"}:
                raise ValueError("program envelope")
            solution = parse(answer["program"], limit=64)
            if type_of(solution, sig.inputs, library) != sig.output:
                raise ValueError("output type")
            receipt = verify(domain, sig, solution, parse(item["target"]))
            return {"pass": receipt["status"] == "finite_exhaustive", "status": receipt["status"],
                    "cases": receipt["cases"], "receipt_id": receipt["receipt_id"]}
        if set(answer) != {"definition", "rewrites"} or not isinstance(answer["rewrites"], list):
            raise ValueError("abstraction envelope")
        definition = parse(answer["definition"], limit=48)
        if type_of(definition, sig.inputs, library) != sig.output:
            raise ValueError("macro output type")
        rewrites = [parse(value, limit=48) for value in answer["rewrites"]]
        originals = [parse(value) for value in item["public"]["programs"]]
        if len(rewrites) != len(originals):
            raise ValueError("rewrite count")
        extended = {**library, MACRO: Operation(sig, definition)}
        if any(MACRO not in set(operators(r)) or type_of(r, sig.inputs, extended) != sig.output for r in rewrites):
            raise ValueError("rewrite must use typed macro")
        checks = [verify(domain, sig, a, b, {MACRO: definition}) for a, b in zip(rewrites, originals, strict=True)]
        exact = all(r["status"] == "finite_exhaustive" for r in checks)
        saving = sum(a.size - b.size for a, b in zip(originals, rewrites, strict=True)) - definition.size
        return {"pass": exact and saving > 0, "status": ("finite_exhaustive" if exact else "refuted"),
                "nodes_saved": saving, "cases": sum(r["cases"] for r in checks),
                "receipt_id": sha256_json([r["receipt_id"] for r in checks])}
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return {"pass": False, "status": "invalid_program", "cases": 0}


def score_reply(item, text):
    return score(item, first_json_object(text))


def load_conceptarc(path, limit=3):
    candidates = defaultdict(list)
    for file in sorted(path.rglob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {"train", "test"} or not data["test"]:
            continue
        size = sum(len(canonical_json(pair)) for pair in [*data["train"], *data["test"]])
        candidates[file.parent.name].append((size, file, data))
    selected = []
    groups = sorted(candidates)
    if len(groups) < limit:
        raise ValueError("ConceptARC checkout does not contain enough distinct concept groups")
    for group in groups[:limit]:
        _, file, data = min(candidates[group])
        target = [pair["output"] for pair in data["test"]]
        public = {"examples": data["train"], "test_inputs": [pair["input"] for pair in data["test"]]}
        selected.append({"id": sha256_json(public), "kind": "conceptarc", "split": "transfer",
                         "source": file.relative_to(path).as_posix(), "public": public, "target": target})
    return selected
