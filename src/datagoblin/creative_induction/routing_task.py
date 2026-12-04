"""Counterfactual action supervision for the creativity gym solver portfolio."""

from __future__ import annotations

from itertools import combinations

from datagoblin.hashing import sha256_json
from datagoblin.hillclimb.agonist_worker import first_json_object
from datagoblin.serialization import canonical_json

from . import creativity
from .archive import anti_unify
from .language import DOMAINS, Expr, Signature, parse
from .search import synthesize

ACTION_HELP = {
    "enumerate": "Enumerate typed programs consistent with the observed examples.",
    "quotient": "Merge programs that agree on the observed examples while searching.",
    "repair": "Include the supplied counterexample and search for a consistent replacement.",
    "compress": "Use anti-unification to find a shared macro and replace repeated expressions.",
    "stop": "Abstain when no applicable option is useful.",
}


def _bind(pattern, term, bindings):
    if isinstance(pattern.name, int):
        return bindings.setdefault(pattern.name, term) == term
    return pattern.name == term.name and len(pattern.args) == len(term.args) and all(
        _bind(a, b, bindings) for a, b in zip(pattern.args, term.args, strict=True)
    )


def _compress(task, signature, library):
    source = [parse(x) for x in task["public"]["programs"]]
    proposals = []
    attempted = 0
    for first, second in combinations(source, 2):
        attempted += 1
        definition, types, _, _ = anti_unify(first, second, signature.inputs, library)
        if signature.inputs[:len(types)] != types:
            continue
        rewrites = []
        for expr in source:
            bindings = {}
            if not _bind(definition, expr, bindings):
                break
            argument_list = tuple(bindings.get(i, Expr(i)) for i in range(len(signature.inputs)))
            rewrites.append(Expr(creativity.MACRO, argument_list))
        if len(rewrites) == len(source):
            gain = sum(x.size - y.size for x, y in zip(source, rewrites, strict=True)) - definition.size
            proposals.append((gain, definition, rewrites))
    if not proposals:
        return None, attempted
    _, definition, rewrites = max(proposals, key=lambda row: row[0])
    return {"definition": definition.json(), "rewrites": [r.json() for r in rewrites]}, attempted


def counterfactual(task, action):
    if action == "stop":
        return {"pass": False, "status": "stop", "cases": 0, "search_work": 0}
    kind = task["kind"]
    if (action not in ACTION_HELP or (action == "repair" and kind != "repair")
            or ((action == "compress") != (kind == "abstraction"))):
        return {"pass": False, "status": "inapplicable", "cases": 0, "search_work": 0}
    sig = Signature(tuple(task["signature"]["inputs"]), task["signature"]["output"])
    library = DOMAINS[task["domain"]]
    if action == "compress":
        answer, work = _compress(task, sig, library)
    else:
        observations = {tuple(x): y for x, y in task["public"]["observations"]}
        if action == "repair":
            witness = task["public"]["counterexample"]
            observations[tuple(witness["input"])] = witness["expected"]
        expr, stats = synthesize(sig, tuple(observations.items()), library,
                                 method="flat" if action == "enumerate" else "semantic",
                                 expansion_limit=task["budget"], seconds=2.0, size_limit=16)
        answer = {"program": expr.json()} if expr is not None else None
        work = stats.expansions + stats.evaluations
    return {**creativity.score(task, answer), "search_work": work}


def prompt(task):
    primitive_names = sorted(DOMAINS[task["domain"]])
    visible = {"task": task["kind"], "domain": task["domain"], "signature": task["signature"],
               "primitives": primitive_names, "expansion_cap": task["budget"], **task["public"]}
    return (
        "Choose one tool for this research task. A verifier will run it and check its result. "
        "Return only a JSON object with one key, action. Do not write a program yourself. "
        f"Available actions: {canonical_json(ACTION_HELP)}.\nTask: {canonical_json(visible)}"
    )


def score(task, reply):
    if not isinstance(reply, dict) or set(reply) != {"action"} or not isinstance(reply["action"], str):
        return {"pass": False, "status": "malformed_action", "cases": 0, "search_work": 0}
    name = reply["action"]
    return {**counterfactual(task, name), "action": name}


def score_reply(task, text):
    return score(task, first_json_object(text))


def generate(seed):
    suite = creativity.generate(seed, per_kind=(8, 2, 3))
    for split, tasks in suite.items():
        for i, item in enumerate(tasks):
            item["budget"] = 400 if i % 2 else 1000
            if split != "train":
                item["answer"] = None
                continue
            branches = {action: counterfactual(item, action) for action in ACTION_HELP}
            selected = max(branches, key=lambda a: (branches[a]["pass"], -branches[a]["search_work"], a == "stop"))
            item["answer"] = {"action": selected}
            item["branch_receipt_id"] = sha256_json(branches)
    return suite


def typed_baseline(task):
    return {"synthesis": "quotient", "repair": "repair", "abstraction": "compress"}[task["kind"]]
