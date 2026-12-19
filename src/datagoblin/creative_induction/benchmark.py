"""Matched-budget CI-13 comparison and counterfactual supervision."""

from __future__ import annotations

from collections import defaultdict
from random import Random
from time import monotonic

from datagoblin.hashing import sha256_json

from .actions import Action, Outcome, ResearchValue, branch
from .archive import Proposal, as_operations, discover, make_operator, parameterize
from .language import DOMAINS, Expr, inputs, operators
from .search import Work, synthesize
from .verify import reference, verify
from .worlds import SPECS

ARMS = ("flat", "beam", "semantic", "handcrafted", "random", "frequency", "compression", "learned",
        "teacher", "hybrid", "classical")
REGIMES = {
    "external": {"observations": 4, "expansions": 2400, "prices": [16, 1, 1]},
    "internal": {"observations": 24, "expansions": 300, "prices": [1, 8, 1]},
    "combined": {"observations": 8, "expansions": 1000, "prices": [8, 4, 2]},
}
LIBRARY_ARMS = ("handcrafted", "random", "frequency", "compression", "learned", "teacher")
ACTIONS = {"semantic": Action.CHANGE_REPRESENTATION, "classical": Action.INVENT_STRATEGY,
           **dict.fromkeys(LIBRARY_ARMS, Action.INDUCE_ABSTRACTION)}


def parameters(regime, seconds):
    return {**REGIMES[regime], "seconds": seconds, "size": 8, "beam_width": 8}


def _fit_table(signature, samples):
    """Complete a finite lookup table with a fixed numeric mode tie-break."""
    from collections import Counter

    known = dict(samples)
    mode = min(Counter(known.values()).items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return tuple(known.get(row, mode) for row in inputs(signature))


def _classical_program(world, observations, budget, library):
    """Bounded ANF/low-degree polynomial, graph and finite-system baselines."""
    domain = world.domain
    x = Expr(0)
    y = Expr(1) if len(world.signature.inputs) >= 2 else None
    z = Expr(2) if len(world.signature.inputs) >= 3 else None
    leaves = tuple(Expr(i) for i, typ in enumerate(world.signature.inputs) if typ == world.signature.output)

    def op(name, *args):
        return Expr(name, args)

    if domain == "boolean":
        terms = [op("one"), x, y, z, op("and", x, y), op("and", x, z), op("and", y, z),
                 op("and", x, op("and", y, z))]
        # Gaussian elimination over GF(2), high-degree coefficients free and zero.
        rows = []
        for sample, value in observations:
            coefficients = 1 | sum(v << (i + 1) for i, v in enumerate(sample))
            for index, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), 4):
                coefficients |= (sample[a] * sample[b]) << index
            rows.append(coefficients | (sample[0] * sample[1] * sample[2] << 7) | (value << 8))
        return _anf_fit(rows, terms, library, budget)
    if domain == "field":
        atoms = (x, y, op("mul", x, x), op("mul", x, y), op("mul", y, y))
        candidates = [*atoms, *(op("neg", a) for a in atoms)]
        for a in atoms:
            for b in atoms:
                candidates.extend((op("add", a, b), op("add", a, op("neg", b))))
    elif domain == "graph":
        a, b = op("reverse", x), op("square", x)
        symmetric = op("union", x, a)
        candidates = [x, a, b, symmetric, op("intersect", x, a), op("square", symmetric),
                      op("union", a, b), op("square", b), op("union", x, b)]
    elif domain == "pointer":
        candidates = [y, op("zero_node")]
        for start in (y, op("rotate", y), op("zero_node")):
            for _ in range(4):
                start = op("follow", x, start)
                candidates.extend((start, op("rotate", start), op("rotate", op("rotate", start))))
    elif domain == "transducer":
        candidates = [y]
        for start in (y, op("shift", y), op("invert", y)):
            for _ in range(3):
                start = op("run", x, start)
                candidates.extend((start, op("invert", start), op("shift", start)))
    elif domain == "boundary":
        candidates = [op("parity", a) for a in (x, y, op("cut", x, y), op("join", x, y),
                                               op("cut", op("flip", x), y), op("cut", x, op("flip", y)),
                                               op("cut", op("join", x, y), y))]
    elif domain == "storyworld":
        next_states = [x]
        candidates = [op("visited", x)]
        for _ in range(3):
            next_states = [op(a, b) for a in ("collect", "unlock", "pass") for b in next_states]
            candidates.extend(op("visited", state) for state in next_states)
    else:
        candidates = []
    return _first_match(world, (*leaves, *candidates), observations, budget, library)


def _anf_fit(rows, terms, library, budget):
    work = Work()
    pivots = {}
    for row in rows:
        mask = row
        for pos, pivot in pivots.items():
            work.expansions += 1
            if (mask >> pos) & 1:
                mask ^= pivot
        if mask & 255:
            pos = ((mask & 255) & -(mask & 255)).bit_length() - 1
            pivots[pos] = mask
        elif mask:
            return None, work
    coefficients = 0
    for pos, pivot in sorted(pivots.items(), reverse=True):
        if (pivot >> 8) ^ ((coefficients & pivot).bit_count() % 2):
            coefficients |= 1 << pos
    selected = [term for i, term in enumerate(terms) if (coefficients >> i) & 1]
    result = selected[0] if selected else Expr("not", (Expr("one"),))
    for term in selected[1:]:
        result = Expr("xor", (result, term))
    if work.expansions > budget["expansions"] or set(operators(result)) - library.keys():
        return None, work
    work.stop = "matched_observations"
    return result, work


def _first_match(world, candidates, observations, budget, library):
    work = Work()
    for expr in dict.fromkeys(candidates):
        if work.expansions >= budget["expansions"]:
            work.stop = "expansion_limit"
            break
        if set(operators(expr)) - library.keys():
            continue
        work.expansions += 1
        for row, expected in observations:
            work.evaluations += 1
            if reference(expr, row, {}) != expected:
                break
        else:
            work.stop = "matched_observations"
            return expr, work
    return None, work


def episode(world, arm, budget, records=()):
    started = monotonic()
    public = world.public()
    observations = world.observations(budget["observations"])
    base = {name: DOMAINS[world.domain][name] for name in public["primitives"]}
    usable = [record for record in records if set(operators(_ast(record))) <= base.keys()]
    macros = as_operations(usable)
    library = {**macros, **base}
    definitions = {key: op.implementation for key, op in macros.items()}
    mode = arm if arm in {"flat", "beam"} else "semantic"
    if arm == "classical":
        result, work = _classical_program(world, observations, budget, library)
    else:
        result, work = synthesize(world.signature, observations, library, method=mode,
                                  size_limit=budget["size"], expansion_limit=budget["expansions"],
                                  beam_width=budget["beam_width"], seconds=budget["seconds"])
    receipt = None
    exact, unseen_correct, unseen_total, checks = 0, 0, 0, 0
    if result is not None:
        receipt = verify(world.domain, world.signature, result, world.target, definitions)
        exact = int(receipt["status"] == "finite_exhaustive")
    if result is not None or arm == "classical":
        rows = inputs(world.signature)
        observed = dict(observations)
        table = _fit_table(world.signature, observations) if result is None else None
        expected_values = []
        for index, row in enumerate(rows):
            if row in observed:
                continue
            unseen_total += 1
            prediction = table[index] if table is not None else reference(result, row, definitions)
            truth = reference(world.target, row, {})
            checks += 1 if table is not None else 2
            unseen_correct += int(prediction == truth)
            expected_values.append([row, prediction, truth])
        if table is not None:
            exact = int(unseen_correct == unseen_total)
            receipt = {"checker": "independent-table-v1", "status": "finite_exhaustive" if exact else "refuted",
                       "cases": len(rows), "evaluations": checks, "digest": sha256_json(expected_values)}
    else:
        unseen_total = len(inputs(world.signature)) - len(observations)
    costs = {"acquisition_queries": len(observations), "synthesis_expansions": work.expansions,
             "internal_evaluations": work.evaluations, "verifier_evaluations":
             (receipt["evaluations"] if receipt else 0) + (checks if result is not None else 0),
             "teacher_tokens": 0, "retained_programs": work.retained}
    costs["unit_cost"] = price(costs, budget)
    result_doc = {"world_id": world.world_id, "domain": world.domain, "split": world.split, "control": world.control,
                  "arm": arm, "semantic_target": world.identity, "public": public,
                  "observations": [[list(row), value] for row, value in observations],
                  "program": result.json() if result is not None else None,
                  "definitions": {key: expr.json() for key, expr in definitions.items()},
                  "operators": [r["operator_id"] for r in usable],
                  "exact": exact, "unseen_correct": unseen_correct, "unseen_total": unseen_total,
                  "stop": work.stop, "verification": receipt, "costs": costs,
                  "wall_seconds": round(monotonic() - started, 6)}
    body = {key: value for key, value in result_doc.items() if key != "wall_seconds"}
    return {**result_doc, "receipt_id": sha256_json(body)}


def price(costs, budget):
    acquisition, computation, verifier = budget["prices"]
    return (acquisition * costs["acquisition_queries"]
            + computation * (costs["synthesis_expansions"] + costs["internal_evaluations"])
            + verifier * costs["verifier_evaluations"])


def _ast(record):
    from .language import parse

    return parse(record["definition_ast"])


def _solution_examples(calibration, seconds):
    examples = defaultdict(list)
    bills = []
    for world in calibration:
        # Independent recovery from paid labeled observations of the public calibration cohort.
        budget = {**parameters("combined", seconds), "observations": 4,
                  "expansions": 4000, "size": 9}
        row = episode(world, "semantic", budget)
        if not row["exact"]:
            budget["observations"] = len(inputs(world.signature))
            row2 = episode(world, "semantic", budget)
            bills.append(row)
            row = row2
        bills.append(row)
        if row["exact"] and row["program"] is not None:
            from .language import parse

            examples[world.domain].append((parse(row["program"]), world.signature, world.world_id))
    return examples, bills


def fit(calibration, development, seconds, seed, teacher_records):
    train = {}
    for world in calibration:
        train.setdefault((world.domain, world.identity), world)
    examples, source_cost = _solution_examples(train.values(), seconds)
    all_records, choices = defaultdict(dict), {}
    offline = {"source_runs": source_cost, "ranking_runs": [], "routing_runs": [],
               "proposals_considered": {}, "induction_work": defaultdict(dict)}
    for domain, spec in SPECS.items():
        domain_samples = examples[domain]
        general = discover(domain, domain_samples, generalize=True)
        exact = discover(domain, domain_samples, generalize=False)
        body, args = parameterize(spec[-1], tuple(spec[0][0].split()))
        baseline = Proposal(body, args, 0, ("preregistered_handcrafted",), 0)
        ranked = sorted(general, key=lambda p: (p.compression, p.support, p.definition.size), reverse=True)
        frequent = sorted(exact, key=lambda p: (p.support, p.definition.size), reverse=True)
        randomly = list(exact)
        Random(f"{seed}:{domain}").shuffle(randomly)
        groups = {"handcrafted": [baseline], "random": randomly[:1], "frequency": frequent[:1],
                  "compression": ranked[:1], "learned": ranked[:4]}
        offline["proposals_considered"][domain] = len(general)
        for arm, proposals in groups.items():
            created = [make_operator(domain, p) for p in proposals]
            offline["induction_work"][arm][domain] = {
                "work": proposals[0].work if proposals else 0,
                "checks": sum(r["discovery_cost"]["independent_evaluations"] for r in created),
            }
            all_records[arm][domain] = created
    for record in teacher_records:
        all_records["teacher"].setdefault(record["domain"], []).append(record)
    ranking_worlds = [w for w in development if w.domain in SPECS]
    for regime in REGIMES:
        budget = parameters(regime, seconds)
        for world in ranking_worlds:
            incumbent = episode(world, "semantic", budget)
            offline["routing_runs"].append({"regime": regime, **incumbent})
            alternatives = all_records["learned"][world.domain]
            by_operator = {}
            for record in alternatives:
                result = episode(world, "learned", budget, [record])
                offline["ranking_runs"].append({"regime": regime, **result})
                reward = incumbent["costs"]["unit_cost"] - result["costs"]["unit_cost"]
                gain = result["exact"] - incumbent["exact"]
                by_operator[record["operator_id"]] = (gain, reward)
            selected = max(by_operator, key=by_operator.get) if by_operator else None
            if selected is not None and by_operator[selected] > (0, 0):
                choices[regime, world.domain, "learned"] = [selected]
            options = []
            for arm in ("flat", "beam", "semantic", "handcrafted", "compression", "classical"):
                result = incumbent if arm == "semantic" else episode(world, arm, budget,
                                                                     all_records[arm].get(world.domain, ()))
                if arm != "semantic":
                    offline["routing_runs"].append({"regime": regime, **result})
                options.append((result["exact"], -result["costs"]["unit_cost"], arm))
            choices[regime, world.domain, "hybrid"] = max(options)[2]
    return dict(all_records), choices, offline


def match_arms(world, regime, seconds, libraries, choices, teacher_available):
    budget = parameters(regime, seconds)
    rows = []
    for arm in ARMS:
        if arm == "teacher" and not teacher_available:
            continue
        strategy = choices.get((regime, world.domain, arm), "semantic") if arm == "hybrid" else arm
        records = libraries.get(strategy, {}).get(world.domain, ())
        if arm == "learned":
            selected = choices.get((regime, world.domain, arm), ())
            records = [record for record in records if record["operator_id"] in selected]
        result = episode(world, strategy, budget, records)
        rows.append({**result, "arm": arm, "routed_strategy": strategy, "regime": regime})
    return rows


def counterfactuals(rows, budget, *, parents=()):
    public = {"research_state": rows[0]["public"], "observations": rows[0]["observations"]}
    actions = [{"type": ACTIONS.get(row["arm"], Action.RUN_EXPERIMENT).value, "parameters": {"arm": row["arm"]}}
               for row in rows]
    actions.append({"type": Action.STOP.value, "parameters": {}})
    by_arm = {row["arm"]: row for row in rows}

    def measured(_, parameters, common_budget):
        row = by_arm[parameters["arm"]]
        cost = row["costs"]
        prices = common_budget["prices"]
        return Outcome("executed", {"experiment_receipt": row["receipt_id"], "verification_status":
                                    (row["verification"] or {}).get("status", "unsolved")},
                       ResearchValue(verified_capability_gain=row["exact"],
                                     acquisition_cost=prices[0] * cost["acquisition_queries"],
                                     reasoning_cost=prices[1] * cost["internal_evaluations"],
                                     experimental_cost=prices[1] * cost["synthesis_expansions"],
                                     verification_cost=prices[2] * cost["verifier_evaluations"]))

    actions_rows = branch(public, actions, budget, dict.fromkeys(set(ACTIONS.values()) | {Action.RUN_EXPERIMENT},
                                                               measured), parents=parents)
    return public, actions_rows


def compact(row):
    return {field: row[field] for field in ("arm", "world_id", "domain", "control", "regime",
                                            "exact", "unseen_correct", "unseen_total", "costs",
                                            "wall_seconds", "receipt_id")}
