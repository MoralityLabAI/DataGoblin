"""Bound the CI-13 actions to a finite evaluator, an archive and an evidence catalog."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from random import Random

from datagoblin.hashing import sha256_json

from .actions import Action, Outcome, ResearchValue, execute
from .archive import Proposal, make_operator
from .language import DOMAINS, Expr, inputs, operators, parse, run, type_of
from .search import repair, synthesize
from .verify import reference, verify


@dataclass
class Laboratory:
    world: object
    abstractions: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)

    def action(self, state, action, budget, *, parents=()):
        handlers = {
            Action.SEEK_SOURCE: self._source, Action.TRACE_PROVENANCE: self._provenance,
            Action.PROPOSE_HYPOTHESIS: self._propose, Action.CHALLENGE_HYPOTHESIS: self._verify,
            Action.CREATE_EVAL: self._generate, Action.MUTATE_EVAL: self._mutate,
            Action.CREATE_GENERATOR: self._generate, Action.INVENT_STRATEGY: self._strategy,
            Action.COMPOSE_OPERATORS: self._propose, Action.INDUCE_ABSTRACTION: self._induce,
            Action.CHANGE_REPRESENTATION: self._represent, Action.RUN_EXPERIMENT: self._search,
            Action.REQUEST_VERIFICATION: self._verify, Action.REPAIR_ABSTRACTION: self._repair,
            Action.TRANSFER_DISCOVERY: self._verify, Action.ALLOCATE_TRAINING: self._allocate,
            Action.RETIRE_OPERATOR: self._retire,
        }
        return execute(state, action, budget, handlers, parents=parents)

    @property
    def primitives(self):
        return DOMAINS[self.world.domain]

    @property
    def library(self):
        return {**self.primitives, **self.abstractions}

    @property
    def definitions(self):
        return {symbol: op.implementation for symbol, op in self.abstractions.items()}

    def _term(self, parameters):
        expr = parse(parameters["program"])
        sig = self.world.signature
        if type_of(expr, sig.inputs, self.library) != sig.output:
            raise ValueError("wrong program output type")
        return expr

    def _source(self, state, parameters, budget):
        source = self.sources.get(parameters.get("source"))
        if source is None:
            return Outcome("source_missing")
        if source["price"] > budget.get("acquisition", 0):
            return Outcome("budget_exhausted")
        return Outcome("acquired", {"observation": source["observation"], "source": parameters["source"]},
                       ResearchValue(acquisition_cost=source["price"]))

    def _provenance(self, state, parameters, budget):
        source = self.sources.get(parameters.get("source"))
        return Outcome("source_missing") if source is None else Outcome("traced", {"provenance": source["provenance"]})

    def _propose(self, state, parameters, budget):
        expr = self._term(parameters)
        return Outcome("typed_proposal", {"program": expr.json(), "evidence_status": "proposed"},
                       ResearchValue(reasoning_cost=expr.size))

    def _check(self, candidate):
        return verify(self.world.domain, self.world.signature, candidate, self.world.target, self.definitions)

    def _verify(self, state, parameters, budget):
        if 2 * len(inputs(self.world.signature)) > budget.get("verify_cases", 0):
            return Outcome("budget_exhausted")
        receipt = self._check(self._term(parameters))
        gain = int(receipt["status"] == "finite_exhaustive")
        return Outcome(receipt["status"], {"verification": receipt},
                       ResearchValue(verified_capability_gain=gain, verification_cost=receipt["evaluations"]))

    def _generate(self, state, parameters, budget):
        expr = self._term(parameters)
        seed, count = parameters["seed"], parameters["count"]
        if type(seed) is not int or type(count) is not int or not 1 <= count <= 64:
            raise ValueError("bounded generator requires integer seed and count")
        candidates = list(inputs(self.world.signature))
        Random(seed).shuffle(candidates)
        picked = candidates[:count]
        if 2 * len(picked) > budget.get("verify_cases", 0):
            return Outcome("budget_exhausted")
        examples = []
        for row in picked:
            expected = reference(expr, row, self.definitions)
            if run(expr, row, self.library) != expected:
                return Outcome("interpreter_disagreement", {"witness": list(row)},
                               ResearchValue(verification_cost=2 * (len(examples) + 1)))
            examples.append([list(row), expected])
        return Outcome("verified_samples", {"generator": parameters, "examples": examples,
                                            "sample_digest": sha256_json(examples)},
                       ResearchValue(verification_cost=2 * len(picked)))

    def _mutate(self, state, parameters, budget):
        term = self._term(parameters)
        mutation = parameters["unary_operator"]
        if mutation not in self.library:
            raise ValueError("unknown eval mutation")
        mutated = Expr(mutation, (term,))
        return self._generate(state, {**parameters, "program": mutated.json()}, budget)

    def _strategy(self, state, parameters, budget):
        method = parameters.get("method")
        if method not in {"flat", "beam", "semantic"}:
            raise ValueError("unknown bounded strategy")
        return Outcome("typed_proposal", {"method": method})

    def _induce(self, state, parameters, budget):
        expr = parse(parameters["program"])
        signature = self.world.signature
        parents = sorted(set(operators(expr)) - self.primitives.keys())
        limit = 4 * len(inputs(signature))
        if limit > budget.get("verify_cases", 0):
            return Outcome("budget_exhausted")
        result = make_operator(self.world.domain, Proposal(expr, signature.inputs, 0, ("action",), expr.size),
                               parents=parents, prior_library=self.abstractions)
        return Outcome("finite_exhaustive", {"operator": result},
                       ResearchValue(reasoning_cost=expr.size,
                                     verification_cost=result["discovery_cost"]["independent_evaluations"]))

    def _represent(self, state, parameters, budget):
        expr = self._term(parameters)
        rows = _samples(state)
        count = min(len(rows), budget.get("expansions", 0))
        if count <= 0:
            return Outcome("budget_exhausted")
        probes = [row for row, _ in islice(rows, count)]
        outputs = [run(expr, row, self.library) for row in probes]
        return Outcome("empirical", {"probe_digest": sha256_json(probes), "output_digest": sha256_json(outputs)},
                       ResearchValue(experimental_cost=count))

    def _search(self, state, parameters, budget):
        expr, cost = synthesize(self.world.signature, _samples(state), self.library, method=parameters["method"],
                                expansion_limit=budget["expansions"], seconds=budget.get("seconds", 2))
        status = "observation_match" if expr is not None else cost.stop
        return Outcome(status, {"program": expr.json() if expr is not None else None},
                       ResearchValue(reasoning_cost=cost.evaluations, experimental_cost=cost.expansions))

    def _repair(self, state, parameters, budget):
        checks = 2 * len(inputs(self.world.signature))
        rounds = min(3, budget.get("verify_cases", 0) // checks - 1)
        if rounds < 0:
            return Outcome("budget_exhausted")
        program, receipts, failures, cost = repair(self.world.signature, self._term(parameters), _samples(state),
                                                   self.library, self._check, rounds=rounds,
                                                   expansion_limit=budget["expansions"],
                                                   seconds=budget.get("seconds", 2))
        return Outcome("finite_exhaustive" if program is not None else "unresolved",
                       {"program": program.json() if program is not None else None,
                        "checks": receipts, "known_counterexamples": failures},
                       ResearchValue(verified_capability_gain=int(program is not None),
                                     experimental_cost=cost.expansions, reasoning_cost=cost.evaluations,
                                     verification_cost=sum(item["evaluations"] for item in receipts)))

    def _allocate(self, state, parameters, budget):
        amount = parameters.get("updates")
        if type(amount) is not int or not 0 < amount <= budget.get("training_updates", 0):
            return Outcome("budget_exhausted")
        return Outcome("training_reservation", {"updates": amount})

    def _retire(self, state, parameters, budget):
        operator = parameters.get("operator")
        if operator not in self.abstractions:
            return Outcome("operator_missing")
        return Outcome("retirement_proposed", {"operator": operator})


def _samples(state):
    return tuple((tuple(row), value) for row, value in state["observations"])
