import json
from dataclasses import replace
from pathlib import Path

import jsonschema
import pytest

from datagoblin.creative_induction.actions import Action, Outcome, ResearchValue, branch
from datagoblin.creative_induction.actions import replay as replay_action
from datagoblin.creative_induction.archive import Archive, Proposal, anti_unify, as_operations, make_operator
from datagoblin.creative_induction.benchmark import episode, parameters
from datagoblin.creative_induction.distill import emit, load_shard
from datagoblin.creative_induction.lab import Laboratory
from datagoblin.creative_induction.language import DOMAINS, Expr, Signature, checked_run, inputs, parse, substitute
from datagoblin.creative_induction.search import repair
from datagoblin.creative_induction.teacher import proposal
from datagoblin.creative_induction.verify import reference, replay, verify
from datagoblin.creative_induction.worlds import World, make_worlds, op

X, Y = Expr(0), Expr(1)
BIT = Signature(("bit", "bit"), "bit")
LIBRARY = DOMAINS["boolean"]
SCHEMAS = Path(__file__).resolve().parents[2] / "research" / "creative_induction" / "schemas"


def validate_schema(document, name):
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(document, schema)


@pytest.mark.parametrize("domain", list(DOMAINS))
def test_reference_and_interpreter_agree_on_all_primitive_inputs(domain):
    library = DOMAINS[domain]
    for name, primitive in library.items():
        sig = primitive.signature
        tree = Expr(name, tuple(Expr(i) for i in range(len(sig.inputs))))
        for row in inputs(sig):
            assert checked_run(tree, sig, row, library) == reference(tree, row, {})


def test_type_and_fuel_bounds():
    with pytest.raises(ValueError, match="argument types"):
        checked_run(op("xor", X), BIT, (0, 0), LIBRARY)
    with pytest.raises(ValueError, match="unknown operator"):
        checked_run(op("false", X), BIT, (0, 0), LIBRARY)
    with pytest.raises(ValueError, match="fuel"):
        checked_run(op("xor", X, Y), BIT, (0, 0), LIBRARY, fuel=2)
    with pytest.raises(ValueError, match="AST"):
        parse({"var": True})
    with pytest.raises(ValueError, match="AST"):
        parse(op("xor", X, Y).json(), limit=2)


def test_anti_unification_equivalence_and_archive_replay(tmp_path):
    left = op("xor", op("not", X), op("not", X))
    right = op("xor", op("not", Y), op("not", Y))
    pattern, types, left_args, right_args = anti_unify(left, right, BIT.inputs, LIBRARY)
    assert types == ("bit",)
    assert substitute(pattern, left_args) == left
    assert substitute(pattern, right_args) == right
    built = make_operator("boolean", Proposal(pattern, types, 2, ("a", "b"), 3,
                                              ((left, left_args, BIT.inputs), (right, right_args, BIT.inputs))))
    validate_schema(built, "operator")
    archive = Archive(tmp_path)
    archive.add(built)
    archive.add(built)
    parent = built["operator_id"]
    derived = make_operator("boolean", Proposal(op("not", op(parent, X)), types, 0, ("derived",), 2),
                            parents=(parent,), prior_library=as_operations((built,)))
    archive.add(derived)
    assert set(archive.load("boolean")) == {parent, derived["operator_id"]}
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_repair_and_empirical_vs_exhaustive():
    target = op("xor", X, Y)
    samples = (((0, 0), 0),)
    sig = ("boolean", BIT)
    empirical = verify(*sig, X, target, cases=((0, 0),))
    assert empirical["status"] == "empirical"
    assert empirical["semantic_id"] is None
    original = verify(*sig, X, target)
    assert original["counterexample"] == {"input": [0, 1], "expected": 1, "actual": 0}
    replay(original, *sig, X, target)
    found, receipts, failures, work = repair(
        BIT, X, samples, LIBRARY, lambda candidate: verify(*sig, candidate, target),
    )
    assert found is not None
    assert receipts[-1]["status"] == "finite_exhaustive"
    assert failures and work.expansions > 0


def test_research_branches_have_same_initial_state_budget_and_lineage():
    def seek(state, requested, budget):
        assert state == {"observations": []}
        state["observations"].append(requested)
        return Outcome("acquired", state, ResearchValue(acquisition_cost=budget["price"]))

    candidates = [{"type": Action.SEEK_SOURCE, "parameters": {"source": i}} for i in range(2)]
    initial = {"observations": []}
    budget = {"price": 3}
    handlers = {Action.SEEK_SOURCE: seek}
    rows = branch(initial, candidates, budget, handlers, parents=("ancestor",))
    assert initial == {"observations": []}
    assert len({r["state_digest"] for r in rows}) == 1
    assert [r["research_value"]["acquisition_cost"] for r in rows] == [3, 3]
    assert rows[0]["parents"] == ["ancestor"]
    replay_action(rows[0], initial, handlers)


def test_bounded_gym_generator_and_challenge_receipts():
    world = World("boolean", BIT, op("xor", X, Y), "train", "standard", 81)
    gym = Laboratory(world)
    action = {"type": Action.CREATE_GENERATOR, "parameters": {"program": world.target.json(), "seed": 4, "count": 4}}
    status = gym.action({}, action, {"verify_cases": 7})
    assert status["status"] == "budget_exhausted"
    receipt = gym.action({}, action, {"verify_cases": 8})
    assert receipt["status"] == "verified_samples"
    assert receipt["research_value"]["verification_cost"] == 8
    challenge = {"type": Action.CHALLENGE_HYPOTHESIS, "parameters": {"program": X.json()}}
    assert gym.action({}, challenge, {"verify_cases": 8})["status"] == "refuted"


def test_teacher_schema_rejects_untrusted_types_and_operators():
    good = {"type": Action.INDUCE_ABSTRACTION, "parameters": {
        "types": ["bit", "bit"], "definition_ast": op("xor", X, Y).json()}}
    assert proposal(good, "boolean").definition == op("xor", X, Y)
    with pytest.raises(ValueError, match="types"):
        proposal({"type": good["type"], "parameters": {**good["parameters"], "types": [[]]}}, "boolean")
    bad = {**good, "parameters": {**good["parameters"], "definition_ast": op("shell", X, Y).json()}}
    with pytest.raises(ValueError, match="unknown operator"):
        make_operator("boolean", proposal(bad, "boolean"))


def test_split_integrity_semantic_and_document_dedup(tmp_path):
    world = World("boolean", BIT, op("xor", X, Y), "train", "standard", 81)
    test = replace(world, target=op("xor", Y, X), split="confirmation", seed=99)
    assert world.world_id != test.world_id and world.identity == test.identity
    budget = parameters("combined", 2)
    row = {**episode(world, "flat", budget), "regime": "combined", "routed_strategy": "flat"}
    held = {**episode(test, "flat", budget), "regime": "combined", "routed_strategy": "flat"}
    result = emit([[row], [held]], tmp_path, {test.identity}, 2)
    assert result["shards"]["verified_programs"]["records"] == 0
    result = emit([[row], [row], [held]], tmp_path, set(), 2)
    assert result["shards"]["verified_programs"]["records"] == 1
    record, = list(load_shard(tmp_path, "verified_programs"))
    validate_schema(record, "train-record")
    assert record["split"] == "train"
    assert record["root"] == world.world_id
    assert record["loss"]["boundary"] == "response_only"


def test_preregistered_experiment_and_cost_replay():
    world = next(w for w in make_worlds("smoke_eval", (400_022,)) if w.domain == "pointer")
    budget = parameters("combined", 2)
    first = episode(world, "semantic", budget)
    second = episode(world, "semantic", budget)
    assert first["receipt_id"] == second["receipt_id"]
    assert first["exact"] in (0, 1)
    costs = first["costs"]
    a, c, v = budget["prices"]
    assert costs["unit_cost"] == a * costs["acquisition_queries"] + c * (
        costs["synthesis_expansions"] + costs["internal_evaluations"]) + v * costs["verifier_evaluations"]
    assert costs["synthesis_expansions"] <= budget["expansions"]


def test_tinker_teacher_uses_scoped_key_and_pins_public_settings(monkeypatch):
    from datagoblin.creative_induction.teacher import TINKER_MODEL, TINKER_URL, Teacher

    for name in ("INKY_BASE_URL", "INKY_MODEL", "INKY_API_KEY", "INKY_CONTEXT_LENGTH",
                 "INKY_MAX_CONCURRENT", "INKY_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TINKER_API_KEY", "fixture-key")
    config = Teacher.env()
    assert (config.url, config.model, config.provider) == (TINKER_URL, TINKER_MODEL, "tinker")
    assert config.api_key == "fixture-key"
    assert "fixture-key" not in repr(config)
    assert "fixture-key" not in repr(config.public_settings())

    monkeypatch.setenv("INKY_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("INKY_MODEL", "external-model")
    config = Teacher.env()
    assert config.provider == "openai_compatible"
    assert config.api_key is None
    monkeypatch.setenv("INKY_API_KEY", "external-key")
    assert Teacher.env().api_key == "external-key"


def test_hosted_teacher_checks_response_and_accounts_usage(monkeypatch):
    from datagoblin.creative_induction import teacher

    monkeypatch.setenv("INKY_BASE_URL", teacher.TINKER_URL)
    monkeypatch.setenv("INKY_MODEL", teacher.TINKER_MODEL)
    monkeypatch.setenv("INKY_API_KEY", "fixture-key")
    monkeypatch.setenv("INKY_MAX_TOKENS", "128")
    value = {"type": "INDUCE_ABSTRACTION", "parameters": {
        "types": ["bit", "bit"], "definition_ast": op("not", op("xor", X, Y)).json(),
    }}

    def response(config, request, timeout):
        assert config.api_key == "fixture-key"
        assert request["max_tokens"] == 128
        return {"model": teacher.TINKER_MODEL, "usage": {"prompt_tokens": 42, "completion_tokens": 54},
                "choices": [{"message": {"content": json.dumps(value), "reasoning_content": "fixture-private"},
                             "finish_reason": "stop"}]}

    monkeypatch.setattr(teacher, "_tinker_post", response)
    summary, records = teacher.collect(["boolean", "field"], calls=2, completion_cap=128)
    assert (summary["requests"], summary["responses"], summary["verified"]) == (1, 1, 1)
    assert summary["prompt_tokens"] + summary["completion_tokens"] == 96
    assert summary["malformed_rate"] == 0.0
    assert "fixture-private" not in repr(summary)
    assert records[0]["verification_receipts"][0]["status"] == "finite_exhaustive"
    assert summary["receipts"][0]["response_sha256"] in records[0]["discovery_provenance"]
