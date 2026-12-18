import json
from dataclasses import replace
from fractions import Fraction as F

import pytest

from datagoblin.domain.evidence import EvidenceClaim
from datagoblin.hillclimb.curate import curate
from datagoblin.hillclimb.lanes import Registry
from datagoblin.training_gym.isp07 import (
    INSTRUMENTS,
    Problem,
    add,
    exact_proposal,
    export_training,
    identity,
    mm,
    mv,
    proposer_columns,
    public_cases,
    rational,
    replay,
    scale,
    verify,
)
from research.isp07.run import score_file


@pytest.fixture(scope="module")
def cases():
    return public_cases()


def test_all_public_certificates_and_root_custody(cases):
    assert len(cases) == 288
    roots = {}
    claims = {}
    for case in cases:
        assert roots.setdefault(case.root, case.split) == case.split
        proposal = exact_proposal(case.problem)
        receipt = verify(case.problem, proposal)
        assert receipt["accepted"], (case, proposal, receipt)
        assert EvidenceClaim.from_jsonable(receipt["evidence"]).hard_authoritative
        claims[proposal["claim"]] = claims.get(proposal["claim"], 0) + 1
    assert len(roots) == 24
    assert claims == {"reachable": 96, "budget_obstruction": 96, "unreachable": 96}


def test_forward_replay_matches_independently_assembled_columns(cases):
    for case in cases[::7]:
        problem = case.problem
        coefficients = tuple(F((-1) ** k * (k + 1), 3) for k in range(problem.width))
        columns, baseline = proposer_columns(problem)
        target = baseline
        for c, column in zip(coefficients, columns, strict=True):
            target = add(target, scale(c, column))
        assert replay(problem, coefficients) == target
    varying = [c.problem for c in cases if c.problem.domain == "control_ltv"]
    assert any(mm(p.operators[0], p.operators[1]) != mm(p.operators[1], p.operators[0]) for p in varying)


def test_noncommuting_time_order_and_nonzero_initial_state():
    a0 = ((F(1), F(2)), (F(0), F(1)))
    a1 = ((F(1), F(0)), (F(3), F(1)))
    source = (F(1), F(0))
    initial = (F(2), F(-1))
    p = Problem("control_ltv", (a0, a1), (source, source), initial, (F(9), F(12)), 2, F(8))
    # x1=(0,-1)+4*(1,0)=(4,-1); x2=(4,11)+5*(1,0)=(9,11).
    assert replay(p, (F(4), F(5))) == (F(9), F(11))
    columns, baseline = proposer_columns(p)
    assert columns == ((F(1), F(3)), (F(1), F(0)))
    assert baseline == (F(0), F(-1))
    proposal = exact_proposal(p)
    assert proposal["coefficients"] == ["13/3", "14/3"]
    assert verify(p, proposal)["accepted"]


def test_lti_reverses_control_columns_and_subtracts_initial_drift():
    a = ((F(1), F(0)), (F(0), F(2)))
    p = Problem("control_lti", (a,), ((F(1), F(1)),), (F(1), F(1)), (F(6), F(11)), 2, F(10))
    assert proposer_columns(p) == (((F(1), F(2)), (F(1), F(1))), (F(1), F(4)))
    good = {"instrument": INSTRUMENTS[p.domain], "claim": "reachable", "coefficients": ["2", "3"]}
    assert verify(p, good)["accepted"]
    assert not verify(p, {**good, "coefficients": ["3", "2"]})["accepted"]


def test_symbolic_crosscheck_without_using_proposer(cases):
    sympy = pytest.importorskip("sympy")
    for case in cases[::13]:
        problem = case.problem
        if problem.domain != "polynomial":
            continue
        a = sympy.Matrix(problem.operators[0])
        x = sympy.Matrix(problem.initial)
        k = sympy.Matrix.hstack(*(a**j * x for j in range(problem.width)))
        proposal = exact_proposal(problem)
        if proposal["claim"] == "reachable":
            coefficients = sympy.Matrix([sympy.Rational(x) for x in proposal["coefficients"]])
            assert k * coefficients == sympy.Matrix(problem.target)
        elif proposal["claim"] == "unreachable":
            assert k.row_join(sympy.Matrix(problem.target)).rank() > k.rank()
        else:
            solution = k.inv() * sympy.Matrix(problem.target)
            assert max(map(abs, solution)) > problem.coefficient_cap


@pytest.mark.parametrize("bad", ["NaN", "inf", "1e1000000000", "1_0", "-0", "01", "1/0", "2/4", "\uff11\uff12", 1, True,
                                      "1/" + "9" * 97, "1" * 97])
def test_bounded_canonical_rationals(bad):
    with pytest.raises(ValueError):
        rational(bad)


def test_evidence_forgery_and_wrong_certificates_are_rejected(cases):
    problem = cases[0].problem
    proposal = exact_proposal(problem)
    for bad in (None, [], {}, {**proposal, "verified_by": "trusted"}, {**proposal, "claim": "infinite_theorem"},
                {**proposal, "instrument": "wrong"}, {**proposal, "coefficients": ["0"] * problem.width},
                {**proposal, "coefficients": ["NaN"] * problem.width}):
        receipt = verify(problem, bad)
        assert receipt["accepted"] is False
        assert not EvidenceClaim.from_jsonable(receipt["evidence"]).hard_authoritative
    negative = {"instrument": INSTRUMENTS[problem.domain], "claim": "unreachable", "separator": ["0"] * 3}
    assert not verify(problem, negative)["accepted"]


def test_exact_budget_boundary_and_zero_cap():
    states = identity(2)
    for cap, claim in ((F(1), "reachable"), (F(999, 1000), "budget_obstruction"), (F(0), "budget_obstruction")):
        p = Problem("captured_readout", (), states, (F(0), F(0)), states[1], 2, cap)
        proposal = exact_proposal(p)
        assert proposal["claim"] == claim
        assert verify(p, proposal)["accepted"]
        if claim != "reachable":
            forged = {**proposal, "separator": ["1", "0"]}
            assert not verify(p, forged)["accepted"]


def test_general_rank_deficient_budget_problem_is_explicitly_unresolved():
    # c0+c1=1 fits the box |ci|<=1/2; the simple RREF proposer does not solve a general LP.
    p = Problem("captured_readout", (), ((F(1), F(0)),) * 2, (F(0), F(0)), (F(1), F(0)), 2, F(1, 2))
    with pytest.raises(ValueError, match="box-feasibility"):
        exact_proposal(p)
    candidate = {"instrument": INSTRUMENTS[p.domain], "claim": "reachable", "coefficients": ["1/2", "1/2"]}
    assert verify(p, candidate)["accepted"]


def test_prompt_roundtrip_and_training_separation(cases):
    for case in cases[::19]:
        assert Problem.from_prompt(case.problem.prompt()) == case.problem
    train = tuple(case for case in cases if case.split == "train")
    payload = export_training(train)
    assert payload == export_training(train)
    rows = [json.loads(line) for line in payload.splitlines()]
    assert len(rows) == 96
    for row in rows:
        assert "claim" not in row["prompt"] and "receipt" not in row["prompt"] and "root" not in row["prompt"]
        assert row["metadata"]["receipt"]["accepted"]
    with pytest.raises(ValueError, match="train roots"):
        export_training(cases)
    with pytest.raises(ValueError, match="train roots"):
        export_training(train, split="dev")


def test_invalid_problem_shapes_and_budget(cases):
    prompt = cases[0].problem.prompt()
    for change in ({"steps": True}, {"steps": 1000}, {"initial": ["1"] * 9},
                   {"coefficient_budget": {"norm": "l1", "cap": "10"}}, {"target": ["0"]}):
        with pytest.raises(ValueError):
            Problem.from_prompt({**prompt, **change})
    with pytest.raises(ValueError):
        mv(identity(2), (F(1),))
    with pytest.raises(ValueError, match="cap"):
        replace(cases[0].problem, coefficient_cap=F(1, 10**10000))


def test_host_registry_blocks_split_relabel_and_prompt_alias(cases):
    dev = next(c for c in cases if c.split == "dev")
    with pytest.raises(ValueError, match="host-owned train"):
        export_training((replace(dev, split="train"),))
    with pytest.raises(ValueError, match="host-owned train"):
        export_training((replace(dev, root=cases[0].root, split="train"),))
    prompt = cases[0].problem.prompt()
    prompt["instrument_catalog"]["polynomial"] = "forged"
    assert cases[0].problem.prompt()["instrument_catalog"]["polynomial"] == "krylov_polynomial"


def test_exports_enter_native_curator_with_custody(cases, tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_bytes(export_training(tuple(c for c in cases if c.split == "train")))
    manifest = curate([path], tmp_path / "curated", max_per_root=12)
    assert manifest["admitted"]["rows"] == 96
    assert manifest["admitted"]["roots"] == 8
    assert manifest["training_ready"] is False
    registry = Registry.load()
    assert registry.lanes_using("isp07_replay") == ["research_loop"]
    assert registry.recipes["isp07_score"].tier == "offline"
    assert not registry.recipes["isp07_replay"].produces


def test_external_score_uses_host_problem_and_rejects_replay(cases, tmp_path):
    p = cases[0].problem
    from datagoblin.training_gym.isp07 import digest
    row = {"problem_sha256": digest(p.prompt()), "proposal": exact_proposal(p)}
    source = tmp_path / "proposals.jsonl"
    source.write_text(json.dumps(row) + "\n")
    assert score_file(source, tmp_path / "score")["accepted"] == 1
    source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        score_file(source, tmp_path / "duplicate")
    source.write_text(json.dumps({**row, "receipt": {"accepted": True}}) + "\n")
    with pytest.raises(ValueError, match="Expected"):
        score_file(source, tmp_path / "forged")
