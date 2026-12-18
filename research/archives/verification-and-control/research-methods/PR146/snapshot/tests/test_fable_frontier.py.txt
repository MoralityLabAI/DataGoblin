"""Qualification of the cross-mechanism frontier without API credentials."""
from __future__ import annotations

from fractions import Fraction

import pytest

from datagoblin.fable_frontier import design
from datagoblin.fable_frontier.__main__ import (
    freeze,
    load_packet,
    mock_proposal,
    observe,
    packet_for,
    parse_visible,
    prepare,
    revise,
)
from datagoblin.fable_frontier.contract import EXAMPLE_ARCH, EXAMPLE_RECIPE, architecture, validate_response
from datagoblin.fable_frontier.work import FAMILIES, build, solve, values
from datagoblin.fable_master import packets as mp


def test_roster():
    rows,coverage=design.roster()
    assert len(rows)==256
    assert set(coverage)==set(FAMILIES)
    assert all(c["eligible_pairs"]==c["covered_pairs"]==95 for c in coverage.values())
    assert sum(r["split"]=="discovery" for r in rows)==192
    assert sum(r["split"]=="dev" for r in rows)==32
    assert sum(r["split"]=="holdout" for r in rows)==32
    assert all(design.withheld(r["levels"])==(r["split"]=="holdout") for r in rows)
    assert design.roster()==(rows,coverage)
    assert len({r["id"] for r in rows})==256
    assert len({(r["family"],tuple(r["levels"])) for r in rows})==256


@pytest.mark.parametrize("family",FAMILIES)
def test_independent_exact_oracles(family):
    for levels in ([0,0,0,0],[1,2,3,1],[3,3,3,3],[2,1,1,2]):
        p=build(family,levels,seed=137)
        q=solve(family,p)
        assert len(p["actions"])==len(q["q"])
        assert q["optimal_indices"]
        assert Fraction(q["value"])==max(values(family,p,independent=True))


def test_no_holdout_packets():
    rows,_=design.roster()
    for row in rows:
        if row["split"]!="discovery":
            with pytest.raises(PermissionError):
                packet_for(row)
        else:
            p=design.public_packet(row)
            assert all(not design.withheld(a["levels"]) for a in p["interventions"])


def test_prepare_freeze_revise(tmp_path):
    result=prepare(tmp_path/"wave",20261129,0,6,"medium",24576)
    assert result["wave_size"]==6 and result["paid_calls"]==0
    plan=mp.verify_plan(mp.read(tmp_path/"wave"/"plan.json"))
    assert len(plan["jobs"])==6
    files=sorted((tmp_path/"wave"/"public").glob("*.json"))
    packet,row=load_packet(files[0],20261129)
    assert packet["prompt_revision"] == 2
    assert "end at L-1" in packet["architecture_contract"]["sigma"]
    proposal=mock_proposal(packet,row)
    assert validate_response(proposal,packet)==architecture(EXAMPLE_ARCH)
    text="===DECISION_JSON===\n"+mp.canonical(proposal)+"\n===SCIENTIFIC_PRINT===\n"+"public derivation "*310
    assert parse_visible(text,packet)[0]==proposal
    freeze(
        tmp_path/"frozen",packet,proposal,"offline fixture",{"kind":"offline_mock","training_eligible":False},20261129
    )
    obs=observe(tmp_path/"frozen"/"frozen.json",tmp_path/"observed")
    assert obs["baseline"]["correct"] and obs["experiment"]["correct"]
    assert obs["baseline"]["absolute_error"]==obs["experiment"]["absolute_error"]=="0"
    revise(tmp_path/"frozen"/"frozen.json",tmp_path/"observed"/"observation.json",
           tmp_path/"revision","medium",24576)
    rev=mp.read(tmp_path/"revision"/"packet.json")
    assert rev["round"]==2
    assert obs["intervention"] not in {a["id"] for a in rev["interventions"]}
    assert rev["prior_observation"]["observed_delta"]==obs["observed_delta"]
    mp.verify_plan(mp.read(tmp_path/"revision"/"plan.json"))


def test_legacy_prompt_archive_still_replays(tmp_path):
    row = design.rank_candidates(design.roster()[0])[0]
    packet = packet_for(row, prompt_revision=1)
    path = tmp_path / "legacy.json"
    mp.write(path, packet)

    assert "prompt_revision" not in packet
    assert load_packet(path, 20261129) == (packet, row)
    assert packet["packet_sha256"] != packet_for(row)["packet_sha256"]


def test_bad_architecture_and_forecast():
    import copy
    row=design.rank_candidates(design.roster()[0])[0]
    packet=packet_for(row)
    proposal=mock_proposal(packet,row)
    bad=copy.deepcopy(proposal)
    bad["architecture"]["w"][0]["reads"]=["x"]
    with pytest.raises(ValueError):
        validate_response(bad,packet)
    bad=copy.deepcopy(proposal)
    bad["forecasts"]["candidate_dev"]=1.1
    with pytest.raises(ValueError):
        validate_response(bad,packet)
    bad=copy.deepcopy(proposal)
    bad["recipe"]["family_weights"][FAMILIES[0]]=0
    with pytest.raises(ValueError):
        validate_response(bad,packet)


def test_real_cpu_factorial(tmp_path):
    pytest.importorskip("torch")
    from datagoblin.fable_frontier.learner import tournament

    report=tournament(tmp_path/"fit",EXAMPLE_ARCH,EXAMPLE_RECIPE,steps=2,batch=4,seeds=(137,))
    records=report["records"]
    assert {r["cell"] for r in records}=={"AA","AB","BA","BB"}
    assert {r["updates"] for r in records}=={2}
    assert len({r["parameters"] for r in records})==1
    assert len({r["example_visits"] for r in records})==1
    by={r["cell"]:r for r in records}
    assert by["AA"]["sample_order_sha256"]==by["BA"]["sample_order_sha256"]
    assert by["AB"]["sample_order_sha256"]==by["BB"]["sample_order_sha256"]
    assert all(0<=r["holdout"]["macro_accuracy"]<=1 for r in records)
