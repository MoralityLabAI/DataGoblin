import json
import os
from pathlib import Path

import pytest

from datagoblin.research_desk.__main__ import deterministic, provider_url, public_prompt
from datagoblin.research_desk.desk import GYMS, Desk, PinnedNative, localize, paired_interventions, select_curriculum

SOURCE = Path(__file__).resolve().parents[2] / "src"


def test_native_retrieval_replay_and_train_only_export(tmp_path):
    desk = Desk(tmp_path / "receipts", PinnedNative(SOURCE, {}))
    opened = desk.reset("rlt-retrieval")
    text = public_prompt(opened)
    assert "reference" not in text and "identities" not in text
    wrong = desk.act(opened["id"], {"kind": "submit", "answer": {}})
    assert wrong["done"] and not wrong["passed"]
    assert desk.replay(wrong["id"]) == wrong
    assert localize(wrong)["first_wrong"] == 0
    export = tmp_path / "train"
    manifest = desk.remediate(wrong["id"], export)
    sft = json.loads((export / "sft.jsonl").read_bytes())["messages"]
    pair = json.loads((export / "preferences.jsonl").read_bytes())
    assert manifest["split"] == "train"
    assert sft[:1] == pair["prompt"] and sft[1:] == pair["chosen"]
    assert pair["chosen"] != pair["rejected"]
    with pytest.raises(ValueError, match="frontier generation"):
        desk.reset("rlt-retrieval", "frontier")
    future = desk.reset("rlt-retrieval", "frontier", seed=917, private=True)
    failed = desk.act(future["id"], {"kind": "submit", "answer": {}})
    with pytest.raises(ValueError, match="failed train"):
        desk.remediate(failed["id"], tmp_path / "forbidden")
    optimal = desk.act(future["id"], desk.load(future["id"])["native"]["reference"])
    plan = {"id": "scripted-control", "training": [wrong["id"]], "pairs": [[failed["id"], optimal["id"]]],
            "training_tokens": 16, "compute_expenditure": 0, "difficulty": 1, "failures": 1,
            "intervention_delta": 1, "synthetic": True}
    transfer = desk.transfer(plan)
    assert transfer["transfer_delta"] == 1 and transfer["gain_per_training_token"] == 1 / 16
    assert select_curriculum([transfer])["selected"] == "scripted-control"
    with pytest.raises(ValueError, match="structurally held-out"):
        desk.transfer({**plan, "pairs": plan["pairs"] * 2})


def test_native_rta_and_creative_pins(tmp_path):
    paths = {GYMS[gym]["revision"]: Path(os.environ[key]).resolve()
             for gym, key in (("rta-03", "DESK_RTA"), ("ci13-frontier", "DESK_CREATIVE")) if key in os.environ}
    if len(paths) != 2:
        pytest.skip("native source checkouts are configured in dedicated CI")
    desk = Desk(tmp_path, PinnedNative(SOURCE, paths))
    trial = deterministic(desk)
    assert len(trial["trials"]) == 8
    assert sum(p["delta"] for p in trial["comparisons"]) == 3
    root = desk.reset("rta-03")
    representation = desk.intervention(root["id"], "representation")
    assert sum(representation["aid"]["posterior_mass_by_claim"]) > 0
    reference = desk.load(root["id"])["native"]["reference"]
    incorrect = {**reference, "flags": {name: not value for name, value in reference["flags"].items()}}
    flagged = desk.act(root["id"], incorrect)
    assert flagged["events"][0]["optimal"] and not any(flagged["events"][0]["flag_checks"].values())
    assert localize(flagged)["observations"][-1]["type"] == "certificate_flag_mismatch"
    for gym, split, seed in (("ci13-frontier", "frontier", 111), ("ci13-abstraction", "train", 111)):
        episode = desk.reset(gym, split, seed, private=True)
        state = desk.load(episode["id"])
        assert not {"reference", "seed", "identities"} & episode.keys()
        accepted = desk.act(episode["id"], state["native"]["reference"])
        assert accepted["passed"] and accepted["events"][0]["certificate"] == "finite_exhaustive"


def test_loopback_provider_and_matched_controls():
    assert provider_url("http://127.0.0.1:18090/v1") == "http://127.0.0.1:18090/v1/chat/completions"
    for url in ("https://127.0.0.1/v1", "http://api.example.com/v1", "http://127.0.0.1/a", "http://user@localhost/v1"):
        with pytest.raises(ValueError):
            provider_url(url)
    shared = {"root": "a", "model": "offline", "budget": 1, "evidence_class": "synthetic"}
    result = paired_interventions([dict(shared, arm="control", passed=False),
                                   dict(shared, arm="hypotheses", passed=True)])
    assert result == [{"root": "a", "model": "offline", "evidence_class": "synthetic", "arm": "hypotheses", "delta": 1}]
    with pytest.raises(ValueError, match="matched controls"):
        paired_interventions([dict(shared, arm="hypotheses", passed=True)])
