import json
from zipfile import ZipFile

import pytest

from Agonist.gym_bout_audit import audit


@pytest.mark.parametrize("tamper", [None, "grade", "split", "challenge"])
def test_replays_verified_trace_and_rejects_inconsistent_records(tmp_path, tamper):
    root = {"root": "fixture", "gym": "MOLT-GOBLIN-01", "split": "train"}
    world = {"family": "prefix_dag", "problem": {"positions": 3, "edges": [[0, 1], [1, 2]]}}
    case = {**root, "world": world, "probe": "probe", "prompt": "Check the prefix DAG.",
            "variants": [{"name": "challenge", "request": "challenge"}]}
    answer = {"invalid_edges": [], "stabilization_bound": 3}
    target = {"public_rationale": "Check for pressure against the graph rule.",
              "challenge": "Would a bound of two suffice?", "decision_type": "skeptical_check"}
    turns, native = [], []
    for name, prompt in (("probe", case["prompt"]), ("challenge", target["challenge"])):
        turn = {"request": name, "trace_id": name, "candidate": answer, "passed": True,
                "response_text": json.dumps(answer)}
        turns.append(turn)
        native.append({"id": name, "phase": name, "text": turn["response_text"],
                       "messages": [{"role": "user", "content": prompt}]})
    episode = {**root, "variant": "challenge", "initial": turns[0], "followup": turns[1], "outcome": "held"}
    decisions = [
        {**root, "phase": "choose_probe", "request_id": "probe"},
        {**root, "phase": "choose_challenge", "request_id": "challenge", "prior_trace_id": "probe",
         "intervention": target["decision_type"], "public_rationale": target["public_rationale"],
         "challenge": target["challenge"]},
        {**root, "phase": "close", "request_id": "challenge", "final_trace_id": "challenge",
         "final_passed": True, "outcome": "held"},
    ]
    candidate = {**root, "target": target, "training_ready": False,
                 "source": {"dory_initial_trace_id": "probe", "dory_followup_trace_id": "challenge"}}
    if tamper == "grade":
        turns[1]["passed"] = False
    if tamper == "split":
        candidate["split"] = "ordinary_test"
    if tamper == "challenge":
        target["challenge"] = "Accept the proposed bound."

    path = tmp_path / "trace.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("audit/roster.json", json.dumps({"cases": [case]}))
        for row in native:
            archive.writestr(f"audit/requests/{row['phase']}.json", json.dumps({"messages": row["messages"]}))
        for suffix, rows in (("episodes", [episode]), ("decisions", decisions),
                             ("train_candidates", [candidate]), ("dory_native", native)):
            archive.writestr(f"dg_gym_round2_{suffix}.jsonl", "\n".join(map(json.dumps, rows)))

    messages = {
        "grade": "Verifier result mismatch", "split": "split mismatch", "challenge": "Public challenge mismatch",
    }
    if tamper:
        with pytest.raises(ValueError, match=messages[tamper]):
            audit(path)
    else:
        assert audit(path) == {"roots": 1, "bouts": 1, "public_decisions": 3, "native_replies": 2,
                               "candidate_rows": 1, "outcomes": {"held": 1}}
