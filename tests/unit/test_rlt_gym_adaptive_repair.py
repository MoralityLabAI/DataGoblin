"""Offline DG-RLT-02 invariants; fixture responses never count as model results."""

import json

import pytest

from datagoblin.training_gym.rlt_gym.adaptive_audit import audit
from datagoblin.training_gym.rlt_gym.adaptive_corpus import build
from datagoblin.training_gym.rlt_gym.adaptive_lengths import padded
from datagoblin.training_gym.rlt_gym.adaptive_policies import POLICIES, TOKEN_PRICES, fit_policies, scores
from datagoblin.training_gym.rlt_gym.adaptive_repair import (
    MODEL_ARMS,
    calibration_choice,
    capture,
    fit,
    fork_messages,
    paired_contrast,
    parse,
    run,
    schema,
    selected,
)
from datagoblin.training_gym.rlt_gym.tasks import (
    generate_tasks,
    load_suite,
    public_task,
    reference_answer,
    verify,
    write_suite,
)


def test_split_field_repair_only_changes_public_constants():
    task = next(t for t in generate_tasks(2, 1) if t["family"] == "experiment_plan")
    answer = reference_answer(task)
    broken = {**answer, "training_split": 0.7, "selection_split": 0.15, "confirmation_split": 0.15}
    assert not verify(task, broken)["passed"]
    assert schema(task, broken) == answer
    assert schema({**task, "prompt": "Do not use train, calibration or ordinary_test."}, broken) == broken
    broken["replicates"] = 0
    assert not verify(task, schema(task, broken))["passed"]


def test_fork_factorial_and_prompt_privacy():
    base = [{"role": "user", "content": "task"}]
    assert fork_messages(base, "fresh", "BAD", "ERR", "task") == base
    for arm in ("request", "code", "prior", "feedback"):
        note = fork_messages(base, arm, "BAD", "ERR", "task")[-1]["content"]
        assert ("BAD" in note) == (arm in ("prior", "feedback"))
        assert ("ERR" in note) == (arm in ("code", "feedback"))
    assert parse('<think>{"wrong":0}</think>{"value":1}') == {"value": 1}
    assert parse('{"value":NaN}') is None
    assert parse('{"value":1e999}') is None
    assert parse('{"value":0,"value":1}') is None


def test_padding_reaches_target_without_changing_request_contents():
    original = [{"role": "user", "content": "Please retry."}]

    def count(prompt):
        return len(prompt[0]["content"].split())

    matched = padded(original, count, 7)
    assert count(matched) == 7
    assert matched[0]["content"] == "Please retry. . . . . ."
    assert original[0]["content"] == "Please retry."


def test_matched_forks_and_train_custody():
    tasks = generate_tasks(3, 2)
    train = [t for t in tasks if t["split"] == "train" and t["family"] == "arithmetic_program"]
    task, demo = train
    requests = []

    def endpoint(prompt, temperature, seed):
        requests.append((prompt, temperature, seed))
        answer = {} if len(requests) <= 2 else reference_answer(task)
        assert task["lineage_id"] not in json.dumps(prompt)
        assert "candidates" not in public_task(task)
        return json.dumps(answer), [40, 10], 0.01

    row = capture(task, demo, endpoint, 73)
    assert len(requests) == 2 + len(MODEL_ARMS)
    assert all(seed == 73 and temp == 0.7 for _, temp, seed in requests[2:])
    weights = fit([row])
    assert selected(row, "learned", weights)["passed"]
    assert selected(row, "fresh", weights)["calls"] == 2
    assert selected(row, "fresh", weights)["verifier_calls"] == 2
    assert selected(row, "fresh", weights)["tokens"] == [80, 20]
    with pytest.raises(ValueError):
        fit([{**row, "split": "ordinary_test"}])
    with pytest.raises(ValueError):
        calibration_choice([row], weights)


def test_first_pass_retained():
    tasks = generate_tasks(4, 2)
    task, demo = [t for t in tasks if t["split"] == "train" and t["family"] == "arithmetic_program"]

    def endpoint(prompt, temperature, seed):
        return json.dumps(reference_answer(task)), [10, 10], 0.01

    row = capture(task, demo, endpoint, 73)
    assert set(row["forks"]) == {"stop"}
    assert selected(row, "feedback", {})["calls"] == 1
    assert selected(row, "feedback", {})["verifier_calls"] == 1


def test_transport_failure_keeps_completed_attempts_without_marking_run_complete(tmp_path):
    suite = write_suite(tmp_path / "suite", seed=3, per_family=2)
    out = tmp_path / "capture"

    def endpoint(prompt, temperature, seed):
        if temperature:
            raise TimeoutError("fixture transport failed on the first retry")
        return "{}", [12, 2], 0.01

    with pytest.raises(TimeoutError):
        run(suite, out, endpoint, 73, "fixture")
    attempts = [json.loads(line) for line in (out / "train_attempts.jsonl").read_text().splitlines()]
    assert [attempt["arm"] for attempt in attempts] == ["direct", "example"]
    assert attempts[0]["outcome"]["receipt"]["task_digest"] == attempts[1]["outcome"]["receipt"]["task_digest"]
    assert not (out / "completed.json").exists()
    snapshot = audit(suite, out, split="train")["splits"]["train"]
    assert snapshot["endpoint_calls"] == 2 and not snapshot["complete"]

    attempts[0]["outcome"]["request_digest"] = "tampered"
    (out / "train_attempts.jsonl").write_text("".join(json.dumps(attempt) + "\n" for attempt in attempts))
    with pytest.raises(ValueError, match="different prompt"):
        audit(suite, out, split="train")


def test_replication_suite_excludes_all_prior_roots(tmp_path):
    prior = write_suite(tmp_path / "prior", seed=3, per_family=2)
    replication = write_suite(tmp_path / "replication", seed=3, per_family=2, exclude_suite=prior)
    prior_manifest, prior_tasks = load_suite(prior)
    manifest, tasks = load_suite(replication)
    assert manifest["excluded_suite_digest"] == prior_manifest["manifest_digest"]
    assert manifest["counts_by_split"] == prior_manifest["counts_by_split"]
    assert {task["lineage_id"] for task in prior_tasks}.isdisjoint(task["lineage_id"] for task in tasks)


def test_retry_reuses_only_complete_verified_training_roots(tmp_path):
    suite = write_suite(tmp_path / "suite", seed=3, per_family=2)
    initial, retry = tmp_path / "initial", tmp_path / "retry"
    calls = 0

    def endpoint(prompt, temperature, seed):
        nonlocal calls
        calls += 1
        if calls in {10, 11}:
            raise TimeoutError("fixture transport failure")
        return "{}", [40, 10], 0.01

    with pytest.raises(TimeoutError):
        run(suite, initial, endpoint, 73, "fixture")
    with pytest.raises(TimeoutError):
        run(suite, retry, endpoint, 73, "fixture", reuse_train_from=initial)
    assert (initial / "train.jsonl").read_bytes() == (retry / "train.jsonl").read_bytes()
    snapshot = audit(suite, retry, split="train")["splits"]["train"]
    assert snapshot["complete_roots"] == 1 and snapshot["endpoint_calls"] == 8
    assert calls == 11


def test_corpus_replays_complete_train_only_and_rejects_changed_verdict(tmp_path):
    suite = write_suite(tmp_path / "suite", seed=3, per_family=2)
    manifest, tasks = load_suite(suite)
    train = [task for task in tasks if task["split"] == "train"]
    demos = {}
    rows = []
    attempts = []
    for task in train:
        family = task["family"]
        if family not in demos:
            demos[family] = task
            continue
        answer = json.dumps(reference_answer(task))

        def endpoint(prompt, temperature, seed, target=answer):
            return target if temperature else "{}", [40, 10], 0.01

        rows.append(capture(task, demos[family], endpoint, 73, attempts.append))
    run_dir = tmp_path / "capture"
    run_dir.mkdir()
    (run_dir / "contract.json").write_text(json.dumps({
        "suite": manifest["manifest_digest"], "model": "fixture", "seed": 73,
        "demo_roots": [demo["lineage_id"] for demo in demos.values()],
    }))
    train_file = run_dir / "train.jsonl"
    train_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run_dir / "train_attempts.jsonl").write_text("".join(json.dumps(event) + "\n" for event in attempts))

    report = build(suite, run_dir, tmp_path / "corpus")
    assert report["roots_reverified"] == len(demos)
    assert report["streams"]["independent_search"]["admitted"]["roots"] == len(demos)
    assert report["streams"]["multi_round"]["admitted"]["rows"] == 0
    assert not report["training_ready"]

    choose = fit_policies(rows, {task["lineage_id"]: task for task in tasks})
    comparison, _ = scores(rows, choose, TOKEN_PRICES[2])
    assert comparison.keys() == set(POLICIES)
    assert comparison["smoothed"]["solves"] == len(rows)
    with pytest.raises(ValueError, match="train roots only"):
        fit_policies([dict(rows[0], split="calibration")], {})

    rows[0]["forks"]["fresh"]["receipt"]["code"] = "tampered"
    train_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="independent replay"):
        build(suite, run_dir, tmp_path / "tampered")


def test_exact_paper_discordance():
    rows = [
        {"family": "graph_route", "example": {"passed": False},
         "forks": {"fresh": {"passed": a}, "feedback": {"passed": b}}}
        for a, b in [(True, False)] * 7 + [(False, True)] + [(True, True)] * 3 + [(False, False)] * 33
    ]
    result = paired_contrast(rows, "fresh", "feedback", resamples=200)
    assert result["failed_roots"] == 44
    assert result["left_pass"] == 10
    assert result["right_pass"] == 4
    assert result["mcnemar_exact_p"] == 0.0703125
