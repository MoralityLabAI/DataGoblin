"""Local action-only adapter checks without running an LLM."""
import json

import pytest

from datagoblin.training_gym import taste_criticism as c
from datagoblin.training_gym import taste_live as live


def call_for(action, usage=None):
    def call(body):
        assert "receipt" not in body["messages"][1]["content"] or "registration" in body["messages"][1]["content"]
        return {"choices": [{"message": {"content": json.dumps(action)}, "finish_reason": "stop"}],
                "usage": usage or {"prompt_tokens": 200, "completion_tokens": 30}}
    return call


def fixture():
    return c.generate("public-live-fixture", "dev", 1, 0, 16)


def run(ep, call, **overrides):
    limits = {"context_cap": 12000, "completion_cap": 384, "total_completion_cap": 3072,
              "max_requests": 10, "prompt_byte_cap": 24000}
    return live.run(ep, call, "test-double", **{**limits, **overrides})


def test_local_url():
    assert live.endpoint("http://127.0.0.1:8080/v1/chat/completions")
    for url in ("https://example.com/v1/chat/completions", "http://127.0.0.1@evil.com/v1/chat/completions",
                "http://127.0.0.1:8080/v1/chat/completions?x=1"):
        with pytest.raises(ValueError):
            live.endpoint(url)


def test_finish():
    ep = fixture()
    result = run(ep, call_for({"kind": "finish", "adopt": -1, "abstain": [False]*len(ep.public["holdout_rows"])}))
    assert result["status"] == "complete"
    assert result["grade"]["work_verified"]
    assert result["receipt_origin"] == "evaluator_assisted"
    assert result["completion_tokens"] == 30
    assert "grade" not in result["requests"][0]


def test_no_private_prompt():
    ep = fixture()
    obs = c.Session(ep).observation()
    p = json.loads(live.prompt(obs)[1]["content"])
    assert not {"target", "labels", "category", "root", "protocol"} & p.keys()
    assert p["history"] == obs["history"]


def test_limits_and_invalid():
    ep = fixture()
    result = run(ep, call_for({"kind": "query", "row": -1, "forecast": "1/2"}))
    assert result["status"] == "invalid_or_server_error" and result["grade"] is None
    result = run(ep, call_for({}, {"prompt_tokens": 12000, "completion_tokens": 30}))
    assert result["status"] == "server_budget_violation"
    result = run(ep, call_for({}), prompt_byte_cap=1)
    assert result["status"] == "prompt_byte_cap" and result["completion_tokens"] == 0
