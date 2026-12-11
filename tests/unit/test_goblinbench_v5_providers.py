"""Local HTTP fixtures verify transport behavior without calling a model service."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from datagoblin.goblinbench_v5.providers import (
    PROVIDER_SCHEMA,
    OpenAICompatibleClient,
    ProviderConfig,
    ProviderError,
    goose_custom_provider,
    probe_native_tools,
)


@pytest.fixture
def mock_api():
    state = {"requests": [], "headers": [], "reply": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(body)
            state["headers"].append(dict(self.headers))
            status, headers, reply = state["reply"](body)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = ProviderConfig(name="fixture", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                            model="fixture-model", model_revision="fixture-sha-only")
    try:
        yield state, config
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def response(message, *, usage=True):
    result = {"model": "fixture-model", "choices": [{"message": message, "finish_reason": "stop"}]}
    if usage:
        result["usage"] = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    return 200, {}, result


def test_native_round_trip_preserves_reasoning_and_records_identity(mock_api, monkeypatch):
    state, config = mock_api
    monkeypatch.setenv("GB_FIXTURE_TOKEN", "test-secret-must-stay-private")
    config = replace(config, api_key_env="GB_FIXTURE_TOKEN", checkpoint_sha256="a" * 64)

    def reply(body):
        if len(state["requests"]) == 1:
            return response({"role": "assistant", "content": None, "reasoning_content": "fixture reasoning",
                             "tool_calls": [{"id": "call_one", "type": "function", "function": {
                                 "name": "gb_echo", "arguments": '{"nonce":"goblinbench-v5-probe"}'}}]})
        assert body["messages"][1]["reasoning_content"] == "fixture reasoning"
        nonce = json.loads(body["messages"][2]["content"])["result"]
        return response({"role": "assistant", "content": nonce})

    state["reply"] = reply
    client = OpenAICompatibleClient(config)
    report = probe_native_tools(client)
    assert report["status"] == "ready"
    assert report["native_tool_call"] and report["tool_result_roundtrip"]
    assert report["benchmark_score"] is None
    assert len(report["receipts"]) == 2
    assert all(r["identity"]["checkpoint_sha256"] == "a" * 64 for r in report["receipts"])
    assert "test-secret" not in json.dumps(report)
    assert state["headers"][0]["Authorization"] == "Bearer test-secret-must-stay-private"
    assert "response_format" not in state["requests"][0]
    assert "tool_choice" not in state["requests"][0]


def test_text_tool_imitation_is_not_native_readiness(mock_api):
    state, config = mock_api
    state["reply"] = lambda _: response({"role": "assistant", "content": '<tool_call>{"name":"gb_echo"}</tool_call>'})
    report = probe_native_tools(OpenAICompatibleClient(config))
    assert report["status"] == "native_tool_call_missing"
    assert not report["native_tool_call"]
    assert len(state["requests"]) == 1


def test_failed_request_reserves_budget_and_does_not_retry(mock_api):
    state, config = mock_api
    state["reply"] = lambda _: (429, {}, {"error": "private upstream text"})
    config = replace(config, max_total_output_tokens=config.max_output_tokens)
    client = OpenAICompatibleClient(config)
    with pytest.raises(ProviderError, match="http_error"):
        client.complete([{"role": "user", "content": "hi"}])
    with pytest.raises(ProviderError, match="total_output_budget"):
        client.complete([{"role": "user", "content": "hi"}])
    assert len(state["requests"]) == 1
    assert client.receipts[0]["http_status"] == 429
    assert "private upstream" not in json.dumps(client.receipts)


def test_redirect_cannot_forward_credentials(mock_api, monkeypatch):
    state, config = mock_api
    monkeypatch.setenv("GB_FIXTURE_TOKEN", "secret")
    state["reply"] = lambda _: (307, {"Location": config.base_url + "/other"}, {})
    client = OpenAICompatibleClient(replace(config, api_key_env="GB_FIXTURE_TOKEN"))
    with pytest.raises(ProviderError, match=r"redirect_refused|http_error"):
        client.complete([{"role": "user", "content": "hi"}])
    assert len(state["requests"]) == 1


def test_missing_usage_is_explicit_and_budgets_stop_before_network(mock_api):
    state, config = mock_api
    state["reply"] = lambda _: response({"role": "assistant", "content": "ok"}, usage=False)
    client = OpenAICompatibleClient(replace(config, max_requests=1))
    result = client.complete([{"role": "user", "content": "hi"}])
    assert result["receipt"]["usage_missing"]
    assert result["receipt"]["usage"]["completion_tokens"] is None
    with pytest.raises(ProviderError, match="request_budget"):
        client.complete([])
    assert len(state["requests"]) == 1


@pytest.mark.parametrize("url", ["http://example.com/v1", "https://user:pass@example.com/v1",
                                 "https://example.com/v1?key=private", "https://example.com/v1#key",
                                 "http://localhost.attacker.example/v1", "https://example.com/other"])
def test_unsafe_endpoint_rejected(url):
    with pytest.raises(ValueError):
        ProviderConfig(name="test", base_url=url, model="model", model_revision="revision")


def test_env_config_and_goose_render_are_credential_free(tmp_path, monkeypatch):
    profile = {"base_url_env": "GB_BASE_URL", "model_env": "GB_MODEL", "model_revision_env": "GB_REVISION",
               "api_key_env": "GB_FIXTURE_TOKEN", "notes": "operator binding required"}
    path = tmp_path / "providers.json"
    path.write_text(json.dumps({"schema_version": PROVIDER_SCHEMA, "profiles": {"inky": profile}}))
    with pytest.raises(ValueError, match="requires configured"):
        ProviderConfig.load(path, "inky")
    monkeypatch.setenv("GB_BASE_URL", "https://model.example/v1")
    monkeypatch.setenv("GB_MODEL", "model")
    monkeypatch.setenv("GB_REVISION", "sha")
    monkeypatch.setenv("GB_FIXTURE_TOKEN", "do-not-copy")
    config = ProviderConfig.load(path, "inky")
    goose = goose_custom_provider(config)
    assert goose["base_url"] == "https://model.example/v1/chat/completions"
    assert goose["api_key_env"] == "GB_FIXTURE_TOKEN"
    assert "do-not-copy" not in json.dumps(goose)
    assert "model.example" not in json.dumps(config.public_identity())


def test_output_byte_and_credential_limits(mock_api, monkeypatch):
    state, config = mock_api
    state["reply"] = lambda _: response({"role": "assistant", "content": "x" * 500})
    client = OpenAICompatibleClient(replace(config, max_response_bytes=128))
    with pytest.raises(ProviderError, match="response_byte_budget"):
        client.complete([])
    with pytest.raises(ProviderError, match="input_byte_budget"):
        OpenAICompatibleClient(replace(config, max_input_bytes=8)).complete([])
    with pytest.raises(ProviderError, match="output_budget"):
        OpenAICompatibleClient(config).complete([], max_tokens=config.max_output_tokens + 1)
    monkeypatch.delenv("GB_MISSING_KEY", raising=False)
    with pytest.raises(ProviderError, match="credential_missing"):
        OpenAICompatibleClient(replace(config, api_key_env="GB_MISSING_KEY")).complete([])
    assert len(state["requests"]) == 1


@pytest.mark.parametrize("content", ["\ud800", float("nan")])
def test_invalid_response_json_is_rejected_before_transcript(mock_api, content):
    state, config = mock_api
    state["reply"] = lambda _: response({"role": "assistant", "content": content})
    client = OpenAICompatibleClient(config)
    with pytest.raises(ProviderError, match="invalid_response"):
        client.complete([])
    assert client.receipts[0]["status"] == "invalid_response"


def test_credential_echo_never_becomes_a_transcript(mock_api, monkeypatch):
    state, config = mock_api
    token = "private-api-token-only-for-fixture"
    monkeypatch.setenv("GB_FIXTURE_TOKEN", token)
    state["reply"] = lambda _: response({"role": "assistant", "content": token})
    client = OpenAICompatibleClient(replace(config, api_key_env="GB_FIXTURE_TOKEN"))
    with pytest.raises(ProviderError, match="credential_echo"):
        client.complete([])
    assert token not in json.dumps(client.receipts)
