"""Operator inventory, hosted disclosure boundary and local tool transport."""
from __future__ import annotations

import http.client
import json
from collections import Counter
from pathlib import Path

import jsonschema
import pytest

from datagoblin.ldt.hosted_adapter import HOST, MODEL, ROUTE, UPSTREAM, ProviderError, adapter, hosted_transport
from datagoblin.ldt.hosted_capture import capture
from datagoblin.ldt.hosted_custody import SIZES, generate, validate
from datagoblin.ldt.rollout_audit import canonical, semantic_fingerprint, sha


def test_complete_separate_custody_and_capture_approval(tmp_path, monkeypatch):
    root, sealed = tmp_path / "private", tmp_path / "operator"
    digest = generate(root, sealed)
    path = root / "custody.json"
    manifest = json.loads(path.read_bytes())
    schema = Path(__file__).parents[2] / "schemas/filt_ldt_17_custody.schema.json"
    jsonschema.Draft202012Validator(json.loads(schema.read_bytes())).validate(manifest)
    tasks = manifest["tasks"]
    assert Counter(r["split"] for r in tasks) == SIZES
    assert all(len({r[key] for r in tasks}) == 128 for key in ("lineage_id", "semantic_sha256"))
    for row in tasks:
        where = sealed if row["split"] == "test" else root / row["split"]
        raw = (where / (row["task_id"] + ".json")).read_bytes()
        assert sha(raw) == row["config_sha256"] and semantic_fingerprint(json.loads(raw)) == row["semantic_sha256"]
    sealed.rename(tmp_path / "unmounted")
    assert [r["task_id"] for r in validate(path, digest)] == manifest["capture_panel"]
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="custody digest"):
        capture(path, "0" * 64, Path("unavailable"))
    assert not (root / "hosted-capture").exists()
    with pytest.raises(ValueError, match="fresh"):
        generate(root, sealed)
    row = tasks[-1]
    for key in ("lineage_id", "semantic_sha256"):
        original = row[key]
        row[key] = tasks[0][key]
        tampered = root / (key + ".json")
        tampered.write_bytes(canonical(manifest).encode())
        with pytest.raises(ValueError, match="duplicate"):
            validate(tampered, sha(tampered.read_bytes()))
        row[key] = original
    train = root / tasks[0]["config"]
    train.chmod(0o600)
    train.write_bytes(train.read_bytes() + b" ")
    with pytest.raises(ValueError, match="config_digest"):
        validate(path, digest)


def test_adapter_preserves_native_calls_and_refuses_unapproved_transport():
    sent = []

    def provider(payload):
        sent.append(payload)
        if len(sent) == 2:
            raise ProviderError("provider_http_429")
        return {"choices": [{"message": {"role": "assistant", "content": "OK"}}]}

    with adapter(provider, limit=2) as (port, token):
        def post(payload, bearer=token):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("POST", ROUTE, json.dumps(payload), {"Authorization": "Bearer " + bearer})
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        messages = [{"role": "tool", "tool_call_id": "call_fixture", "content": "public"}]
        tools = [{"type": "function", "function": {"name": "ldt_status", "parameters": {"type": "object"}}}]
        payload = {"model": MODEL, "messages": messages, "tools": tools}
        assert post(payload, "wrong")[0] == 403
        assert post({**payload, "model": "paid"})[0] == 400
        assert post({**payload, "stream": True})[0] == 400
        assert post({**payload, "max_tokens": 769})[0] == 400
        assert not sent
        assert post(payload)[0] == 200
        assert sent[0]["tools"] == tools and sent[0]["messages"] == messages and token not in json.dumps(sent[0])
        assert post(payload) == (502, {"error": "provider_http_429"})
        assert post(payload)[0] == 429 and len(sent) == 2


def test_hosted_endpoint_pins_origin_and_hides_provider_errors(monkeypatch):
    secret = "fixture-credential-never-log"
    monkeypatch.setenv("TINKER_API_KEY", secret)
    seen = []

    class Refusal:
        status = 307

        def read(self, limit):
            raise AssertionError("read provider error body")

    class Connection:
        def __init__(self, host, timeout):
            assert host == HOST and timeout == 60

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", UPSTREAM)
            assert headers["Authorization"] == "Bearer " + secret
            assert secret.encode() not in body
            seen.append(json.loads(body)["model"])

        def getresponse(self):
            return Refusal()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    with pytest.raises(ValueError, match="free model"):
        hosted_transport()({"model": "paid", "messages": []})
    with pytest.raises(ProviderError, match=r"^provider_http_307$"):
        hosted_transport()({"model": MODEL, "messages": []})
    assert seen == [MODEL]
