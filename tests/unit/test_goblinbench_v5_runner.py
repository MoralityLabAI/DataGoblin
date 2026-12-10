"""Exercise real HTTP/MCP transports against scripted responses, without a model."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from datagoblin.goblinbench_v5.__main__ import main
from datagoblin.goblinbench_v5.engine import Episode, replay
from datagoblin.goblinbench_v5.fixtures import REPAIRS, run_fixture
from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig
from datagoblin.goblinbench_v5.runner import export_candidates, run_api, run_suite, serve_stream, stage
from datagoblin.goblinbench_v5.tasks import FAMILIES, canonical, digest, make_task


def call(index, name, args):
    return {"id": f"call_{index}", "type": "function",
            "function": {"name": name, "arguments": canonical(args)}}


@pytest.fixture
def scripted_api():
    state = {"requests": [], "omit_usage": False, "fail": False, "idle": False, "repeat": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(body)
            if state["fail"]:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"mock failure"}')
                return
            replies = [json.loads(m["content"]) for m in body["messages"] if m.get("role") == "tool"]
            if state["idle"]:
                message = {"role": "assistant", "content": "I finished."}
            elif state["repeat"]:
                message = {"role": "assistant", "content": None, "tool_calls": [call(0, "list_files", {})]}
            else:
                if not replies:
                    calls = [call(0, "read_file", {"path": "README.md"}),
                             call(1, "read_file", {"path": "candidate.py"}),
                             call(2, "read_file", {"path": "source_context.json"}), call(3, "run_checks", {})]
                elif len(replies) == 4:
                    # Test-only scripted repair. This fixture carries no model-capability evidence.
                    family = replies[0]["content"].split("\n")[0].split(" / ")[1]
                    calls = [call(4, "write_file", {"path": "candidate.py", "content": REPAIRS[family]})]
                elif len(replies) == 5:
                    calls = [call(5, "run_checks", {})]
                else:
                    context = json.loads(replies[2]["content"])
                    calls = [call(6, "submit_report", {"check_id": replies[-1]["check_id"],
                                  "source_sha256": replies[-1]["source_sha256"], "verdict": "verified",
                                  "findings": "Scripted HTTP test completed the public workflow.",
                                  "limitations": ["public_procedural_workflow", "scripted_http_test"],
                                  "source_url": context["url"]})]
                message = {"role": "assistant", "content": None, "tool_calls": calls,
                           "reasoning_content": "A scripted fixture supplied this action."}
            payload = {"model": "scripted-test-server", "choices": [
                {"message": message, "finish_reason": "stop" if state["idle"] else "tool_calls"}]}
            if not state["omit_usage"]:
                payload["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = ProviderConfig(name="scripted_test", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                            model="scripted-test-server", model_revision="test-only")
    try:
        yield state, config
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def episode(directory, split="train"):
    return Episode(make_task("root_statistics", 0, split), out=directory, controller_kind="native_api")


def test_http_actions_complete_workflow_and_replay(scripted_api, tmp_path):
    state, config = scripted_api
    ep = episode(tmp_path / "episode")
    result = run_api(ep, OpenAICompatibleClient(config))
    assert result["score"]["task_success"]
    assert result["score"]["baseline_measured"]
    assert result["model_turns_attempted"] == 4
    assert len(state["requests"]) == 4
    assert result["usage"]["total_tokens"] == 60
    assert result["usage"]["cost_usd"] is None
    assert replay(ep.out)["replayed"]
    messages = json.loads((ep.out / "messages.json").read_text())
    assert "private_checks" not in canonical(messages)
    assert "private_cases" not in canonical(messages)
    assert "withheld_until_episode_end" in canonical(messages)
    report = export_candidates([ep.out], tmp_path / "candidates.jsonl")
    assert report["rows"] == 1 and report["training_ready"] is False
    row = json.loads((tmp_path / "candidates.jsonl").read_text())
    assert row["split"] == "train" and row["training_ready"] is False
    assert row["verification"] == "local_replay_passed"


def test_missing_usage_blocks_token_efficiency_score(scripted_api, tmp_path):
    state, config = scripted_api
    state["omit_usage"] = True
    result = run_api(episode(tmp_path / "episode"), OpenAICompatibleClient(config))
    assert result["score"]["task_success"]
    assert result["usage"]["total_tokens"] is None
    assert not result["usage"]["usage_complete"]
    assert result["success_per_1000_tokens"] is None


@pytest.mark.parametrize("mode,reason", [("fail", "provider_error"), ("idle", "model_stopped"),
                                         ("repeat", "model_budget")])
def test_terminal_failure_is_retained_and_replays(scripted_api, tmp_path, mode, reason):
    state, config = scripted_api
    state[mode] = True
    ep = episode(tmp_path / "episode")
    result = run_api(ep, OpenAICompatibleClient(config), max_turns=1)
    assert result["score"]["terminal_reason"] == reason
    assert not result["score"]["task_success"]
    assert replay(ep.out)["replayed"]
    assert len(state["requests"]) == 1


def test_export_rejects_dev_and_fixtures(scripted_api, tmp_path):
    _, config = scripted_api
    ep = episode(tmp_path / "dev", split="dev")
    run_api(ep, OpenAICompatibleClient(config))
    with pytest.raises(ValueError, match="successful_native_api_train"):
        export_candidates([ep.out], tmp_path / "dev-export.jsonl")
    fixture = run_fixture("root_statistics", 0, "train", tmp_path / "fixture")
    with pytest.raises(ValueError, match="successful_native_api_train"):
        export_candidates([fixture.out], tmp_path / "fixture-export.jsonl")


def test_export_checks_transcript_against_environment(scripted_api, tmp_path):
    _, config = scripted_api
    ep = episode(tmp_path / "episode")
    run_api(ep, OpenAICompatibleClient(config))
    path = ep.out / "messages.json"
    messages = json.loads(path.read_text())
    messages[3]["content"] = '{"forged":true}'
    path.write_text(canonical(messages))
    run_path = ep.out / "run.json"
    run = json.loads(run_path.read_text())
    run["messages_sha256"] = digest(messages)
    run_path.write_text(canonical(run))
    with pytest.raises(ValueError, match="message_trace_mismatch"):
        export_candidates([ep.out], tmp_path / "export.jsonl")


def test_export_rejects_provider_identity_laundering(scripted_api, tmp_path):
    _, config = scripted_api
    ep = episode(tmp_path / "episode")
    run_api(ep, OpenAICompatibleClient(config))
    path = ep.out / "run.json"
    result = json.loads(path.read_text())
    result["provider"]["model"] = "unrelated-claimed-model"
    path.write_text(canonical(result))
    with pytest.raises(ValueError, match="provider_identity_mismatch"):
        export_candidates([ep.out], tmp_path / "export.jsonl")


def test_export_rejects_edited_assistant_turn(scripted_api, tmp_path):
    _, config = scripted_api
    ep = episode(tmp_path / "episode")
    run_api(ep, OpenAICompatibleClient(config))
    path = ep.out / "messages.json"
    messages = json.loads(path.read_text())
    messages[2]["reasoning_content"] = "Fabricated post-hoc reasoning."
    path.write_text(canonical(messages))
    run_path = ep.out / "run.json"
    result = json.loads(run_path.read_text())
    result["messages_sha256"] = digest(messages)
    run_path.write_text(canonical(result))
    with pytest.raises(ValueError, match="provider_message_mismatch"):
        export_candidates([ep.out], tmp_path / "export.jsonl")


def test_suite_shared_budget_retains_unattempted_denominator(scripted_api, tmp_path):
    state, config = scripted_api
    suite = tmp_path / "suite"
    manifest = stage(suite, split="dev", roots_per_family=1)
    config = replace(config, max_requests=4)
    result = run_suite(suite, tmp_path / "run", OpenAICompatibleClient(config))
    assert result["total_roots"] == len(FAMILIES)
    assert result["attempted_roots"] == 1
    assert result["successful_roots"] == 1
    assert result["blocked_unattempted_roots"] == len(FAMILIES) - 1
    assert result["success_rate_all_roots"] == 1 / len(FAMILIES)
    assert result["expected_root_ids"] == [r["root_id"] for r in manifest["roots"]]
    assert len(state["requests"]) == 4
    assert len(result["records"]) == len(FAMILIES)


def test_suite_refuses_modified_public_pack_before_inference(scripted_api, tmp_path):
    state, config = scripted_api
    suite = tmp_path / "suite"
    manifest = stage(suite, split="dev", roots_per_family=1)
    path = suite / manifest["roots"][0]["root_id"] / "candidate.py"
    path.write_text("changed")
    with pytest.raises(ValueError, match="suite_public_file_mismatch"):
        run_suite(suite, tmp_path / "run", OpenAICompatibleClient(config))
    assert not state["requests"]


def test_mcp_cli_frames_execute_and_withhold_private_score(tmp_path):
    fixture = run_fixture("root_statistics", 0, "dev")
    frames = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18"}},
              {"jsonrpc": "2.0", "method": "notifications/initialized"},
              {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    frames += [{"jsonrpc": "2.0", "id": i + 3, "method": "tools/call",
                "params": {"name": row["tool"], "arguments": row["arguments"]}}
               for i, row in enumerate(fixture.trace)]
    out = tmp_path / "mcp"
    proc = subprocess.run([sys.executable, "-m", "datagoblin.goblinbench_v5", "serve",
                           "--family", "root_statistics", "--seed", "0", "--split", "dev", "--out", str(out)],
                          input="\n".join(canonical(f) for f in frames) + "\n", text=True,
                          capture_output=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(replies) == len(fixture.trace) + 2
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert len(replies[1]["result"]["tools"]) == 5
    assert replies[-1]["result"]["structuredContent"]["accepted"]
    assert "private_checks" not in proc.stdout
    score = json.loads((out / "score.json").read_text())
    assert score["task_success"]
    assert score["controller_kind"] == "goose_mcp_unqualified"
    assert replay(out)["replayed"]


def test_mcp_bad_frames_do_not_execute_actions(tmp_path):
    ep = episode(tmp_path / "episode")
    source = io.StringIO('not-json\n{"jsonrpc":"2.0","id":3,"method":"bad"}\n')
    sink = io.StringIO()
    score = serve_stream(ep, source, sink)
    replies = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert replies[0]["error"]["code"] == -32600
    assert replies[1]["error"]["code"] == -32601
    assert score["tool_calls"] == 0


def test_mcp_rejects_nonfinite_json_and_unpaired_unicode(tmp_path):
    ep = episode(tmp_path / "episode")
    source = io.StringIO('{"jsonrpc":"2.0","id":NaN,"method":"ping"}\n'
                         '{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}\n')
    sink = io.StringIO()
    serve_stream(ep, source, sink)
    replies = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert all(r["error"]["code"] == -32600 and r["id"] is None for r in replies)


def test_cli_stage_reports_full_public_pack(tmp_path, capsys):
    assert main(["stage", "--split", "public_test", "--roots-per-family", "1", "--out", str(tmp_path / "pack")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["root_count"] == len(FAMILIES)
    assert not result["private_inputs_included"]
    assert not result["scientific_confirmation"]
