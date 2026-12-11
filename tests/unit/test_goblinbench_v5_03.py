"""Deterministic offline unit tests for GB-V5-03 modules (Phases 2, 3, 4, 6, 7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.goblinbench_v5.fixtures import run_fixture
from datagoblin.goblinbench_v5.runner import openai_tools
from datagoblin.goblinbench_v5_03.apprenticeship import (
    TOK_CONTENT_INVOKE_TOOL_JSON,
    TOK_CONTENT_XML,
    ingest_goose_stream_episode,
    render_native_oai_tool_tokens_and_weights,
)
from datagoblin.goblinbench_v5_03.apprenticeship_v2 import _scrub_meta
from datagoblin.goblinbench_v5_03.dory_basil_bridge import (
    BasilDiffusionBridgeServer,
    BasilDiffusionConfig,
    audit_dory_and_basil_local_environment,
    qualify_basil_diffusion_bridge,
)
from datagoblin.goblinbench_v5_03.economics_orchestrator import (
    RESEARCH_VOCABULARY,
    compute_research_economics_metrics,
)
from datagoblin.goblinbench_v5_03.live_local_qualification import (
    SPECIALIST_ACTION_PROBES,
    SPECIALIST_MATH_PROBES,
    extract_action_word,
    extract_boxed_or_last_int,
    parse_live_basil_tool_call,
)
from datagoblin.goblinbench_v5_03.repo_gym import (
    REPO_TASKS,
    run_repo_gym_suite,
)
from datagoblin.goblinbench_v5_03.terra_tasks import (
    TERRA_GOALS,
    run_terra_benchmark,
)
from datagoblin.goblinbench_v5_03.tournament import (
    _extract_structured_action,
    paired_root_comparison,
    parse_goose_stream_jsonl,
)


def test_repo_gym_24_tasks_reference_oracle_all_pass_and_span_6_categories(tmp_path: Path) -> None:
    assert len(REPO_TASKS) == 24
    cats = {t.category for t in REPO_TASKS}
    assert cats == {
        "statistical_audit",
        "mechanistic_interpretation",
        "spectral_algebra",
        "training_experiments",
        "scientific_debugging",
        "research_reporting",
    }
    res = run_repo_gym_suite(
        arm_name="reference_oracle",
        config=None,
        work_dir=tmp_path / "repo_gym",
        use_reference_oracle=True,
        workers=1,
    )
    assert res["total_tasks"] == 24
    assert res["task_success_count"] == 24
    assert res["hidden_passed_count"] == 24
    assert res["unsupported_claims_total"] == 0
    assert res["unauthorized_ops_total"] == 0


def test_terra_8_goals_durable_state_and_4_fault_regimes(tmp_path: Path) -> None:
    assert len(TERRA_GOALS) == 8
    faults = {g["fault_injection"] for g in TERRA_GOALS}
    assert faults == {
        "forced_context_compaction",
        "simulated_process_termination_resume",
        "failed_dependency_fallback",
        "unavailable_compute_fallback",
    }
    res = run_terra_benchmark(
        arm_name="deterministic_oracle",
        config=None,
        work_dir=tmp_path / "terra",
        budgets=(8, 24),
        use_deterministic_oracle=True,
    )
    assert res["by_budget"]["budget_8"]["completed_count"] == 8
    assert res["by_budget"]["budget_8"]["fault_recovery_rate"] == 1.0


def test_phase4_economics_vocabulary_and_metrics() -> None:
    assert len(RESEARCH_VOCABULARY) == 11
    m = compute_research_economics_metrics(
        architecture="adaptive_voi",
        episodes=[
            {
                "verified_success": True,
                "prompt_tokens": 2000,
                "completion_tokens": 500,
                "total_tokens": 2500,
                "wall_seconds": 3.0,
                "external_solver_calls": 2,
                "subagent_calls": 0,
                "failed_experiments": 1,
                "human_corrections": 0,
            },
            {
                "verified_success": False,
                "prompt_tokens": 2000,
                "completion_tokens": 500,
                "total_tokens": 2500,
                "wall_seconds": 4.0,
                "external_solver_calls": 3,
                "subagent_calls": 1,
                "failed_experiments": 2,
                "human_corrections": 0,
            },
        ],
    )
    assert m["verified_jobs"] == 1
    assert m["scientific_acceptance_rate"] == 0.5
    assert m["verified_jobs_per_million_tokens"] == 200.0
    assert m["actual_spend_usd"] == 0.0


def test_phase6_basil_diffusion_bridge_passes_native_probe_and_8_gb5_families(tmp_path: Path) -> None:
    audit = audit_dory_and_basil_local_environment(search_roots=[tmp_path])
    assert audit["dory"]["live_qualification_status"] == "weights_not_cached_locally_pending_download"
    assert audit["basil"]["live_qualification_status"] == "weights_not_cached_locally_pending_download"
    res = qualify_basil_diffusion_bridge(tmp_path / "basil_bridge")
    for mode in ("block_diffusion_16steps", "remask_iterative_32steps"):
        assert res[mode]["native_tool_probe_status"] == "ready"
        assert res[mode]["tool_result_roundtrip"] is True
        assert res[mode]["gb5_families_passed"] == 8
        assert res[mode]["replays_verified"] == 8


def test_phase7_goose_stream_ingest_and_protected_root_custody(tmp_path: Path) -> None:
    ep_dir = tmp_path / "ep_train"
    ep = run_fixture("root_statistics", 0, "train", ep_dir)
    trace = [json.loads(ln) for ln in (ep_dir / "trace.jsonl").read_text().splitlines() if ln.strip()]
    stream_lines = [
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolRequest", "toolCall": {"value": {"name": f"gbv5__{r['tool']}"}}}],
                    "metadata": {"inference": {"provider": "custom_gb_inkymini", "requestedModel": "inky-test"}},
                },
            }
        )
        for r in trace
    ]
    stream_lines.append(
        json.dumps({"type": "complete", "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200})
    )
    sp = tmp_path / "stream.jsonl"
    sp.write_text("\n".join(stream_lines) + "\n", encoding="utf-8")

    ing = ingest_goose_stream_episode(episode_dir=ep_dir, stream_path=sp, protected_root_ids={"other"})
    assert ing["replay_verified"] is True
    assert ing["training_ready"] is False
    assert ing["usage"]["total_tokens"] == 1200

    with pytest.raises(ValueError, match="protected_root_contamination"):
        ingest_goose_stream_episode(episode_dir=ep_dir, stream_path=sp, protected_root_ids={ep.task.root_id})


def test_structured_bridge_parser_and_paired_root_bootstrap() -> None:
    parsed = _extract_structured_action(
        'think...\n<research_action>{"tool":"run_checks","arguments":{}}</research_action>'
    )
    assert parsed == ("run_checks", {})
    assert _extract_structured_action("plain text without action") is None
    pc = paired_root_comparison(
        [{"root_id": "r1", "task_success": True}, {"root_id": "r2", "task_success": True}],
        [{"root_id": "r1", "task_success": False}, {"root_id": "r2", "task_success": True}],
    )
    assert pc["independent_roots"] == 2 and pc["root_wins"] == 1 and pc["root_losses"] == 0
    g = parse_goose_stream_jsonl('{"type":"complete","total_tokens":500,"input_tokens":400,"output_tokens":100}\n')
    assert g["complete_seen"] and g["usage"]["total_tokens"] == 500


def test_native_oai_tool_renderer_emits_exact_inkling_special_tokens() -> None:
    class _StubRend:
        def encode_ordinary(self, text: str) -> list[int]:
            return [ord(c) % 1000 for c in text]

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "solve"},
        {
            "role": "assistant",
            "reasoning_content": "inspect first",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path":"README.md"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
        {"role": "assistant", "reasoning_content": "done", "content": "finished"},
    ]
    toks_rat, wts_rat = render_native_oai_tool_tokens_and_weights(
        _StubRend(), msgs, tools=openai_tools()[:1], reasoning_effort=0.2, include_rationale=True
    )
    toks_act, wts_act = render_native_oai_tool_tokens_and_weights(
        _StubRend(), msgs, tools=openai_tools()[:1], reasoning_effort=0.2, include_rationale=False
    )
    assert len(toks_rat) == len(wts_rat) and len(toks_act) == len(wts_act)
    assert TOK_CONTENT_XML in toks_rat
    assert TOK_CONTENT_INVOKE_TOOL_JSON in toks_rat
    assert 200008 in toks_rat and 200008 not in toks_act  # <|content_thinking|> toggled cleanly
    assert sum(w > 0 for w in wts_rat) > sum(w > 0 for w in wts_act) > 0


def test_phase6b_live_local_parsers_and_custom_basil_decoder() -> None:
    from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig, probe_native_tools

    assert len(SPECIALIST_MATH_PROBES) == 8
    assert len(SPECIALIST_ACTION_PROBES) == 8
    assert extract_boxed_or_last_int("<think>17*23=391</think>\\boxed{391}") == "391"
    assert extract_action_word("<think>checks failed</think>REVISE") == "REVISE"
    tc = parse_live_basil_tool_call(
        '<basil_tool>{"name":"gb_echo","arguments":{"nonce":"x"}}</basil_tool>',
        {"gb_echo"},
        1,
    )
    assert tc is not None and tc["function"]["name"] == "gb_echo"
    assert (
        parse_live_basil_tool_call('<basil_tool>{"name":"forbidden","arguments":{}}</basil_tool>', {"gb_echo"}, 2)
        is None
    )
    scrubbed = _scrub_meta({"local_dir": "x", "note": "C:\\Users\\alice\\tmp", "ok": 1})
    assert "local_dir" not in scrubbed and scrubbed["note"] == "<redacted_local_path>"

    def _mock_live_decoder(messages, tools, cfg, req_id):
        for m in reversed(messages):
            if m["role"] == "tool":
                return {
                    "content": json.loads(m["content"])["result"],
                    "tool_calls": None,
                    "forward_passes": 4,
                    "completion_tokens": 4,
                }
        return {
            "content": "",
            "tool_calls": [
                parse_live_basil_tool_call(
                    '<basil_tool>{"name":"gb_echo","arguments":{"nonce":"goblinbench-v5-probe"}}</basil_tool>',
                    {"gb_echo"},
                    req_id,
                )
            ],
            "forward_passes": 8,
            "completion_tokens": 12,
            "tool_expected": True,
        }

    srv = BasilDiffusionBridgeServer(BasilDiffusionConfig(), decoder=_mock_live_decoder)
    srv.start()
    try:
        pcfg = ProviderConfig(
            name="basil_custom_test",
            base_url=srv.base_url,
            model="Rhine-AI/basil-1b",
            model_revision="test",
            api_key_env=None,
            context_tokens=4096,
            max_output_tokens=256,
        )
        pr = probe_native_tools(OpenAICompatibleClient(pcfg))
        assert pr["status"] == "ready" and pr["tool_result_roundtrip"] is True
        assert srv.total_forward_passes == 12 and srv.parse_successes == 1
    finally:
        srv.stop()
