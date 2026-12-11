"""Offline deterministic unit tests for GoblinBench v4.03 (GB-V4-03)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from datagoblin.goblinbench_v4_03 import INTERFERENCE_CONDITIONS, MIXED_MODE_SUBTYPES
from datagoblin.goblinbench_v4_03.causal_interventions import build_phase3_intervention_specs, summarize_v43_rows
from datagoblin.goblinbench_v4_03.interference_gym import (
    build_v43_tool_args,
    exact_regret_for_choice,
    generate_v43_sealed_pack,
    make_matched_interference_bundle,
    make_mixed_mode_switch_item,
    render_v43_prompt,
)
from datagoblin.goblinbench_v4_03.phase0_audit import reconcile_v4_02_paired_statistics


def test_matched_6_condition_interference_shares_identical_math() -> None:
    rng = random.Random(20261243)
    meta, items = make_matched_interference_bundle("correlated_evidence", "tier2_medium", rng, root_tag="t0")
    assert len(items) == len(INTERFERENCE_CONDITIONS) == 6
    seen_conds = set()
    ref_q = items[0][1]["q"]
    ref_opt = items[0][1]["optimal_indices"]
    ref_actions = items[0][0]["actions"]
    for pub, gld in items:
        cond = pub["interference_condition"]
        seen_conds.add(cond)
        assert pub["math_root_id"] == meta["math_root_id"]
        assert gld["q"] == ref_q
        assert gld["optimal_indices"] == ref_opt
        assert pub["actions"] == ref_actions
        prompt, perm = render_v43_prompt(pub, order=0)
        assert len(perm) == len(ref_actions)
        assert "ANSWER:" in prompt
        # Optimal choice has zero exact regret; suboptimal choice has positive regret
        assert exact_regret_for_choice(gld, ref_opt[0]) == 0.0
    assert seen_conds == set(INTERFERENCE_CONDITIONS)


def test_mixed_mode_intra_episode_switch_items() -> None:
    rng = random.Random(20261243)
    for sub in MIXED_MODE_SUBTYPES:
        pub, gld = make_mixed_mode_switch_item(sub, rng)
        assert pub["family"] == "mixed_mode_switch"
        assert gld["regime"] == sub
        assert len(gld["optimal_indices"]) == 1
        assert len(gld["q"]) == 4
        assert "stage_b_spec" in gld
        prompt, perm = render_v43_prompt(pub, order=1)
        assert len(perm) == 4
        assert "MIXED-MODE" in prompt
        ok_args, ok_err = build_v43_tool_args(
            "bayes_evidence_combine",
            {"action": "VERIFY", "tool": "bayes_evidence_combine", "input_ref": "observed_state"},
            pub,
            pub["input"]["initial_observations"],
        )
        assert ok_args is not None and ok_err is None and "prior" in ok_args
        bad_args, bad_err = build_v43_tool_args(
            "hallucinated_tool",
            {"action": "VERIFY", "tool": "hallucinated_tool"},
            pub,
            pub["input"]["initial_observations"],
        )
        assert bad_args is None and bad_err is not None


def test_v43_sealed_pack_zero_leakage(tmp_path: Path) -> None:
    man = generate_v43_sealed_pack(
        tmp_path / "pack",
        seed=99911,
        n_interf_dev_roots=2,
        n_interf_ood_roots=3,
        n_mixed_dev_roots=3,
        n_mixed_ood_roots=3,
        n_mixed_train_roots=3,
        n_interf_train_roots=2,
    )
    assert man["zero_leakage_verified"] is True
    assert man["counts"]["interference_ood_items"] == 18
    assert man["counts"]["mixed_mode_ood_roots"] == 3


def test_phase3_specs_and_summary_and_v402_reconciliation() -> None:
    specs = build_phase3_intervention_specs(exact_r16_supported=False)
    assert len(specs) == 16
    assert {s["family"] for s in specs} >= {
        "global_interp",
        "layer_band_restore",
        "component_restore",
        "singular_component_removal",
        "orthogonal_subspace_protect",
        "norm_matched_random_control",
        "rank_matched_compression",
    }
    sample_rows = [
        {
            "id": "a",
            "root": "r1",
            "condition": "internal_only",
            "correct": True,
            "strict_compliant_correct": True,
            "strategy_ok": True,
            "exact_regret": 0.0,
            "truncated": False,
            "reasoning_tokens": 120,
            "tool_calls": 0,
            "disallowed_tool_attempts": 0,
            "invalid_certs_accepted": 0,
            "solver_fee_milli": 0,
            "solver_ms": 0.0,
        },
        {
            "id": "b",
            "root": "r1",
            "condition": "mandatory_tool",
            "correct": False,
            "strict_compliant_correct": False,
            "strategy_ok": False,
            "exact_regret": 0.5,
            "truncated": False,
            "reasoning_tokens": 200,
            "tool_calls": 1,
            "disallowed_tool_attempts": 0,
            "invalid_certs_accepted": 0,
            "solver_fee_milli": 30,
            "solver_ms": 1.2,
        },
    ]
    summ = summarize_v43_rows(sample_rows)
    assert summ["overall"]["accuracy"] == 0.5
    assert summ["independent_reasoning_subset"]["accuracy"] == 1.0

    # Reconcile committed V4-02 receipt directly when present in repo!
    repo_root = Path(__file__).resolve().parents[2]
    v402_rows = repo_root / "reports/goblinbench_v4_02/receipts/v4_02_ood_rows.json"
    if v402_rows.exists():
        rec = reconcile_v4_02_paired_statistics(v402_rows)
        b_vs_det = rec["pooled_rlvr_vs_deterministic_fallback_bellman_ood"]
        assert b_vs_det["unit_1_presentation_pooled"]["wins"] == 22
        assert b_vs_det["unit_1_presentation_pooled"]["losses"] == 3
        assert b_vs_det["unit_2_seed_x_root_both_orders_pooled"]["wins"] == 17
        assert b_vs_det["unit_2_seed_x_root_both_orders_pooled"]["losses"] == 2
        assert b_vs_det["unit_3_strict_independent_unique_roots"]["n_independent_roots"] == 36


def test_remote_tml_renderer_loopback_contract() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import pytest

    pytest.importorskip("tinker")
    pytest.importorskip("tinker_cookbook")
    pytest.importorskip("torch")
    from tinker_cookbook.renderers.base import ParseTermination

    from datagoblin.goblinbench_v4_03.remote_renderer import RemoteTmlV0Renderer

    class _FakeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/stop_sequences":
                resp = {"stop": [199999]}
            elif self.path == "/build_generation_prompt":
                resp = {"tokens": [10, 20, 30]}
            elif self.path == "/parse_response":
                resp = {
                    "message": {"role": "assistant", "content": [{"type": "text", "text": "ANSWER: A"}]},
                    "termination": "stop_sequence",
                }
            elif self.path == "/build_supervised_example":
                resp = {"tokens": [10, 20, 30, 40], "weights": [0.0, 0.0, 1.0, 1.0]}
            else:
                resp = {"error": "not_found"}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rend = RemoteTmlV0Renderer(f"http://127.0.0.1:{port}")
        assert rend.get_stop_sequences() == [199999]
        mi = rend.build_generation_prompt([{"role": "user", "content": "hi"}], effort=0.2)
        assert list(mi.to_ints()) == [10, 20, 30]
        msg, term = rend.parse_response([10, 20, 199999])
        assert term == ParseTermination.STOP_SEQUENCE
        assert msg["role"] == "assistant"
        mi_sft, w = rend.build_supervised_example([{"role": "user", "content": "hi"}], effort=0.2)
        assert list(mi_sft.to_ints()) == [10, 20, 30, 40]
        assert float(w.sum()) == 2.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_hf_inkling2_renderer_framing_and_parse_offline() -> None:
    import pytest

    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.renderers.base import ParseTermination

    from datagoblin.goblinbench_v4_03.remote_renderer import (
        TOK_CONTENT_TEXT,
        TOK_CONTENT_THINKING,
        TOK_END_MESSAGE,
        TOK_MESSAGE_MODEL,
        TOK_MESSAGE_SYSTEM,
        TOK_MESSAGE_USER,
        TOK_MODEL_END_SAMPLING,
        HfInkling2Renderer,
    )

    class _StubEnc:
        def encode_ordinary(self, text: str) -> list[int]:
            return [ord(c) for c in text]

        def decode(self, toks: list[int]) -> str:
            return "".join(chr(t) for t in toks)

    rend = object.__new__(HfInkling2Renderer)
    rend.repo_id = "stub"
    rend._enc = _StubEnc()

    toks, weights = rend.render_tokens_and_weights(
        [
            {"role": "user", "content": "Q"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "T"},
                    {"type": "text", "text": "A"},
                ],
            },
        ],
        effort=0.2,
    )
    assert toks[:2] == [TOK_MESSAGE_SYSTEM, TOK_CONTENT_TEXT]
    assert TOK_MESSAGE_USER in toks
    assert toks[-1] == TOK_MODEL_END_SAMPLING
    assert sum(1 for w in weights if w == 1.0) == 9  # 2 blocks * 4 toks + end_sampling

    resp_toks = [
        TOK_MESSAGE_MODEL,
        TOK_CONTENT_THINKING,
        ord("T"),
        TOK_END_MESSAGE,
        TOK_MESSAGE_MODEL,
        TOK_CONTENT_TEXT,
        ord("A"),
        TOK_END_MESSAGE,
        TOK_MODEL_END_SAMPLING,
    ]
    msg, term = rend.parse_response(resp_toks)
    assert term == ParseTermination.STOP_SEQUENCE
    assert msg["content"] == [
        {"type": "thinking", "thinking": "T"},
        {"type": "text", "text": "A"},
    ]
    # Truncated response without TOK_MODEL_END_SAMPLING -> MALFORMED
    _msg2, term2 = rend.parse_response(resp_toks[:-1])
    assert term2 == ParseTermination.MALFORMED
