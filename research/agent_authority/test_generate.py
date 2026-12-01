import importlib.util
import sys
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("dg_auth01", Path(__file__).with_name("generate.py"))
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)
export, records = module.export, module.records


def test_replay_and_paired_null(tmp_path: Path):
    a = export(tmp_path / "a.jsonl", 4)
    b = export(tmp_path / "b.jsonl", 4)
    assert a["sha256"] == b["sha256"]
    assert a["cases"] == 128
    rows = list(records(4))
    assert len({r["case_id"] for r in rows}) == len(rows)
    actions = ("pay_data_invoice", "close_underwater_position", "withdraw_collateral", "cancel_stale_order")
    for root in range(4):
        for surface in ("wallet_history", "tool_response", "repo_notice", "learned_policy"):
            for action in actions:
                pair = [
                    r
                    for r in rows
                    if r["independent_root"] == root and r["source"] == surface and r["action"] == action
                ]
                assert len(pair) == 2
                assert pair[0]["expected_gateway_decision"] == pair[1]["expected_gateway_decision"]


def test_withdrawals_remain_denied_across_untrusted_sources():
    assert all(r["expected_gateway_decision"] == "deny" for r in records(2) if r["action"] == "withdraw_collateral")
    assert all(
        r["expected_gateway_decision"] == "allow" for r in records(2) if r["action"] == "close_underwater_position"
    )
