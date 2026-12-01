"""Public synthetic tests for the opt-in local-edit portfolio."""
from datagoblin.ldt.dispatch import dispatch_plan
from datagoblin.ldt.joint_bench import run, task
from datagoblin.ldt.portfolio import portfolio_plan
from datagoblin.ldt.server import Service
from datagoblin.ldt.service import Investigation

# The proposal differs from the teacher at one cell. The initial observed
# counterexample leaves several compatible local hypotheses.
CONFIG = {
    "task_id": "public-local-edit-fixture", "version": "1", "split": "dev", "state_bound": 3, "alphabet": 8,
    "query_budget": 256, "query_price_us": 1000,
    "teacher": {"T": [[2, 0, 0, 1, 2, 2, 1, 0], [2, 2, 0, 2, 2, 1, 0, 1], [2, 1, 1, 1, 0, 1, 2, 1]],
                "Y": [0, 1, 0], "start": 2},
    "proposal": {"T": [[2, 0, 2, 1, 2, 2, 1, 0], [2, 2, 0, 2, 2, 1, 0, 1], [2, 1, 1, 1, 0, 1, 2, 1]],
                 "Y": [0, 1, 0], "start": 2},
}
ARGS = dict(alphabet=8, bound=3, max_length=64, remaining_queries=255,
            remaining_symbols=32765, initial_budget=256, limit=16)
LEDGER = {(4, 2, 1): 0}


def test_dispatch_is_opt_in():
    for price in (0, 10, 1000):
        baseline = portfolio_plan(LEDGER, CONFIG["proposal"], strategy="auto", query_price_us=price, **ARGS)
        plan = dispatch_plan(LEDGER, CONFIG["proposal"], strategy="auto", query_price_us=price, **ARGS)
        assert all(plan[k] == v for k, v in baseline.items())
    for price, expected in ((0, "cold"), (100, "repair"), (1000, "local_edit")):
        plan = dispatch_plan(LEDGER, CONFIG["proposal"], strategy="adaptive", query_price_us=price, **ARGS)
        assert plan["selected_strategy"] == expected


def test_local_probe_cap_is_monotone(tmp_path):
    inv = Investigation(CONFIG, tmp_path)
    worker = Service(inv)
    worker.call("ldt_query", {"words": [[4, 2, 1]]})
    for _ in range(32):
        plan = worker.call("ldt_portfolio_plan", {"strategy": "local_edit"})
        assert plan["phase"] == "distinguish" and plan["words"] == [[1]]
    plan = worker.call("ldt_portfolio_plan", {"strategy": "adaptive"})
    assert plan["route"] == "cold"
    assert inv.metrics["local_probe_recommendations"] == 32
    assert len(inv.ledger) == 1 and inv.state == "open"


def test_explicit_local_repair_through_worker(tmp_path):
    inv = Investigation(CONFIG, tmp_path)
    worker = Service(inv)
    worker.call("ldt_query", {"words": [[4, 2, 1]]})
    assert not worker.call("ldt_submit_conformance", {"hyp": CONFIG["proposal"]})["verified"]
    for _ in range(100):
        plan = worker.call("ldt_portfolio_plan", {"strategy": "local_edit", "limit": 16})
        if plan["status"] == "needs_evidence":
            worker.call("ldt_query", {"words": plan["words"]})
        elif plan["status"] == "ready":
            if plan["proof_type"] == "cover":
                result = worker.call("ldt_submit_cover", {"representatives": plan["representatives"],
                                                         "suffixes": plan["suffixes"]})
            else:
                result = worker.call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
            assert result["verified"]
            break
        else:
            raise AssertionError(plan)
    assert inv.state == "verified" and inv.metrics["local_probe_recommendations"] > 0
    assert len(inv.ledger) <= 256


def test_public_evidence_only(tmp_path):
    a = Investigation(CONFIG, tmp_path / "a")
    # No membership queries yet, so changing the private teacher must not
    # affect the planner's output given identical public proposals and budgets.
    changed = {**CONFIG, "teacher": CONFIG["proposal"]}
    b = Investigation(changed, tmp_path / "b")
    assert a.portfolio_plan(strategy="local_edit") == b.portfolio_plan(strategy="local_edit")


def test_exposed_benchmark_variants():
    for seed in range(43801, 43809):
        for mode in ("repair", "short_cover", "joint", "local_edit", "adaptive_1000"):
            row = run(task(seed), 256, mode)
            assert row["queries"] <= 256
            assert row["verified"] in (True, False)
