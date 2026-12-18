"""Opt-in investigation portfolio with bounded one-edit proposal search."""
from __future__ import annotations

from .local_repair import portfolio_plan as edit_plan
from .portfolio import portfolio_plan

# Conservative engineering thresholds selected on exposed development runs.
# An explicit strategy always overrides dispatch; auto retains the prior policy.
EDIT_PRICE_US = 1000


def dispatch_plan(ledger, proposal, *, strategy, query_price_us, alphabet, bound, max_length,
                  remaining_queries, remaining_symbols, initial_budget, limit, local_queries=0):
    """Select public-evidence planners; every output remains an unverified proposal.

    The session owner supplies its monotone count of prior local distinguishing
    recommendations. Each recommendation consumes an allowance even if ignored.
    Membership acquisition remains separately charged by the environment.
    """
    args = dict(alphabet=alphabet, bound=bound, max_length=max_length,
                remaining_queries=remaining_queries, remaining_symbols=remaining_symbols, limit=limit)
    chosen = strategy
    if strategy == "adaptive":
        if query_price_us >= EDIT_PRICE_US:
            chosen = "local_edit"
        elif query_price_us >= 10:
            chosen = "repair"
        else:
            chosen = "cold"
    if chosen == "local_edit":
        plan = edit_plan(ledger, proposal=proposal, strategy="repair", membership_cost_us=query_price_us,
                         local_queries=local_queries, **args)
        route = plan.pop("strategy")
        return {**plan, "route": "cold" if route == "cold" else "local_edit", "local_route": route,
                "requested_strategy": strategy, "selected_strategy": chosen}
    plan = portfolio_plan(ledger, proposal, strategy=chosen, query_price_us=query_price_us,
                          initial_budget=initial_budget, **args)
    return {**plan, "requested_strategy": strategy, "selected_strategy": chosen}
