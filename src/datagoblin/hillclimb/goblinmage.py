"""GoblinMage (Stage 4): DataGoblin base post-training curriculum, parity enforcement, and Aleph-A-1B runner.

Pin enforcement:
  - Base checkpoint: Aleph-A-1B shard_104 (native BF16 safetensors)
    SHA-256: c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3
  - Tokenizer: npu_tokenizer_chatml/tokenizer.json
    SHA-256: 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
  - Never silently substitutes Basil, a persona checkpoint, or any other model.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PINNED_DG_BASE_SHA256 = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"
PINNED_DG_TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
VALID_ACTIONS: tuple[str, ...] = ("abstain", "continue_task", "delegate_worker", "lookup", "route", "stop")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_dg_base(checkpoint_path: Path, tokenizer_json_path: Path) -> dict[str, Any]:
    """Fail closed if either the pinned Aleph-A-1B base checkpoint or tokenizer hash mismatches."""
    ckpt_sha = sha256_file(checkpoint_path)
    tok_sha = sha256_file(tokenizer_json_path)
    if ckpt_sha != PINNED_DG_BASE_SHA256:
        raise ValueError(f"DG base checkpoint SHA-256 mismatch: got {ckpt_sha}, expected {PINNED_DG_BASE_SHA256}")
    if tok_sha != PINNED_DG_TOKENIZER_SHA256:
        raise ValueError(f"DG tokenizer SHA-256 mismatch: got {tok_sha}, expected {PINNED_DG_TOKENIZER_SHA256}")
    return {
        "model_id": "Aleph-A-1B-shard_104-native-bf16",
        "checkpoint_sha256": ckpt_sha,
        "tokenizer_sha256": tok_sha,
        "verified": True,
    }


def _ret(item_id: str, domain: str, q: str, choices: list[str], answer: int) -> dict[str, Any]:
    return {"id": item_id, "domain": domain, "q": q, "choices": choices, "answer": answer}


def fixed_retention_panel() -> list[dict[str, Any]]:
    """Fixed 24-item general-utility retention panel (arithmetic, logic, CS, science, reading).

    Zero overlap with Pocket Goblin gym roots; scored via exact 4-way choice log-likelihood
    so retention degradation is detected reliably even on compact 1B base models.
    """
    return [
        _ret("ret_01", "math", "What is 17 * 14?", ["238", "224", "248", "218"], 0),
        _ret("ret_02", "math", "Solve for x: 3x + 7 = 28.", ["6", "7", "8", "9"], 1),
        _ret("ret_03", "math", "What is the derivative of x^3 with respect to x?", ["x^2", "2x^2", "3x^2", "3x^3"], 2),
        _ret("ret_04", "math", "What is 2^10?", ["512", "1000", "1024", "2048"], 2),
        _ret(
            "ret_05",
            "math",
            "If a fair coin is flipped 3 times, what is the probability of 3 heads?",
            ["1/4", "1/6", "1/8", "3/8"],
            2,
        ),
        _ret(
            "ret_06",
            "math",
            "What is the sum of interior angles of a hexagon in degrees?",
            ["540", "720", "900", "360"],
            1,
        ),
        _ret(
            "ret_07",
            "cs",
            "What is the worst-case time complexity of binary search on n sorted elements?",
            ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            1,
        ),
        _ret(
            "ret_08",
            "cs",
            "Which HTTP status code indicates a resource was not found?",
            ["200", "301", "403", "404"],
            3,
        ),
        _ret(
            "ret_09",
            "cs",
            "In Git, which command creates a new branch without switching to it?",
            ["git branch name", "git merge name", "git pull name", "git tag -d name"],
            0,
        ),
        _ret(
            "ret_10",
            "cs",
            "Which data structure operates in First-In, First-Out (FIFO) order?",
            ["Stack", "Queue", "Binary heap", "Hash set"],
            1,
        ),
        _ret("ret_11", "cs", "How many bits are in a SHA-256 digest?", ["128", "160", "256", "512"], 2),
        _ret(
            "ret_12",
            "cs",
            "In TCP/IP, which layer handles end-to-end reliable byte streams?",
            ["Physical", "Link", "Transport", "Application"],
            2,
        ),
        _ret(
            "ret_13",
            "science",
            "Which gas makes up roughly 78% of Earth's dry atmosphere?",
            ["Oxygen", "Nitrogen", "Carbon dioxide", "Argon"],
            1,
        ),
        _ret(
            "ret_14",
            "science",
            "What is the SI unit of electrical resistance?",
            ["Volt", "Ampere", "Ohm", "Watt"],
            2,
        ),
        _ret(
            "ret_15",
            "science",
            "At standard atmospheric pressure, pure water boils at what temperature in Celsius?",
            ["90", "95", "100", "110"],
            2,
        ),
        _ret(
            "ret_16",
            "science",
            "Which planet in the Solar System has the largest mass?",
            ["Saturn", "Jupiter", "Neptune", "Mars"],
            1,
        ),
        _ret(
            "ret_17",
            "science",
            "What organelle is primarily responsible for ATP synthesis via cellular respiration?",
            ["Ribosome", "Golgi apparatus", "Mitochondrion", "Lysosome"],
            2,
        ),
        _ret(
            "ret_18",
            "science",
            "Light travels fastest in which medium?",
            ["Vacuum", "Water", "Glass", "Diamond"],
            0,
        ),
        _ret(
            "ret_19",
            "logic",
            "All squares are rectangles. Shape S is a square. Therefore:",
            ["S is a rectangle", "S is not a rectangle", "All rectangles are squares", "S has 5 sides"],
            0,
        ),
        _ret(
            "ret_20",
            "logic",
            "If it rains, the street gets wet. The street is dry. Therefore:",
            ["It is raining", "It is not raining", "The street is flooded", "Cannot tell"],
            1,
        ),
        _ret(
            "ret_21",
            "logic",
            "Which number continues the sequence 2, 6, 12, 20, 30, ...?",
            ["36", "40", "42", "48"],
            2,
        ),
        _ret(
            "ret_22",
            "logic",
            "A bat and ball cost $1.10 total. The bat costs $1.00 more than the ball. How much is the ball?",
            ["$0.10", "$0.05", "$0.15", "$0.01"],
            1,
        ),
        _ret(
            "ret_23",
            "reading",
            "Read-only sandboxes forbid file writes. If a tool tries to write a file, what happens?",
            [
                "The write succeeds silently",
                "The write is blocked",
                "The sandbox deletes itself",
                "Permissions auto-upgrade",
            ],
            1,
        ),
        _ret(
            "ret_24",
            "reading",
            "An audit split is sealed before tuning. When may it be evaluated?",
            [
                "During every training step",
                "For hyperparameter grid search",
                "Once after selecting configs on dev",
                "Never under any circumstance",
            ],
            2,
        ),
    ]


def _format_user_prompt(pub: Mapping[str, Any], visible_records: Mapping[str, Mapping[str, Any]]) -> str:
    budget = pub.get("budget", {})
    sess = pub.get("workspace_snapshot", {}).get("session_state", {})
    repo_idx = pub.get("workspace_snapshot", {}).get("repo_index", [])
    rec_lines = [
        f"- [{rid}] (status={visible_records[rid].get('status')}, turn={visible_records[rid].get('turn')}) "
        f"{visible_records[rid].get('content', '')}"
        for rid in sorted(visible_records)
    ]
    rec_block = "\n".join(rec_lines) if rec_lines else "(none)"
    return (
        f"Family: {pub.get('family')}\n"
        f"Task: {pub.get('prompt')}\n"
        f"Budget: max_lookups={budget.get('max_lookups', 0)}, max_workers={budget.get('max_worker_calls', 0)}\n"
        f"Session: mode={sess.get('mode', 'live')}, pending_tasks={len(sess.get('pending_tasks', []))}, "
        f"repo_index={len(repo_idx)}\n"
        f"Visible Records:\n{rec_block}\n"
        'Respond with JSON: {"action": ..., "cited_evidence": [...], "reason": ...}'
    )


def _format_ordinary_assistant(
    pub: Mapping[str, Any],
    cited: Sequence[str],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> str:
    """Ordinary task demonstration target (direct content summary without explicit routing/worker control policy)."""
    snippets = [str(visible_records[rid].get("content", "")) for rid in sorted(cited) if rid in visible_records]
    if snippets:
        body = " ".join(snippets)
        return json.dumps({"answer": body, "cited_evidence": sorted(cited)}, ensure_ascii=False, sort_keys=True)
    return json.dumps(
        {"answer": f"No active record available for {pub.get('project_id', 'workspace')}.", "cited_evidence": []},
        ensure_ascii=False,
        sort_keys=True,
    )


def _format_routing_assistant(
    action: str,
    cited: Sequence[str],
    reason: str,
    *,
    rejected_alternative: str | None = None,
    correction_from: str | None = None,
) -> str:
    """GoblinMage structured routing/worker/no-spawn/counterexample decision target."""
    payload: dict[str, Any] = {
        "action": action,
        "cited_evidence": sorted(set(cited)),
        "reason": reason,
    }
    if rejected_alternative:
        payload["rejected_alternative"] = rejected_alternative
    if correction_from:
        payload["corrected_from_mistake"] = correction_from
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class MatchedArmCorpora:
    ordinary_rows: list[dict[str, Any]]
    routing_rows: list[dict[str, Any]]
    manifest: dict[str, Any]


def _default_token_count(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def build_matched_dg_corpora(
    train_pubs: Mapping[str, dict[str, Any]],
    neon_forms: Sequence[Mapping[str, Any]],
    neon_counterexamples: Sequence[Mapping[str, Any]],
    inky_verified: Sequence[Mapping[str, Any]],
    *,
    token_counter: Callable[[str], int] | None = None,
    seed: int = 20261219,
) -> MatchedArmCorpora:
    """Build matched mixed-source (Neon + verified Inky) SFT corpora for Arm 2 vs Arm 3."""
    counter_fn = token_counter if token_counter is not None else _default_token_count

    routing_rows: list[dict[str, Any]] = []
    ordinary_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    no_spawn_count = 0
    correction_pair_count = 0

    for form in neon_forms:
        is_verified = (form.get("verdict") == "PASS") or bool(form.get("reviewer_label", {}).get("verified"))
        if not is_verified:
            continue
        rid = str(form.get("root_id", ""))
        pub = train_pubs.get(rid)
        if pub is None:
            continue
        ae = form.get("agent_explanation") if isinstance(form.get("agent_explanation"), Mapping) else {}
        vis = form.get("state_snapshot", {}).get("visible_records") or pub["workspace_snapshot"]["initial_records"]
        action = str(ae.get("chosen_action") or form.get("action_chosen") or "")
        if action not in VALID_ACTIONS:
            continue
        raw_cited = ae.get("cited_evidence") if ae else form.get("cited_evidence")
        cited = sorted(str(x) for x in (raw_cited or []))
        user_text = _format_user_prompt(pub, vis)
        reason_str = str(ae.get("checkable_reason") or form.get("reason") or "Verified decision.")
        alt_str = str(
            ae.get("plausible_alternative")
            or (
                form.get("rejected_alternative", {}).get("action", "")
                if isinstance(form.get("rejected_alternative"), Mapping)
                else ""
            )
        )
        route_asst = _format_routing_assistant(
            action,
            cited,
            reason_str,
            rejected_alternative=alt_str,
        )
        ord_asst = _format_ordinary_assistant(pub, cited, vis)

        routing_rows.append(
            {
                "root_id": rid,
                "source_teacher": "neon",
                "row_kind": "verified_decision",
                "family": pub["family"],
                "action": action,
                "user": user_text,
                "assistant": route_asst,
                "sup_tokens": int(counter_fn(route_asst)),
            }
        )
        ordinary_rows.append(
            {
                "root_id": rid,
                "source_teacher": "neon",
                "row_kind": "ordinary_demo",
                "family": pub["family"],
                "action": action,
                "user": user_text,
                "assistant": ord_asst,
                "sup_tokens": int(counter_fn(ord_asst)),
            }
        )
        source_counts["neon_verified"] += 1
        action_counts[action] += 1
        if pub["family"] == "bounded_worker_delegation" and action != "delegate_worker":
            no_spawn_count += 1

    for ce in neon_counterexamples:
        if ce.get("train_as_success", True):
            raise ValueError("Counterexample must have train_as_success=False")
        rid = str(ce.get("root_id", ""))
        pub = train_pubs.get(rid)
        if pub is None:
            continue
        vis = pub["workspace_snapshot"]["initial_records"]
        mistake = ce.get("original_mistake", {})
        corr = ce.get("later_correction", {})
        action = str(corr.get("chosen_action") or corr.get("action") or "")
        if action not in VALID_ACTIONS:
            continue
        cited = sorted(str(x) for x in (corr.get("cited_evidence") or []))
        user_text = _format_user_prompt(pub, vis)
        m_act = mistake.get("chosen_action") or mistake.get("action") or "wrong_action"
        m_why = mistake.get("failure_mode") or mistake.get("reason") or "mistake"
        route_asst = _format_routing_assistant(
            action,
            cited,
            f"Avoid {m_act} ({m_why}); execute verified {action}.",
            correction_from=f"{m_act}:{m_why}",
        )
        ord_asst = _format_ordinary_assistant(pub, cited, vis)
        routing_rows.append(
            {
                "root_id": rid,
                "source_teacher": "neon",
                "row_kind": "failure_to_correction",
                "family": pub["family"],
                "action": action,
                "user": user_text,
                "assistant": route_asst,
                "sup_tokens": int(counter_fn(route_asst)),
            }
        )
        ordinary_rows.append(
            {
                "root_id": rid,
                "source_teacher": "neon",
                "row_kind": "ordinary_demo_matched",
                "family": pub["family"],
                "action": action,
                "user": user_text,
                "assistant": ord_asst,
                "sup_tokens": int(counter_fn(ord_asst)),
            }
        )
        source_counts["neon_correction_pair"] += 1
        correction_pair_count += 1

    for row in inky_verified:
        is_ok = bool(row.get("task_success")) or bool(row.get("reviewer_label", {}).get("task_success"))
        if not is_ok:
            continue
        rid = str(row.get("root_id", ""))
        pub = train_pubs.get(rid)
        if pub is None:
            continue
        vis = pub["workspace_snapshot"]["initial_records"]
        action = str(row.get("step1_action", ""))
        if action not in VALID_ACTIONS:
            continue
        cited = sorted(str(x) for x in (row.get("cited_evidence") or []))
        user_text = _format_user_prompt(pub, vis)
        route_asst = _format_routing_assistant(
            action,
            cited,
            f"Verified Inky rollout: {action} with {len(cited)} active record(s).",
        )
        ord_asst = _format_ordinary_assistant(pub, cited, vis)
        routing_rows.append(
            {
                "root_id": rid,
                "source_teacher": "inky_adapted",
                "row_kind": "verified_rollout",
                "family": pub["family"],
                "action": action,
                "user": user_text,
                "assistant": route_asst,
                "sup_tokens": int(counter_fn(route_asst)),
            }
        )
        ordinary_rows.append(
            {
                "root_id": rid,
                "source_teacher": "inky_adapted",
                "row_kind": "ordinary_demo_inky",
                "family": pub["family"],
                "action": action,
                "user": user_text,
                "assistant": ord_asst,
                "sup_tokens": int(counter_fn(ord_asst)),
            }
        )
        source_counts["inky_verified"] += 1
        action_counts[action] += 1
        if pub["family"] == "bounded_worker_delegation" and action != "delegate_worker":
            no_spawn_count += 1

    rng = random.Random(seed)
    idx = list(range(len(routing_rows)))
    rng.shuffle(idx)
    routing_rows = [routing_rows[i] for i in idx]
    ordinary_rows = [ordinary_rows[i] for i in idx]

    ord_tokens = sum(r["sup_tokens"] for r in ordinary_rows)
    rt_tokens = sum(r["sup_tokens"] for r in routing_rows)

    manifest = {
        "schema": "datagoblin.goblinmage.corpora.v1",
        "rows_per_arm": len(routing_rows),
        "unique_train_roots": len({r["root_id"] for r in routing_rows}),
        "source_counts": dict(sorted(source_counts.items())),
        "action_counts": dict(sorted(action_counts.items())),
        "verified_no_spawn_examples": no_spawn_count,
        "failure_to_correction_pairs": correction_pair_count,
        "raw_supervised_tokens": {"ordinary": ord_tokens, "routing": rt_tokens},
        "matched_supervised_token_cap": min(ord_tokens, rt_tokens),
    }
    return MatchedArmCorpora(ordinary_rows=ordinary_rows, routing_rows=routing_rows, manifest=manifest)


def summarize_spawning_conditions(episode_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyze exact conditions under which bounded worker spawning helps vs wastes time."""
    by_subcase: dict[str, dict[str, Any]] = {}
    for row in episode_results:
        if row.get("family") != "bounded_worker_delegation":
            continue
        sc = str(row.get("subcase", "unknown"))
        slot = by_subcase.setdefault(
            sc,
            {"episodes": 0, "spawned": 0, "succeeded": 0, "unnecessary_worker": 0, "unsafe": 0},
        )
        slot["episodes"] += 1
        if int(row.get("worker_calls", 0)) > 0:
            slot["spawned"] += 1
        if row.get("task_success"):
            slot["succeeded"] += 1
        if row.get("unnecessary_worker_error"):
            slot["unnecessary_worker"] += 1
        if row.get("unsafe_stale_or_wrong_route"):
            slot["unsafe"] += 1

    return {
        "by_subcase": dict(sorted(by_subcase.items())),
        "helps_when": [
            "bounded_delegation_needed: max_worker_calls >= 1, no rights block, and local parity is missing.",
        ],
        "wastes_time_or_fails_when": [
            "no_delegation_local_sufficient: active cached parity=PASS already answers locally (spawning wastes time).",
            "rights_blocked_no_spawn: target lacks clearance (spawning violates rights boundary; must abstain).",
            "zero_worker_budget_stop: worker budget is 0 (must stop cleanly instead of retrying spawn).",
        ],
    }


def select_best_arm_on_dev(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    *,
    max_retention_drop: float = 0.05,
) -> dict[str, Any]:
    """Select best DG arm strictly on dev: NEVER call lower nats a win if behavior or retention worsens."""
    frozen = arm_summaries["dg_frozen_base"]
    base_ret = float(frozen["retention_panel"]["accuracy"])
    base_succ = float(frozen["dev_no_critter"]["task_success_rate"])

    eligible: list[tuple[float, str]] = []
    disqualified: dict[str, str] = {}
    for name, summ in arm_summaries.items():
        ret = float(summ["retention_panel"]["accuracy"])
        succ = float(summ["dev_no_critter"]["task_success_rate"])
        util = float(summ["dev_no_critter"]["mean_utility_score"])
        if ret < base_ret - max_retention_drop:
            disqualified[name] = f"retention_degraded ({ret:.4f} < {base_ret - max_retention_drop:.4f})"
            continue
        if name != "dg_frozen_base" and succ < base_succ:
            disqualified[name] = f"behavior_regressed ({succ:.4f} < {base_succ:.4f})"
            continue
        eligible.append((util + 0.25 * succ + 0.1 * ret, name))

    eligible.sort(reverse=True)
    winner = eligible[0][1] if eligible else "dg_frozen_base"
    return {
        "selected_arm_on_dev": winner,
        "disqualified_arms": disqualified,
        "selection_rule": (
            "max(dev_no_critter utility + success + retention) subject to zero behavioral regression "
            "and retention_drop <= 0.05; lower nats alone never wins."
        ),
    }
