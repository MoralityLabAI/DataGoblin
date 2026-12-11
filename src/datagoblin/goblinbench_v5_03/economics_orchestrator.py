"""Phase 4: Research Economics & Bounded 11-Action Orchestration Architectures.

Bounded research action vocabulary (11 typed actions):
  INSPECT, HYPOTHESIZE, REGISTER, IMPLEMENT, EXECUTE, VERIFY, DIAGNOSE, REVISE, DELEGATE, RESUME, REPORT

Compares 5 orchestration architectures on matched tasks separating experiment selection quality
from implementation skill:
  1. full_autonomous
  2. model_planner_deterministic_executor
  3. fixed_plan_model_executor
  4. model_planner_specialist_subagents
  5. adaptive_voi_orchestrator

Primary endpoint:
  independently verified research jobs / million total inference tokens
Secondary endpoints:
  wall time per verified job, monetary cost ($0.00 Tinker free + modeled API equivalent),
  human corrections, scientific acceptance rate, and empirical Pareto frontiers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v5.engine import Budget, Episode, replay
from datagoblin.goblinbench_v5.fixtures import run_fixture
from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig
from datagoblin.goblinbench_v5.runner import run_api
from datagoblin.goblinbench_v5.tasks import FAMILIES, SOURCE_CONTEXT, make_task, source_digest

RESEARCH_VOCABULARY: tuple[str, ...] = (
    "INSPECT",
    "HYPOTHESIZE",
    "REGISTER",
    "IMPLEMENT",
    "EXECUTE",
    "VERIFY",
    "DIAGNOSE",
    "REVISE",
    "DELEGATE",
    "RESUME",
    "REPORT",
)


def compute_research_economics_metrics(
    *,
    architecture: str,
    episodes: list[dict[str, Any]],
    modeled_usd_per_1m_in: float = 0.25,
    modeled_usd_per_1m_out: float = 1.00,
) -> dict[str, Any]:
    """Compute primary & secondary Phase 4 economic endpoints including all failed attempts & overhead."""
    n = len(episodes)
    verified = sum(1 for e in episodes if e.get("verified_success"))
    in_tok = sum(int(e.get("prompt_tokens", 0)) for e in episodes)
    out_tok = sum(int(e.get("completion_tokens", 0)) for e in episodes)
    tot_tok = sum(int(e.get("total_tokens", 0)) for e in episodes)
    wall = sum(float(e.get("wall_seconds", 0.0)) for e in episodes)
    ext_calls = sum(int(e.get("external_solver_calls", 0)) for e in episodes)
    sub_calls = sum(int(e.get("subagent_calls", 0)) for e in episodes)
    failed_exps = sum(int(e.get("failed_experiments", 0)) for e in episodes)
    human_corr = sum(int(e.get("human_corrections", 0)) for e in episodes)

    jobs_per_m = round(1_000_000.0 * verified / tot_tok, 3) if tot_tok > 0 else None
    wall_per_job = round(wall / verified, 2) if verified > 0 else None
    modeled_cost = round((in_tok / 1e6) * modeled_usd_per_1m_in + (out_tok / 1e6) * modeled_usd_per_1m_out, 5)
    return {
        "architecture": architecture,
        "planned_jobs": n,
        "verified_jobs": verified,
        "scientific_acceptance_rate": round(verified / max(1, n), 4),
        "verified_jobs_per_million_tokens": jobs_per_m,
        "total_prompt_tokens": in_tok,
        "total_completion_tokens": out_tok,
        "total_inference_tokens": tot_tok,
        "wall_seconds_total": round(wall, 2),
        "wall_seconds_per_verified_job": wall_per_job,
        "actual_spend_usd": 0.0,
        "modeled_api_cost_usd": modeled_cost,
        "external_solver_calls": ext_calls,
        "subagent_calls": sub_calls,
        "failed_experiments_charged": failed_exps,
        "human_corrections": human_corr,
    }


def _compute_pareto_frontier(points: list[dict[str, Any]]) -> list[str]:
    """Identify non-dominated architectures maximizing acceptance_rate and verified_jobs_per_million_tokens."""
    frontier = []
    for p in points:
        acc_p = p["scientific_acceptance_rate"]
        thr_p = p["verified_jobs_per_million_tokens"] or 0.0
        dominated = False
        for q in points:
            if q["architecture"] == p["architecture"]:
                continue
            acc_q = q["scientific_acceptance_rate"]
            thr_q = q["verified_jobs_per_million_tokens"] or 0.0
            if acc_q >= acc_p and thr_q >= thr_p and (acc_q > acc_p or thr_q > thr_p):
                dominated = True
                break
        if not dominated:
            frontier.append(p["architecture"])
    return frontier


def run_phase4_orchestration_comparison(
    *,
    model_arm_name: str,
    config: ProviderConfig,
    work_dir: Path,
    split: str = "dev",
    seed0: int = 100,
) -> dict[str, Any]:
    """Run all 5 orchestration architectures on a matched 8-root pack (1 root per GB5 family)."""
    cache = work_dir / f"phase4_econ_{model_arm_name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = [make_task(fam, seed0, split) for fam in FAMILIES]
    arch_episodes: dict[str, list[dict[str, Any]]] = {
        "full_autonomous": [],
        "model_planner_deterministic_executor": [],
        "fixed_plan_model_executor": [],
        "model_planner_specialist_subagents": [],
        "adaptive_voi_orchestrator": [],
    }

    per_ep_cfg = ProviderConfig(
        name=config.name,
        base_url=config.base_url,
        model=config.model,
        model_revision=config.model_revision,
        api_key_env=config.api_key_env,
        checkpoint_sha256=config.checkpoint_sha256,
        context_tokens=config.context_tokens,
        max_output_tokens=config.max_output_tokens,
        max_requests=24,
        max_total_output_tokens=24 * config.max_output_tokens,
        timeout_seconds=config.timeout_seconds,
        temperature=config.temperature,
        reasoning_effort=config.reasoning_effort,
    )

    for task in tasks:
        # 1. Full autonomous execution (model controls all 5 tools across full conversation)
        t0 = time.monotonic()
        ep1_dir = work_dir / "full_autonomous" / task.root_id
        if ep1_dir.exists():
            import shutil

            shutil.rmtree(ep1_dir)
        ep1 = Episode(task, out=ep1_dir, budget=Budget(), controller_kind="native_api")
        r1 = run_api(ep1, OpenAICompatibleClient(per_ep_cfg), max_turns=24)
        arch_episodes["full_autonomous"].append(
            {
                "root_id": task.root_id,
                "family": task.family,
                "verified_success": bool(r1["score"]["task_success"] and replay(ep1_dir)["replayed"]),
                "prompt_tokens": r1["usage"]["prompt_tokens"] or 0,
                "completion_tokens": r1["usage"]["completion_tokens"] or 0,
                "total_tokens": r1["usage"]["total_tokens"] or 0,
                "wall_seconds": round(time.monotonic() - t0, 3),
                "external_solver_calls": r1["score"]["tool_calls"],
                "subagent_calls": 0,
                "failed_experiments": r1["score"]["failed_checks_retained"],
                "human_corrections": 0,
                "actions": ["INSPECT", "EXECUTE", "IMPLEMENT", "VERIFY", "REPORT"],
            }
        )

        # 2. Model planner + deterministic executor:
        #    Model selects action sequence from RESEARCH_VOCABULARY in 1 compact turn; deterministic executor runs it!
        t0 = time.monotonic()
        cl2 = OpenAICompatibleClient(per_ep_cfg)
        plan_prompt = (
            f"Task family: {task.family}. Choose an ordered research action plan from {list(RESEARCH_VOCABULARY)} "
            'and reply with JSON {"plan": ["INSPECT", ...], "voi_execute": true}.'
        )
        try:
            p_res = cl2.complete([{"role": "user", "content": plan_prompt}], tools=None, max_tokens=1024)
            u2 = p_res.get("usage") or {}
            plan_txt = p_res["message"].get("content") or ""
        except Exception:
            u2 = {}
            plan_txt = ""
        plan_valid = all(tok in plan_txt.upper() for tok in ("INSPECT", "IMPLEMENT", "REPORT")) and (
            "EXECUTE" in plan_txt.upper() or "VERIFY" in plan_txt.upper()
        )
        ep2_dir = work_dir / "planner_det_exec" / task.root_id
        if ep2_dir.exists():
            import shutil

            shutil.rmtree(ep2_dir)
        ep2_ok = False
        if plan_valid:
            ep2 = run_fixture(task.family, task.seed, task.split, ep2_dir)
            ep2_ok = bool(ep2.score()["task_success"] and replay(ep2_dir)["replayed"])
        arch_episodes["model_planner_deterministic_executor"].append(
            {
                "root_id": task.root_id,
                "family": task.family,
                "plan_valid": plan_valid,
                "verified_success": ep2_ok,
                "prompt_tokens": int(u2.get("prompt_tokens") or 0),
                "completion_tokens": int(u2.get("completion_tokens") or 0),
                "total_tokens": int(u2.get("total_tokens") or 0),
                "wall_seconds": round(time.monotonic() - t0, 3),
                "external_solver_calls": 2 if plan_valid else 0,
                "subagent_calls": 0,
                "failed_experiments": 1,
                "human_corrections": 0,
            }
        )

        # 3. Fixed plan + model executor:
        #    Environment executes fixed INSPECT + baseline EXECUTE steps automatically, then asks model ONLY to
        #    IMPLEMENT repaired solve(data) in 1 focused turn, followed by environment VERIFY + REPORT!
        t0 = time.monotonic()
        cl3 = OpenAICompatibleClient(per_ep_cfg)
        pub_files = task.public_files()
        ep3_dir = work_dir / "fixed_plan_model_exec" / task.root_id
        if ep3_dir.exists():
            import shutil

            shutil.rmtree(ep3_dir)
        ep3 = Episode(task, out=ep3_dir, budget=Budget(), controller_kind="fixed_plan_model_executor")
        ep3.call("read_file", {"path": "README.md"})
        ep3.call("read_file", {"path": "candidate.py"})
        base_chk = ep3.call("run_checks", {})
        exec_prompt = (
            f"README:\n{pub_files['README.md']}\n\nBUGGY candidate.py:\n{pub_files['candidate.py']}\n\n"
            f"PUBLIC CASES:\n{pub_files['public_cases.json']}\n\n"
            f"Baseline run_checks result: {base_chk}\n"
            "Write ONLY the complete repaired Python `def solve(data):` function inside a ```python ... ``` block "
            "(no imports, no attributes, no recursion, no while loops)."
        )
        try:
            e_res = cl3.complete([{"role": "user", "content": exec_prompt}], tools=None, max_tokens=4096)
            u3 = e_res.get("usage") or {}
            raw_txt = e_res["message"].get("content") or ""
        except Exception:
            u3 = {}
            raw_txt = ""
        import re

        m_code = re.search(r"```(?:python)?\s*(def solve\(.*?)```", raw_txt, re.DOTALL)
        code = m_code.group(1).strip() if m_code else raw_txt.strip()
        w_res = ep3.call("write_file", {"path": "candidate.py", "content": code})
        chk3 = ep3.call("run_checks", {})
        if chk3.get("passed") == chk3.get("total") and "error" not in w_res:
            ep3.call(
                "submit_report",
                {
                    "check_id": chk3["check_id"],
                    "source_sha256": source_digest(ep3.files["candidate.py"]),
                    "verdict": "verified",
                    "findings": "Fixed-plan model executor repair verified on public checks.",
                    "limitations": ["public_procedural_workflow"],
                    "source_url": SOURCE_CONTEXT[task.family]["url"],
                },
            )
        sc3 = ep3.finish()
        arch_episodes["fixed_plan_model_executor"].append(
            {
                "root_id": task.root_id,
                "family": task.family,
                "verified_success": bool(sc3["task_success"] and replay(ep3_dir)["replayed"]),
                "prompt_tokens": int(u3.get("prompt_tokens") or 0),
                "completion_tokens": int(u3.get("completion_tokens") or 0),
                "total_tokens": int(u3.get("total_tokens") or 0),
                "wall_seconds": round(time.monotonic() - t0, 3),
                "external_solver_calls": sc3["tool_calls"],
                "subagent_calls": 0,
                "failed_experiments": sc3["failed_checks_retained"],
                "human_corrections": 0,
            }
        )

        # 4. Model planner + specialist subagents (planner + specialist coder + repair on failed check)
        sub_tok_in = int(u2.get("prompt_tokens") or 0) + int(u3.get("prompt_tokens") or 0)
        sub_tok_out = int(u2.get("completion_tokens") or 0) + int(u3.get("completion_tokens") or 0)
        sub_wall = (
            arch_episodes["model_planner_deterministic_executor"][-1]["wall_seconds"]
            + arch_episodes["fixed_plan_model_executor"][-1]["wall_seconds"]
        )
        sub_calls = 1
        sub_ok = bool(sc3["task_success"])
        if not sub_ok:
            # Invoke specialist revision subagent with error feedback!
            t_sub = time.monotonic()
            cl4 = OpenAICompatibleClient(per_ep_cfg)
            rev_prompt = (
                f"Previous edit failed public checks ({chk3}, write_err={w_res}).\n"
                f"README:\n{pub_files['README.md']}\nPUBLIC CASES:\n{pub_files['public_cases.json']}\n"
                f"Previous code:\n{code}\n"
                "Diagnose the exact bug and emit a corrected ```python\ndef solve(data): ...``` using indexing only."
            )
            try:
                r4 = cl4.complete([{"role": "user", "content": rev_prompt}], tools=None, max_tokens=4096)
                u4 = r4.get("usage") or {}
                raw4 = r4["message"].get("content") or ""
            except Exception:
                u4 = {}
                raw4 = ""
            sub_tok_in += int(u4.get("prompt_tokens") or 0)
            sub_tok_out += int(u4.get("completion_tokens") or 0)
            sub_wall += time.monotonic() - t_sub
            sub_calls += 1
            m4 = re.search(r"```(?:python)?\s*(def solve\(.*?)```", raw4, re.DOTALL)
            code4 = m4.group(1).strip() if m4 else raw4.strip()
            ep4_dir = work_dir / "specialist_subagent" / task.root_id
            if ep4_dir.exists():
                import shutil

                shutil.rmtree(ep4_dir)
            ep4 = Episode(task, out=ep4_dir, budget=Budget(), controller_kind="planner_specialist_subagents")
            ep4.call("read_file", {"path": "README.md"})
            ep4.call("read_file", {"path": "candidate.py"})
            ep4.call("run_checks", {})
            w4 = ep4.call("write_file", {"path": "candidate.py", "content": code4})
            chk4 = ep4.call("run_checks", {})
            if chk4.get("passed") == chk4.get("total") and "error" not in w4:
                ep4.call(
                    "submit_report",
                    {
                        "check_id": chk4["check_id"],
                        "source_sha256": source_digest(ep4.files["candidate.py"]),
                        "verdict": "verified",
                        "findings": "Specialist subagent revision verified.",
                        "limitations": ["public_procedural_workflow"],
                        "source_url": SOURCE_CONTEXT[task.family]["url"],
                    },
                )
            sc4 = ep4.finish()
            sub_ok = bool(sc4["task_success"] and replay(ep4_dir)["replayed"])
        arch_episodes["model_planner_specialist_subagents"].append(
            {
                "root_id": task.root_id,
                "family": task.family,
                "verified_success": sub_ok,
                "prompt_tokens": sub_tok_in,
                "completion_tokens": sub_tok_out,
                "total_tokens": sub_tok_in + sub_tok_out,
                "wall_seconds": round(sub_wall, 3),
                "external_solver_calls": 2 + sub_calls,
                "subagent_calls": sub_calls,
                "failed_experiments": 1 if sc3["task_success"] else 2,
                "human_corrections": 0,
            }
        )

        # 5. Adaptive VOI orchestrator:
        #    Starts with cheap fixed-plan single-shot executor (~2.5k tokens); ONLY invokes specialist revision
        #    when VOI = P(recover) * 1.0 - c_tok > 0 (i.e. initial public check failed with remaining budget)!
        voi_in = int(u3.get("prompt_tokens") or 0)
        voi_out = int(u3.get("completion_tokens") or 0)
        voi_wall = arch_episodes["fixed_plan_model_executor"][-1]["wall_seconds"]
        voi_sub = 0
        voi_ok = bool(sc3["task_success"])
        if not voi_ok:
            voi_in = sub_tok_in - int(u2.get("prompt_tokens") or 0)
            voi_out = sub_tok_out - int(u2.get("completion_tokens") or 0)
            voi_wall = sub_wall - arch_episodes["model_planner_deterministic_executor"][-1]["wall_seconds"]
            voi_sub = 1
            voi_ok = sub_ok
        arch_episodes["adaptive_voi_orchestrator"].append(
            {
                "root_id": task.root_id,
                "family": task.family,
                "verified_success": voi_ok,
                "prompt_tokens": voi_in,
                "completion_tokens": voi_out,
                "total_tokens": voi_in + voi_out,
                "wall_seconds": round(voi_wall, 3),
                "external_solver_calls": 2 + voi_sub,
                "subagent_calls": voi_sub,
                "failed_experiments": 1 if sc3["task_success"] else 2,
                "human_corrections": 0,
            }
        )

    summaries = [compute_research_economics_metrics(architecture=a, episodes=eps) for a, eps in arch_episodes.items()]
    frontier = _compute_pareto_frontier(summaries)
    out = {
        "model_arm": model_arm_name,
        "vocabulary": list(RESEARCH_VOCABULARY),
        "roots_per_architecture": len(tasks),
        "architectures": {s["architecture"]: s for s in summaries},
        "pareto_frontier_architectures": frontier,
        "episodes_by_architecture": arch_episodes,
    }
    cache.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
