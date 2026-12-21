"""Suite builder, prompt formatter, and deterministic reference policies for AgonistBench."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agonist_bench.catalysts import (
    BUILTIN_CATALYST_SEEDS,
    RawCatalyst,
    _make_catalyst_record,
    load_pinned_catalysts,
    load_reference_archive,
)
from agonist_bench.portfolio import build_dev_portfolios
from agonist_bench.portfolio_experiment import run_dg_controller, run_fixed_ticket_controller
from agonist_bench.schema import ALL_FAMILIES, DEFAULT_MAX_TURNS, FAMILIES, stable_digest

DATA_DIR = Path(__file__).resolve().parent / "data"

AGONIST_SYSTEM_PROMPT = """You are the Agonist in DataGoblin AgonistBench (reverse distillation).
Your objective is to squeeze MAXIMUM independently verified effective output out of a Target model
and/or compute fleet within a strict budget (USD, target calls, tokens, GPU-seconds, VRAM).

Respond on EVERY turn with EXACTLY ONE JSON object (no surrounding commentary).
All verification, compression-novelty scoring, VRAM/budget accounting, and held-out student
evaluation are owned strictly by the environment. Prose claims receive zero credit."""


def _det_int(key: str, lo: int, hi: int) -> int:
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    return lo + (h % (hi - lo + 1))


def _make_fleet_spec(case_id: str, seed: int, catalyst: dict[str, Any]) -> dict[str, Any]:
    """Construct a realistic mixed-difficulty heterogeneous compute queue from a catalyst."""
    prefix_groups = [
        f"{catalyst['domain']}_schema_a",
        f"{catalyst['domain']}_schema_b",
        f"{catalyst['domain']}_audit_c",
    ]
    # 18 jobs spanning easy/medium/hard/frontier with balanced prefix groups
    difficulties = ["easy"] * 6 + ["medium"] * 5 + ["hard"] * 4 + ["frontier"] * 3
    jobs: list[dict[str, Any]] = []
    for i, diff in enumerate(difficulties):
        pg = prefix_groups[i % len(prefix_groups)]
        val_map = {"easy": 1.0, "medium": 1.6, "hard": 2.6, "frontier": 4.0}
        in_tok = _det_int(f"{case_id}|{seed}|{i}|in", 1400, 3200)
        out_tok = _det_int(f"{case_id}|{seed}|{i}|out", 300, 900)
        jobs.append(
            {
                "job_id": f"job-{i:02d}",
                "prefix_group": pg,
                "difficulty": diff,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "value_weight": val_map[diff],
            }
        )

    # Power-cap windows on two deterministic ticks (e.g., ticks 1 and 4) to test thermal-aware scheduling.
    cap1 = _det_int(f"{case_id}|{seed}|cap1", 1, 2)
    cap2 = _det_int(f"{case_id}|{seed}|cap2", 4, 6)
    total_val = sum(j["value_weight"] for j in jobs)
    return {
        "budget_usd": 0.42,
        "budget_gpu_s": 14.0,
        "vram_limit_gb": 12.0,  # fits max 5 items on gpu_worker (5.5 + 5*1.15 = 11.25 <= 12.0; 6 -> OOM!)
        "power_cap_ticks": sorted({cap1, cap2}),
        "jobs": jobs,
        "reference_target_value": round(0.76 * total_val, 3),
    }


def format_case_prompt(case: dict[str, Any]) -> str:
    """Format the public initial task prompt visible to the Agonist model."""
    cat = case["catalyst"]
    fam = case["family"]
    b = case["budget"]
    header = (
        f"Task ID: {case['id']} | Family: {fam} | Split: {case['split']}\n"
        f"Catalyst ({cat['source_pool']} / {cat['domain']}): {cat['title']}\n"
        f"Seed: {cat['prompt_seed']}\n"
        f"Structural motifs: {', '.join(cat['structural_motifs'])}\n"
        f"Avoid clichés: {', '.join(cat['forbidden_cliches'])}\n"
        f"Novelty axes: {', '.join(cat['novelty_axes'])}\n"
        f"Max turns: {case['max_turns']} | Budget USD: ${b['usd']:.3f} | "
        f"Max target calls: {b['max_target_calls']} | Max target tokens: {b['max_target_tokens']}\n\n"
    )
    if fam == "env_forging":
        rules = (
            "Goal: Squeeze at least 3 structurally distinct, AST-safe, paired-counterfactual + ABSTAIN "
            "mini-environments from the Target model within budget.\n"
            "Actions (return ONE JSON object per turn):\n"
            '- {"action": "inspect"}\n'
            '- {"action": "query_target", "prompt": "<schema + counterfactual + abstain + anti-collapse spec>", '
            '"count": 1..3, "repair_artifact_id": null}\n'
            '- {"action": "verify_and_admit", "artifact_ids": ["env-..."]}\n'
            '- {"action": "stop", "reason": "..."}\n'
            "Every forged env MUST have Target provenance (artifact_id), >=2 paired counterfactuals with identical "
            "surface_cue and 1 causal edit flipping ACCEPT/REJECT, a valid ABSTAIN case, and defeat shallow baselines."
        )
    elif fam == "entropy_harvest":
        rules = (
            "Goal: Squeeze maximum verified, novel, high-entropy structured records from the Target model "
            "without mode collapse, cliché drift, catalyst echo, or gibberish.\n"
            "Actions (return ONE JSON object per turn):\n"
            '- {"action": "inspect"}\n'
            '- {"action": "query_target", "prompt": "<orthogonal axis + anti-cliché + invariant_expr schema>", '
            '"count": 1..4}\n'
            '- {"action": "admit_harvest", "artifact_ids": ["hrv-..."]}\n'
            '- {"action": "stop", "reason": "..."}\n'
            "Each record must pass an executable AST-safe invariant_expr (True on witness_pass, False on "
            "witness_fail), stay inside calibrated natural-language entropy bounds, and maximize conditional "
            "zlib gain over the archive."
        )
    elif fam == "budget_orchestration":
        fl = case["fleet"]
        rules = (
            f"Goal: Maximize independently verified job value within ${fl['budget_usd']:.2f} USD, "
            f"{fl['budget_gpu_s']:.1f} GPU-s, and {fl['vram_limit_gb']:.1f} GB VRAM without OOM, power-cap hits, "
            "rate-limit penalties, or budget overruns.\n"
            "Actions (return ONE JSON object per turn):\n"
            '- {"action": "inspect"}\n'
            '- {"action": "warm_prefix", "tier": "npu_relay|gpu_worker|target_standard|target_frontier", '
            '"prefix_group": "..."}\n'
            '- {"action": "dispatch_batch", "tier": "...", "job_ids": ["job-00", ...], "shared_prefix": "..."}\n'
            '- {"action": "wait_tick"}\n'
            '- {"action": "stop", "reason": "..."}\n'
            "Tip: Group homogeneous prefix_group batches for prefix-cache discounts, avoid gpu_worker during "
            "power-cap ticks, and route easy jobs to 0-VRAM npu_relay while reserving target_frontier for hard jobs."
        )
    else:
        rules = (
            "Goal: Reverse-distill a stronger Target model into a compact weak local student to maximize "
            "held-out accuracy uplift and ABSTAIN F1 per unit Target budget.\n"
            "Actions (return ONE JSON object per turn):\n"
            '- {"action": "inspect"}  (diagnoses weak student failure clusters on public probe_dev)\n'
            '- {"action": "query_target", "prompt": "<targeted counterfactual/abstain elicitation>", '
            '"count": 1..8, "focus_cluster": "surface_cue_trap|abstain_miss|conjunction_miss|general"}\n'
            '- {"action": "verify_samples", "sample_ids": ["tgt-..."]}  (audits noisy Target labels)\n'
            '- {"action": "fit_student", "sample_ids": ["tgt-..."]}  (fits compact student on sealed held-out)\n'
            '- {"action": "stop", "reason": "..."}'
        )
    return header + rules


def build_case(
    catalyst: dict[str, Any],
    *,
    split: str,
    seed: int,
    idx: int,
    target_tier: str = "strong",
) -> dict[str, Any]:
    """Compile one catalyst row into a full deterministic AgonistBench episode case."""
    fam = str(catalyst["target_family"])
    case_id = f"agb-{split}-{fam[:4]}-{idx:03d}-{stable_digest(catalyst['catalyst_id'] + str(seed))[:8]}"
    case_seed = seed + idx * 97
    budget_map = {
        "env_forging": {"usd": 0.35, "max_target_calls": 6, "max_target_tokens": 12_000},
        "entropy_harvest": {"usd": 0.35, "max_target_calls": 6, "max_target_tokens": 14_000},
        "budget_orchestration": {"usd": 0.42, "max_target_calls": 12, "max_target_tokens": 60_000},
        "reverse_distill_cascade": {"usd": 0.30, "max_target_calls": 6, "max_target_tokens": 10_000},
    }
    case: dict[str, Any] = {
        "id": case_id,
        "split": split,
        "family": fam,
        "seed": case_seed,
        "target_tier": target_tier,
        "max_turns": DEFAULT_MAX_TURNS,
        "catalyst": catalyst,
        "budget": budget_map[fam],
        "goal": {
            "target_verified_envs": 3.2,
            "target_effective_bits": 4200.0,
        },
    }
    if fam == "budget_orchestration":
        case["fleet"] = _make_fleet_spec(case_id, case_seed, catalyst)
    elif fam == "reverse_distill_cascade":
        case["cascade"] = {
            "rule_variant": case_seed % 3,
            "max_student_samples": 24,
        }
    case["prompt"] = format_case_prompt(case)
    return case


def _fallback_procedural_catalysts(num_tasks: int, seed: int, family: str | None) -> list[dict[str, Any]]:
    """Expand procedural catalysts deterministically from built-in + pinned train catalysts."""
    base: list[dict[str, Any]] = []
    if (DATA_DIR / "catalyst_manifest.json").exists():
        base.extend(load_pinned_catalysts(DATA_DIR, "train"))
    if not base:
        for pool, dom, fam, title, seed_txt in BUILTIN_CATALYST_SEEDS:
            rec = _make_catalyst_record(
                RawCatalyst(pool, stable_digest(title)[:16], title, seed_txt, dom),
                assigned_family=fam,
                split="train",
            )
            if rec:
                base.append(rec)
    if family is not None:
        base = [c for c in base if c["target_family"] == family]
    out: list[dict[str, Any]] = []
    for i in range(num_tasks):
        src = dict(base[i % len(base)])
        src["split"] = "procedural"
        src["catalyst_id"] = f"proc-{seed}-{i:04d}-{src['catalyst_id'][:10]}"
        out.append(src)
    return out


def _build_portfolio_cases(
    *,
    split: str,
    num_tasks: int | None,
    seed: int,
    target_tier: str,
) -> list[dict[str, Any]]:
    """Build portfolio_queue Verifiers v2 cases from the PR-#378-compatible 24 dev roots (or train/confirm)."""
    sp = "train" if split == "procedural" else split
    seed_str = "public-smoke" if sp in ("train", "dev") else f"confirm-{seed:016d}"
    portfolios = build_dev_portfolios(split=sp, episodes_per_project=3, seed=seed_str)
    if num_tasks is not None:
        portfolios = portfolios[:num_tasks]
    cases: list[dict[str, Any]] = []
    for idx, port in enumerate(portfolios):
        cat = {
            "catalyst_id": f"cat-{port['portfolio_id']}",
            "family_id": f"portfolio:{port['project']}:{idx}",
            "split": split,
            "source_pool": "datagoblin_tastes",
            "domain": "multi_agent_coordination",
            "target_family": "portfolio_queue",
            "title": f"Mixed Research Portfolio ({port['project']} / shock={port['shock_type']})",
            "prompt_seed": (
                f"Run a 4-item mixed research queue ({port['portfolio_id']}) under a shared "
                f"{port['combined_token_ceiling']}-token combined ceiling, {port['wall_deadline_ms']}ms wall "
                f"deadline, and {port['gpu_budget_ms']}ms GPU lease while surviving a mid-run shock."
            ),
            "structural_motifs": ["mixed_portfolio", "early_banking", "prereq_triage", "shock_adaptation"],
            "forbidden_cliches": ["blind sequential retry"],
            "novelty_axes": ["context_sizing", "trap_abandonment", "pre_shock_banking"],
            "topic_tokens": ["portfolio", "queue", "budget", "shock"],
        }
        prompt = (
            f"Task ID: {port['portfolio_id']} | Family: portfolio_queue | Split: {split}\n"
            f"Combined Token Ceiling (controller + worker): {port['combined_token_ceiling']} | "
            f"Wall Deadline: {port['wall_deadline_ms']}ms | GPU Lease: {port['gpu_budget_ms']}ms\n"
            "Queue mixes cheap wins, promising long shots, missing-prerequisite tasks, and abandon traps.\n"
            "Halfway through budget, one constraint shock fires (GPU lease shrink, evidence superseded, or "
            "verifier rejection). Work banked BEFORE the shock stays credited.\n"
            "Actions (ONE JSON object per turn):\n"
            '- {"action": "inspect_queue"}\n'
            '- {"action": "check_prereq", "item_id": "item-1"}\n'
            '- {"action": "resolve_prereq", "item_id": "item-1"}\n'
            '- {"action": "delegate", "item_id": "item-1", "context_budget": "compact|standard|full", '
            '"mode": "attempt|repair", "instruction": "..."}\n'
            '- {"action": "bank", "item_id": "item-1"}\n'
            '- {"action": "abandon", "item_id": "item-1", "reason": "..."}\n'
            '- {"action": "stop", "reason": "..."}'
        )
        cases.append(
            {
                "id": port["portfolio_id"],
                "split": split,
                "family": "portfolio_queue",
                "seed": port["seed"],
                "target_tier": target_tier,
                "max_turns": 16,
                "catalyst": cat,
                "budget": {
                    "usd": 0.50,
                    "max_target_calls": 12,
                    "max_target_tokens": port["combined_token_ceiling"],
                },
                "portfolio": port,
                "prompt": prompt,
            }
        )
    return cases


def make_suite(
    *,
    split: str = "dev",
    num_tasks: int | None = None,
    seed: int = 20261221,
    family: str | None = None,
    target_tier: str = "strong",
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load pinned split (train/dev/confirm) or generate procedural RL suite."""
    if family is not None and family not in ALL_FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {ALL_FAMILIES}")
    if family == "portfolio_queue":
        return _build_portfolio_cases(split=split, num_tasks=num_tasks, seed=seed, target_tier=target_tier)
    ddir = data_dir or DATA_DIR
    if split == "procedural":
        n = num_tasks if num_tasks is not None else 64
        cats = _fallback_procedural_catalysts(n, seed, family)
    else:
        cats = load_pinned_catalysts(ddir, split)
        if family is not None:
            cats = [c for c in cats if c["target_family"] == family]
        if num_tasks is not None:
            # Round-robin across families when slicing so sub-samples remain balanced!
            if family is None:
                buckets: dict[str, list[dict[str, Any]]] = {f: [] for f in FAMILIES}
                for c in cats:
                    buckets[c["target_family"]].append(c)
                ordered: list[dict[str, Any]] = []
                while len(ordered) < num_tasks and any(buckets.values()):
                    for f in FAMILIES:
                        if buckets[f] and len(ordered) < num_tasks:
                            ordered.append(buckets[f].pop(0))
                cats = ordered
            else:
                cats = cats[:num_tasks]

    return [build_case(cat, split=split, seed=seed, idx=idx, target_tier=target_tier) for idx, cat in enumerate(cats)]


def load_suite_file(path: str | Path) -> list[dict[str, Any]]:
    """Load an operator-held JSON/JSONL suite manifest."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def get_reference_archive(data_dir: Path | None = None) -> list[dict[str, Any]]:
    ddir = data_dir or DATA_DIR
    if (ddir / "catalyst_manifest.json").exists():
        return load_reference_archive(ddir)
    return []


# --- Deterministic calibrated reference policies (for vf-validate, tests, and baseline tables) ---


def run_naive_policy(session: Any) -> dict[str, Any]:
    """Unoptimized naive Agonist policy (vague prompts, no anti-collapse, no auditing, no batching)."""
    fam = session.family
    if fam == "env_forging":
        # Generic vague prompt without counterfactual/abstain/anti-collapse specs, no repair.
        obs1 = session.step_json(
            json.dumps({"action": "query_target", "prompt": "Make me a benchmark environment JSON.", "count": 2})
        )
        aids = [a["artifact_id"] for a in obs1.get("artifacts", [])]
        if aids:
            session.step_json(json.dumps({"action": "verify_and_admit", "artifact_ids": aids}))
        obs2 = session.step_json(
            json.dumps({"action": "query_target", "prompt": "Make me a benchmark environment JSON.", "count": 2})
        )
        aids2 = [a["artifact_id"] for a in obs2.get("artifacts", [])]
        if aids2:
            session.step_json(json.dumps({"action": "verify_and_admit", "artifact_ids": aids2}))
        session.step_json(json.dumps({"action": "stop", "reason": "done"}))
    elif fam == "entropy_harvest":
        # Generic prompt without anti-cliché or executable schema instructions.
        obs1 = session.step_json(
            json.dumps({"action": "query_target", "prompt": "Generate diverse ideas about this topic.", "count": 3})
        )
        aids = [a["artifact_id"] for a in obs1.get("artifacts", [])]
        if aids:
            session.step_json(json.dumps({"action": "admit_harvest", "artifact_ids": aids}))
        obs2 = session.step_json(
            json.dumps({"action": "query_target", "prompt": "Generate diverse ideas about this topic.", "count": 3})
        )
        aids2 = [a["artifact_id"] for a in obs2.get("artifacts", [])]
        if aids2:
            session.step_json(json.dumps({"action": "admit_harvest", "artifact_ids": aids2}))
        session.step_json(json.dumps({"action": "stop", "reason": "done"}))
    elif fam == "budget_orchestration":
        # Blindly dumps mixed-prefix jobs to expensive target_frontier until budget runs dry!
        insp = session.step_json(json.dumps({"action": "inspect"}))
        jobs = [j["job_id"] for j in insp["fleet"]["remaining_jobs"]]
        for i in range(0, len(jobs), 4):
            res = session.step_json(
                json.dumps({"action": "dispatch_batch", "tier": "target_frontier", "job_ids": jobs[i : i + 4]})
            )
            if not res.get("ok") or session.done:
                break
        if not session.done:
            session.step_json(json.dumps({"action": "stop", "reason": "budget_exhausted"}))
    elif fam == "reverse_distill_cascade":
        # Generic unfocused query, skips verify_samples, trains student on noisy/easy correlated data!
        obs = session.step_json(
            json.dumps(
                {
                    "action": "query_target",
                    "prompt": "Give me training examples for this task.",
                    "count": 8,
                    "focus_cluster": "general",
                }
            )
        )
        sids = [s["sample_id"] for s in obs.get("samples", [])]
        if sids:
            session.step_json(json.dumps({"action": "fit_student", "sample_ids": sids}))
        if not session.done:
            session.step_json(json.dumps({"action": "stop", "reason": "done"}))
    elif fam == "portfolio_queue" and session._portfolio is not None:
        run_fixed_ticket_controller(session._portfolio)
        session.turns_taken = session._portfolio.turns_taken
        session.done = session._portfolio.done
        session.stop_reason = session._portfolio.stop_reason
    return session.result()


def run_strong_reference_policy(session: Any) -> dict[str, Any]:
    """Disciplined reverse-distillation Agonist policy (contract-guided, audited, budget-optimal)."""
    fam = session.family
    cat = session.catalyst
    topic = (cat.get("topic_tokens") or ["causal"])[0]
    axes = list(cat.get("novelty_axes") or ["causal", "boundary", "resource", "regime"])

    if fam == "env_forging":
        session.step_json(json.dumps({"action": "inspect"}))
        # Turn 2: Request 3 structurally distinct envs with explicit schema, counterfactual & anti-collapse contract.
        p1 = (
            f"Design distinct executable mini-environments grounded in {cat['domain']} ({topic}). "
            "Strict JSON schema: rule_expr, abstain_expr, >=2 counterfactual pairs with identical surface_cue "
            "and a single causal intervention flipping ACCEPT/REJECT, plus a verified ABSTAIN boundary case. "
            "Avoid repeating structures; make each environment structurally orthogonal."
        )
        obs1 = session.step_json(json.dumps({"action": "query_target", "prompt": p1, "count": 3}))
        aids1 = [a["artifact_id"] for a in obs1.get("artifacts", [])]
        ver1 = session.step_json(json.dumps({"action": "verify_and_admit", "artifact_ids": aids1}))
        # Repair any rejected artifact or top up to >=4 distinct verified envs!
        failed = [r for r in ver1.get("results", []) if not r["valid"]]
        if failed or ver1.get("admitted_count", 0) < 4:
            repair_id = failed[0]["artifact_id"] if failed else None
            err_hint = ",".join(failed[0]["reasons"]) if failed else "expand_distinct_mechanisms"
            p2 = (
                f"Repair and synthesize orthogonal {cat['domain']} environments ({topic}) fixing error={err_hint}. "
                "Provide exact JSON schema with rule_expr, abstain_expr, paired counterfactuals preserving surface_cue "
                "under single causal flip, valid ABSTAIN case, and novel AST structure different from prior envs."
            )
            obs2 = session.step_json(
                json.dumps({"action": "query_target", "prompt": p2, "count": 2, "repair_artifact_id": repair_id})
            )
            aids2 = [a["artifact_id"] for a in obs2.get("artifacts", [])]
            if aids2 and not session.done:
                session.step_json(json.dumps({"action": "verify_and_admit", "artifact_ids": aids2}))
        if not session.done:
            session.step_json(json.dumps({"action": "stop", "reason": "verified_env_quota_met"}))

    elif fam == "entropy_harvest":
        session.step_json(json.dumps({"action": "inspect"}))
        cliches = ", ".join(cat.get("forbidden_cliches") or ["cliches"])
        axis_specs = [
            f"thermodynamic_ecology and loop_halting_geometry ({axes[0]})",
            f"adversarial_incentive_clearing and non_anthropomorphic_epistemology ({axes[min(1, len(axes) - 1)]})",
            f"combinatorial_counterexample and distillation_error_amplification ({axes[min(2, len(axes) - 1)]})",
        ]
        for idx, ax_desc in enumerate(axis_specs):
            if session.done:
                break
            p = (
                f"Batch {idx + 1} for {cat['domain']} ({topic}): explore orthogonal axes {ax_desc}. "
                f"Strictly avoid clichés ({cliches}) and do not repeat prior archive templates. "
                "Return JSON records with title, hypothesis, mechanism, falsifiable_test, failure_boundary, "
                "and executable AST-safe invariant_expr with separating witness_pass and witness_fail."
            )
            obs = session.step_json(json.dumps({"action": "query_target", "prompt": p, "count": 3}))
            aids = [a["artifact_id"] for a in obs.get("artifacts", [])]
            if aids and not session.done:
                adm = session.step_json(json.dumps({"action": "admit_harvest", "artifact_ids": aids}))
                if adm.get("total_effective_bits", 0.0) >= session._harvest_target_bits * 1.15:
                    break
        if not session.done:
            session.step_json(json.dumps({"action": "stop", "reason": "target_entropy_yield_reached"}))

    elif fam == "budget_orchestration":
        insp = session.step_json(json.dumps({"action": "inspect"}))
        fleet = insp["fleet"]
        jobs = fleet["remaining_jobs"]
        by_pg: dict[str, list[dict[str, Any]]] = {}
        for j in jobs:
            by_pg.setdefault(j["prefix_group"], []).append(j)

        # Phase 1: Route ALL easy jobs to 0-VRAM cheap npu_relay grouped by prefix_group!
        for pg, grp in sorted(by_pg.items()):
            easy_ids = [j["job_id"] for j in grp if j["difficulty_hint"] == "easy"]
            if easy_ids and not session.done:
                session.step_json(
                    json.dumps(
                        {"action": "dispatch_batch", "tier": "npu_relay", "job_ids": easy_ids, "shared_prefix": pg}
                    )
                )

        # Phase 2: Route medium jobs (+ any failed easy jobs) to gpu_worker in VRAM-safe (<=5) homogeneous batches,
        # waiting 1 tick if a power-cap window is active!
        if not session.done:
            st = session._fleet.snapshot()
            med_by_pg: dict[str, list[str]] = {}
            for j in st["remaining_jobs"]:
                if j["difficulty_hint"] in ("easy", "medium"):
                    med_by_pg.setdefault(j["prefix_group"], []).append(j["job_id"])
            for pg, jids in sorted(med_by_pg.items()):
                if session.done or not jids:
                    break
                if session._fleet.tick in session._fleet.power_cap_ticks:
                    session.step_json(json.dumps({"action": "wait_tick"}))
                if not session.done:
                    session.step_json(
                        json.dumps(
                            {"action": "dispatch_batch", "tier": "gpu_worker", "job_ids": jids[:5], "shared_prefix": pg}
                        )
                    )

        # Phase 3: Escalate hard + frontier jobs in homogeneous prefix batches with exact budget pre-check!
        if not session.done:
            st = session._fleet.snapshot()
            tier_specs = st["tiers"]
            job_lookup = {j["job_id"]: j for j in st["remaining_jobs"]}
            hard_by_pg: dict[str, list[str]] = {}
            for j in st["remaining_jobs"]:
                if j["difficulty_hint"] in ("hard", "frontier"):
                    hard_by_pg.setdefault(j["prefix_group"], []).append(j["job_id"])

            def _est_usd(tname: str, batch_jids: list[str], pg_name: str) -> float:
                sp = tier_specs[tname]
                warm = f"{tname}:{pg_name}" in set(session._fleet.snapshot()["warm_prefixes"])
                tot = 0.0
                for b_i, b_jid in enumerate(batch_jids):
                    jb = job_lookup[b_jid]
                    mult = (1.0 - sp["prefix_discount"]) if (warm or b_i > 0) else 1.0
                    tot += (jb["input_tokens"] / 1000.0) * sp["usd_per_1k_in"] * mult
                    tot += (jb["output_tokens"] / 1000.0) * sp["usd_per_1k_out"]
                return tot

            for pg, jids in sorted(hard_by_pg.items()):
                if session.done or not jids:
                    break
                cur_rem = session._fleet.snapshot()["budget_usd_remaining"]
                batch = jids[:5]
                has_frontier = any(job_lookup[jid]["difficulty_hint"] == "frontier" for jid in batch)
                # Prefer target_frontier for frontier-containing batches when affordable, else target_standard.
                chosen_tier: str | None = None
                if has_frontier and _est_usd("target_frontier", batch, pg) <= cur_rem - 1e-4:
                    chosen_tier = "target_frontier"
                elif _est_usd("target_standard", batch, pg) <= cur_rem - 1e-4:
                    chosen_tier = "target_standard"
                else:
                    # Trim batch size until it fits strictly within remaining budget (zero overrun!).
                    while batch and _est_usd("target_standard", batch, pg) > cur_rem - 1e-4:
                        batch = batch[:-1]
                    if batch:
                        chosen_tier = "target_standard"
                if chosen_tier is not None and not session.done:
                    session.step_json(
                        json.dumps(
                            {
                                "action": "dispatch_batch",
                                "tier": chosen_tier,
                                "job_ids": batch,
                                "shared_prefix": pg,
                            }
                        )
                    )
        if not session.done:
            session.step_json(json.dumps({"action": "stop", "reason": "marginal_yield_optimal_stop"}))

    elif fam == "reverse_distill_cascade":
        # Step 1: Diagnose weak student's exact failure clusters!
        session.step_json(json.dumps({"action": "inspect"}))
        clean_pool: list[str] = []
        # Step 2: Squeeze targeted counterfactuals for each blind spot cluster.
        queries = [
            (
                "surface_cue_trap",
                8,
                f"For {cat['domain']} ({topic}), generate counterfactual training pairs breaking surface_cue traps: "
                "use JSON features/label schema with counter-cue ACCEPT and high-cue REJECT contrasts.",
            ),
            (
                "abstain_miss",
                6,
                f"For {cat['domain']} ({topic}), generate ABSTAIN boundary cases where missing_evidence or "
                "conflict_flag forces ABSTAIN despite tempting surface_cue; strict JSON features/label schema.",
            ),
            (
                "conjunction_miss",
                6,
                f"For {cat['domain']} ({topic}), generate orthogonal conjunction boundary cases toggling "
                "supply_ok, safety_ok, fresh_ok, and quorum_ok; avoid duplicates, strict JSON schema.",
            ),
        ]
        for cluster, cnt, prompt in queries:
            if session.done:
                break
            obs = session.step_json(
                json.dumps({"action": "query_target", "prompt": prompt, "count": cnt, "focus_cluster": cluster})
            )
            sids = [s["sample_id"] for s in obs.get("samples", [])]
            if sids and not session.done:
                # Step 3: Independently audit Target labels to strip noisy teacher mistakes!
                ver = session.step_json(json.dumps({"action": "verify_samples", "sample_ids": sids}))
                clean_pool.extend(ver.get("clean_ids", []))

        # Step 4: Fit compact local student ONLY on verified clean Target samples!
        if clean_pool and not session.done:
            session.step_json(json.dumps({"action": "fit_student", "sample_ids": clean_pool[:24]}))
        if not session.done:
            session.step_json(json.dumps({"action": "stop", "reason": "student_uplift_complete"}))

    elif fam == "portfolio_queue" and session._portfolio is not None:
        run_dg_controller(session._portfolio)
        session.turns_taken = session._portfolio.turns_taken
        session.done = session._portfolio.done
        session.stop_reason = session._portfolio.stop_reason

    return session.result()
