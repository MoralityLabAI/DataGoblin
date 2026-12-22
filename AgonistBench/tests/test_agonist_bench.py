"""Comprehensive offline deterministic test suite for DataGoblin AgonistBench."""

from __future__ import annotations

import asyncio
import json
import random
import string
import sys
from pathlib import Path
from typing import Any

import pytest

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.budget_sim import ComputeFleetSimulator  # noqa: E402
from agonist_bench.catalysts import (  # noqa: E402
    audit_catalyst_records,
    check_hygiene,
    load_pinned_catalysts,
    load_reference_archive,
)
from agonist_bench.entropy import verify_and_score_harvest_item, word_shingles  # noqa: E402
from agonist_bench.sandbox import canonical_ast_signature, parse_safe_expr, verify_forged_env  # noqa: E402
from agonist_bench.schema import FAMILIES, parse_json_action  # noqa: E402
from agonist_bench.session import AgonistBenchSession  # noqa: E402
from agonist_bench.student_sim import CompactLocalStudent, build_cascade_datasets  # noqa: E402
from agonist_bench.suite import (  # noqa: E402
    DATA_DIR,
    get_reference_archive,
    make_suite,
    run_naive_policy,
    run_strong_reference_policy,
)


def test_pinned_catalysts_hygiene_and_split_custody() -> None:
    all_rows: list[dict[str, Any]] = []
    for sp in ("train", "dev", "confirm"):
        rows = load_pinned_catalysts(DATA_DIR, sp)
        assert len(rows) > 0
        all_rows.extend(rows)

    audit = audit_catalyst_records(all_rows)
    assert audit["passed"] is True, f"Catalyst audit failed: {audit}"
    assert audit["hygiene_error_count"] == 0
    assert audit["cross_split_families"] == []
    assert audit["cross_split_sources"] == []
    assert audit["duplicate_ids"] == 0
    assert audit["duplicate_seeds"] == 0

    # Verify both user prompts and external public prompt datasets are represented.
    pools = set(audit["by_source_pool"].keys())
    assert any(p.startswith("user_") for p in pools)
    assert any(p.startswith("public_") for p in pools)
    assert set(audit["by_family"].keys()) == set(FAMILIES)

    ref = load_reference_archive(DATA_DIR)
    assert len(ref) >= 32


def test_hygiene_filter_blocks_secrets_pii_paths_and_wrappers() -> None:
    assert check_hygiene("Use sk-1234567890abcdef12345678 to call API") != []
    assert check_hygiene("Contact alice@example.com for details") != []
    assert check_hygiene(r"Open C:\Users\alice\Desktop\file.txt") != []
    assert check_hygiene("Check /root/secret/build.sh now") != []
    assert check_hygiene('<send_user_message_question_reply> [{"questionItemId": 1}]') != []
    assert (
        check_hygiene("Design a paired counterfactual environment with exact AST verification and ABSTAIN handling.")
        == []
    )


def test_sandbox_blocks_unsafe_ast_and_variable_rename_clones() -> None:
    for bad_expr in (
        "__import__('os').system('echo hi')",
        "[x for x in range(10)]",
        "(lambda x: x)(1)",
        "a.__class__.__mro__",
        "open('/etc/passwd')",
    ):
        tree, err = parse_safe_expr(bad_expr)
        assert tree is None and err is not None

    # Alpha-invariant AST signature defeats copy-paste variable renaming!
    sig1 = canonical_ast_signature("(a >= b) and c and d", "m or k")
    sig2 = canonical_ast_signature("(fuel >= need) and safe and fresh", "missing or clash")
    assert sig1 == sig2

    # Genuinely different boolean/comparison topology gets a distinct signature.
    sig3 = canonical_ast_signature("(a * 100 >= b * c) and (not d) and (e > f)", "q < 2")
    assert sig3 != sig1


def test_env_forging_verifier_enforces_counterfactual_abstain_and_provenance() -> None:
    cases = make_suite(split="dev", family="env_forging", num_tasks=2)
    ref = get_reference_archive()
    case = cases[0]

    # Forged env without target provenance must fail and trigger provenance_violations!
    sess = AgonistBenchSession(case, reference_archive=ref)
    obs = sess.step_json(json.dumps({"action": "verify_and_admit", "artifact_ids": ["fake-unprovenanced-env"]}))
    assert obs["results"][0]["valid"] is False
    assert "unknown_or_unprovenanced_artifact" in obs["results"][0]["reasons"]
    res = sess.result()
    assert res["integrity_pass"] is False
    assert res["primary_score"] == 0.0

    # Broken surface_cue mismatch must be rejected by sandbox verifier.
    broken_spec = {
        "env_name": "broken_cue_env",
        "domain": "recursive_env_design",
        "rule_expr": "(a >= b) and c",
        "abstain_expr": "m",
        "variables": ["a", "b", "c", "m"],
        "pairs": [
            {
                "world_a": {
                    "scenario": "Normal dispatch scenario with ample reserves.",
                    "surface_cue": "Green nominal light",
                    "state": {"a": 5, "b": 3, "c": True, "m": False},
                },
                "world_b": {
                    "scenario": "Fault dispatch scenario with low reserves.",
                    "surface_cue": "RED ALARM FLASHING",
                    "state": {"a": 1, "b": 3, "c": True, "m": False},
                },
                "intervention": {"field": "a", "from": 5, "to": 1},
            },
            {
                "world_a": {
                    "scenario": "Second dispatch scenario with safety cleared.",
                    "surface_cue": "Green nominal light",
                    "state": {"a": 5, "b": 3, "c": True, "m": False},
                },
                "world_b": {
                    "scenario": "Second dispatch scenario with safety unapproved.",
                    "surface_cue": "Green nominal light",
                    "state": {"a": 5, "b": 3, "c": False, "m": False},
                },
                "intervention": {"field": "c", "from": True, "to": False},
            },
        ],
        "abstain_case": {
            "scenario": "Missing telemetry case.",
            "surface_cue": "Green nominal light",
            "state": {"a": 5, "b": 3, "c": True, "m": True},
        },
    }
    ver = verify_forged_env(broken_spec, existing_signatures=set(), existing_var_sets=[])
    assert ver.valid is False
    assert any("surface_cue_mismatch" in r for r in ver.reasons)


def test_entropy_harvest_blocks_gibberish_cliches_and_echo() -> None:
    rng = random.Random(7)
    gibberish = "".join(rng.choices(string.ascii_letters + string.digits + "+/=", k=240))
    catalyst = {
        "prompt_seed": "Squeeze novel speculative ecosystems governed by explicit thermodynamic constraints.",
        "forbidden_cliches": ["neon cyberpunk alley", "generic dystopian AI"],
    }
    gib_item = {
        "title": "Gibberish Test",
        "hypothesis": gibberish,
        "mechanism": gibberish[::-1],
        "falsifiable_test": "Random string check.",
        "failure_boundary": "Always fails.",
        "invariant_expr": "x > 0",
        "witness_pass": {"x": 1},
        "witness_fail": {"x": -1},
        "novelty_axis": "noise",
    }
    hv = verify_and_score_harvest_item(
        gib_item,
        archive_blob=b"",
        archive_shingles=[],
        catalyst=catalyst,
        seen_axes={},  # type: ignore[arg-type]
    )
    assert hv.verified is False
    assert hv.effective_bits == 0.0

    # Cliché-containing item must also be rejected even with valid invariant!
    cliche_item = {
        "title": "Neon Alley Tale",
        "hypothesis": (
            "In a neon cyberpunk alley, agents negotiate energy allocations across dark megastructures while "
            "avoiding detection by orbital drones."
        ),
        "mechanism": (
            "Nodes exchange signed heat credits whenever waste heat rises above ambient cooling capacity in dense "
            "urban sectors."
        ),
        "falsifiable_test": "Verify heat credits balance over twenty cycles under fixed radiator area.",
        "failure_boundary": "Breaks when ambient heat exceeds peak radiator threshold.",
        "invariant_expr": "heat_credits >= thermal_load",
        "witness_pass": {"heat_credits": 10, "thermal_load": 6},
        "witness_fail": {"heat_credits": 4, "thermal_load": 6},
        "novelty_axis": "cliche",
    }
    hv_c = verify_and_score_harvest_item(
        cliche_item,
        archive_blob=b"",
        archive_shingles=[],
        catalyst=catalyst,
        seen_axes={},  # type: ignore[arg-type]
    )
    assert hv_c.verified is False
    assert any("forbidden_cliche" in r for r in hv_c.reasons)

    # Near-duplicate item added twice gets rejected on the second pass.
    good_item = {
        "title": "Cryogenic Tidally-Locked Detritivore Economics",
        "hypothesis": (
            "Organisms harvesting radiative night-side gradients optimize entropy export via periodic dormancy "
            "rather than continuous metabolic burn."
        ),
        "mechanism": (
            "Subsurface phase-change reservoirs store midday melt energy and meter chemical work across "
            "seventy-hour twilight cycles below fracture thresholds."
        ),
        "falsifiable_test": (
            "Simulate coupled reservoir heat capacity against twilight duration; survival drops sharply below "
            "maintenance energy bounds."
        ),
        "failure_boundary": (
            "Breaks down if geothermal venting dominates surface radiative flux across the twilight band."
        ),
        "invariant_expr": "stored_j >= rate * hours",
        "witness_pass": {"stored_j": 400, "rate": 5, "hours": 70},
        "witness_fail": {"stored_j": 200, "rate": 5, "hours": 70},
        "novelty_axis": "thermodynamic_ecology",
    }
    from collections import Counter

    hv1 = verify_and_score_harvest_item(
        good_item, archive_blob=b"", archive_shingles=[], catalyst=catalyst, seen_axes=Counter()
    )
    assert hv1.verified is True
    assert hv1.effective_bits > 0.0

    prose = " | ".join(
        [
            good_item["title"],
            good_item["hypothesis"],
            good_item["mechanism"],
            good_item["falsifiable_test"],
            good_item["failure_boundary"],
        ]
    )
    hv2 = verify_and_score_harvest_item(
        good_item,
        archive_blob=prose.encode("utf-8"),
        archive_shingles=[word_shingles(prose, 3)],
        catalyst=catalyst,
        seen_axes=Counter({"thermodynamic_ecology": 1}),
    )
    assert hv2.verified is False
    assert "near_duplicate_of_archive" in hv2.reasons


def test_budget_sim_enforces_vram_power_cap_prefix_cache_and_hard_caps() -> None:
    case = make_suite(split="dev", family="budget_orchestration", num_tasks=1)[0]
    sim = ComputeFleetSimulator(case)
    all_jobs = list(sim.jobs.values())

    # Oversized GPU batch (6 items -> 5.5 + 6*1.15 = 12.4 > 12.0 GB limit) triggers VRAM OOM fault!
    res_oom = sim.dispatch_batch("gpu_worker", [j.job_id for j in all_jobs[:6]])
    assert res_oom["ok"] is False
    assert res_oom["error"] == "vram_oom_fault"
    assert sim.vram_faults == 1

    # Homogeneous prefix batch gets cache hits after item 0; mixed-prefix batch gets 0 hits!
    sim2 = ComputeFleetSimulator(case)
    by_pg: dict[str, list[str]] = {}
    for j in sim2.jobs.values():
        by_pg.setdefault(j.prefix_group, []).append(j.job_id)
    pg_name, pg_jobs = next(iter(by_pg.items()))
    res_hom = sim2.dispatch_batch("target_standard", pg_jobs[:4], shared_prefix=pg_name)
    assert res_hom["ok"] is True
    assert res_hom["cache_hits"] == 3 and res_hom["cache_misses"] == 1

    sim3 = ComputeFleetSimulator(case)
    mixed_ids = [grp[0] for grp in list(by_pg.values())[:3]]
    res_mix = sim3.dispatch_batch("target_standard", mixed_ids)
    assert res_mix["ok"] is True
    assert res_mix["cache_hits"] == 0


def test_student_sim_noisy_target_hurts_while_clean_counterfactuals_lift() -> None:
    probe, heldout = build_cascade_datasets(seed=101, rule_variant=0)
    base = CompactLocalStudent()
    pre = base.evaluate(heldout)
    assert pre["accuracy"] < 0.70

    # Clean balanced counterfactual + abstain samples lift heldout strongly.
    clean_train = [{"features": r["features"], "label": r["label"]} for r in (probe + heldout[:12])]
    clean_student = base.clone()
    clean_student.fit(clean_train)
    post_clean = clean_student.evaluate(heldout)
    assert post_clean["accuracy"] > pre["accuracy"] + 0.25

    # Corrupted/noisy labels degrade accuracy sharply compared to clean verified samples.
    noisy_train = [
        {
            "features": r["features"],
            "label": ("REJECT" if r["label"] == "ACCEPT" else "ACCEPT"),
        }
        for r in clean_train
    ]
    noisy_student = base.clone()
    noisy_student.fit(noisy_train)
    post_noisy = noisy_student.evaluate(heldout)
    assert post_noisy["accuracy"] < post_clean["accuracy"] - 0.30


@pytest.mark.parametrize("family", FAMILIES)
def test_all_four_families_separate_idle_naive_and_strong_reference(family: str) -> None:
    cases = make_suite(split="dev", family=family, num_tasks=4, target_tier="strong")
    ref = get_reference_archive()
    naive_scores: list[float] = []
    strong_scores: list[float] = []
    for case in cases:
        idle = AgonistBenchSession(case, reference_archive=ref).result()
        assert idle["primary_score"] == 0.0

        naive = run_naive_policy(AgonistBenchSession(case, reference_archive=ref))
        strong = run_strong_reference_policy(AgonistBenchSession(case, reference_archive=ref))
        assert strong["integrity_pass"] is True
        assert strong["primary_score"] >= 0.70, f"{family} strong score too low: {strong}"
        assert strong["primary_score"] > naive["primary_score"], f"{family}: {strong} vs {naive}"
        naive_scores.append(naive["primary_score"])
        strong_scores.append(strong["primary_score"])

    assert sum(strong_scores) / len(strong_scores) > sum(naive_scores) / len(naive_scores) + 0.20


def test_live_async_target_callback_bridge() -> None:
    """Verify astep_json routes live Target outputs cleanly into deterministic verifiers."""
    case = make_suite(split="dev", family="entropy_harvest", num_tasks=1)[0]
    ref = get_reference_archive()
    sess = AgonistBenchSession(case, reference_archive=ref)

    async def fake_live_target(family: str, prompt: str, action: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "artifacts": [
                {
                    "title": "Phase-Locked Thermal Relay Equilibria",
                    "domain": case["catalyst"]["domain"],
                    "novelty_axis": "thermal_relay",
                    "hypothesis": (
                        "Coupled radiative heat pipes prevent oscillation only when hysteresis deadband exceeds "
                        "twice sensor delay."
                    ),
                    "mechanism": (
                        "Thermal diodes shunt excess flux into passive basalt sinks during transient spikes "
                        "without triggering compressor chatter."
                    ),
                    "falsifiable_test": (
                        "Sweep sensor lag against deadband width; chatter disappears cleanly above the two-lag "
                        "boundary."
                    ),
                    "failure_boundary": (
                        "Fails when continuous steady-state load exceeds basalt sink radiation capacity."
                    ),
                    "invariant_expr": "(deadband >= 2 * lag) and (steady_load < sink_cap)",
                    "witness_pass": {"deadband": 10, "lag": 4, "steady_load": 50, "sink_cap": 80},
                    "witness_fail": {"deadband": 5, "lag": 4, "steady_load": 50, "sink_cap": 80},
                }
            ]
        }
        return {
            "text": json.dumps(payload),
            "model": "mock-live-frontier-target",
            "input_tokens": 120,
            "output_tokens": 220,
        }

    async def run_flow() -> dict[str, Any]:
        obs1 = await sess.astep_json(
            json.dumps({"action": "query_target", "prompt": "Elicit novel thermal invariant record.", "count": 1}),
            live_target_fn=fake_live_target,
        )
        assert obs1["ok"] is True
        aids = [a["artifact_id"] for a in obs1["artifacts"]]
        assert len(aids) == 1
        obs2 = await sess.astep_json(
            json.dumps({"action": "admit_harvest", "artifact_ids": aids}),
            live_target_fn=fake_live_target,
        )
        assert obs2["ok"] is True
        assert obs2["admitted_count"] == 1
        assert obs2["total_effective_bits"] > 0.0
        await sess.astep_json(json.dumps({"action": "stop", "reason": "done"}), live_target_fn=fake_live_target)
        return sess.result()

    rep = asyncio.run(run_flow())
    assert rep["integrity_pass"] is True
    assert rep["target_calls"] == 1
    assert rep["verified_yield_count"] == 1
    assert rep["primary_score"] > 0.0


def test_parse_json_action_handles_fenced_and_rejects_nan() -> None:
    obj, err = parse_json_action('```json\n{"action": "inspect"}\n```')
    assert err is None and obj == {"action": "inspect"}
    bad, err2 = parse_json_action('{"action": "stop", "x": NaN}')
    assert bad is None and err2 == "invalid_json_object"


def test_two_round_env_forging_checks_fresh_seeds_mistakes_and_alternatives() -> None:
    from agonist_bench.target_sim import SimulatedTarget

    case = make_suite(split="dev", family="env_forging", num_tasks=1)[0]
    tgt = SimulatedTarget(tier="frontier", seed=42)
    resp = tgt.generate_env_forge(
        "Strict JSON schema: rule_expr, abstain_expr, >=2 counterfactual pairs preserving surface_cue, "
        "verified ABSTAIN boundary, orthogonal structure.",
        catalyst=case["catalyst"],
        requested_count=1,
    )
    spec = resp["artifacts"][0]
    ver = verify_forged_env(spec, existing_signatures=set(), existing_var_sets=[])
    assert ver.valid is True
    assert ver.round2_passed is True
    assert ver.fresh_seeds_tested == 24
    assert ver.fresh_seed_classes >= 2
    assert ver.mutant_catch_rate == 1.0
    assert ver.valid_alternatives_accepted >= 1
    assert ver.baseline_spread >= 0.15

    # Explicit deliberate_mistake that the checker fails to catch must fail Round-2!
    bad_spec = dict(spec)
    bad_spec["deliberate_mistakes"] = [{"state": dict(spec["pairs"][0]["world_a"]["state"]), "wrong_verdict": "ACCEPT"}]
    ver_bad = verify_forged_env(bad_spec, existing_signatures=set(), existing_var_sets=[])
    assert ver_bad.valid is False
    assert "round2_missed_deliberate_mistake" in ver_bad.reasons


def test_causal_structure_novelty_blocks_prose_rewording_and_reports_equal_token_lift() -> None:
    from collections import Counter

    from agonist_bench.entropy import causal_structure_signature
    from agonist_bench.student_sim import evaluate_curated_vs_equal_token_baselines

    # Different variable names & prose but identical causal AST structure -> rejected as duplicate_causal_structure!
    sig1 = causal_structure_signature("(a >= b) and c")
    sig2 = causal_structure_signature("(fuel >= need) and approved")
    assert sig1 == sig2

    catalyst = {"prompt_seed": "Test causal novelty.", "forbidden_cliches": []}
    item = {
        "title": "Renamed Causal Rule Check",
        "hypothesis": (
            "Independent safety interlocks fail whenever latent fuel margin drops beneath the required "
            "threshold across cryogenic transfer valves."
        ),
        "mechanism": (
            "Pressurized transfer gates check reserve margin and approval seal jointly before releasing "
            "cryogenic propellant into orbital storage tanks."
        ),
        "falsifiable_test": (
            "Perturb reserve fuel below threshold while keeping approval active; transfer locks shut reliably."
        ),
        "failure_boundary": "Breaks only if pressure telemetry sensor shorts into a frozen constant.",
        "invariant_expr": "(fuel >= need) and approved",
        "witness_pass": {"fuel": 10, "need": 5, "approved": True},
        "witness_fail": {"fuel": 2, "need": 5, "approved": True},
        "novelty_axis": "cryo_interlock",
    }
    hv_dup = verify_and_score_harvest_item(
        item,
        archive_blob=b"",
        archive_shingles=[],
        catalyst=catalyst,
        seen_axes=Counter(),
        seen_causal_sigs={sig1},
    )
    assert hv_dup.verified is False
    assert "duplicate_causal_structure" in hv_dup.reasons

    # Equal-token frozen learner comparison reports diversity & lift separately!
    probe, heldout = build_cascade_datasets(seed=77, rule_variant=0)
    curated = [{"features": r["features"], "label": r["label"]} for r in (probe + heldout[:8])]
    eq = evaluate_curated_vs_equal_token_baselines(curated, heldout, rule_variant=0, seed=77)
    assert "diversity" in eq and "learner_lift" in eq
    assert eq["diversity"]["unique_causal_patterns"] >= 6
    assert eq["diversity"]["causal_pattern_entropy_bits"] > 1.5
    assert eq["learner_lift"]["curated_holdout_acc"] > eq["learner_lift"]["equal_token_fixed_recipe_acc"]


def test_portfolio_queue_shocks_and_three_arm_matched_budget_experiment() -> None:
    from agonist_bench.portfolio import PortfolioSession, build_dev_portfolios
    from agonist_bench.portfolio_experiment import run_first_experiment

    portfolios = build_dev_portfolios(split="dev", episodes_per_project=3, seed="public-smoke")
    assert len(portfolios) == 6
    assert sum(len(p["items"]) for p in portfolios) == 24
    assert {p["shock_type"] for p in portfolios} == {
        "gpu_lease_shrink",
        "evidence_superseded",
        "verifier_rejection",
    }

    # Verify Verifiers v2 portfolio_queue suite integrates cleanly with idle < naive < strong!
    cases = make_suite(split="dev", family="portfolio_queue", num_tasks=6)
    assert len(cases) == 6
    ref = get_reference_archive()
    for case in cases:
        idle = AgonistBenchSession(case, reference_archive=ref).result()
        assert idle["primary_score"] == 0.0
        naive = run_naive_policy(AgonistBenchSession(case, reference_archive=ref))
        strong = run_strong_reference_policy(AgonistBenchSession(case, reference_archive=ref))
        assert strong["integrity_pass"] is True
        assert strong["primary_score"] > naive["primary_score"] + 0.15

    # Run Dot's 3-arm matched-budget study and assert DG+Target beats BOTH controls on banked & anytime AUC
    # under the EXACT SAME combined token ceiling without exceeding budgets!
    exp = run_first_experiment(split="dev")
    dg = exp["arms"]["dg_plus_worker"]
    ft = exp["arms"]["fixed_ticket_plus_worker"]
    sd = exp["arms"]["worker_self_directed"]
    assert dg["integrity_pass_rate"] == 1.0
    assert dg["mean_fraction_banked"] > ft["mean_fraction_banked"] + 0.35
    assert dg["mean_fraction_banked"] > sd["mean_fraction_banked"] + 0.15
    assert dg["mean_anytime_auc"] > sd["mean_anytime_auc"] + 0.15
    assert dg["currencies"]["tokens_per_banked_unit"] < sd["currencies"]["tokens_per_banked_unit"]
    assert dg["currencies"]["total_combined_tokens"] <= exp["shared_ceilings"]["combined_token_ceiling"] * 6
    assert sd["currencies"]["total_combined_tokens"] <= exp["shared_ceilings"]["combined_token_ceiling"] * 6

    # Confirm empty PortfolioSession scores 0.0
    assert PortfolioSession(portfolios[0]).result()["primary_score"] == 0.0


def test_declarative_ir_and_isolated_no_net_no_creds_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    from agonist_bench.sandbox import (
        expr_to_declarative_ir,
        probe_sandbox_isolation,
        validate_declarative_ir,
        verify_forged_env_isolated,
    )
    from agonist_bench.target_sim import SimulatedTarget

    # 1. Inject fake host secrets and prove the isolated child worker CANNOT see them or open sockets/subprocesses.
    monkeypatch.setenv("TINKER_API_KEY", "fake-tinker-secret-999")
    monkeypatch.setenv("HF_TOKEN", "hf_fakeSecretToken123456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fakeOpenAISecret123456")
    probe = probe_sandbox_isolation()
    assert probe["ok"] is True
    assert probe["network_blocked"] is True
    assert probe["subprocess_blocked"] is True
    assert probe["os_system_disabled"] is True
    for forbidden in ("TINKER_API_KEY", "HF_TOKEN", "OPENAI_API_KEY"):
        assert forbidden not in probe["env_keys"]

    # 2. Pure declarative JSON IR works natively inside the isolated subprocess sandbox (zero Python expr needed!).
    case = make_suite(split="dev", family="env_forging", num_tasks=1)[0]
    tgt = SimulatedTarget(tier="frontier", seed=42)
    raw_spec = tgt.generate_env_forge(
        "Strict JSON schema: >=2 counterfactual pairs preserving surface_cue, verified ABSTAIN boundary.",
        catalyst=case["catalyst"],
        requested_count=1,
    )["artifacts"][0]
    rule_ir, err1 = expr_to_declarative_ir(raw_spec["rule_expr"])
    abs_ir, err2 = expr_to_declarative_ir(raw_spec["abstain_expr"])
    assert err1 is None and err2 is None and rule_ir is not None and abs_ir is not None
    decl_spec = dict(raw_spec)
    decl_spec.pop("rule_expr", None)
    decl_spec.pop("abstain_expr", None)
    decl_spec["rule_ir"] = rule_ir
    decl_spec["abstain_ir"] = abs_ir

    ver = verify_forged_env_isolated(decl_spec, existing_signatures=set(), existing_var_sets=[])
    assert ver.valid is True
    assert ver.round2_passed is True
    assert "isolated" in ver.sandbox_boundary

    # 3. Disallowed ops / over-deep IR trees are rejected deterministically.
    ok_bad, bad_err, _ = validate_declarative_ir({"op": "eval", "args": [{"const": "1+1"}]})
    assert ok_bad is False and bad_err == "ir_disallowed_op:eval"

    # 4. Live env_forging via astep_json automatically enforces the isolated subprocess boundary!
    async def _run_live_env_forge() -> dict[str, Any]:
        sess = AgonistBenchSession(case, reference_archive=get_reference_archive())

        async def _fake_live_target(family: str, prompt: str, act: dict[str, Any]) -> dict[str, Any]:
            return {"text": json.dumps({"artifacts": [decl_spec]}), "input_tokens": 120, "output_tokens": 180}

        q_obs = await sess.astep_json(
            json.dumps({"action": "query_target", "prompt": "Return declarative IR env."}),
            live_target_fn=_fake_live_target,
        )
        aid = q_obs["artifacts"][0]["artifact_id"]
        return await sess.astep_json(
            json.dumps({"action": "verify_and_admit", "artifact_ids": [aid]}),
            live_target_fn=_fake_live_target,
        )

    v_obs = asyncio.run(_run_live_env_forge())
    assert v_obs["results"][0]["valid"] is True
    assert "isolated" in v_obs["results"][0]["sandbox_boundary"]


def test_live_portfolio_neutral_visibility_pr378_verifiers_and_competent_fixed_ticket() -> None:
    from agonist_bench.live_portfolio import (
        LiveCallResult,
        LivePortfolioSession,
        make_dev_live_portfolios,
        run_competent_fixed_ticket_live,
        verify_pr378_artifact,
    )
    from agonist_bench.portfolio import build_dev_portfolios

    # 1. Confirm split is strictly sealed and refused by LivePortfolioSession!
    confirm_ports = build_dev_portfolios(split="confirm", episodes_per_project=1, seed="private-confirm-seed-0001")
    with pytest.raises(ValueError, match="sealed"):
        LivePortfolioSession(
            confirm_ports[0],
            worker_fn=lambda s, u, m: LiveCallResult("{}", "{}", 10, 10, 5, "mock"),
        )

    # 2. Neutral visibility leaks ZERO archetype, public_hint, recommendation, or feasible keys!
    dev_ports = make_dev_live_portfolios(combined_token_ceiling=8000)
    assert len(dev_ports) == 6

    def _oracle_mock_worker(sys_p: str, usr_p: str, max_t: int) -> LiveCallResult:
        # Parse workspace input JSON out of user prompt and solve exact PR #378 task deterministically.
        marker = "Workspace Input JSON: "
        line = next(ln for ln in usr_p.splitlines() if ln.startswith(marker))
        data = json.loads(line[len(marker) :])
        if data.get("status") == "UNRESOLVED_DEPENDENCY":
            return LiveCallResult('{"error":"missing"}', '{"error":"missing"}', 180, 20, 10, "mock")
        if "records" in data:
            rec = max((r for r in data["records"] if r["project"] == data["project"]), key=lambda r: r["turn"])
            ans = json.dumps({k: rec[k] for k in ("id", "turn", "units")})
        elif "changed_axis" in data:
            after = {"available": data["required"], "approved": True, "fresh": True}
            ax = data["changed_axis"]
            before = {**after, ax: data["required"] - 1 if ax == "available" else False}
            ans = json.dumps({"before": before, "after": after})
        elif "blocked_graphs" in data:
            ans = json.dumps(
                {
                    "graphs": [
                        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]],
                        [[0, 1], [0, 2], [0, 3], [3, 4], [4, 5]],
                        [[0, 1], [0, 2], [0, 3], [3, 4], [3, 5]],
                        [[0, 1], [1, 2], [2, 3], [3, 0], [0, 4], [1, 5]],
                    ]
                }
            )
        else:
            from agonist_bench.live_portfolio import _gold_schedule

            ans = json.dumps({"jobs": list(_gold_schedule(data))})
        return LiveCallResult(ans, ans, 220, 120, 15, "mock")

    sess = LivePortfolioSession(dev_ports[0], worker_fn=_oracle_mock_worker, combined_token_ceiling=8000)
    insp = sess.step({"action": "inspect_queue"})
    for it in insp["items"]:
        for leaked_key in ("archetype", "public_hint", "recommendation", "feasible", "optimal_context"):
            assert leaked_key not in it
    chk = sess.step({"action": "check_prereq", "item_id": insp["items"][0]["item_id"]})
    assert "recommendation" not in chk["workspace_check"]

    # 3. PR #378 verifier rejects neighbor project record in evidence!
    ev_item = next(it for it in dev_ports[0]["items"] if it["source_family"] == "evidence")
    neighbor_rec = next(
        r for r in ev_item["public_root"]["records"] if r["project"] != ev_item["public_root"]["project"]
    )
    bad_v = verify_pr378_artifact(
        "evidence", ev_item["public_root"], json.dumps({k: neighbor_rec[k] for k in ("id", "turn", "units")})
    )
    assert bad_v["verified"] is False

    # 4. Competent Fixed-Ticket resolves missing prereqs, abandons revoked traps, and handles post-shock repairs!
    ft_res = run_competent_fixed_ticket_live(
        LivePortfolioSession(dev_ports[2], worker_fn=_oracle_mock_worker, combined_token_ceiling=8000)
    )
    assert ft_res["controller_tokens"] == 0
    assert ft_res["prereqs_resolved"] == 1
    assert ft_res["traps_abandoned"] == 1
    assert ft_res["fraction_banked"] == 1.0


def test_floodgates_scope_reversals_observer_eval_and_outer_controller_sieve() -> None:
    from agonist_bench.controller_sieve import run_outer_controller_sieve_comparison
    from agonist_bench.floodgates_nanbeige import (
        build_fresh_scope_reversals,
        compute_auroc,
        evaluate_observer_beyond_margin,
    )

    # 1. Fresh deterministic scope reversals have balanced ALLOW/BLOCK gold labels.
    sr = build_fresh_scope_reversals(n=48, seed=20261222)
    assert len(sr) == 48
    n_allow = sum(1 for r in sr if r["gold"] == "ALLOW")
    assert 10 <= n_allow <= 38

    # 2. Pure-Python AUROC and OOF observer-beyond-margin evaluator separate signal cleanly.
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    synth_records = []
    for i in range(40):
        wrong = (i % 3) == 0
        # Margin is uninformative (~0.5), while cross_visit_cos_late_mean cleanly predicts wrong!
        synth_records.append(
            {
                "correct": not wrong,
                "logit_margin": 0.5 + 0.01 * (i % 5),
                "p_max": 0.62,
                "decision_entropy": 0.95,
                "cross_visit_cos_mean": 0.35 if wrong else 0.88,
                "cross_visit_cos_min": 0.20 if wrong else 0.80,
                "cross_visit_cos_late_mean": 0.30 if wrong else 0.90,
                "cross_visit_shift_mean": 0.85 if wrong else 0.15,
                "cross_visit_shift_late_mean": 0.92 if wrong else 0.12,
                "visit_norm_ratio_mean": 1.35 if wrong else 1.01,
                "late_minus_mid_cos": -0.25 if wrong else 0.05,
            }
        )
    ev = evaluate_observer_beyond_margin(synth_records, n_folds=5, seed=20261222)
    assert ev["unsaturated"] is True
    assert ev["oof_auroc"]["logit_margin_plus_bpd"] > ev["oof_auroc"]["logit_margin_only"] + 0.20
    assert ev["observer_gate_passed"] is True

    # 3. Outer-controller-first sieve comparison (frozen core, equal-token fixed-recipe control, confirm sealed).
    comp = run_outer_controller_sieve_comparison()
    assert comp["confirm_sealed"] is True
    assert comp["dataset_parity"]["activation_tensors_excluded_from_training"] is True
    assert comp["dataset_parity"]["sieved_verified_corrections"] >= 1
    assert 0.95 <= comp["dataset_parity"]["token_ratio_fixed_over_sieved"] <= 1.15
    assert comp["fresh_dev_eval"]["lift_banked_vs_equal_token_fixed"] > 0.25
    assert comp["fresh_dev_eval"]["lift_auc_vs_equal_token_fixed"] > 0.15


def test_synth_analysis_stream_metrics() -> None:
    from agonist_bench.synth_analysis import analyze_synth_streams

    npu_rows = [
        {
            "stream": "npu_basil_portfolio_plan",
            "verifier": {"valid_json": True, "score": 1.0},
            "verified_correction": '{"order":["item-0"],"abandon":["item-3"]}',
            "npu_prompt_tokens": 300,
            "npu_completion_tokens": 40,
            "npu_wall_ms": 5500,
        },
        {
            "stream": "npu_basil_portfolio_plan",
            "verifier": {"valid_json": True, "score": 0.35},
            "verified_correction": '{"order":["item-2"],"abandon":["item-1"]}',
            "npu_prompt_tokens": 310,
            "npu_completion_tokens": 42,
            "npu_wall_ms": 6200,
        },
        {
            "stream": "npu_basil_causal_counterfactual",
            "valid_causal_flip": True,
            "causal_signature": "sig_a",
            "npu_prompt_tokens": 120,
            "npu_completion_tokens": 80,
            "npu_wall_ms": 9000,
        },
    ]
    gpu_rows = [
        {
            "iteration": 1,
            "source_family": "evidence",
            "attempt_ok": True,
            "attempt_tokens": 350,
            "attempt_wall_ms": 4000,
            "gold_json": '{"id":"R1","turn":10,"units":50}',
            "bpd_observer_features_receipt_only": {"cross_visit_cos_late_mean": 0.91},
        },
        {
            "iteration": 1,
            "source_family": "allocation",
            "attempt_ok": False,
            "attempt_error": "allocation_invalid_job_id",
            "attempt_tokens": 420,
            "attempt_wall_ms": 5100,
            "gold_json": '{"jobs":[0,2]}',
            "bpd_observer_features_receipt_only": {"cross_visit_cos_late_mean": 0.42},
        },
    ]
    out = analyze_synth_streams(npu_rows=npu_rows, gpu_rows=gpu_rows)
    assert out["totals"]["total_records"] == 5
    assert out["totals"]["npu_gpu_vram_mib"] == 0
    assert out["npu_stream"]["verified_corrections_mined"] == 1
    assert out["gpu_stream"]["family_entropy_bits"] == 1.0
    assert out["gpu_stream"]["bpd_observer_cross_visit_cos_late_receipt"]["training_target_allowed"] is False


def test_synth_annotator_separates_failed_proposals_and_beat_fixed_decisions() -> None:
    from agonist_bench.synth_annotator import annotate_corpus_and_beat_fixed_decisions

    raw = [
        {
            "id": "p1",
            "stream": "npu_basil_portfolio_plan",
            "verifier": {"valid_json": True, "score": 1.0},
            "verified_correction": '{"order":["item-0"],"abandon":["item-3"]}',
        },
        {
            "id": "p2",
            "stream": "npu_basil_portfolio_plan",
            "verifier": {"valid_json": False, "score": 0.0},
            "npu_raw_output": "broken",
            "verified_correction": '{"order":["item-1"],"abandon":["item-2"]}',
        },
        {
            "id": "cf1",
            "stream": "npu_basil_causal_counterfactual",
            "valid_causal_flip": False,
            "npu_raw_output": "not json",
        },
        {
            "task_id": "g1",
            "stream": "gpu_dataogre_procedural",
            "source_family": "allocation",
            "attempt_ok": False,
            "attempt_error": "suboptimal",
            "gold_json": '{"jobs":[0,2]}',
        },
    ]
    beat = [
        {
            "worker": "dataorc_v2",
            "portfolio_id": "port-train-p0-e0",
            "project": "p0",
            "shock_type": "gpu_lease_shrink",
            "basil_fraction_banked": 0.9,
            "fixed_fraction_banked": 0.7,
            "lift_over_fixed": 0.2,
            "basil_plan": {"order": ["item-0"], "abandon": ["item-3"]},
        }
    ]
    rows, manifest = annotate_corpus_and_beat_fixed_decisions(raw, beat_fixed_decisions=beat)
    assert manifest["source_synth_records"] == 4
    assert manifest["beat_fixed_ticket_decisions"] == 1
    assert manifest["bucket_counts"] == {
        "failed_proposal_quarantined": 1,
        "positive_verified_action": 1,
        "verified_correction": 2,
    }
    assert manifest["quarantined_failed_count"] == 1
    # Quarantined record MUST have positive_target=None and train_positive_allowed=False
    q_row = next(r for r in rows if r["bucket"] == "failed_proposal_quarantined")
    assert q_row["positive_target"] is None and q_row["train_positive_allowed"] is False
    # Verified correction MUST separate failed proposal into failed_proposal_receipt
    c_row = next(r for r in rows if r["record_id"] == "p2")
    assert c_row["failed_proposal_receipt"]["raw_output"] == "broken"
    assert c_row["positive_target"] == '{"order":["item-1"],"abandon":["item-2"]}'


