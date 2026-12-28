"""Offline CPU unit tests for NB43-OMEGA-01 custody, observable class hygiene, TGR separation, and rewrites."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

from Gimme.nb43_omega_01.omega_corpus import (
    FORBIDDEN_TRAIN_OOD_RULES,
    assign_observable_class,
    build_nb43_omega_bundle,
    build_omega_candidates,
)
from Gimme.nb43_omega_01.omega_selector import (
    OBJECTIVE_NAMES,
    OmegaSelectorConfig,
    run_all_omega_selectors_and_tgr,
)

PKG_DIR = Path(__file__).resolve().parent


class _DeterministicWordTokenizer:
    """Fast offline mock tokenizer for CI verification of exact token-budget & manifold feasibility."""

    eos_token_id = 166101

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (hash(tok) % 50000) for tok in text.split()]


def test_omega_corpus_custody_and_zero_ood_leak() -> None:
    bundle = build_nb43_omega_bundle()
    assert bundle["test_reserved_accessed"] is False
    # Exact PR #383 pinned replay anchor block has 620 train items (300 + 160 + 160)
    assert len(bundle["replay_items"]) == 620

    for wk, stats in bundle["custody"].items():
        for pair, ov in stats["pairwise_root_overlaps"].items():
            assert ov == 0, f"{wk} {pair} leaked {ov} roots"

    # Zero leakage of the 4 strictly zero-shot held-out OOD rules into replay, task, or cal!
    for it in bundle["all_train_items"] + bundle["cal_items"]:
        if it.task_family == "constitution":
            leaked = set(it.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES
            assert not leaked, f"Leaked forbidden OOD rules: {leaked}"

    # Verify all 4 zero-shot OOD rules genuinely appear in constitution_compound eval
    ood_found = {
        v
        for it in bundle["eval_suites"]["constitution_compound"]
        if it.sub_family.startswith("ood_zero_shot:")
        for v in it.gold_payload["violations"]
    }
    assert ood_found == set(FORBIDDEN_TRAIN_OOD_RULES)


def test_observable_class_assignment_ignores_gold_labels() -> None:
    """Verify semantic class assignment depends strictly on observable inputs, NEVER gold labels."""
    bundle = build_nb43_omega_bundle()
    sample = bundle["task_items"][::25]
    assert len(sample) >= 10
    for ex in sample:
        orig = assign_observable_class(ex)
        tampered = dataclasses.replace(
            ex,
            target_json='{"tampered":true}',
            gold_payload={"tampered": True},
        )
        after = assign_observable_class(tampered)
        assert orig[:4] == after[:4], f"Class assignment leaked gold label on {ex.example_id}"


def test_omega_selector_exact_feasibility_tgr_and_separation() -> None:
    bundle = build_nb43_omega_bundle()
    tok = _DeterministicWordTokenizer()
    candidates, _ = build_omega_candidates(bundle["all_train_items"], tok)

    # Scale offline mock-tokenizer budget proportionally so it matches ~100 items (~60 task + ~40 replay)
    mean_cost = sum(c.cost_tokens for c in candidates) / len(candidates)
    tgt_tot = round(100 * mean_cost)
    tgt_rep = round(40 * mean_cost)

    res = run_all_omega_selectors_and_tgr(
        candidates,
        target_tokens=tgt_tot,
        target_replay_tokens=tgt_rep,
        cfg=OmegaSelectorConfig(steps=60, restarts=2, seed=20261228),
    )

    # 1. TGR certificate rigor & exact clone invariance
    cert = res["omega_certificate"]
    assert cert["guardrails"]["universal_omega_claimed"] is False
    assert cert["guardrails"]["kolmogorov_complexity_uncomputable"] is True
    assert cert["roundtrip_verifications_passed"] >= 24
    for cfg_k in cert["kraft_checks_by_config"].values():
        assert cfg_k["kraft_ok"] is True
    for row in cert["clone_injection_sensitivity"]:
        assert row["exact_clone_invariance_pass"] is True

    # 2. All 4 matched slates feasible with 0 repair edits
    for oname in OBJECTIVE_NAMES:
        sl = res["slates"][oname]
        assert sl["evaluation"]["feasible"] is True, f"{oname} infeasible: {sl['evaluation']}"
        assert sl["diagnostics"]["repair_edits"] == 0

    # 3. TGR predicted separation: normalized_omega_rco strictly beats primitive_only_rco on compound coverage & mass
    sep = res["tgr_predicted_separation"]
    assert sep["delta_compound_class_coverage_frac"] > 0.25, f"Insufficient compound separation: {sep}"
    assert sep["delta_unresolved_task_mean_mass"] < -0.15, f"Insufficient mass separation: {sep}"


def test_rewrite_suite_surface_change_and_size() -> None:
    bundle = build_nb43_omega_bundle()
    total_pairs = 0
    for wk, pairs in bundle["rewrite_suites"].items():
        assert len(pairs) == 12, f"Expected 12 rewrite pairs for {wk}, got {len(pairs)}"
        for ex, rw_user in pairs:
            assert rw_user != ex.user_prompt, f"Rewrite did not modify surface text on {ex.example_id}"
            assert len(rw_user) > 50
            total_pairs += 1
    assert total_pairs == 36


def test_sha256sums_manifest_integrity_if_present() -> None:
    manifest = PKG_DIR / "SHA256SUMS.txt"
    if not manifest.exists():
        return
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines, "SHA256SUMS.txt is empty"
    for line in lines:
        expected_sha, rel = line.split("  ", 1)
        fp = PKG_DIR / rel
        assert fp.exists(), f"Missing manifest file: {rel}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_sha, f"SHA-256 mismatch on {rel}"
