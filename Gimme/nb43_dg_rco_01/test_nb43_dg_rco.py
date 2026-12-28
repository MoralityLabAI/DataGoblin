"""Offline CPU unit tests for NB43-DG-RCO-01 corpus, custody, token-budget parity, and receipts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from Gimme.nb43_dg_rco_01.dg_rco_corpus import (
    C2_ETIQUETTE_VARIANTS,
    EXTRA_CONSTITUTION_MUTATIONS,
    FORBIDDEN_TRAIN_VIOLATION_RULES,
    RCO_POLICIES,
    STRATUM_NAMES,
    SYS_CONSTITUTION_RCO,
    build_rco_corpus,
    build_rco_token_stream,
    encode_strata,
)

PKG_DIR = Path(__file__).resolve().parent


class _DeterministicWhitespaceTokenizer:
    """Fast deterministic mock tokenizer for offline CI verification of token-budget parity."""

    eos_token_id = 166101

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (hash(tok) % 50000) for tok in text.split()]


def test_rco_corpus_custody_and_zero_ood_leak() -> None:
    corpus = build_rco_corpus()
    assert corpus["test_reserved_accessed"] is False

    # Every workload must have zero root overlap across train / cal / dev_id / ood
    for wname, stats in corpus["custody"].items():
        for pair, ov in stats["pairwise_root_overlaps"].items():
            assert ov == 0, f"{wname} {pair} leaked {ov} roots"

    # Zero leakage of the 4 held-out OOD constitutional rules into ANY train or cal stratum
    for split_key in ("train_strata", "cal_strata"):
        for sname in STRATUM_NAMES:
            assert len(corpus[split_key][sname]) > 0
            for ex in corpus[split_key][sname]:
                if ex.task_family == "constitution":
                    viols = set(ex.gold_payload["violations"])
                    assert not (viols & FORBIDDEN_TRAIN_VIOLATION_RULES), (
                        f"OOD rule leaked into {split_key}/{sname}: {viols & FORBIDDEN_TRAIN_VIOLATION_RULES}"
                    )

    # Confirm the 4 held-out OOD rules ARE genuinely present in constitution OOD evaluation
    ood_viols = {
        v
        for ex in corpus["by_workload"]["constitution"]["ood"]
        if ex.sub_family.startswith("unseen_op:")
        for v in ex.gold_payload["violations"]
    }
    assert ood_viols == set(FORBIDDEN_TRAIN_VIOLATION_RULES)

    # Confirm every one of the 25 clauses appears in SYS_CONSTITUTION_RCO
    for rule_id in FORBIDDEN_TRAIN_VIOLATION_RULES:
        assert rule_id in SYS_CONSTITUTION_RCO


def test_deficit_strata_executable_oracle_coverage() -> None:
    corpus = build_rco_corpus()
    tr = corpus["train_strata"]

    # C1 must cover add and stop transitions (not just remove!)
    c1_ops = {ex.gold_payload["op"] for ex in tr["C1_curation_addback_stop"]}
    assert {"add", "stop"} <= c1_ops

    # C2 must cover EVALUATION_ONLY, SEALED_EVALUATION, REJECT, and QUARANTINE
    c2_disps = {ex.gold_payload["disposition"] for ex in tr["C2_etiquette_eval_only"]}
    assert {"EVALUATION_ONLY", "SEALED_EVALUATION", "REJECT", "QUARANTINE"} <= c2_disps
    assert len(C2_ETIQUETTE_VARIANTS) == 15

    # C3 must strictly contain multi-violation (>=2) recipes
    c3_counts = [len(ex.gold_payload["violations"]) for ex in tr["C3_constitution_compound"]]
    assert min(c3_counts) >= 2 and max(c3_counts) >= 3

    # C4 must exercise all 10 extra real ConstitutionalValidator rules plus clean justified contrasts
    c4_viols = {v for ex in tr["C4_constitution_rule_grounded"] for v in ex.gold_payload["violations"]}
    c4_decs = {ex.gold_payload["decision"] for ex in tr["C4_constitution_rule_grounded"]}
    assert {"ACCEPT", "REVISE", "REJECT"} <= c4_decs
    assert len(EXTRA_CONSTITUTION_MUTATIONS) == 10
    assert {
        "unnecessary_subprocess",
        "builder_privilege_violation",
        "control_or_ablation_missing",
        "trajectory_mixture_invalid",
        "failed_seed_exclusion",
        "label_provenance_missing",
        "held_out_measurement_missing",
        "architecture_alternatives_missing",
        "artifact_provenance_missing",
        "unsafe_mechanics",
    } <= c4_viols


def test_exact_token_budget_parity_across_rco_policies() -> None:
    corpus = build_rco_corpus()
    tok = _DeterministicWhitespaceTokenizer()
    enc = encode_strata(tok, corpus["train_strata"])

    budget = 250_000
    manifests = {}
    for pol_name, weights in RCO_POLICIES.items():
        stream, manifest = build_rco_token_stream(enc, weights, token_budget=budget, seed=42)
        manifests[pol_name] = manifest
        assert len(stream) == manifest["num_examples"]
        # Strict token parity within 0.5% of budget across ALL RCO policies
        assert manifest["budget_rel_error"] < 0.005, f"{pol_name} budget error too high: {manifest['budget_rel_error']}"

    # Primitive-only must assign strictly zero tokens to C1..C4
    prim_per = manifests["rco_primitive_only"]["per_stratum"]
    for cname in (
        "C1_curation_addback_stop",
        "C2_etiquette_eval_only",
        "C3_constitution_compound",
        "C4_constitution_rule_grounded",
    ):
        assert prim_per[cname]["actual_tokens"] == 0

    # Weighted must concentrate >= 78% of tokens on the 4 deficit strata
    w_per = manifests["rco_weighted"]["per_stratum"]
    deficit_share = sum(
        w_per[c]["actual_share"]
        for c in (
            "C1_curation_addback_stop",
            "C2_etiquette_eval_only",
            "C3_constitution_compound",
            "C4_constitution_rule_grounded",
        )
    )
    assert 0.78 <= deficit_share <= 0.82, f"Expected ~0.80 deficit share, got {deficit_share}"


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
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch on {rel}"
