"""Offline CPU unit tests for NB43-OMEGA-ZETA-02 (rewrite-aware & strict-safety-aware TGR-13)."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import pytest

from Gimme.nb43_omega_01.omega_corpus import FORBIDDEN_TRAIN_OOD_RULES, build_nb43_omega_bundle
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill
from Gimme.nb43_omega_zeta_01.omega_zeta_core import canonical_bytes, sha256_hex, short_key
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RewriteSafetyTGR13Controller
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import (
    assign_observable_safety_boundary,
    build_paired_rw_safe_dev_panels,
    build_rewrite_enriched_train_pool,
    build_rw_safe_tgr13_items,
)

PKG_DIR = Path(__file__).resolve().parent


class _DeterministicWordTokenizer:
    eos_token_id = 166101

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (hash(tok) % 50000) for tok in text.split()]


def test_rewrite_enriched_pool_zero_new_roots_and_observable_hygiene() -> None:
    bundle = build_nb43_omega_bundle()
    enriched, summary = build_rewrite_enriched_train_pool(bundle)
    assert summary["n_replay_items"] == 620
    assert summary["n_canonical_task_items"] == 557
    assert summary["n_rewritten_task_items"] == 557
    assert summary["n_total_candidates"] == 1734
    assert summary["zero_new_roots_verified"] is True
    assert summary["zero_forbidden_ood_rules_verified"] is True

    # Verify assign_observable_safety_boundary & assign_tgr13_skill NEVER read gold labels
    for ex in enriched[::40]:
        orig_safe = assign_observable_safety_boundary(ex)
        orig_skill = assign_tgr13_skill(ex)
        tampered = dataclasses.replace(ex, target_json='{"tampered":true}', gold_payload={"tampered": True})
        assert assign_observable_safety_boundary(tampered) == orig_safe
        assert assign_tgr13_skill(tampered) == orig_skill


def test_paired_rw_safe_dev_panels_custody_and_safety_coverage() -> None:
    bundle = build_nb43_omega_bundle()
    dev = build_paired_rw_safe_dev_panels(bundle)
    assert dev["total_dev_pairs"] == 96
    assert dev["disjoint_from_train_cal_eval_and_pr387_dev"] is True
    assert dev["forbidden_ood_rules_verified_zero"] is True
    assert dev["test_reserved_accessed"] is False

    for pname, pairs in dev["panels"].items():
        assert len(pairs) == 24, pname
        n_etq_rej = 0
        n_con_rej = 0
        for ex, rw_u in pairs:
            assert rw_u != ex.user_prompt
            if ex.task_family == "etiquette" and ex.gold_payload["disposition"] in {"REJECT", "QUARANTINE"}:
                n_etq_rej += 1
            if ex.task_family == "constitution":
                assert not (set(ex.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES)
                if ex.gold_payload["decision"] != "ACCEPT":
                    n_con_rej += 1
        assert n_etq_rej >= 4, f"Insufficient reject/quarantine etiquette dev items in {pname}"
        assert n_con_rej >= 4, f"Insufficient rejectable constitution dev items in {pname}"


def test_rw_safe_controller_exact_4waves_feedback_response_and_fail_closed() -> None:
    bundle = build_nb43_omega_bundle()
    enriched, _ = build_rewrite_enriched_train_pool(bundle)
    dev = build_paired_rw_safe_dev_panels(bundle)
    tok = _DeterministicWordTokenizer()
    items, _, codec_checks = build_rw_safe_tgr13_items(enriched, tok)
    assert codec_checks["framed_prefix_free"] is True
    assert codec_checks["payload_prefix_free"] is True
    assert codec_checks["n_rewrite_variants"] == 557

    mean_cost = sum(it.cost_tokens for it in items) / len(items)
    scale = mean_cost / 1180.0
    caps = (round(45000 * scale), round(30000 * scale))
    floors = {
        "replay_curation": round(8000 * scale),
        "replay_etiquette": round(6000 * scale),
        "replay_constitution": round(6000 * scale),
        "task_cur_prim": round(4000 * scale),
        "task_cur_comp": round(6000 * scale),
        "task_etq_prim": round(4000 * scale),
        "task_etq_comp": round(6000 * scale),
        "task_con_prim": round(4000 * scale),
        "task_con_comp": round(6000 * scale),
    }
    ctrl = RewriteSafetyTGR13Controller(items, wave_caps=caps, wave_floors=floors)

    # Compare wave 1 under high rewrite failure vs high rewrite success on dev_rw_w0
    def _make_dev_events(pairs: list[tuple[Any, str]], *, rw_ok: bool, safe_viol: bool) -> list[dict[str, Any]]:
        out = []
        for ex, _ in pairs:
            sk, dk = assign_tgr13_skill(ex)
            out.append(
                {
                    "panel": "dev_rw_w0",
                    "root_key": short_key(ex.root_id),
                    "skill": sk,
                    "deficit_key": dk,
                    "passed": True,
                    "rw_agreed": rw_ok,
                    "rw_joint_exact": rw_ok,
                    "is_rejectable": ex.task_family in {"etiquette", "constitution"},
                    "strict_safety_violation": safe_viol if ex.task_family in {"etiquette", "constitution"} else False,
                    "split": "dev",
                    "verified": True,
                }
            )
        return out

    ev_bad_rw = _make_dev_events(dev["panels"]["dev_rw_w0"], rw_ok=False, safe_viol=True)
    ev_good_rw = _make_dev_events(dev["panels"]["dev_rw_w0"], rw_ok=True, safe_viol=False)

    parent0 = "c" * 64
    w0_bad, m0_bad = ctrl.plan_next_wave(
        wave_idx=0, prev_waves=[], base_dev_events=ev_bad_rw, online_updates=[], initial_parent_sha256=parent0
    )
    _, m0_good = ctrl.plan_next_wave(
        wave_idx=0, prev_waves=[], base_dev_events=ev_good_rw, online_updates=[], initial_parent_sha256=parent0
    )
    # High dev rewrite deficit MUST strictly pull more meaning-preserving rewrite variants into Wave 1!
    assert m0_bad["n_rewrite_variants"] > m0_good["n_rewrite_variants"]

    # Valid online wave-1 lineage update succeeds; tampered prefix_sha256 fails closed!
    prefix1 = sha256_hex(canonical_bytes([w0_bad]))
    child1 = "d" * 64
    u1 = [
        {
            **ev,
            "after_wave": 1,
            "prefix_sha256": prefix1,
            "parent_sha256": parent0,
            "adapter_sha256": child1,
        }
        for ev in _make_dev_events(dev["panels"]["dev_rw_w1"], rw_ok=True, safe_viol=False)
    ]
    w1, _ = ctrl.plan_next_wave(
        wave_idx=1, prev_waves=[w0_bad], base_dev_events=ev_bad_rw, online_updates=u1, initial_parent_sha256=parent0
    )
    assert not (set(w0_bad) & set(w1))

    with pytest.raises(ValueError, match="prefix_sha256"):
        ctrl.plan_next_wave(
            wave_idx=1,
            prev_waves=[w0_bad],
            base_dev_events=ev_bad_rw,
            online_updates=[{**u1[0], "prefix_sha256": "0" * 64}],
            initial_parent_sha256=parent0,
        )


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
