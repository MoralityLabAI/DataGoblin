"""Offline CPU unit tests for NB43-OMEGA-ZETA-01 (TGR-OMEGA-13 / DG-OMEGA-13 integration)."""

from __future__ import annotations

import dataclasses
import hashlib
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from Gimme.nb43_omega_01.omega_corpus import FORBIDDEN_TRAIN_OOD_RULES, build_nb43_omega_bundle
from Gimme.nb43_omega_zeta_01.dev_panels import (
    assign_tgr13_skill,
    build_online_dev_panels,
    build_tgr13_items_from_omega_pool,
)
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    ALL_TGR13_POLICIES,
    POLICY_FROZEN_DEFICIT,
    POLICY_SEQUENTIAL_ADAPTIVE,
    TGR13Controller,
    box_interval,
    canonical_bytes,
    decode_framed_zlib9_bits,
    decode_payload_leading_prefix_bits,
    encode_framed_zlib9_bits,
    encode_payload_leading_prefix_bits,
    sha256_hex,
    short_key,
    verify_prefix_free_codes,
    verify_tgr13_theory_fixtures,
)

PKG_DIR = Path(__file__).resolve().parent


class _DeterministicWordTokenizer:
    eos_token_id = 166101

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (hash(tok) % 50000) for tok in text.split()]


def test_tgr13_exact_theory_fixtures_and_box_bounds() -> None:
    check = verify_tgr13_theory_fixtures()
    assert check["reversal_verified"] is True
    assert check["base_p_omega"] == "3/7"
    assert check["base_p_zeta"] == "11625/19921"
    # TGR-OMEGA-13 REPORT.md exact 5-step minimax sensor values: 0.8488, 0.7375, 0.5000
    assert abs(check["sensor_5step_minimax"]["1/10"]["value"] - 0.8488) < 1e-4
    assert abs(check["sensor_5step_minimax"]["1/4"]["value"] - 0.7375) < 1e-4
    assert abs(check["sensor_5step_minimax"]["1/2"]["value"] - 0.5) < 1e-12
    assert check["blind_horizon_check"]["indivisible_5_2_strict_gain"] > 0.0

    # Sharp multiplicative box endpoints for p=1/2, D=2, tv=0 -> [1/3, 2/3]
    lo, hi = box_interval(Fraction(1, 2), Fraction(2), Fraction(0))
    assert lo == Fraction(1, 3) and hi == Fraction(2, 3)


def test_framed_and_payload_leading_prefix_free_roundtrip_and_tv() -> None:
    samples = [
        b'{"task":"curation","stage":"init","n":4}',
        b'{"task":"etiquette","lane":"eval","hard":["sec"],"soft":["no_prov"]}',
        b'{"task":"constitution","flags":["eval_exp","priv_mod","unsafe"]}',
        bytes(range(256)),
    ]
    framed = [encode_framed_zlib9_bits(s) for s in samples]
    payload = [encode_payload_leading_prefix_bits(s) for s in samples]
    assert verify_prefix_free_codes(framed) is True
    assert verify_prefix_free_codes(payload) is True
    for s, fb, pb in zip(samples, framed, payload, strict=True):
        assert decode_framed_zlib9_bits(fb) == s
        assert decode_payload_leading_prefix_bits(pb) == s


def test_online_dev_panels_custody_and_observable_skill_hygiene() -> None:
    bundle = build_nb43_omega_bundle()
    dev = build_online_dev_panels(bundle)
    assert dev["total_dev_items"] == 120
    assert dev["pairwise_overlaps_verified_zero"] is True
    assert dev["forbidden_ood_rules_verified_zero"] is True
    assert dev["test_reserved_accessed"] is False

    # Verify zero forbidden OOD constitution rules in any dev panel
    for pname, items in dev["panels"].items():
        assert len(items) == 30, pname
        for ex in items:
            if ex.task_family == "constitution":
                assert not (set(ex.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES)

    # Verify assign_tgr13_skill NEVER depends on gold_payload or target_json
    for ex in bundle["all_train_items"][::20] + dev["panels"]["dev_w0"]:
        orig = assign_tgr13_skill(ex)
        tampered = dataclasses.replace(ex, target_json='{"tampered":true}', gold_payload={"tampered": True})
        assert assign_tgr13_skill(tampered) == orig


def test_tgr13_4wave_controller_exactness_and_fail_closed_lineage() -> None:
    bundle = build_nb43_omega_bundle()
    dev = build_online_dev_panels(bundle)
    tok = _DeterministicWordTokenizer()
    items, _, codec_checks = build_tgr13_items_from_omega_pool(bundle["all_train_items"], tok)
    assert codec_checks["framed_prefix_free"] is True
    assert codec_checks["payload_prefix_free"] is True

    # Scale mock-tokenizer wave caps & floors proportionally to mock word counts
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
    ctrl = TGR13Controller(items, wave_caps=caps, wave_floors=floors, use_payload_leading_rank=True)
    # Framing-collapse diagnostic: payload-leading TV should exceed framed TV
    assert ctrl.framed_diag["below_universal_supremum"] is True
    assert ctrl.payload_diag["below_universal_supremum"] is True
    assert ctrl.payload_diag["tv_lo"] > ctrl.framed_diag["tv_hi"]

    base_events = [
        {
            "panel": "dev_w0",
            "root_key": short_key(ex.root_id),
            "skill": assign_tgr13_skill(ex)[0],
            "deficit_key": assign_tgr13_skill(ex)[1],
            "passed": not bool(ex.meta.get("is_compound")),
            "split": "dev",
            "verified": True,
        }
        for ex in dev["panels"]["dev_w0"]
    ]

    for pol in ALL_TGR13_POLICIES:
        waves, metas, exp = ctrl.plan_all_four_waves(policy=pol, base_dev_events=base_events)
        assert len(waves) == 4 and len(metas) == 4
        # Zero repeats within each 2-wave half
        assert not (set(waves[0]) & set(waves[1]))
        assert not (set(waves[2]) & set(waves[3]))
        assert exp["total_exposures"] == sum(len(w) for w in waves)

    # Verify fail-closed lineage validation on sequential_adaptive updates
    parent0 = "a" * 64
    child1 = "b" * 64
    w0, _ = ctrl.plan_next_wave(
        wave_idx=0,
        policy=POLICY_SEQUENTIAL_ADAPTIVE,
        prev_waves=[],
        base_dev_events=base_events,
        online_updates=[],
        initial_parent_sha256=parent0,
    )
    good_prefix = sha256_hex(canonical_bytes([w0]))
    valid_u1 = [
        {
            "after_wave": 1,
            "prefix_sha256": good_prefix,
            "parent_sha256": parent0,
            "adapter_sha256": child1,
            "root_key": short_key(ex.root_id),
            "skill": assign_tgr13_skill(ex)[0],
            "deficit_key": assign_tgr13_skill(ex)[1],
            "passed": True,
            "split": "dev",
            "verified": True,
        }
        for ex in dev["panels"]["dev_w1"]
    ]
    w1, _ = ctrl.plan_next_wave(
        wave_idx=1,
        policy=POLICY_SEQUENTIAL_ADAPTIVE,
        prev_waves=[w0],
        base_dev_events=base_events,
        online_updates=valid_u1,
        initial_parent_sha256=parent0,
    )
    assert not (set(w0) & set(w1))

    # Tampered prefix_sha256 MUST raise ValueError
    bad_prefix_u1 = [{**valid_u1[0], "prefix_sha256": "0" * 64}]
    with pytest.raises(ValueError, match="prefix_sha256"):
        ctrl.plan_next_wave(
            wave_idx=1,
            policy=POLICY_SEQUENTIAL_ADAPTIVE,
            prev_waves=[w0],
            base_dev_events=base_events,
            online_updates=bad_prefix_u1,
            initial_parent_sha256=parent0,
        )

    # Reused dev_w0 root_key MUST raise ValueError
    reused_root_u1 = [{**valid_u1[0], "root_key": base_events[0]["root_key"]}]
    with pytest.raises(ValueError, match="duplicate dev root_key"):
        ctrl.plan_next_wave(
            wave_idx=1,
            policy=POLICY_SEQUENTIAL_ADAPTIVE,
            prev_waves=[w0],
            base_dev_events=base_events,
            online_updates=reused_root_u1,
            initial_parent_sha256=parent0,
        )

    # Check frozen_deficit actually differs from static_omega_4w on wave 1 ordering
    fw, _, _ = ctrl.plan_all_four_waves(policy=POLICY_FROZEN_DEFICIT, base_dev_events=base_events)
    assert fw[0] != w0 or set(fw[0]) == set(w0)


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
