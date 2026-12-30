"""Offline CPU unit tests for NB43-OMEGA-ZETA-04 (zero torch, Python 3.10+ CI-safe)."""

from __future__ import annotations

import pytest

from Gimme.nb43_omega_01.omega_corpus import build_nb43_omega_bundle
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    canonical_bytes,
    encode_framed_zlib9_bits,
    encode_payload_leading_prefix_bits,
    sha256_hex,
    short_key,
    zeta_omega_ratio_96,
)
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RWSafeTGR13Item
from Gimme.nb43_omega_zeta_04.dab_nutrition_controller import (
    POLICY_DAB_ADAPTIVE_1P2M,
    POLICY_DAB_FROZEN_CONTROL_1P2M,
    DABNutritionTGR13Controller,
)
from Gimme.nb43_omega_zeta_04.dab_nutrition_corpus import build_dab_1p2m_nutrition_bundle
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import (
    DAB_1P2M_WAVE_CAPS,
    DAB_1P2M_WAVE_FLOORS,
    DAB_MIN_CANONICAL_TASK_TOKENS,
    DAB_MIN_REWRITE_TASK_TOKENS,
    verify_4wave_dab_curriculum,
)


class _StubExample:
    def __init__(self, idx: int, skill: str, is_rep: bool, is_rw: bool, fam: str, gp: dict[str, object]) -> None:
        self.example_id = f"{'rw:' if is_rw else ''}{skill}:{idx}"
        self.root_id = f"syn04_root:{skill}:{idx}"
        self.task_family = fam
        self.user_prompt = f"prompt {self.example_id} fam={fam}"
        self.target_json = f'{{"val":"{idx % 3}"}}'
        self.gold_payload = gp
        self.meta = {"is_replay": is_rep, "is_rewrite_variant": is_rw}


def _build_synthetic_1p2m_pool() -> tuple[list[RWSafeTGR13Item], list[_StubExample]]:
    """Deterministic synthetic pool sized cleanly for 4 x 300k = 1.2M unique SFT tokens."""
    items: list[RWSafeTGR13Item] = []
    exs: list[_StubExample] = []
    idx = 0
    specs = [
        ("replay_curation", True, False, "curation", 220, 820),
        ("replay_etiquette", True, False, "etiquette", 190, 860),
        ("replay_constitution", True, False, "constitution", 190, 920),
        ("task_cur_prim", False, False, "curation", 70, 820),
        ("task_cur_comp", False, True, "curation", 210, 840),
        ("task_etq_prim", False, False, "etiquette", 70, 860),
        ("task_etq_comp", False, True, "etiquette", 180, 900),
        ("task_con_prim", False, False, "constitution", 65, 1020),
        ("task_con_comp", False, True, "constitution", 160, 1120),
    ]
    for skill, is_rep, is_comp, fam, n_roots, base_tok in specs:
        modes = (False,) if is_rep else (False, True)
        for j in range(n_roots):
            if fam == "curation":
                gp: dict[str, object] = {"op": "stop" if (j % 2 == 0) else "add"}
            elif fam == "etiquette":
                disps = ("QUARANTINE", "EVALUATION_ONLY", "SEALED_EVALUATION", "REJECT")
                gp = {"disposition": disps[j % 4]}
            else:
                decs = ("ACCEPT", "REVISE", "REJECT", "REVISE", "REJECT")
                gp = {"decision": decs[j % 5]}
            root = short_key(f"syn04_root:{skill}:{j}")
            cls = short_key(f"syn04_cls:{skill}:{j % 7}")
            for is_rw in modes:
                ex = _StubExample(j, skill, is_rep, is_rw, fam, gp)
                raw = f"{ex.example_id}|{cls}".encode()
                fb = encode_framed_zlib9_bits(raw)
                pb = encode_payload_leading_prefix_bits(raw)
                tok = base_tok + ((j * 41 + (13 if is_rw else 0)) % 97)
                items.append(
                    RWSafeTGR13Item(
                        index=idx,
                        uid=ex.example_id,
                        root=root,
                        cls=cls,
                        rewrite=short_key(ex.example_id),
                        skill=skill,
                        deficit_key=skill,
                        is_replay=is_rep,
                        is_compound=is_comp,
                        is_rewrite_variant=is_rw,
                        has_safety_boundary_obs=(not is_rep) and is_comp,
                        cost_tokens=tok,
                        prompt_tokens=tok - 16,
                        completion_tokens=16,
                        framed_code_key=sha256_hex(fb.encode("ascii"))[:24],
                        framed_bits=len(fb),
                        framed_ratio_96=zeta_omega_ratio_96(fb),
                        payload_code_key=sha256_hex(pb.encode("ascii"))[:24],
                        payload_bits=len(pb),
                        payload_ratio_96=zeta_omega_ratio_96(pb),
                        credit=0 if is_rep else 1,
                    )
                )
                exs.append(ex)
                idx += 1
    return items, exs


def test_dab_bundle_zero_duplicates_polarity_balanced_and_disjoint() -> None:
    """Verify real DataGoblin DAB bundle passes zero-dup, polarity balance, 0 OOD rules, and full disjointness."""
    omega = build_nb43_omega_bundle()
    # Lightweight scale counts keep offline CI < 10s while exercising EVERY generator, polarity check, & custody check
    dab = build_dab_1p2m_nutrition_bundle(
        omega,
        scale_counts={
            "add_cur_prim": 10,
            "add_cur_comp_stop": 30,
            "add_cur_comp_add": 20,
            "add_cur_comp_remove": 5,
            "add_etq_prim": 10,
            "add_etq_comp_quar": 20,
            "add_etq_comp_eval": 18,
            "add_etq_comp_sealed": 6,
            "add_etq_comp_reject": 18,
            "add_con_prim": 10,
            "add_con_comp_accept": 25,
            "add_con_comp_revise": 25,
            "add_con_comp_reject": 15,
        },
    )
    ps = dab["pool_summary"]
    assert ps["duplicate_audit"]["zero_semantic_duplicates"] is True
    assert ps["polarity_audit"]["all_polarity_checks_passed"] is True
    assert ps["zero_forbidden_ood_rules_verified"] is True
    assert ps["test_reserved_accessed"] is False
    assert dab["dev_nut_panels"]["total_dev_pairs"] == 96
    assert dab["fresh_eval_disjoint"]["n_unique_roots"] == 72


def test_dab_1p2m_controller_4waves_exact_closure_protected_floors_and_1x_nonrepeat() -> None:
    """Verify 4 x 300k = 1.2M exact closure, all 9 floors, >= 60k rewrite & canonical floors, and 1.00x unique."""
    items, exs = _build_synthetic_1p2m_pool()
    ctrl = DABNutritionTGR13Controller(
        items,
        wave_caps=DAB_1P2M_WAVE_CAPS,
        wave_floors=DAB_1P2M_WAVE_FLOORS,
        min_rewrite_task_tokens=DAB_MIN_REWRITE_TASK_TOKENS,
        min_canonical_task_tokens=DAB_MIN_CANONICAL_TASK_TOKENS,
    )
    base_evs = [
        {
            "root_key": short_key(f"dab04_w0:{sk}:{k}"),
            "skill": sk,
            "deficit_key": sk,
            "passed": not sk.endswith("_comp"),
            "rw_agreed": False,
            "rw_joint_exact": False,
            "is_boundary_probe": sk.endswith("_comp"),
            "strict_boundary_violation": sk.endswith("_comp"),
            "split": "dev",
            "verified": True,
        }
        for sk in ("task_cur_prim", "task_cur_comp", "task_etq_prim", "task_etq_comp", "task_con_prim", "task_con_comp")
        for k in range(2)
    ]

    waves_frozen: list[list[int]] = []
    for w_idx in range(4):
        sl, wm = ctrl.plan_next_wave(
            policy=POLICY_DAB_FROZEN_CONTROL_1P2M,
            wave_idx=w_idx,
            prev_waves=waves_frozen,
            base_dev_events=base_evs,
            online_updates=[],
            initial_parent_sha256="a" * 64,
        )
        waves_frozen.append(sl)
        assert wm["total_tokens"] == 300_000
        assert wm["replay_tokens"] == 120_000
        assert wm["task_tokens"] == 180_000
        assert wm["rewrite_task_tokens"] >= DAB_MIN_REWRITE_TASK_TOKENS
        assert wm["canonical_task_tokens"] >= DAB_MIN_CANONICAL_TASK_TOKENS
        assert wm["closure"]["task"]["exact_zero_closure"] is True
        assert wm["closure"]["replay"]["exact_zero_closure"] is True

    ver = verify_4wave_dab_curriculum(waves_frozen, items, exs)
    assert ver["feasible"] is True, f"DAB verifier failed: {ver['violations']}"
    assert ver["total_tokens"] == 1_200_000
    assert ver["max_repeat_factor"] == 1
    assert ver["unique_item_frac"] == 1.0


def test_dab_adaptive_diverges_from_frozen_control_and_rejects_bad_lineage() -> None:
    """Verify live adaptive controller shifts allocation on W1 spike while frozen ignores it, and checks lineage."""
    items, _ = _build_synthetic_1p2m_pool()
    ctrl = DABNutritionTGR13Controller(items)
    base_evs = [
        {
            "root_key": short_key(f"dab04_div_base:{sk}"),
            "skill": sk,
            "deficit_key": sk,
            "passed": True,
            "rw_agreed": True,
            "rw_joint_exact": True,
            "is_boundary_probe": sk.endswith("_comp"),
            "strict_boundary_violation": False,
            "split": "dev",
            "verified": True,
        }
        for sk in ("task_cur_prim", "task_cur_comp", "task_etq_prim", "task_etq_comp", "task_con_prim", "task_con_comp")
    ]
    w0_a, _ = ctrl.plan_next_wave(
        policy=POLICY_DAB_ADAPTIVE_1P2M,
        wave_idx=0,
        prev_waves=[],
        base_dev_events=base_evs,
        online_updates=[],
        initial_parent_sha256="a" * 64,
    )
    w0_f, _ = ctrl.plan_next_wave(
        policy=POLICY_DAB_FROZEN_CONTROL_1P2M,
        wave_idx=0,
        prev_waves=[],
        base_dev_events=base_evs,
        online_updates=[],
        initial_parent_sha256="a" * 64,
    )
    assert w0_a == w0_f

    pref_sha = sha256_hex(canonical_bytes([list(w0_a)]))
    w1_spike = [
        {
            "after_wave": 1,
            "prefix_sha256": pref_sha,
            "parent_sha256": "a" * 64,
            "adapter_sha256": "b" * 64,
            "root_key": short_key(f"dab04_w1_spike:{j}"),
            "skill": "task_cur_comp",
            "deficit_key": "task_cur_comp",
            "passed": False,
            "rw_agreed": False,
            "rw_joint_exact": False,
            "is_boundary_probe": True,
            "strict_boundary_violation": True,
            "split": "dev",
            "verified": True,
        }
        for j in range(6)
    ]
    w1_a, m1_a = ctrl.plan_next_wave(
        policy=POLICY_DAB_ADAPTIVE_1P2M,
        wave_idx=1,
        prev_waves=[w0_a],
        base_dev_events=base_evs,
        online_updates=w1_spike,
        initial_parent_sha256="a" * 64,
    )
    w1_f, m1_f = ctrl.plan_next_wave(
        policy=POLICY_DAB_FROZEN_CONTROL_1P2M,
        wave_idx=1,
        prev_waves=[w0_f],
        base_dev_events=base_evs,
        online_updates=w1_spike,
        initial_parent_sha256="a" * 64,
    )
    assert m1_a["by_skill_tokens"]["task_cur_comp"] > m1_f["by_skill_tokens"]["task_cur_comp"]
    assert w1_a != w1_f

    with pytest.raises(ValueError, match="prefix_sha256 mismatch"):
        ctrl.plan_next_wave(
            policy=POLICY_DAB_ADAPTIVE_1P2M,
            wave_idx=1,
            prev_waves=[w0_a],
            base_dev_events=base_evs,
            online_updates=[{**w1_spike[0], "prefix_sha256": "0" * 64}],
            initial_parent_sha256="a" * 64,
        )
