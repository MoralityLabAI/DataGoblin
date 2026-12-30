"""Offline CPU unit tests for NB43-OMEGA-ZETA-03 (Python 3.10+ CI-safe, zero GPU required)."""

from __future__ import annotations

import pytest

from Gimme.nb43_omega_01.omega_corpus import build_nb43_omega_bundle
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    DEFAULT_WAVE_CAPS,
    canonical_bytes,
    encode_framed_zlib9_bits,
    encode_payload_leading_prefix_bits,
    sha256_hex,
    short_key,
    zeta_omega_ratio_96,
)
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RWSafeTGR13Item
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import build_paired_rw_safe_dev_panels
from Gimme.nb43_omega_zeta_03.cur_balanced_controller import (
    CUR_PROTECTED_WAVE_FLOORS,
    POLICY_CUR_BALANCED_ADAPTIVE,
    POLICY_FROZEN_CONT_CONTROL,
    CurationBalancedTGR13Controller,
)
from Gimme.nb43_omega_zeta_03.cur_balanced_corpus import build_paired_cur_balanced_dev_panels


def _build_synthetic_items() -> list[RWSafeTGR13Item]:
    """Deterministic synthetic 9-skill pool with paired canonical+rewrite items & boundary obs."""
    items: list[RWSafeTGR13Item] = []
    idx = 0
    specs = [
        ("replay_curation", True, False, 50, 750),
        ("replay_etiquette", True, False, 40, 700),
        ("replay_constitution", True, False, 40, 750),
        ("task_cur_prim", False, False, 24, 650),
        ("task_cur_comp", False, True, 34, 800),
        ("task_etq_prim", False, False, 24, 650),
        ("task_etq_comp", False, True, 34, 800),
        ("task_con_prim", False, False, 24, 650),
        ("task_con_comp", False, True, 34, 850),
    ]
    for skill, is_rep, is_comp, n_roots, base_tok in specs:
        modes = (False,) if is_rep else (False, True)
        for j in range(n_roots):
            root = short_key(f"syn03_root:{skill}:{j}")
            cls = short_key(f"syn03_cls:{skill}:{j % 5}")
            for is_rw in modes:
                uid = f"{'rw:' if is_rw else ''}{skill}:{j}"
                raw = f"{uid}|{cls}".encode()
                fb = encode_framed_zlib9_bits(raw)
                pb = encode_payload_leading_prefix_bits(raw)
                tok = base_tok + ((j * 37 + (11 if is_rw else 0)) % 97)
                items.append(
                    RWSafeTGR13Item(
                        index=idx,
                        uid=uid,
                        root=root,
                        cls=cls,
                        rewrite=short_key(uid),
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
                idx += 1
    return items


def test_dev_cur_panels_disjoint_from_all_prior_splits_and_pr388() -> None:
    """Verify dev_cur_w0..w3 have 0 overlap with train, cal, eval, PR #387 dev, PR #388 dev, and OOD rules."""
    bundle = build_nb43_omega_bundle()
    pr388_dev = build_paired_rw_safe_dev_panels(bundle)
    dev_cur = build_paired_cur_balanced_dev_panels(bundle)

    assert dev_cur["total_dev_pairs"] == 96
    assert dev_cur["disjoint_from_train_cal_eval_pr387_and_pr388_dev"] is True
    assert dev_cur["forbidden_ood_rules_verified_zero"] is True
    assert dev_cur["test_reserved_accessed"] is False

    pr388_roots = {ex.root_id for pairs in pr388_dev["panels"].values() for ex, _ in pairs}
    cur_roots = {ex.root_id for pairs in dev_cur["panels"].values() for ex, _ in pairs}
    assert len(cur_roots) == 96
    assert not (cur_roots & pr388_roots)

    for w in range(4):
        pairs = dev_cur["panels"][f"dev_cur_w{w}"]
        assert len(pairs) == 24
        skills = [assign_tgr13_skill(ex)[0] for ex, _ in pairs]
        assert skills.count("task_cur_comp") == 4
        assert skills.count("task_etq_comp") == 4
        assert skills.count("task_con_comp") == 4


def test_cur_balanced_protected_floor_and_symmetric_boundary_response() -> None:
    """Verify task_cur_comp >= 10,500/wave protected floor and live curation boundary surge."""
    items = _build_synthetic_items()
    ctrl = CurationBalancedTGR13Controller(
        items, wave_caps=DEFAULT_WAVE_CAPS, wave_floors=CUR_PROTECTED_WAVE_FLOORS
    )

    def _mk_base(cur_viol: bool, etq_viol: bool, con_viol: bool) -> list[dict[str, object]]:
        evs: list[dict[str, object]] = []
        for idx, (sk, is_bnd, viol) in enumerate(
            [
                ("task_cur_prim", False, False),
                ("task_cur_comp", True, cur_viol),
                ("task_cur_comp", True, cur_viol),
                ("task_etq_prim", False, False),
                ("task_etq_comp", True, etq_viol),
                ("task_etq_comp", True, etq_viol),
                ("task_con_prim", False, False),
                ("task_con_comp", True, con_viol),
                ("task_con_comp", True, con_viol),
            ]
        ):
            evs.append(
                {
                    "root_key": short_key(f"dev03_w0:{idx}:{cur_viol}:{etq_viol}"),
                    "skill": sk,
                    "deficit_key": sk,
                    "passed": not viol,
                    "rw_agreed": not viol,
                    "rw_joint_exact": not viol,
                    "is_boundary_probe": is_bnd,
                    "strict_boundary_violation": viol,
                    "split": "dev",
                    "verified": True,
                }
            )
        return evs

    # Scenario A: curation compound boundary broken, etiquette/constitution healthy -> curation surges above floor!
    s_cur, m_cur = ctrl.plan_next_wave(
        policy=POLICY_CUR_BALANCED_ADAPTIVE,
        wave_idx=0,
        prev_waves=[],
        base_dev_events=_mk_base(cur_viol=True, etq_viol=False, con_viol=False),
        online_updates=[],
        initial_parent_sha256="a" * 64,
    )
    # Scenario B: constitution broken, curation healthy -> curation STILL protected >= 10,500!
    s_con, m_con = ctrl.plan_next_wave(
        policy=POLICY_CUR_BALANCED_ADAPTIVE,
        wave_idx=0,
        prev_waves=[],
        base_dev_events=_mk_base(cur_viol=False, etq_viol=False, con_viol=True),
        online_updates=[],
        initial_parent_sha256="a" * 64,
    )
    assert m_cur["total_tokens"] == 75000 and m_con["total_tokens"] == 75000
    assert m_cur["closure"]["task"]["exact_zero_closure"] and m_con["closure"]["task"]["exact_zero_closure"]
    assert m_con["by_skill_tokens"]["task_cur_comp"] >= CUR_PROTECTED_WAVE_FLOORS["task_cur_comp"]
    assert m_cur["by_skill_tokens"]["task_cur_comp"] > m_con["by_skill_tokens"]["task_cur_comp"]
    assert s_cur != s_con


def test_adaptive_vs_matched_frozen_control_and_fail_closed_lineage() -> None:
    """Verify matched frozen control ignores online updates while adaptive responds & checks lineage."""
    items = _build_synthetic_items()
    ctrl = CurationBalancedTGR13Controller(
        items, wave_caps=DEFAULT_WAVE_CAPS, wave_floors=CUR_PROTECTED_WAVE_FLOORS
    )
    base_evs = [
        {
            "root_key": short_key(f"dev03_base:{sk}"),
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
    w0_adapt, _ = ctrl.plan_next_wave(
        policy=POLICY_CUR_BALANCED_ADAPTIVE,
        wave_idx=0,
        prev_waves=[],
        base_dev_events=base_evs,
        online_updates=[],
        initial_parent_sha256="a" * 64,
    )
    w0_frozen, _ = ctrl.plan_next_wave(
        policy=POLICY_FROZEN_CONT_CONTROL,
        wave_idx=0,
        prev_waves=[],
        base_dev_events=base_evs,
        online_updates=[],
        initial_parent_sha256="a" * 64,
    )
    assert w0_adapt == w0_frozen  # Identical Wave 1 from identical dev_cur_w0!

    prefix_sha = sha256_hex(canonical_bytes([list(w0_adapt)]))
    # Wave-1 live failure spike on curation + rewrite!
    w1_updates = [
        {
            "after_wave": 1,
            "prefix_sha256": prefix_sha,
            "parent_sha256": "a" * 64,
            "adapter_sha256": "b" * 64,
            "root_key": short_key(f"dev03_w1_spike:{j}"),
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
        for j in range(4)
    ]
    w1_adapt, m1_a = ctrl.plan_next_wave(
        policy=POLICY_CUR_BALANCED_ADAPTIVE,
        wave_idx=1,
        prev_waves=[w0_adapt],
        base_dev_events=base_evs,
        online_updates=w1_updates,
        initial_parent_sha256="a" * 64,
    )
    w1_frozen, m1_f = ctrl.plan_next_wave(
        policy=POLICY_FROZEN_CONT_CONTROL,
        wave_idx=1,
        prev_waves=[w0_frozen],
        base_dev_events=base_evs,
        online_updates=w1_updates,
        initial_parent_sha256="a" * 64,
    )
    assert m1_a["by_skill_tokens"]["task_cur_comp"] > m1_f["by_skill_tokens"]["task_cur_comp"]
    assert w1_adapt != w1_frozen
    exp = ctrl.evaluate_waves_exposure([w0_adapt, w1_adapt])
    assert exp["total_tokens"] == 150000
    assert exp["total_tokens_by_skill"]["task_cur_comp"] >= 2 * CUR_PROTECTED_WAVE_FLOORS["task_cur_comp"]

    # Fail-closed lineage rejection on bad parent_sha256
    bad_updates = [{**w1_updates[0], "parent_sha256": "f" * 64}]
    with pytest.raises(ValueError, match="parent_sha256 mismatch"):
        ctrl.plan_next_wave(
            policy=POLICY_CUR_BALANCED_ADAPTIVE,
            wave_idx=1,
            prev_waves=[w0_adapt],
            base_dev_events=base_evs,
            online_updates=bad_updates,
            initial_parent_sha256="a" * 64,
        )


def test_optional_torch_analytic_jvp_and_pos_gate_substitution() -> None:
    """When torch is installed, verify < 1e-12 analytic JVP parity & 0% negative channels under pos_scalar_iso."""
    torch = pytest.importorskip("torch")
    from torch.func import jvp as func_jvp

    from Gimme.nb43_dg_curation_01.interpass_graft import InterPassEBRModule
    from Gimme.nb43_omega_zeta_03.ebr_stability_metrics import (
        PositiveScalarInterPassEBR,
        apply_zero_shot_gate_substitution,
        compute_gate_vector,
        exact_ebr_forward_and_jvp,
    )

    torch.manual_seed(7)
    d = 32
    mod = InterPassEBRModule(d_model=d, d_energy=16, num_steps=3).eval()
    with torch.no_grad():
        mod.gamma_gate.normal_(0.0, 0.15)
    sub_iso, ginfo = apply_zero_shot_gate_substitution(mod, "pos_scalar_iso")
    assert ginfo["sub_neg_frac"] == 0.0
    assert ginfo["orig_neg_frac"] > 0.2

    # PositiveScalarInterPassEBR matches pos_scalar_iso to < 1e-6
    ps = PositiveScalarInterPassEBR.from_signed_state_dict(mod.state_dict(), d_model=d, d_energy=16, num_steps=3).eval()
    h = torch.randn(2, d)
    hm = torch.randn(2, d)
    out_iso, _ = sub_iso(h, hm)
    out_ps, _ = ps(h, hm)
    assert float((out_iso - out_ps).abs().max().item()) < 1e-6

    # Exact float64 analytic JVP check
    mod64 = InterPassEBRModule(d_model=d, d_energy=16, num_steps=3).double().eval()
    mod64.load_state_dict({k: v.double() for k, v in mod.state_dict().items()})
    h64 = h.double()
    u64 = hm.double() / torch.sqrt(hm.double().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v64 = torch.randn(2, 2, d, dtype=torch.float64)
    out_a, jv_a, _ = exact_ebr_forward_and_jvp(mod64, h64, u64, v64, gate_mode="pos_scalar_iso")
    g_iso = compute_gate_vector(mod64.gamma_gate, "pos_scalar_iso")
    assert float((g_iso <= 0).float().sum().item()) == 0.0

    def _fn(x: torch.Tensor) -> torch.Tensor:
        return exact_ebr_forward_and_jvp(mod64, x, u64, torch.zeros_like(v64), gate_mode="pos_scalar_iso")[0]

    _, jv_ref = func_jvp(_fn, (h64,), (v64[:, 0, :],))
    assert float((jv_a[:, 0, :] - jv_ref).abs().max().item()) < 1e-12
    assert out_a.shape == h64.shape
