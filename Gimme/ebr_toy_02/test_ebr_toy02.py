#!/usr/bin/env python3
"""Comprehensive CPU-only verification & unit test suite for EBR-TOY-02."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ebr_native_model import (  # noqa: E402
    NativeEBRModel,
    build_matched_model_suite,
    parameter_parity_report,
    riemannian_tangent_project,
    rms_norm_unit,
)
from generate_manifest import (  # noqa: E402
    EVALMATH_EXPECTED_SHA256,
    MANIFEST_PATH,
    scan_and_build_manifest,
)
from mam02_frontier import verify_mam02_rational_witness  # noqa: E402
from tiny_stagecraft_csp import (  # noqa: E402
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    NUM_CHOICES,
    NUM_SCENES,
    build_stagecraft_splits,
    check_mode_coverage,
    encode_world,
    exact_symbolic_solve,
    summarize_splits,
    verify_assignment,
)
from verify_ebr_gradients import (  # noqa: E402
    _make_batch_tensors,
    verify_inner_energy_and_manifold,
    verify_outer_sxm_parameter_gradients,
)


class TestEBRToy02(unittest.TestCase):
    def test_01_strictly_cpu_only_no_cuda_init(self) -> None:
        self.assertFalse(torch.cuda.is_initialized())

    def test_02_evalmath_preflight_unmodified(self) -> None:
        p = THIS_DIR / "evalmath_preflight.py"
        self.assertTrue(p.exists())
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(digest, EVALMATH_EXPECTED_SHA256)

    def test_03_stagecraft_csp_splits_exact_and_disjoint(self) -> None:
        splits = build_stagecraft_splits(n_train=256, n_dev=64, n_heldout=64)
        summary = summarize_splits(splits)
        self.assertTrue(summary["all_splits_fingerprint_disjoint"])
        self.assertEqual(summary["total_unique_roots"], 384)
        for split_name, expected_n in (("train", 256), ("dev", 64), ("heldout", 64)):
            s = summary[split_name]
            self.assertEqual(s["n_roots"], expected_n)
            self.assertEqual(s["n_unique_solution"], expected_n // 2)
            self.assertEqual(s["n_multi_solution"], expected_n // 2)
            self.assertGreaterEqual(s["min_decoys"], 2)

        # Verify symbolic verifier on valid solutions, decoys, and encodings
        for w in splits["heldout"][:8]:
            sol_res = exact_symbolic_solve(w)
            self.assertEqual(sol_res["n_solutions"], w.n_solutions)
            for sol in w.valid_solutions:
                v = verify_assignment(w, sol)
                self.assertTrue(v["exact_solved"])
                self.assertTrue(v["local_satisfied"])
                self.assertFalse(v["is_decoy_false_consistent"])
                self.assertEqual(v["local_deficit_vc"], 0.0)
            for dec in w.decoy_assignments[:3]:
                vd = verify_assignment(w, dec)
                self.assertFalse(vd["exact_solved"])
                self.assertTrue(vd["local_satisfied"])
                self.assertTrue(vd["is_decoy_false_consistent"])
                self.assertEqual(vd["local_deficit_vc"], 0.0)
                self.assertGreater(vd["global_violations"], 0)
            nf, ef = encode_world(w)
            self.assertEqual(nf.shape, (NUM_SCENES, NODE_FEAT_DIM))
            self.assertEqual(ef.shape, (NUM_SCENES, NUM_SCENES, EDGE_FEAT_DIM))

        # Check multi-solution mode coverage helper
        multi_w = next(w for w in splits["heldout"] if w.is_multi_solution)
        mc_full = check_mode_coverage(multi_w, list(multi_w.valid_solutions))
        self.assertAlmostEqual(mc_full["mode_coverage_fraction"], 1.0)
        mc_one = check_mode_coverage(multi_w, [multi_w.valid_solutions[0], multi_w.decoy_assignments[0]])
        self.assertEqual(mc_one["n_distinct_modes_found"], 1)
        self.assertTrue(mc_one["hit_any_valid"])

    def test_04_manifold_geometry_and_parameter_parity(self) -> None:
        suite = build_matched_model_suite(d_model=16, n_heads=4, n_layers=1, num_steps=4)
        parity = parameter_parity_report(suite)
        self.assertTrue(parity["within_3pct_parity"])
        self.assertLessEqual(parity["max_relative_diff"], 0.01)

        torch.manual_seed(1234)
        raw = torch.randn((3, NUM_SCENES, 16), dtype=torch.float64) * 3.1
        z = rms_norm_unit(raw)
        rms_err = float((torch.sqrt(z.pow(2).mean(dim=-1)) - 1.0).abs().max().item())
        self.assertLess(rms_err, 1e-12)

        g = torch.randn_like(z)
        g_tan = riemannian_tangent_project(g, z)
        ortho_err = float((g_tan * z).sum(dim=-1).abs().max().item())
        self.assertLess(ortho_err, 1e-12)

    def test_05_live_float64_inner_and_outer_gradient_check(self) -> None:
        splits = build_stagecraft_splits(n_train=8, n_dev=2, n_heldout=2)
        batch = _make_batch_tensors(splits["train"][:2], dtype=torch.float64)
        torch.manual_seed(202699)
        mini = NativeEBRModel(d_model=8, n_heads=2, n_layers=1, d_ff=16, d_edge=8, num_steps=2)

        inner = verify_inner_energy_and_manifold(mini, batch, h=1e-5)
        self.assertTrue(inner["inner_grad_z_pass_lt_1e6"])
        self.assertTrue(inner["tangent_orthogonality_pass_lt_1e12"])
        self.assertTrue(inner["manifold_invariance_pass_lt_1e12"])
        self.assertTrue(inner["directional_descent_all_decreased"])

        outer = verify_outer_sxm_parameter_gradients(
            mini,
            batch,
            num_steps=2,
            k_traj=2,
            max_coords_per_tensor=2,
            h=1e-5,
            seed=202655,
        )
        self.assertTrue(outer["all_tensors_pass_lt_1e5"])
        self.assertLess(outer["max_rel_err"], 1e-5)

    def test_06_gradient_verification_receipt_integrity(self) -> None:
        p = THIS_DIR / "receipts" / "gradient_and_loss_verification.json"
        self.assertTrue(p.exists())
        rec = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(rec["all_checks_passed"])
        self.assertTrue(rec["cpu_only_verified"])
        self.assertFalse(rec["cuda_initialized"])
        self.assertEqual(rec["gpu_vram_mib"], 0)
        self.assertLess(rec["inner_energy_and_manifold"]["inner_grad_z_max_rel_err"], 1e-6)
        self.assertLess(rec["inner_energy_and_manifold"]["tangent_orthogonality_max_abs_inner"], 1e-12)
        self.assertLess(rec["inner_energy_and_manifold"]["manifold_rms_err_post_descent"], 1e-12)
        self.assertTrue(rec["outer_sxm_exhaustive_d8_t3"]["exhaustive_all_scalars"])
        self.assertTrue(rec["outer_sxm_exhaustive_d8_t3"]["all_tensors_pass_lt_1e5"])
        self.assertTrue(rec["outer_sxm_production_d16_t4"]["all_tensors_pass_lt_1e5"])
        self.assertTrue(rec["parameter_parity"]["within_3pct_parity"])

    def test_07_qualification_receipt_and_evalmath_integrity(self) -> None:
        p = THIS_DIR / "receipts" / "ebr_toy02_qualification.json"
        self.assertTrue(p.exists())
        rec = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(rec["cpu_only_verified"])
        self.assertFalse(rec["cuda_initialized"])
        self.assertEqual(rec["gpu_vram_mib"], 0)
        self.assertTrue(rec["evalmath_preflight_pin"]["unmodified_verified"])
        self.assertEqual(rec["evalmath_preflight_pin"]["file_sha256"], EVALMATH_EXPECTED_SHA256)

        # Verify MAM-02 rational witness
        w = verify_mam02_rational_witness()
        self.assertTrue(w["exact_rational_witness_verified"])
        self.assertTrue(rec["mam02_rational_witness"]["exact_rational_witness_verified"])

        # Verify 2x2 stationarity count conservation (64 heldout roots x 3 seeds = 192)
        for key, st in rec["stationarity_vs_correctness_2x2"].items():
            g = st["pooled_grad_stationarity_2x2"]
            j = st["pooled_joint_stat_lowE_2x2"]
            self.assertEqual(g["stat_solved"] + g["stat_wrong"] + g["nonstat_solved"] + g["nonstat_wrong"], 192, key)
            self.assertEqual(j["stat_lowE_solved"] + j["stat_lowE_wrong"] + j["other_solved"] + j["other_wrong"], 192, key)

        # Verify all EvalMath dev preflight receipts exist and enforce confirmation_authorized == False
        for slug_k, ev in rec["evalmath_preflight_dev_receipts"].items():
            self.assertFalse(ev["confirmation_authorized"], slug_k)
            self.assertIn(ev["strict_exit_code"], (0, 2))
            self.assertTrue((THIS_DIR / "receipts" / "evalmath" / ev["pilot_file"]).exists())
            self.assertTrue((THIS_DIR / "receipts" / "evalmath" / ev["preflight_file"]).exists())

        # Verify all expected docs exist
        for doc_name in ("THEORY_NOTE.md", "REPORT.md", "VERDICT.md", "README.md"):
            self.assertTrue((THIS_DIR / doc_name).exists(), doc_name)

    def test_08_manifest_hygiene_lf_size_and_sha256_parity(self) -> None:
        self.assertTrue(MANIFEST_PATH.exists(), "Run generate_manifest.py before tests")
        committed = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        live = scan_and_build_manifest(THIS_DIR)
        self.assertTrue(live["all_gates_passed"])
        self.assertEqual(live["hygiene_violation_count"], 0)
        self.assertEqual(live["crlf_violation_count"], 0)
        self.assertEqual(live["pycache_violation_count"], 0)
        self.assertTrue(live["within_size_limit"])
        self.assertTrue(live["evalmath_preflight_pin"]["unmodified_verified"])
        self.assertEqual(committed["files"], live["files"])
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
