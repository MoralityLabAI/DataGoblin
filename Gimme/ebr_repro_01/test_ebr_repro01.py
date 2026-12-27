#!/usr/bin/env python3
"""Comprehensive end-to-end verification test suite for EBR-REPRO-01."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import mam02_frontier as mam02  # noqa: E402
import stagecraft_benchmark as sb  # noqa: E402
import stagecraft_models as sm  # noqa: E402
import stagecraft_narrative_extractor as sne  # noqa: E402

EXPECTED_PREFLIGHT_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
EXPECTED_SUDOKU_CKPT_SHA256 = "541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a"
EXPECTED_SILICO_PHASE_A_MERGED_SHA256 = "5653b19bdd3de980439bf37ca0edb4a0375b5a48cdb78adbd5ae486517585f36"
EXPECTED_SILICO_PHASE_B_MERGED_SHA256 = "000bceef7956a321b2d868818365210168461dfe2d5c3fdb0626eb55b82fb718"
EXPECTED_SILICO_FINAL_MANIFEST_SHA256 = "fa3a9549e84ba7205f6af6eb1df570e5881574490191997d38dc5988baa396de"
EXPECTED_SILICO_DATASET_MANIFEST_SHA256 = "7ef69abab68a5a968f22229b2a7f2e8cf38306d7ff8eafc76d18cc863983e1ee"


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


class TestEBRRepro01(unittest.TestCase):
    def test_01_evalmath_preflight_pin_and_mam02_witness(self) -> None:
        pf = EXP_DIR / "evalmath_preflight.py"
        self.assertEqual(hashlib.sha256(pf.read_bytes()).hexdigest(), EXPECTED_PREFLIGHT_SHA256)
        self.assertEqual(_git_blob_sha1(pf), EXPECTED_PREFLIGHT_BLOB_SHA1)
        w = mam02.verify_mam02_rational_witness()
        self.assertTrue(w["exact_rational_witness_verified"])

    def test_02_stagecraft_lossless_board_roundtrip_and_zero_privileged_info(self) -> None:
        bundle = sb.build_stagecraft_splits(
            n_train_per_tier_regime=2, n_dev_per_tier_regime=1, n_confirm_per_tier_regime=1
        )
        self.assertTrue(bundle["summary"]["all_splits_fingerprint_disjoint"])
        for sp_name in ("train", "dev", "sealed_confirm"):
            for rec in bundle["splits"][sp_name]:
                specs = (
                    [rec["spec"], rec["counterfactual_voided_spec"]]
                    if "spec" in rec
                    else [v["spec"] for v in rec["quad"].values()]
                )
                for sp in specs:
                    board = sb.encode_spec_to_board(sp)
                    self.assertEqual(board.shape, (sb.BOARD_SEQ_LEN,))
                    self.assertGreaterEqual(int(board.min()), 0)
                    self.assertLess(int(board.max()), sb.VOCAB_SIZE)
                    sp_rt = sb.decode_board_to_spec(board)
                    self.assertEqual(sb.canonical_spec_fingerprint(sp), sb.canonical_spec_fingerprint(sp_rt))
                    # Board reconstruction must NOT carry pivotal_obl_idx or solver metadata
                    self.assertEqual(sp_rt.pivotal_obl_idx, -1)

    def test_03_exact_solver_matches_exhaustive_bruteforce_on_g6(self) -> None:
        bundle = sb.build_stagecraft_splits(
            n_train_per_tier_regime=2, n_dev_per_tier_regime=1, n_confirm_per_tier_regime=1
        )
        checked = 0
        for rec in bundle["splits"]["dev"]:
            for _qk, item in rec["quad"].items():
                sp = item["spec"]
                if sp.G == 6:
                    bf = sb.solve_stagecraft_bruteforce(sp)
                    ex = sb.solve_stagecraft_exact(sp, solution_limit=64, verify_every_solution=True)
                    self.assertEqual(set(bf), set(ex["solutions"]), f"Mismatch on {sp.world_id}")
                    checked += 1
        self.assertGreaterEqual(checked, 12)

    def test_04_binding_vs_voided_counterfactual_and_paraphrase_invariance(self) -> None:
        bundle = sb.build_stagecraft_splits(
            n_train_per_tier_regime=1, n_dev_per_tier_regime=2, n_confirm_per_tier_regime=1
        )
        for rec in bundle["splits"]["dev"]:
            q = rec["quad"]
            sb_sols = set(q["orig_binding"]["solutions"])
            sv_sols = set(q["orig_voided"]["solutions"])
            pb_sols = set(q["para_binding"]["solutions"])
            pv_sols = set(q["para_voided"]["solutions"])
            # Counterfactual flip strictly changes solution set; paraphrase preserves it identically
            self.assertNotEqual(sb_sols, sv_sols, f"Counterfactual flip did not alter Y* for {rec['root_id']}")
            self.assertEqual(sb_sols, pb_sols, f"Paraphrase altered binding Y* for {rec['root_id']}")
            self.assertEqual(sv_sols, pv_sols, f"Paraphrase altered voided Y* for {rec['root_id']}")
            # Non-trivial UNSAT: every scene retains >= 2 locally legal options
            if rec["target_regime"] == "UNSAT":
                self.assertEqual(len(sb_sols), 0)
                self.assertGreater(len(sv_sols), 0)
                for row in q["orig_binding"]["spec"].options:
                    self.assertGreaterEqual(sum(1 for op in row if op.legal), 2)

    def test_05_two_genre_narrative_and_strict_extractor_adversarial_checks(self) -> None:
        bundle = sb.build_stagecraft_splits(
            n_train_per_tier_regime=1, n_dev_per_tier_regime=1, n_confirm_per_tier_regime=1
        )
        for rec in bundle["splits"]["dev"]:
            sp = rec["quad"]["orig_binding"]["spec"]
            for genre in ("chronicle", "protocol"):
                nar = sb.render_stagecraft_narrative(sp, genre=genre)
                ext = sne.extract_board_strict_indexed(nar["passage"], world_id=sp.world_id)
                self.assertTrue(ext["extracted"], f"Valid extraction failed ({genre}): {ext['errors']}")
                self.assertFalse(ext["abstained"])
                self.assertEqual(sb.canonical_spec_fingerprint(ext["spec"]), sb.canonical_spec_fingerprint(sp))

            # Adversarial check: dropping a QUORUM RULING line in 2-hop protocol MUST cause abstention!
            nar_p = sb.render_stagecraft_narrative(sp, genre="protocol")
            tampered_lines = [ln for ln in nar_p["passage"].splitlines() if "QUORUM RULING" not in ln]
            ext_bad = sne.extract_board_strict_indexed("\n".join(tampered_lines), world_id="tampered")
            self.assertFalse(ext_bad["extracted"])
            self.assertTrue(ext_bad["abstained"])

    def test_06_flops_and_param_parity_if_ebr_repo_available(self) -> None:
        plan = sm.compute_flops_matched_steps(base_ebr_steps=1200, batch_size=128)
        for arm, row in plan.items():
            self.assertLess(row["rel_diff_vs_ebr_native"], 0.005, f"FLOPs diff too high for {arm}")

        ebr_repo_env = os.environ.get("EBR_REF_REPO")
        if ebr_repo_env and Path(ebr_repo_env).is_dir():
            sm.ensure_ebr_on_path(ebr_repo_env)
            counts = {}
            for arm in ("ebr_native", "recurrent_transformer", "ebr_ablated", "ebr_progress_sup"):
                if arm == "recurrent_transformer":
                    m = sm.build_recurrent_transformer(forward_dtype="float32", cycles=4, grad_cycles=2)
                else:
                    m = sm.build_ebr_arm(
                        arm,
                        forward_dtype="float32",
                        cycles=4,
                        grad_cycles=2,
                        use_fused_triton=False,
                        energy_compile=False,
                    )
                counts[arm] = sum(p.numel() for p in m.parameters())
            ref = counts["ebr_native"]
            for arm, n in counts.items():
                self.assertLess(abs(n - ref) / ref, 0.005, f"Param diff too high for {arm}: {n} vs {ref}")

    def test_07_receipts_and_manifest_if_present(self) -> None:
        # Check Phase A receipts if generated
        pa_ver = EXP_DIR / "receipts" / "phase_a" / "phase_a_verification.json"
        if pa_ver.is_file():
            doc = json.loads(pa_ver.read_text(encoding="utf-8"))
            self.assertEqual(doc["hashes"]["checkpoint"]["sha256"], EXPECTED_SUDOKU_CKPT_SHA256)
            self.assertTrue(doc["hashes"]["checkpoint"]["sha256_verified"])
            self.assertTrue(doc["gradient_and_parity"]["all_verification_checks_passed"])

        pa_full = EXP_DIR / "receipts" / "phase_a" / "sudoku_extreme_full_16shards.json"
        if pa_full.is_file():
            doc = json.loads(pa_full.read_text(encoding="utf-8"))
            self.assertTrue(doc["protocol"]["all_shards_collected"])
            self.assertEqual(doc["protocol"]["actual_boards_merged"], 422786)

        pa_silico = EXP_DIR / "receipts" / "phase_a" / "silico_phase_a_merged.json"
        if pa_silico.is_file():
            self.assertEqual(hashlib.sha256(pa_silico.read_bytes()).hexdigest(), EXPECTED_SILICO_PHASE_A_MERGED_SHA256)
            doc = json.loads(pa_silico.read_text(encoding="utf-8"))
            self.assertEqual(doc["D64"]["boards"], 422786)
            self.assertGreater(doc["D64"]["pass@1"], 99.5)
            self.assertGreater(doc["D64"]["pass@5"], 99.95)

        pb_silico = EXP_DIR / "receipts" / "phase_b" / "silico_phase_b_merged.json"
        if pb_silico.is_file():
            self.assertEqual(hashlib.sha256(pb_silico.read_bytes()).hexdigest(), EXPECTED_SILICO_PHASE_B_MERGED_SHA256)
            doc = json.loads(pb_silico.read_text(encoding="utf-8"))
            self.assertEqual(doc["D64"]["boards"], 422786)
            self.assertAlmostEqual(round(doc["D64"]["pass@1"], 1), 99.4)
            self.assertAlmostEqual(round(doc["D64"]["pass@5"], 1), 99.9)

        pb_manifest = EXP_DIR / "receipts" / "phase_b" / "silico_final_manifest.json"
        if pb_manifest.is_file():
            self.assertEqual(
                hashlib.sha256(pb_manifest.read_bytes()).hexdigest(), EXPECTED_SILICO_FINAL_MANIFEST_SHA256
            )
            doc = json.loads(pb_manifest.read_text(encoding="utf-8"))
            self.assertEqual(doc["source_commit"], "5036bda850a3db12f0db381935d1a4cbbfda9c30")
            self.assertEqual(doc["released_weights_sha256"], EXPECTED_SUDOKU_CKPT_SHA256)
            self.assertTrue(doc["training"]["status"]["completed"])
            self.assertEqual(doc["training"]["status"]["step"], 60000)
            self.assertEqual(doc["training"]["nonfinite_count"], 0)
            self.assertEqual(len(doc["checkpoints"]), 12)
            self.assertEqual(len(doc["results"]["phase_a"]["shards"]), 16)
            self.assertEqual(len(doc["results"]["phase_b"]["shards"]), 16)

        pb_ds = EXP_DIR / "receipts" / "phase_b" / "silico_dataset_publish_manifest.json"
        if pb_ds.is_file():
            self.assertEqual(
                hashlib.sha256(pb_ds.read_bytes()).hexdigest(), EXPECTED_SILICO_DATASET_MANIFEST_SHA256
            )
            doc = json.loads(pb_ds.read_text(encoding="utf-8"))
            self.assertEqual(doc["verified_file_count"], 13)
            self.assertEqual(doc["checkpoint_count_preserved"], 12)
            self.assertEqual(doc["source_receipt"]["metadata"]["train"]["total_samples"], 1001000)
            self.assertEqual(doc["source_receipt"]["metadata"]["test"]["total_samples"], 422786)

        pc_pre = EXP_DIR / "receipts" / "phase_c" / "phase_c_preregistration.json"
        if pc_pre.is_file():
            doc = json.loads(pc_pre.read_text(encoding="utf-8"))
            self.assertEqual(doc["integrity_audits"]["witness_overlap_with_blc24"], 0)
            self.assertEqual(doc["integrity_audits"]["alias_overlap_with_blc24"], 0)
            self.assertTrue(doc["integrity_audits"]["mam02_rational_witness"]["exact_rational_witness_verified"])

        # Check SHA256SUMS.txt & MANIFEST.json if generated
        man_p = EXP_DIR / "MANIFEST.json"
        sha_p = EXP_DIR / "SHA256SUMS.txt"
        if man_p.is_file() and sha_p.is_file():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertTrue(man["all_gates_passed"], f"Manifest gate failed: {man}")
            for line in sha_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                digest, rel = line.split("  ", 1)
                actual_digest = hashlib.sha256((EXP_DIR / rel).read_bytes()).hexdigest()
                self.assertEqual(actual_digest, digest, f"SHA mismatch: {rel}")


if __name__ == "__main__":
    unittest.main()
