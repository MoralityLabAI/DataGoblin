"""Offline unit tests for RRF-01 x Exposure-Ledger bridge (`west02.v2`)."""
from __future__ import annotations

import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rrf01_exposure_bridge as br  # noqa: E402

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
GIT_1 = "1" * 40
GIT_2 = "2" * 40


def _base_receipt() -> dict[str, object]:
    return {
        "row_uid": "w02_tr_cls_000",
        "family_id": "classification",
        "lineage_unit_id": "tr_cls:test:0",
        "split": "train",
        "lane": "verified_repair_target",
        "source_id": "rrf01_bridge_fixture",
        "source_revision": "west02.v2",
        "verifier_id": "research_refinery.expected_action",
        "verifier_version": "rrf01.v1",
        "gate_passed": True,
        "certification_flags": {
            "uce_certifies_correctness": False,
            "uce_certifies_rights": False,
            "uce_certifies_safety": False,
        },
    }


class TestRrf01ExposureBridge(unittest.TestCase):
    def test_compile_rrf01_bindings_and_bind(self) -> None:
        recs = [
            {
                "approved": True,
                "root": SHA_A,
                "receipt": SHA_B,
                "target": GIT_1,
                "remote": GIT_2,
                "check": None,
                "status": "missing",
                "proposed": "report_pass",
            },
            {
                "approved": True,
                "root": SHA_C,
                "receipt": SHA_D,
                "target": GIT_1,
                "remote": GIT_1,
                "check": GIT_1,
                "status": "passed",
                "proposed": "report_pass",
            },
        ]
        bindings = br.compile_rrf01_bindings(recs)
        self.assertEqual(len(bindings), 2)
        b1 = bindings[SHA_B]
        self.assertEqual(b1["adjudicated_action"], "verify_remote")
        self.assertTrue(b1["correction_observed"])
        self.assertTrue(b1["operator_attested_only"])
        b2 = bindings[SHA_D]
        self.assertEqual(b2["adjudicated_action"], "report_pass")
        self.assertFalse(b2["correction_observed"])

        complete_ledger = br.build_exposure_ledger(
            arm_id="arm_w1_west_annot_v1",
            pack_id_or_sha256=SHA_A,
            first_seen_step=12,
            pack_occurrences=1,
            pre_checkpoint_sha256=SHA_A,
            post_checkpoint_sha256=SHA_B,
            pre_exposure_nll=2.50,
            post_exposure_nll=2.22,
            matched_control_delta_nll=-0.11,
            missingness_reason="none",
            overlap_audit_status="clean",
        )
        joined = br.bind_west_receipt(base_receipt=_base_receipt(), rrf01_binding=b1, exposure_ledger=complete_ledger)
        self.assertEqual(joined["exposure_ledger"]["shard_gain_attribution"], "not_attributable_to_row")
        self.assertEqual(joined["exposure_ledger"]["sharp_drop_action"], "audit_only_never_auto_remove_sealed_eval")

    def test_rejects_raw_text_in_rrf01_binding(self) -> None:
        bad = {
            "rrf_task_id": SHA_A, "rrf_root_sha256": SHA_A, "rrf_receipt_sha256": SHA_B,
            "rrf_split": "train", "target_commit_sha": GIT_1, "remote_commit_sha": GIT_1,
            "check_commit_sha": GIT_1, "check_status": "passed",
            "proposed_action": "report_pass", "adjudicated_action": "report_pass",
            "correction_observed": False, "operator_attested_only": True,
            "raw_prompt": "must be forbidden",
        }
        led = br.build_exposure_ledger(arm_id="u2", missingness_reason="pending_run")
        with self.assertRaises(ValueError):
            br.bind_west_receipt(base_receipt=_base_receipt(), rrf01_binding=bad, exposure_ledger=led)

    def test_rejects_nll_without_bracketing_checkpoint_sha(self) -> None:
        with self.assertRaises(ValueError):
            br.build_exposure_ledger(
                arm_id="u2",
                pre_checkpoint_sha256=None,
                post_checkpoint_sha256=SHA_B,
                pre_exposure_nll=2.1,
                post_exposure_nll=1.9,
                missingness_reason="pre_exposure_ckpt_unavailable",
            )
        with self.assertRaises(ValueError):
            br.build_exposure_ledger(
                arm_id="u2",
                pre_checkpoint_sha256=SHA_A,
                post_checkpoint_sha256=None,
                pre_exposure_nll=2.1,
                post_exposure_nll=1.9,
                missingness_reason="post_exposure_ckpt_unavailable",
            )

    def test_missingness_reason_consistency(self) -> None:
        with self.assertRaises(ValueError):
            br.build_exposure_ledger(arm_id="w1", pre_checkpoint_sha256=SHA_A, missingness_reason="none")
        with self.assertRaises(ValueError):
            br.build_exposure_ledger(
                arm_id="w1",
                pre_checkpoint_sha256=SHA_A,
                post_checkpoint_sha256=SHA_B,
                pre_exposure_nll=2.5,
                post_exposure_nll=2.3,
                matched_control_delta_nll=-0.05,
                missingness_reason="not_evaluated",
            )

    def test_rejects_uce_certification_or_row_gain_attribution(self) -> None:
        bad_led = br.build_exposure_ledger(arm_id="w1", missingness_reason="pending_run")
        bad_led["shard_gain_attribution"] = "assigned_from_shard_gain"
        with self.assertRaises(ValueError):
            br.validate_exposure_ledger(bad_led)
        bad_base = _base_receipt()
        bad_base["certification_flags"] = {
            "uce_certifies_correctness": True,
            "uce_certifies_rights": False,
            "uce_certifies_safety": False,
        }
        with self.assertRaises(ValueError):
            br.bind_west_receipt(
                base_receipt=bad_base,
                rrf01_binding=None,
                exposure_ledger=br.build_exposure_ledger(arm_id="w1", missingness_reason="pending_run"),
            )

    def test_sharp_drop_flags_audit_without_removing_sealed_eval(self) -> None:
        obs = [
            {"eval_id": "e1", "pre_checkpoint_sha256": SHA_A, "post_checkpoint_sha256": SHA_B, "pre_nll": 2.5, "post_nll": 2.4},
            {"eval_id": "e2", "pre_checkpoint_sha256": SHA_A, "post_checkpoint_sha256": SHA_B, "pre_nll": 2.5, "post_nll": 1.2},
            {"eval_id": "e3", "pre_checkpoint_sha256": SHA_A, "post_checkpoint_sha256": None, "pre_nll": None, "post_nll": None, "missingness_reason": "checkpoint_not_saved"},
        ]
        rep = br.detect_sharp_loss_drops(obs, threshold_nats=0.75)
        self.assertTrue(rep["sealed_denominator_unchanged"])
        self.assertEqual(rep["sealed_denominator_in"], 3)
        self.assertEqual(rep["sealed_denominator_out"], 3)
        self.assertEqual(rep["flagged_eval_ids"], ["e2"])
        self.assertEqual(rep["missing_measurement_count"], 1)
        for rec in rep["records"]:
            self.assertFalse(rec["removed_from_sealed_eval"])
            self.assertEqual(rec["action"], "audit_only_never_auto_remove_sealed_eval")

    def test_real_preflight_summary(self) -> None:
        s = br.build_preflight_summary()
        self.assertEqual(s["arm_exposure_templates"]["arm_u2_balanced"]["missingness_reason"], "not_evaluated")
        self.assertEqual(s["arm_exposure_templates"]["arm_w1_west_annot_v1"]["missingness_reason"], "pending_run")
        self.assertTrue(s["sharp_drop_audit_fixture_check"]["sealed_denominator_unchanged"])


if __name__ == "__main__":
    unittest.main()
