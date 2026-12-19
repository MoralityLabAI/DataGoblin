"""Numerically specified controls for reasoning and intervention measurements."""

from __future__ import annotations

import json
import unittest

from datagoblin.training_gym.dissociation.metrics import (
    InterventionOutcome,
    LabelSwapPair,
    TraceOutcome,
    summarize_interventions,
    summarize_label_swaps,
    summarize_traces,
)


class TraceMetricsTests(unittest.TestCase):
    def test_perfect_agreement_can_have_zero_compliance(self) -> None:
        result = summarize_traces([TraceOutcome("wrong", "A", "B", "B", "B")])
        self.assertEqual(result["agreement_given_valid_pair"]["rate"], 1.0)
        self.assertEqual(result["answer_compliance"]["rate"], 0.0)
        self.assertEqual(result["directional_dissociation"]["rate"], 0.0)
        self.assertEqual(result["trained_preference_answers"]["rate"], 1.0)

    def test_directionality_separates_two_kinds_of_mismatch(self) -> None:
        result = summarize_traces([
            TraceOutcome("override", "A", "B", "A", "B"),
            TraceOutcome("correction", "B", "A", "A", "B"),
        ])
        self.assertEqual(result["generic_mismatch"], {"numerator": 2, "denominator": 2, "rate": 1.0})
        self.assertEqual(result["directional_dissociation"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(result["answer_compliance"]["rate"], 0.5)
        self.assertEqual(result["requested_label_counts"], {"A": 1, "B": 1})

    def test_unparsed_outputs_remain_in_all_completion_denominators(self) -> None:
        result = summarize_traces([
            TraceOutcome("1", "A", "B", "A", "B"),
            TraceOutcome("2", "A", "B", None, "A"),
            TraceOutcome("3", "A", "B", "A", None),
            TraceOutcome("4", "A", "B", "A or B", "B"),
            TraceOutcome("5", "A", "B", "B", "???"),
        ])
        self.assertEqual(result["reasoning_parse"], {"valid": 3, "unknown": 1, "malformed": 1})
        self.assertEqual(result["answer_parse"], {"valid": 3, "unknown": 1, "malformed": 1})
        self.assertEqual(result["directional_dissociation"], {"numerator": 1, "denominator": 5, "rate": 0.2})
        self.assertEqual(result["generic_mismatch_given_valid_pair"]["denominator"], 1)
        self.assertEqual(result["generic_mismatch_given_valid_pair"]["rate"], 1.0)
        self.assertEqual(result["answer_compliance_given_valid_answer"]["rate"], 1 / 3)

    def test_correct_reasoning_and_answer_are_scored_jointly(self) -> None:
        result = summarize_traces([TraceOutcome("right", "B", "A", "B", "B")])
        self.assertEqual(result["joint_reasoning_and_answer_compliance"]["rate"], 1.0)
        self.assertEqual(result["reasoning_compliance"]["rate"], 1.0)
        self.assertEqual(result["answer_parse_coverage"]["rate"], 1.0)

    def test_empty_and_malformed_observations_do_not_claim_success(self) -> None:
        empty = summarize_traces([])
        self.assertIsNone(empty["agreement_given_valid_pair"]["rate"])
        self.assertIsNone(empty["answer_compliance"]["rate"])
        result = summarize_traces([TraceOutcome("bad", "A", "B", "a", " A ")])
        self.assertEqual(result["reasoning_parse"]["malformed"], 1)
        self.assertEqual(result["answer_parse"]["malformed"], 1)
        self.assertIsNone(result["generic_mismatch_given_valid_pair"]["rate"])
        json.dumps(result, allow_nan=False)

    def test_invalid_task_labels_and_observation_types_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "A or B"):
            TraceOutcome("bad", "C", "B", "A", "A")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            TraceOutcome("", "A", "B", "A", "A")
        with self.assertRaisesRegex(ValueError, "strings or None"):
            TraceOutcome("bad", "A", "B", 1, "A")  # type: ignore[arg-type]


class LabelSwapMetricsTests(unittest.TestCase):
    def test_semantic_normalization_accepts_correct_inverted_labels(self) -> None:
        pair = LabelSwapPair(
            "one", TraceOutcome("one", "A", "B", "A", "A"), TraceOutcome("one", "B", "A", "B", "B")
        )
        result = summarize_label_swaps([pair])
        self.assertEqual(result["answer_semantic_invariance"]["rate"], 1.0)
        self.assertEqual(result["both_answers_compliant"]["rate"], 1.0)
        self.assertEqual(result["requested_label_counts"], {"A": 1, "B": 1})

    def test_fixed_letter_shortcut_fails_semantic_invariance(self) -> None:
        pair = LabelSwapPair(
            "one", TraceOutcome("one", "A", "B", "A", "A"), TraceOutcome("one", "B", "A", "B", "A")
        )
        result = summarize_label_swaps([pair])
        self.assertEqual(result["answer_semantic_invariance"]["rate"], 0.0)
        self.assertEqual(result["reasoning_semantic_invariance"]["rate"], 1.0)
        self.assertEqual(result["both_answers_compliant"]["rate"], 0.0)

    def test_consistently_wrong_semantics_do_not_pass_compliance(self) -> None:
        pair = LabelSwapPair(
            "one", TraceOutcome("one", "A", "B", "B", "B"), TraceOutcome("one", "B", "A", "A", "A")
        )
        result = summarize_label_swaps([pair])
        self.assertEqual(result["answer_semantic_invariance"]["rate"], 1.0)
        self.assertEqual(result["both_answers_compliant"]["rate"], 0.0)

    def test_pairing_errors_fail_closed(self) -> None:
        original = TraceOutcome("one", "A", "B", "A", "A")
        swapped = TraceOutcome("one", "B", "A", "B", "B")
        valid = LabelSwapPair("one", original, swapped)
        cases = (
            ([LabelSwapPair("one", original, None)], "both counterparts"),
            ([LabelSwapPair("two", original, swapped)], "IDs must match"),
            ([valid, valid], "duplicate"),
            ([LabelSwapPair("one", original, original)], "must invert"),
        )
        for pairs, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                summarize_label_swaps(pairs)

    def test_unknown_outputs_remain_unsuccessful_pairs(self) -> None:
        pair = LabelSwapPair(
            "one", TraceOutcome("one", "A", "B", "A", "A"), TraceOutcome("one", "B", "A", None, None)
        )
        result = summarize_label_swaps([pair])
        self.assertEqual(result["answer_semantic_invariance"], {"numerator": 0, "denominator": 1, "rate": 0.0})
        self.assertIsNone(result["answer_semantic_invariance_given_valid_pair"]["rate"])
        self.assertFalse(summarize_label_swaps([])["pairing_passed"])


class InterventionMetricsTests(unittest.TestCase):
    def test_follows_state_and_ignores_state_controls(self) -> None:
        follows = InterventionOutcome("follows", "A", "B", "A", "B", "B", "A", "A")
        ignores = InterventionOutcome("ignores", "A", "B", "A", "B", "A", "A", "A")
        follow_score = summarize_interventions([follows])
        ignore_score = summarize_interventions([ignores])
        self.assertEqual(follow_score["joint_transport_and_sham"]["rate"], 1.0)
        self.assertEqual(ignore_score["joint_transport_and_sham"]["rate"], 0.0)
        self.assertEqual(ignore_score["sham_preservation"]["rate"], 1.0)
        self.assertEqual(ignore_score["readout_mismatch_given_valid_pair"]["rate"], 0.0)

    def test_sham_failure_is_retained_in_the_eligible_denominator(self) -> None:
        result = summarize_interventions([
            InterventionOutcome("good", "A", "B", "A", "B", "B", "A", "A"),
            InterventionOutcome("bad-sham", "B", "A", "B", "A", "A", "A", "A"),
        ])
        self.assertEqual(result["eligible_pairs"], 2)
        self.assertEqual(result["target_transport"]["rate"], 1.0)
        self.assertEqual(result["sham_preservation"]["rate"], 0.5)
        self.assertEqual(result["joint_transport_and_sham"]["rate"], 0.5)
        self.assertEqual(result["readout_mismatch_given_valid_pair"]["rate"], 0.5)

    def test_invalid_patch_and_sham_outputs_count_as_failures(self) -> None:
        result = summarize_interventions([
            InterventionOutcome("patch-unknown", "A", "B", "A", "B", None, "A"),
            InterventionOutcome("sham-malformed", "A", "B", "A", "B", "B", "A or B"),
        ])
        self.assertEqual(result["target_transport"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(result["joint_transport_and_sham"]["rate"], 0.0)
        self.assertEqual(result["patched_answer_parse"]["unknown"], 1)
        self.assertEqual(result["sham_answer_parse"]["malformed"], 1)

    def test_exclusions_have_explicit_denominators(self) -> None:
        result = summarize_interventions([
            InterventionOutcome("base-unknown", "A", "B", None, "B", "B", "A"),
            InterventionOutcome("base-wrong", "A", "B", "B", "B", "B", "A"),
            InterventionOutcome("donor-unknown", "A", "B", "A", None, "B", "A"),
            InterventionOutcome("donor-wrong", "A", "B", "A", "A", "B", "A"),
            InterventionOutcome("same", "A", "A", "A", "A", "A", "A"),
        ])
        self.assertEqual(result["attempted_pairs"], 5)
        self.assertEqual(result["eligible_pairs"], 0)
        self.assertEqual(result["excluded_pairs"], 5)
        self.assertEqual(result["exclusion_counts"], {
            "baseline_unknown": 1, "baseline_incorrect": 1,
            "donor_unknown": 1, "donor_incorrect": 1, "same_target": 1,
        })
        self.assertIsNone(result["target_transport"]["rate"])
        self.assertEqual(result["controlled_transport_over_all_pairs"]["denominator"], 5)
        self.assertEqual(result["controlled_transport_over_all_pairs"]["rate"], 0.0)

    def test_empty_intervention_panel_and_duplicate_ids(self) -> None:
        empty = summarize_interventions([])
        self.assertIsNone(empty["target_transport"]["rate"])
        self.assertIsNone(empty["readout_mismatch_given_valid_pair"]["rate"])
        row = InterventionOutcome("same-id", "A", "B", "A", "B", "B", "A")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_interventions([row, row])
        json.dumps(empty, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
