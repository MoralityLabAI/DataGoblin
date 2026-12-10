"""Custody, token exposure, loss-mask and label-blind generation checks."""

from __future__ import annotations

import importlib.util
import random
import unittest

from datagoblin.training_gym.basil_dg01 import student


def fixture(root: str, prompt: str, answer: str = "3", split: str = "train") -> dict[str, str]:
    return {"root_id": root, "family": "arithmetic", "prompt": prompt, "answer_text": answer, "split": split}


class StudentContractTests(unittest.TestCase):
    def test_loss_starts_at_first_answer_and_includes_eos(self) -> None:
        encoded = student.encode_example(fixture("a", "Add two and three.", "5"))
        observed = [value for value, used in zip(encoded.targets, encoded.loss_mask, strict=True) if used]
        self.assertEqual(observed, [ord("5"), student.EOS])
        self.assertEqual(encoded.supervised_tokens, 2)
        self.assertEqual(encoded.inputs[len(encoded.prefix):], (ord("5"),))
        self.assertNotIn(student.PAD, encoded.inputs)
        self.assertEqual(encoded.nonpadding_tokens, len(encoded.prefix) + 1)

    def test_rejects_truncation_and_nonnumeric_or_noncanonical_targets(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_positions"):
            student.encode_example(fixture("a", "Long prompt."), max_positions=4)
        for answer in ("", "03", "3 and 4", "The answer is 3", "NaN", "-0"):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                student.encode_example(fixture("a", "Prompt.", answer))

    def test_split_and_normalized_prompt_leakage_fail_closed(self) -> None:
        train = [fixture("a", "Add two and three.")]
        for dev in (
            [fixture("a", "Another prompt.", split="dev")],
            [fixture("b", " ADD  two and three. ", split="dev")],
            [fixture("b", "Another prompt.", split="train")],
        ):
            with self.subTest(dev=dev), self.assertRaises(ValueError):
                student.validate_custody({"random": train}, dev)
        dev = [fixture("b", "Another prompt.", split="dev")]
        with self.assertRaisesRegex(ValueError, "non-train"):
            student.validate_custody({"random": [fixture("c", "Third prompt.", split="dev")]}, dev)

    def test_aliasing_one_root_to_different_content_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "conflicting content"):
            student.validate_custody(
                {"a": [fixture("same", "First problem.")], "b": [fixture("same", "Other problem.")]},
                [fixture("dev", "Public development problem.", split="dev")],
            )

    def test_exact_complete_example_budget_and_replay(self) -> None:
        examples = [student.encode_example(fixture("a", "Add 2+1.")),
                    student.encode_example(fixture("b", "Compute 7-2.", "5"))]
        budget = sum(row.nonpadding_tokens for row in examples) * 3
        reachable = student.reachable_budget([row.nonpadding_tokens for row in examples], budget)
        first = student.sample_exact_batch(examples, budget, reachable, random.Random(71))
        second = student.sample_exact_batch(examples, budget, reachable, random.Random(71))
        self.assertEqual(first, second)
        self.assertEqual(sum(row.nonpadding_tokens for row in first), budget)
        self.assertTrue(all(row in examples for row in first))
        with self.assertRaisesRegex(ValueError, "cannot fill"):
            student.reachable_budget([4, 6], 9)
        with self.assertRaises(ValueError):
            student.reachable_budget([0], 9)

    def test_label_prior_uses_training_answers_with_fixed_ties(self) -> None:
        train = [student.encode_example(fixture("a", "First train problem.", "4")),
                 student.encode_example(fixture("b", "Second train problem.", "2"))]
        dev = [student.encode_example(fixture("c", "Dev problem.", "2", "dev"))]
        baseline = student.label_prior_baselines(train, dev)
        self.assertEqual(baseline["global_mode"]["answer"], "2")
        self.assertEqual(baseline["family_mode"]["accuracy"], 1.0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU torch is unavailable")
class StudentNeuralChecks(unittest.TestCase):
    def test_greedy_predictions_do_not_depend_on_gold_answers(self) -> None:
        import torch

        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                model = student._build_model(torch, 8, 16)
                one = student.encode_example(fixture("a", "Add 1 and 2.", "3", "dev"))
                wrong = student.encode_example(fixture("a", "Add 1 and 2.", "45", "dev"))
                first = student._evaluate(torch, model, [one])
                changed = student._evaluate(torch, model, [wrong])
            self.assertEqual(first["cases"][0]["token_ids"], changed["cases"][0]["token_ids"])
            self.assertEqual(first["cases"][0]["prediction"], changed["cases"][0]["prediction"])
        finally:
            torch.set_num_threads(previous_threads)

    def test_matched_arms_have_identical_training_and_exact_exposures(self) -> None:
        train = [fixture("a", "Compute 2 plus 1.", "3"), fixture("b", "Compute 4 plus 3.", "7")]
        dev = [fixture("c", "Compute 1 plus 1.", "2", "dev")]
        budget = sum(student.encode_example(row).nonpadding_tokens for row in train)
        result = student.run_tournament(
            {"a": train, "same_content_control": train}, dev, seeds=(123,), steps=2,
            tokens_per_step=budget, embedding_dim=8, hidden_size=16, threads=1,
        )
        first, second = result["runs"]
        self.assertEqual(first["initial_weight_sha256"], second["initial_weight_sha256"])
        self.assertEqual(first["final_weight_sha256"], second["final_weight_sha256"])
        self.assertEqual(first["presentation_schedule_sha256"], second["presentation_schedule_sha256"])
        self.assertEqual(first["evaluation"], second["evaluation"])
        self.assertEqual(first["processed_nonpadding_positions"], 2 * budget)
        self.assertEqual(first["optimizer_steps"], 2)
        self.assertFalse(result["production_policy_promoted"])
        self.assertFalse(result["scale_transfer_measured"])
        self.assertEqual(result["student"]["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
