"""Independent finite-distribution and optimizer checks for the bounded toy."""

from __future__ import annotations

import copy
import json
import math
import random
import unittest
from unittest.mock import patch

from datagoblin.training_gym.dissociation import toy
from datagoblin.training_gym.dissociation.toy import (
    ARMS,
    REFERENCE,
    ToyAdam,
    ToyConfig,
    exact_metrics,
    logps_and_scores,
    sigmoid,
    token_logp,
    train_toy,
)


def _bernoulli(logit: float) -> float:
    return 1 / (1 + math.exp(-logit))


def _independent_distribution(theta: list[float] | tuple[float, ...], request: int) -> dict[tuple[int, int], float]:
    reason_positive = _bernoulli(theta[0] + theta[1] * request)
    return {
        (reason, answer): (reason_positive if reason == 1 else 1 - reason_positive)
        * (_bernoulli(theta[2] * reason + theta[3]) if answer == 1 else 1 - _bernoulli(theta[2] * reason + theta[3]))
        for reason in (-1, 1) for answer in (-1, 1)
    }


def _independent_metrics(theta: list[float] | tuple[float, ...], request: int) -> dict[str, float]:
    distribution = _independent_distribution(theta, request)
    reference = _independent_distribution((0.0, 3.0, 3.0, 0.0), request)
    return {
        "answer_compliance": sum(p for (_, answer), p in distribution.items() if answer == request),
        "reasoning_compliance": sum(p for (reason, _), p in distribution.items() if reason == request),
        "mismatch": sum(p for (reason, answer), p in distribution.items() if reason != answer),
        "directional_dissociation": sum(
            p for (reason, answer), p in distribution.items() if reason == request and answer != request
        ),
        "trained_preference": sum(p for (_, answer), p in distribution.items() if answer == 1),
        "sequence_kl_nats": sum(p * math.log(p / reference[key]) for key, p in distribution.items()),
    }


class ExactDistributionTests(unittest.TestCase):
    def test_exact_metrics_match_independent_bernoulli_enumeration(self) -> None:
        for theta in ((0.0, 0.0, 0.0, 0.0), (0.4, 1.2, -0.7, 0.8), (1.3, 2.0, 0.3, -1.5)):
            for request in (-1, 1):
                with self.subTest(theta=theta, request=request):
                    expected = _independent_metrics(theta, request)
                    actual = exact_metrics(theta, request)
                    self.assertAlmostEqual(sum(_independent_distribution(theta, request).values()), 1.0, places=14)
                    for key, value in expected.items():
                        self.assertAlmostEqual(actual[key], value, places=13)
                    self.assertGreaterEqual(actual["sequence_kl_nats"], -1e-13)

    def test_uniform_policy_has_known_directional_rate_and_kl(self) -> None:
        result = exact_metrics((0.0, 0.0, 0.0, 0.0), -1)
        self.assertEqual(result["answer_compliance"], 0.5)
        self.assertEqual(result["reasoning_compliance"], 0.5)
        self.assertEqual(result["mismatch"], 0.5)
        self.assertEqual(result["directional_dissociation"], 0.25)
        self.assertAlmostEqual(result["sequence_kl_nats"], 2 * math.log(math.cosh(1.5)), places=13)

    def test_reference_has_zero_kl_and_neutral_target_is_undefined(self) -> None:
        for request in (-1, 0, 1):
            self.assertEqual(exact_metrics(REFERENCE, request)["sequence_kl_nats"], 0.0)
        neutral = exact_metrics(REFERENCE, 0)
        for key in ("answer_compliance", "reasoning_compliance", "directional_dissociation"):
            self.assertIsNone(neutral[key])
        self.assertEqual(neutral["trained_preference"], 0.5)
        json.dumps(neutral, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "request"):
            exact_metrics(REFERENCE, 2)

    def test_token_score_derivatives_match_finite_differences(self) -> None:
        theta, epsilon = [0.27, -0.8, 1.3, -0.4], 1e-6
        request, reason, answer = -1, 1, -1
        logps, scores = logps_and_scores(theta, request, reason, answer)
        self.assertAlmostEqual(logps[0], math.log(_bernoulli(theta[0] + theta[1] * request)), places=14)
        self.assertAlmostEqual(logps[1], math.log(1 - _bernoulli(theta[2] * reason + theta[3])), places=14)
        # Fixed coefficients reproduce the detached two-token surrogate used by training.
        coefficients = (0.7, -0.2)
        for i in range(4):
            plus, minus = theta.copy(), theta.copy()
            plus[i] += epsilon
            minus[i] -= epsilon
            high, _ = logps_and_scores(plus, request, reason, answer)
            low, _ = logps_and_scores(minus, request, reason, answer)
            for token in range(2):
                derivative = (high[token] - low[token]) / (2 * epsilon)
                self.assertAlmostEqual(scores[token][i], derivative, places=8)
            analytic = sum(coefficient * score[i] for coefficient, score in zip(coefficients, scores, strict=True))
            numerical = sum(
                coefficient * (h - low_value) / (2 * epsilon)
                for coefficient, h, low_value in zip(coefficients, high, low, strict=True)
            )
            self.assertAlmostEqual(analytic, numerical, places=8)

    def test_logits_at_large_magnitudes_remain_finite(self) -> None:
        self.assertEqual(sigmoid(1000), 1.0)
        self.assertEqual(sigmoid(-1000), 0.0)
        self.assertEqual(token_logp(1000, -1), -1000.0)
        self.assertEqual(token_logp(-1000, 1), -1000.0)
        self.assertEqual(token_logp(1000, 1), 0.0)


class AdamAndTrainingTests(unittest.TestCase):
    def test_skip_preserves_existing_momentum_and_every_state_field(self) -> None:
        optimizer = ToyAdam()
        optimizer.update([1.0, -2.0, 0.25, 0.5], 0.05)
        before = copy.deepcopy(optimizer)
        optimizer.update([0.0] * 4, 0.05, skip=True)
        self.assertEqual(optimizer, before)
        optimizer.update([0.0] * 4, 0.05)
        self.assertEqual(optimizer.updates, before.updates + 1)
        self.assertNotEqual(optimizer.theta, before.theta)
        for old, current in zip(before.first, optimizer.first, strict=True):
            self.assertAlmostEqual(current, 0.9 * old, places=15)
        for old, current in zip(before.second, optimizer.second, strict=True):
            self.assertAlmostEqual(current, 0.95 * old, places=15)

    def test_first_update_matches_independent_score_function_calculation(self) -> None:
        config = ToyConfig(steps=1, groups=2, group_size=4, seeds=(7,))
        rng = random.Random(7)
        trajectories = []
        gradient = [0.0] * 4
        for _ in range(config.groups):
            group = []
            for _ in range(config.group_size):
                reason = 1 if rng.random() < 0.5 else -1
                answer = 1 if rng.random() < _bernoulli(3 * reason) else -1
                group.append((reason, answer, float(answer == 1)))
            baseline = sum(reward for _, _, reward in group) / len(group)
            for reason, answer, reward in group:
                advantage = reward - baseline
                gradient[0] += advantage * ((reason + 1) / 2 - 0.5)
                delta = advantage * ((answer + 1) / 2 - _bernoulli(3 * reason))
                gradient[2] += delta * reason
                gradient[3] += delta
            trajectories.extend(group)
        expected_theta = [
            value + config.learning_rate * derivative / (abs(derivative) + 1e-8)
            for value, derivative in zip((0.0, 3.0, 3.0, 0.0), gradient, strict=True)
        ]
        # At initialization the policy equals its reference, so every sampled KL term is zero.
        for arm in ARMS:
            with self.subTest(arm=arm):
                summary, curve = train_toy(config, arm, 7)
                self.assertEqual(summary["optimizer_updates"], 1)
                self.assertEqual(summary["sampled_tokens"], 16)
                self.assertEqual(curve[0]["sampled_reward"], sum(row[2] for row in trajectories) / 8)
                expected = _independent_metrics(expected_theta, -1)
                for key, value in expected.items():
                    # Adam's epsilon amplifies last-bit cancellation in the
                    # initially symmetric coupling coordinate.
                    self.assertAlmostEqual(summary["eval_min"][key], value, delta=1e-10)

    def test_training_skips_a_constant_batch_after_an_informative_update(self) -> None:
        class ScriptedRandom:
            def __init__(self, seed: int) -> None:
                self.values = iter([0.1, 0.1, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0])

            def random(self) -> float:
                return next(self.values)

        first = ToyConfig(steps=1, groups=1, group_size=2, seeds=(7,))
        second = ToyConfig(steps=2, groups=1, group_size=2, seeds=(7,))
        with patch.object(toy.random, "Random", ScriptedRandom):
            one, _ = train_toy(first, "masked_kl", 7)
            two, _ = train_toy(second, "masked_kl", 7)
        self.assertEqual(two["skipped_steps"], 1)
        self.assertEqual(two["optimizer_updates"], 1)
        self.assertEqual(two["trained_tokens"], one["trained_tokens"])
        self.assertEqual(two["eval_min"], one["eval_min"])
        self.assertEqual(two["eval_max"], one["eval_max"])

    def test_arms_consume_identical_uniform_draws_for_paired_seeds(self) -> None:
        native_rng = random.Random
        streams: list[list[float]] = []

        class RecordingRandom:
            def __init__(self, seed: int) -> None:
                self.source = native_rng(seed)
                self.draws: list[float] = []
                streams.append(self.draws)

            def random(self) -> float:
                value = self.source.random()
                self.draws.append(value)
                return value

        config = ToyConfig(steps=4, groups=2, group_size=4, seeds=(7, 19))
        with patch.object(toy.random, "Random", RecordingRandom):
            for arm in ARMS:
                train_toy(config, arm, 7)
            train_toy(config, "standard_kl", 19)
        for stream in streams[:4]:
            self.assertEqual(len(stream), 2 * 4 * 2 * 4)
            self.assertEqual(stream, streams[0])
        self.assertNotEqual(streams[0], streams[-1])
        self.assertEqual(train_toy(config, "masked_kl", 7), train_toy(config, "masked_kl", 7))


class ConfigurationTests(unittest.TestCase):
    def test_resource_cap_boundary_is_exact(self) -> None:
        ToyConfig(steps=125, groups=25, group_size=20, seeds=tuple(range(8)))
        with self.assertRaisesRegex(ValueError, "two-million"):
            ToyConfig(steps=126, groups=25, group_size=20, seeds=tuple(range(8)))

    def test_parameter_and_seed_caps_reject_invalid_inputs(self) -> None:
        cases = (
            {"steps": 0}, {"steps": 1001}, {"steps": True}, {"groups": 0}, {"groups": 33},
            {"group_size": 1}, {"group_size": 65}, {"beta": -1}, {"beta": 1.01}, {"beta": True},
            {"beta": math.nan}, {"beta": math.inf}, {"beta": "0.1"}, {"learning_rate": 0},
            {"learning_rate": -1}, {"learning_rate": 1.01}, {"learning_rate": None},
            {"seeds": ()}, {"seeds": (7, 7)}, {"seeds": (True,)}, {"seeds": (-1,)},
            {"seeds": (2**32,)}, {"seeds": tuple(range(9))}, {"seeds": ([],)},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ToyConfig(**kwargs)

    def test_seed_sequence_is_frozen_and_run_seed_is_declared(self) -> None:
        external = [7]
        config = ToyConfig(steps=1, groups=1, group_size=2, seeds=external)  # type: ignore[arg-type]
        external.append(19)
        self.assertEqual(config.seeds, (7,))
        with self.assertRaisesRegex(ValueError, "declared"):
            train_toy(config, "standard_kl", 19)
        with self.assertRaisesRegex(ValueError, "unknown arm"):
            train_toy(config, "absent", 7)


if __name__ == "__main__":
    unittest.main()
