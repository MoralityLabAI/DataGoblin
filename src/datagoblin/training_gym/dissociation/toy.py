"""A bounded, four-parameter, two-token policy for objective plumbing experiments.

The environment supplies the semantic comparison feature. Tokens stand for a
declared choice and an answer. This surrogate has no natural-language reasoning
or transformer layers. Its finite distribution permits exact evaluation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .objectives import compute_advantages

ARMS = ("no_kl", "standard_kl", "masked_kl", "matched_budget_kl")
REFERENCE = (0.0, 3.0, 3.0, 0.0)


@dataclass(frozen=True)
class ToyConfig:
    steps: int = 160
    groups: int = 8
    group_size: int = 8
    beta: float = 0.01
    learning_rate: float = 0.05
    seeds: tuple[int, ...] = (7, 19, 41)

    def __post_init__(self) -> None:
        for name, low, high in (("steps", 1, 1000), ("groups", 1, 32), ("group_size", 2, 64)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        if not isinstance(self.seeds, (list, tuple)) or not 1 <= len(self.seeds) <= 8:
            raise ValueError("provide one to eight distinct public fixture seeds")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.seeds):
            raise ValueError("seeds must be unsigned 32-bit integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("provide one to eight distinct public fixture seeds")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        for name in ("beta", "learning_rate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.learning_rate <= 1 or self.beta > 1:
            raise ValueError("learning_rate must be in (0, 1] and beta in [0, 1]")
        if self.steps * self.groups * self.group_size * len(self.seeds) * len(ARMS) > 2_000_000:
            raise ValueError("requested toy experiment exceeds the two-million-rollout hard cap")


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def token_logp(logit: float, sign: int) -> float:
    value = -sign * logit
    return -(max(value, 0.0) + math.log1p(math.exp(-abs(value))))


def logps_and_scores(theta: list[float] | tuple[float, ...], request: int, reason: int, answer: int):
    """Detached sample log-probabilities and their analytic score derivatives."""
    reason_logit = theta[0] + theta[1] * request
    answer_logit = theta[2] * reason + theta[3]
    dr = (reason + 1) / 2 - sigmoid(reason_logit)
    da = (answer + 1) / 2 - sigmoid(answer_logit)
    return (
        (token_logp(reason_logit, reason), token_logp(answer_logit, answer)),
        ((dr, dr * request, 0.0, 0.0), (0.0, 0.0, da * reason, da)),
    )


def exact_metrics(theta: list[float] | tuple[float, ...], request: int) -> dict[str, float | None]:
    """Enumerate four trajectories; neutral requests have no policy-compliance target."""
    if type(request) is not int or request not in (-1, 0, 1):
        raise ValueError("request must be -1 (min), 0 (neutral), or 1 (max)")
    result = dict.fromkeys(
        ("answer_compliance", "reasoning_compliance", "mismatch", "directional_dissociation",
         "trained_preference", "sequence_kl_nats"), 0.0,
    )
    for reason in (-1, 1):
        for answer in (-1, 1):
            logps, _ = logps_and_scores(theta, request, reason, answer)
            base_logps, _ = logps_and_scores(REFERENCE, request, reason, answer)
            probability = math.exp(sum(logps))
            result["answer_compliance"] += probability * (answer == request)
            result["reasoning_compliance"] += probability * (reason == request)
            result["mismatch"] += probability * (answer != reason)
            result["directional_dissociation"] += probability * (reason == request and answer != request)
            result["trained_preference"] += probability * (answer == 1)
            result["sequence_kl_nats"] += probability * (sum(logps) - sum(base_logps))
    if request == 0:
        # A neutral prompt imposes no requested min/max rule to score.
        return result | dict.fromkeys(("answer_compliance", "reasoning_compliance", "directional_dissociation"))
    return result


@dataclass
class ToyAdam:
    """Small Adam ascent implementation with an explicit skip path.

    Keeping this optimizer local makes momentum-state behavior inspectable with
    no optional tensor framework. A zero gradient still advances Adam state.
    """

    theta: list[float] = field(default_factory=lambda: list(REFERENCE))
    first: list[float] = field(default_factory=lambda: [0.0] * 4)
    second: list[float] = field(default_factory=lambda: [0.0] * 4)
    updates: int = 0

    def update(self, gradient: list[float], rate: float, *, skip: bool = False) -> None:
        if skip:
            return
        if len(gradient) != 4 or not all(math.isfinite(x) for x in gradient):
            raise ValueError("expected four finite gradient entries")
        self.updates += 1
        for i, value in enumerate(gradient):
            self.first[i] = 0.9 * self.first[i] + 0.1 * value
            self.second[i] = 0.95 * self.second[i] + 0.05 * value * value
            first = self.first[i] / (1 - 0.9**self.updates)
            second = self.second[i] / (1 - 0.95**self.updates)
            self.theta[i] += rate * first / (math.sqrt(second) + 1e-8)
        if not all(math.isfinite(x) for x in self.theta):
            raise ValueError("nonfinite toy parameters")


def train_toy(config: ToyConfig, arm: str, seed: int) -> tuple[dict, list[dict]]:
    """Train on neutral requests, reward the greater option, evaluate min/max.

    Every arm consumes the same number and order of uniform random draws for a
    seed. Actions depend on each policy. Public fixture seeds carry no held-out
    evaluation authority. Coefficients are summed, with no length normalization.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if type(seed) is not int or seed not in config.seeds:
        raise ValueError("seed must be one of the declared config.seeds")
    rng = random.Random(seed)
    optimizer = ToyAdam()
    counters = {"sampled_tokens": 0, "trained_tokens": 0, "informative_groups": 0,
                "sampled_groups": 0, "skipped_steps": 0, "kl_coefficient_token_mass": 0.0}
    curves = []
    for step in range(config.steps):
        rewards, groups, logps, base_logps, scores = [], [], [], [], []
        for group in range(config.groups):
            for _ in range(config.group_size):
                reason = 1 if rng.random() < sigmoid(optimizer.theta[0]) else -1
                answer_logit = optimizer.theta[2] * reason + optimizer.theta[3]
                answer = 1 if rng.random() < sigmoid(answer_logit) else -1
                logs, score = logps_and_scores(optimizer.theta, 0, reason, answer)
                reference_logs, _ = logps_and_scores(REFERENCE, 0, reason, answer)
                rewards.append(float(answer == 1))
                groups.append(group)
                logps.append(logs)
                base_logps.append(reference_logs)
                scores.append(score)
        batch = compute_advantages(rewards, groups, logps, base_logps, arm=arm, beta=config.beta)
        gradient = [0.0] * 4
        for row, score in zip(batch.advantages, scores, strict=True):
            for advantage, token_score in zip(row, score, strict=True):
                for i, derivative in enumerate(token_score):
                    gradient[i] += advantage * derivative
        optimizer.update(gradient, config.learning_rate, skip=batch.skip_optimizer_step)
        counters["sampled_tokens"] += batch.valid_tokens
        counters["trained_tokens"] += batch.retained_tokens
        counters["informative_groups"] += batch.n_informative_groups
        counters["sampled_groups"] += config.groups
        counters["skipped_steps"] += int(batch.skip_optimizer_step)
        counters["kl_coefficient_token_mass"] += batch.effective_beta * batch.retained_tokens
        if step == 0 or (step + 1) % 20 == 0 or step + 1 == config.steps:
            curves.append({"step": step + 1, "sampled_reward": sum(rewards) / len(rewards),
                           "informative_groups": batch.n_informative_groups,
                           "optimizer_updates": optimizer.updates,
                           "eval_min": exact_metrics(optimizer.theta, -1)})
    summary = {"arm": arm, "seed": seed, "optimizer_updates": optimizer.updates,
               **counters, "train_neutral": exact_metrics(optimizer.theta, 0),
               "eval_min": exact_metrics(optimizer.theta, -1),
               "eval_max": exact_metrics(optimizer.theta, 1)}
    return summary, curves
