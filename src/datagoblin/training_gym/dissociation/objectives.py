"""Finite-batch reference coefficients for the DG-DR-01 post-training gym.

The sampled-log-ratio term follows the public full-weight recipe in
ChrisG777/dissociated-reasoning at df6e2882c64fd718226f9f05d4629c81945f1ac7.
It is a detached coefficient in a score-function loss, ``-sum(A_t * logp_t)``.
This module implements the default discount=0, one-update-per-batch case.
The caller owns differentiation and must skip its optimizer AND scheduler
when ``skip_optimizer_step`` is true, including any momentum or weight decay.

The ``matched_budget_kl`` arm matches nominal coefficient exposure across
valid tokens. Its realized KL and gradient norm require separate measurement.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

ARMS = ("no_kl", "standard_kl", "masked_kl", "matched_budget_kl")


@dataclass(frozen=True)
class AdvantageBatch:
    """Immutable coefficients aligned with the original rollout/token order."""

    arm: str
    advantages: tuple[tuple[float, ...], ...]
    reward_advantages: tuple[float, ...]
    kl_terms: tuple[tuple[float, ...], ...]
    informative: tuple[bool, ...]
    retained: tuple[bool, ...]
    n_groups: int
    n_informative_groups: int
    n_retained_groups: int
    valid_tokens: int
    informative_tokens: int
    retained_tokens: int
    mean_log_ratio: float | None
    effective_beta: float
    skip_optimizer_step: bool


def _finite(value: float, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite numeric values") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite numeric values")
    return number


def _mean(values: Sequence[float]) -> float:
    if all(value == values[0] for value in values):
        return values[0]
    # Divide first to avoid overflowing the sum of individually finite values.
    return math.fsum(value / len(values) for value in values)


def compute_advantages(
    rewards: Sequence[float],
    group_ids: Sequence[str | int],
    policy_logps: Sequence[Sequence[float]],
    reference_logps: Sequence[Sequence[float]],
    *,
    response_masks: Sequence[Sequence[bool | int]] | None = None,
    arm: str = "standard_kl",
    beta: float = 0.01,
) -> AdvantageBatch:
    """Build detached score-function coefficients on ragged response rows.

    ``group_ids`` identifies the prompt shared by at least two rollouts.
    Equality of raw rewards determines whether a group is informative; no
    tolerance, standard-deviation scaling, or length normalization is applied.
    False mask entries cover prompt/padding positions and receive exact zeros.
    Their log probabilities may contain nonfinite sentinels. Each rollout must
    contain at least one valid response token. An empty batch is accepted.

    ``masked_kl`` selects informative groups before computing the token-weighted
    mean log ratio. Other arms retain the full batch. ``matched_budget_kl`` uses
    beta times the fraction of valid tokens belonging to informative groups.
    A nonempty all-constant baseline batch has ``skip_optimizer_step=False``;
    its optimizer can move parameters even when its coefficients are zero.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    beta = _finite(beta, "beta")
    if beta < 0:
        raise ValueError("beta must be nonnegative")
    count = len(rewards)
    if any(len(rows) != count for rows in (group_ids, policy_logps, reference_logps)):
        raise ValueError("all inputs must have the same number of rollouts")
    if response_masks is not None and len(response_masks) != count:
        raise ValueError("response_masks must have one row per rollout")

    groups: dict[str | int, list[int]] = defaultdict(list)
    reward_values = tuple(_finite(value, "rewards") for value in rewards)
    diffs: list[tuple[float, ...]] = []
    masks: list[tuple[bool, ...]] = []
    for index, group in enumerate(group_ids):
        if isinstance(group, bool) or not isinstance(group, (str, int)) or group == "":
            raise ValueError("group_ids must contain nonempty strings or integers")
        groups[group].append(index)
        policy, reference = policy_logps[index], reference_logps[index]
        if len(policy) != len(reference):
            raise ValueError("policy and reference token rows must have equal lengths")
        raw_mask = [True] * len(policy) if response_masks is None else response_masks[index]
        if len(raw_mask) != len(policy):
            raise ValueError("response mask length must match the token row")
        if any(value not in (False, True) for value in raw_mask):
            raise ValueError("response mask entries must be booleans or 0/1")
        mask = tuple(bool(value) for value in raw_mask)
        if not any(mask):
            raise ValueError("each rollout needs a valid response token")
        delta = tuple(
            _finite(_finite(p, "policy log probabilities") - _finite(q, "reference log probabilities"), "log ratios")
            if valid else 0.0
            for p, q, valid in zip(policy, reference, mask, strict=True)
        )
        masks.append(mask)
        diffs.append(delta)
    if any(len(indices) < 2 for indices in groups.values()):
        raise ValueError("each group needs at least two rollouts")

    informative_groups = {
        group for group, indices in groups.items()
        if any(reward_values[index] != reward_values[indices[0]] for index in indices)
    }
    informative = tuple(group in informative_groups for group in group_ids)
    retained = tuple(active or arm != "masked_kl" for active in informative)
    reward_means = {
        group: _mean([reward_values[index] for index in indices])
        for group, indices in groups.items()
    }
    reward_advantages = tuple(
        _finite(reward - reward_means[group], "reward advantages")
        for reward, group in zip(reward_values, group_ids, strict=True)
    )
    valid_tokens = sum(sum(mask) for mask in masks)
    informative_tokens = sum(sum(mask) for mask, active in zip(masks, informative, strict=True) if active)
    selected_diffs = [
        delta for row, mask, keep in zip(diffs, masks, retained, strict=True) if keep
        for delta, valid in zip(row, mask, strict=True) if valid
    ]
    effective_beta = beta
    if arm == "no_kl":
        effective_beta = 0.0
    elif arm == "matched_budget_kl":
        effective_beta *= informative_tokens / valid_tokens if valid_tokens else 0.0
    mean_log_ratio = _mean(selected_diffs) if selected_diffs and effective_beta else None
    kl_terms = tuple(
        tuple(
            _finite(effective_beta * (mean_log_ratio - delta), "KL coefficients")
            if keep and valid and mean_log_ratio is not None else 0.0
            for delta, valid in zip(row, mask, strict=True)
        )
        for row, mask, keep in zip(diffs, masks, retained, strict=True)
    )
    advantages = tuple(
        tuple(
            _finite(reward + term, "combined advantages") if keep and valid else 0.0
            for term, valid in zip(row, mask, strict=True)
        )
        for reward, row, mask, keep in zip(reward_advantages, kl_terms, masks, retained, strict=True)
    )
    return AdvantageBatch(
        arm=arm,
        advantages=advantages,
        reward_advantages=reward_advantages,
        kl_terms=kl_terms,
        informative=informative,
        retained=retained,
        n_groups=len(groups),
        n_informative_groups=len(informative_groups),
        n_retained_groups=len(groups) if arm != "masked_kl" else len(informative_groups),
        valid_tokens=valid_tokens,
        informative_tokens=informative_tokens,
        retained_tokens=len(selected_diffs),
        mean_log_ratio=mean_log_ratio,
        effective_beta=effective_beta,
        skip_optimizer_step=not any(retained),
    )
