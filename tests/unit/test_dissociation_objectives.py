from __future__ import annotations

import math
from dataclasses import asdict

import pytest

from datagoblin.training_gym.dissociation.objectives import ARMS, compute_advantages


def _batch(arm="standard_kl", beta=0.2):
    # Mixed group's d values 0, 2, 4 have token mean 2. The constant
    # group's values 8, 10 move the full-batch mean to 24/5 = 4.8.
    return compute_advantages(
        [0, 1, 1, 1],
        ["mixed", "mixed", "constant", "constant"],
        [[-12, -10], [-8], [-4], [-2]],
        [[-12, -12], [-12], [-12], [-12]],
        arm=arm,
        beta=beta,
    )


def test_mask_filters_before_token_centering_and_preserves_alignment():
    result = _batch("masked_kl")
    assert result.mean_log_ratio == pytest.approx(2.0)
    assert result.reward_advantages == (-0.5, 0.5, 0.0, 0.0)
    assert result.kl_terms[0] == pytest.approx((0.4, 0.0))
    assert result.kl_terms[1] == pytest.approx((-0.4,))
    assert result.advantages[0] == pytest.approx((-0.1, -0.5))
    assert result.advantages[1] == pytest.approx((0.1,))
    assert result.advantages[2:] == ((0.0,), (0.0,))
    assert result.informative == result.retained == (True, True, False, False)
    assert (result.n_groups, result.n_informative_groups, result.n_retained_groups) == (2, 1, 1)
    assert (result.valid_tokens, result.informative_tokens, result.retained_tokens) == (5, 3, 3)
    assert result.skip_optimizer_step is False


def test_standard_retains_constant_group_kl_and_uses_all_response_tokens():
    result = _batch()
    assert result.mean_log_ratio == pytest.approx(4.8)
    assert result.kl_terms[0] == pytest.approx((0.96, 0.56))
    assert result.kl_terms[1] == pytest.approx((0.16,))
    assert result.kl_terms[2] == pytest.approx((-0.64,))
    assert result.kl_terms[3] == pytest.approx((-1.04,))
    assert result.retained == (True,) * 4
    assert result.retained_tokens == 5
    assert math.fsum(value for row in result.kl_terms for value in row) == pytest.approx(0.0, abs=1e-15)


def test_no_kl_keeps_unnormalized_group_centered_reward_only():
    result = _batch("no_kl")
    assert result.advantages == ((-0.5, -0.5), (0.5,), (0.0,), (0.0,))
    assert result.kl_terms == ((0.0, 0.0), (0.0,), (0.0,), (0.0,))
    assert result.effective_beta == 0.0
    assert result.mean_log_ratio is None
    assert result.skip_optimizer_step is False


def test_matched_budget_controls_nominal_exposure_and_keeps_placement():
    result = _batch("matched_budget_kl")
    masked = _batch("masked_kl")
    assert result.effective_beta == pytest.approx(0.12)
    assert result.mean_log_ratio == pytest.approx(4.8)
    assert result.kl_terms[2] == pytest.approx((-0.384,))
    assert result.effective_beta * result.retained_tokens == pytest.approx(
        masked.effective_beta * masked.retained_tokens
    )
    # Nominal budget matching still changes the gradient coefficients.
    assert result.kl_terms[0] == pytest.approx((0.576, 0.336))


@pytest.mark.parametrize("reward", [0.0, 1.0, -0.1])
def test_constant_raw_reward_groups_are_removed_at_every_reward_value(reward):
    result = compute_advantages([reward, reward], [0, 0], [[-1], [-2]], [[-2], [-2]], arm="masked_kl")
    assert result.skip_optimizer_step is True
    assert result.advantages == ((0.0,), (0.0,))
    assert result.mean_log_ratio is None
    assert result.retained_tokens == result.n_retained_groups == 0
    assert result.informative == (False, False)


def test_equal_reward_baseline_can_have_kl_signal():
    result = compute_advantages([1, 1], [0, 0], [[-1], [-3]], [[-3], [-3]], beta=0.1)
    assert result.advantages[0] == pytest.approx((-0.1,))
    assert result.advantages[1] == pytest.approx((0.1,))
    assert result.skip_optimizer_step is False


def test_constant_nonbinary_reward_has_exact_zero_advantage_after_centering():
    result = compute_advantages([0.1] * 11, [0] * 11, [[-1]] * 11, [[-1]] * 11, arm="no_kl")
    assert result.reward_advantages == (0.0,) * 11
    assert result.advantages == ((0.0,),) * 11


@pytest.mark.parametrize("arm", ["no_kl", "standard_kl", "matched_budget_kl"])
def test_zero_coefficients_do_not_assert_an_optimizer_skip(arm):
    result = compute_advantages([1, 1], [0, 0], [[-2], [-2]], [[-2], [-2]], arm=arm)
    assert result.advantages == ((0.0,), (0.0,))
    assert result.skip_optimizer_step is False


def test_response_mask_excludes_padding_and_prompt_sentinels_from_centering():
    result = compute_advantages(
        [0, 1], [0, 0],
        [[float("nan"), -3, -1], [-2, float("inf")]],
        [[float("inf"), -3, -3], [-3, float("nan")]],
        response_masks=[[0, 1, 1], [1, 0]], beta=0.5,
    )
    assert result.mean_log_ratio == pytest.approx(1.0)
    assert result.advantages == ((0.0, 0.0, -1.0), (0.5, 0.0))
    assert result.valid_tokens == 3


def test_group_mask_uses_exact_raw_equality_without_a_tolerance():
    result = compute_advantages([0, 1e-20], [0, 0], [[-1], [-1]], [[-1], [-1]], arm="masked_kl")
    assert result.informative == (True, True)
    assert result.reward_advantages == (-5e-21, 5e-21)
    assert result.skip_optimizer_step is False


@pytest.mark.parametrize("arm", ARMS)
def test_empty_batch_is_an_explicit_no_step(arm):
    result = compute_advantages([], [], [], [], arm=arm)
    assert result.skip_optimizer_step is True
    assert result.advantages == result.kl_terms == ()
    assert result.valid_tokens == result.retained_tokens == result.n_groups == 0
    assert result.mean_log_ratio is None


def test_reordering_groups_preserves_corresponding_coefficients():
    original = _batch("masked_kl")
    result = compute_advantages(
        [1, 1, 1, 0], ["constant", "constant", "mixed", "mixed"],
        [[-2], [-4], [-8], [-12, -10]], [[-12], [-12], [-12], [-12, -12]],
        arm="masked_kl", beta=0.2,
    )
    assert result.advantages == original.advantages[::-1]
    assert result.mean_log_ratio == original.mean_log_ratio


def test_reward_affine_scaling_is_not_standardized():
    result = compute_advantages([2, 6], [0, 0], [[-1], [-1]], [[-1], [-1]], arm="no_kl")
    assert result.advantages == ((-2.0,), (2.0,))


def test_result_serializes_without_an_optimizer_or_tensor_dependency():
    result = asdict(_batch("masked_kl"))
    assert result["n_retained_groups"] == 1
    assert result["skip_optimizer_step"] is False


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"rewards": [0]}, "same number"),
        ({"group_ids": [0, 1]}, "at least two"),
        ({"group_ids": [None, None]}, "group_ids"),
        ({"group_ids": [True, True]}, "group_ids"),
        ({"group_ids": ["", ""]}, "group_ids"),
        ({"rewards": [0, float("nan")]}, "rewards"),
        ({"policy_logps": [[float("inf")], [-1]]}, "policy log"),
        ({"reference_logps": [[float("nan")], [-1]]}, "reference log"),
        ({"reference_logps": [[-1, -1], [-1]]}, "equal lengths"),
        ({"response_masks": [[1]]}, "one row"),
        ({"response_masks": [[1, 0], [1]]}, "mask length"),
        ({"response_masks": [[0], [1]]}, "valid response"),
        ({"response_masks": [[2], [1]]}, "booleans"),
        ({"beta": -1}, "nonnegative"),
        ({"beta": float("inf")}, "beta"),
        ({"arm": "unknown"}, "arm must"),
    ],
)
def test_malformed_batches_are_rejected(kwargs, match):
    inputs = dict(rewards=[0, 1], group_ids=[0, 0], policy_logps=[[-1], [-1]], reference_logps=[[-1], [-1]])
    with pytest.raises(ValueError, match=match):
        compute_advantages(**(inputs | kwargs))
