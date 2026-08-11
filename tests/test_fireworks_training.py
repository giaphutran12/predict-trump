import pytest

from predict_trump.budget import BudgetPolicy
from predict_trump.fireworks_training import estimate_sft_cost


def test_sft_cost_estimate_counts_epochs() -> None:
    policy = BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=10,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={"fireworks_sft_upto_16b_usd_per_million_tokens": 0.5},
    )

    assert estimate_sft_cost(2_000_000, 2, policy) == pytest.approx(2)


def test_sft_cost_estimate_uses_larger_model_tier() -> None:
    policy = BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=50,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={"fireworks_sft_16p1_to_80b_usd_per_million_tokens": 3},
    )

    assert estimate_sft_cost(
        2_000_000,
        1,
        policy,
        base_model="accounts/fireworks/models/qwen3p5-27b",
    ) == pytest.approx(6)


def test_sft_cost_estimate_rejects_unknown_model() -> None:
    policy = BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=10,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={},
    )

    with pytest.raises(ValueError, match="no conservative SFT price tier"):
        estimate_sft_cost(
            1_000_000,
            1,
            policy,
            base_model="accounts/fireworks/models/unknown",
        )
