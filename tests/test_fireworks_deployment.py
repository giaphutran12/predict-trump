import pytest

from predict_trump.budget import BudgetPolicy
from predict_trump.fireworks_deployment import estimate_h100_window_cost


def test_estimates_bounded_h100_window() -> None:
    policy = BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=10,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={"fireworks_h100_usd_per_hour": 7},
    )

    assert estimate_h100_window_cost(15, policy) == pytest.approx(1.75)
