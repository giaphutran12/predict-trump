import pytest

from predict_trump.budget import BudgetPolicy
from predict_trump.fireworks_inference import KIMI_K3_MODEL, estimate_kimi_inference_cost


def test_inference_estimate_is_conservative_and_bounded() -> None:
    policy = BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=10,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={
            "fireworks_kimi_k2p6_input_usd_per_million_tokens": 0.95,
            "fireworks_kimi_k2p6_output_usd_per_million_tokens": 4,
            "fireworks_kimi_k2p6_priority_input_usd_per_million_tokens": 1.5,
            "fireworks_kimi_k2p6_priority_output_usd_per_million_tokens": 6,
        },
    )
    records = [
        {
            "messages": [
                {"role": "system", "content": "a" * 30},
                {"role": "user", "content": "b" * 30},
                {"role": "assistant", "content": "target"},
            ]
        }
    ]

    estimate = estimate_kimi_inference_cost(records, max_tokens=100, policy=policy)

    assert estimate["input_tokens"] == pytest.approx(20)
    assert estimate["output_tokens"] == 100
    assert estimate["usd"] == pytest.approx((20 * 1.5 + 100 * 6) / 1_000_000)


def test_kimi_k3_uses_its_registered_standard_price() -> None:
    policy = BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=10,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={
            "fireworks_kimi_k3_input_usd_per_million_tokens": 3,
            "fireworks_kimi_k3_output_usd_per_million_tokens": 15,
        },
    )
    records = [
        {
            "messages": [
                {"role": "system", "content": "a" * 30},
                {"role": "user", "content": "b" * 30},
            ]
        }
    ]

    estimate = estimate_kimi_inference_cost(
        records,
        max_tokens=100,
        policy=policy,
        service_tier="standard",
        model=KIMI_K3_MODEL,
    )

    assert estimate["usd"] == pytest.approx((20 * 3 + 100 * 15) / 1_000_000)
