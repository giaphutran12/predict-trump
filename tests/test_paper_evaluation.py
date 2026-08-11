import pytest

from predict_trump.paper_evaluation import evaluate_paper_forecasts


def test_scores_resolved_paper_forecasts_against_market() -> None:
    forecasts = [
        {
            "market_id": "one",
            "model_yes_probability": 0.8,
            "market_yes_probability": 0.6,
            "paper_trading_only": True,
            "order_placed": False,
        },
        {
            "market_id": "pending",
            "model_yes_probability": 0.2,
            "market_yes_probability": 0.3,
            "paper_trading_only": True,
            "order_placed": False,
        },
    ]
    report = evaluate_paper_forecasts(
        forecasts,
        [{"market_id": "one", "resolved_yes": 1}],
    )

    assert report["resolved_forecasts"] == 1
    assert report["resolution_coverage"] == 0.5
    assert report["metrics"]["model"]["brier"] == pytest.approx(0.04)
    assert report["metrics"]["market_at_forecast"]["brier"] == pytest.approx(0.16)
    assert report["orders_placed"] == 0


def test_rejects_any_non_paper_forecast() -> None:
    with pytest.raises(ValueError, match="paper-only"):
        evaluate_paper_forecasts(
            [
                {
                    "market_id": "one",
                    "model_yes_probability": 0.5,
                    "market_yes_probability": 0.5,
                    "paper_trading_only": False,
                    "order_placed": False,
                }
            ],
            [],
        )
