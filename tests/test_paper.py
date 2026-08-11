import pytest

from predict_trump.paper import rolling_phrase_paper_forecasts


def test_builds_paper_forecast_without_order() -> None:
    history = [
        {"phrase_key": "china", "resolved_yes": 1},
        {"phrase_key": "china", "resolved_yes": 0},
    ]
    active = [
        {
            "observed_at": "2026-01-01T00:00:00Z",
            "event_id": "event",
            "market_id": "market",
            "phrase_key": "china",
            "market_yes_probability": 0.4,
        }
    ]

    forecast = rolling_phrase_paper_forecasts(history, active)[0]

    assert forecast["model_yes_probability"] == 0.5
    assert forecast["edge_vs_market"] == pytest.approx(0.1)
    assert forecast["paper_trading_only"] is True
    assert forecast["validated_edge"] is False
    assert forecast["paper_action"] == "observe_only"
    assert forecast["actionable"] is False
    assert forecast["order_placed"] is False
