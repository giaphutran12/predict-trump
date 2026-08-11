from predict_trump.prices import calculate_opening_vwap


def test_opening_vwap_converts_no_prices_to_yes_probability() -> None:
    trades = [
        {
            "conditionId": "condition-1",
            "outcome": "Yes",
            "outcomeIndex": 0,
            "price": 0.6,
            "size": 10,
            "timestamp": 1_000,
        },
        {
            "conditionId": "condition-1",
            "outcome": "No",
            "outcomeIndex": 1,
            "price": 0.2,
            "size": 10,
            "timestamp": 2_000,
        },
        {
            "conditionId": "condition-1",
            "outcome": "Yes",
            "outcomeIndex": 0,
            "price": 0.1,
            "size": 100,
            "timestamp": 100_000,
        },
    ]

    result = calculate_opening_vwap(trades, window_hours=6)

    assert result["condition-1"]["opening_yes_probability"] == 0.7
    assert result["condition-1"]["opening_trade_count"] == 2
