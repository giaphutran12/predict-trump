from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from .evaluation import score_probabilities


def evaluate_paper_forecasts(
    forecasts: list[dict[str, Any]], resolved_markets: list[dict[str, Any]]
) -> dict[str, Any]:
    if not forecasts:
        raise ValueError("at least one paper forecast is required")
    if any(
        row.get("paper_trading_only") is not True or row.get("order_placed") is not False
        for row in forecasts
    ):
        raise ValueError("every forecast must be paper-only with no order placed")
    resolved_by_id: dict[str, dict[str, Any]] = {}
    for row in resolved_markets:
        market_id = str(row.get("market_id") or "")
        if not market_id:
            continue
        if market_id in resolved_by_id:
            raise ValueError(f"duplicate resolved market id: {market_id}")
        resolved_by_id[market_id] = row

    matched = [
        (forecast, resolved_by_id[str(forecast.get("market_id") or "")])
        for forecast in forecasts
        if str(forecast.get("market_id") or "") in resolved_by_id
    ]
    labels = [int(resolved["resolved_yes"]) for _, resolved in matched]
    model_probabilities = [float(forecast["model_yes_probability"]) for forecast, _ in matched]
    market_probabilities = [float(forecast["market_yes_probability"]) for forecast, _ in matched]
    metrics: dict[str, Any] | None = None
    if matched:
        model_metrics = score_probabilities(labels, model_probabilities)
        market_metrics = score_probabilities(labels, market_probabilities)
        metrics = {
            "model": model_metrics,
            "market_at_forecast": market_metrics,
            "model_minus_market": {
                "brier": round(model_metrics["brier"] - market_metrics["brier"], 6),
                "log_loss": round(model_metrics["log_loss"] - market_metrics["log_loss"], 6),
                "accuracy_at_0_5": round(
                    model_metrics["accuracy_at_0_5"] - market_metrics["accuracy_at_0_5"],
                    6,
                ),
            },
        }
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "paper_trading_only": True,
        "orders_placed": 0,
        "forecasts": len(forecasts),
        "resolved_forecasts": len(matched),
        "resolution_coverage": round(len(matched) / len(forecasts), 6),
        "metrics": metrics,
    }
