from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any


def rolling_phrase_paper_forecasts(
    resolved_markets: list[dict[str, Any]],
    active_markets: list[dict[str, Any]],
    *,
    prior_strength: float = 6,
) -> list[dict[str, Any]]:
    if not resolved_markets or prior_strength <= 0:
        raise ValueError("resolved history and a positive prior strength are required")
    labels = [int(row["resolved_yes"]) for row in resolved_markets]
    base_rate = sum(labels) / len(labels)
    history: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in resolved_markets:
        phrase = str(row.get("phrase_key") or "")
        if phrase:
            history[phrase][0] += int(row["resolved_yes"])
            history[phrase][1] += 1
    generated_at = datetime.now(UTC).isoformat()
    forecasts: list[dict[str, Any]] = []
    for market in active_markets:
        phrase = str(market.get("phrase_key") or "")
        yes_count, total = history.get(phrase, [0, 0])
        probability = (yes_count + prior_strength * base_rate) / (total + prior_strength)
        market_probability = float(market["market_yes_probability"])
        forecasts.append(
            {
                "generated_at": generated_at,
                "observed_at": market.get("observed_at"),
                "event_id": market.get("event_id"),
                "event_title": market.get("event_title"),
                "event_ends_at": market.get("event_ends_at"),
                "market_id": market.get("market_id"),
                "market_question": market.get("market_question"),
                "phrase_key": phrase,
                "historical_examples": total,
                "historical_yes": yes_count,
                "forecast_method": "rolling_phrase_history",
                "model_yes_probability": probability,
                "market_yes_probability": market_probability,
                "edge_vs_market": probability - market_probability,
                "validated_edge": False,
                "paper_action": "observe_only",
                "actionable": False,
                "paper_trading_only": True,
                "order_placed": False,
            }
        )
    return forecasts
