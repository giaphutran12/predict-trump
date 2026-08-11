from __future__ import annotations

from typing import Any


def context_sensitivity_report(
    variants: dict[str, list[dict[str, Any]]], *, max_stable_range: float = 0.2
) -> dict[str, Any]:
    if len(variants) < 2:
        raise ValueError("at least two context variants are required")
    if not 0 <= max_stable_range <= 1:
        raise ValueError("max_stable_range must be between 0 and 1")
    by_variant = {
        name: {str(row["market_id"]): row for row in rows}
        for name, rows in variants.items()
    }
    shared_ids = set.intersection(*(set(rows) for rows in by_variant.values()))
    markets: list[dict[str, Any]] = []
    for market_id in sorted(shared_ids):
        rates = {
            name: float(rows[market_id]["next_utterance_mention_rate"])
            for name, rows in by_variant.items()
        }
        spread = max(rates.values()) - min(rates.values())
        first = next(iter(by_variant.values()))[market_id]
        markets.append(
            {
                "market_id": market_id,
                "market_question": first.get("market_question"),
                "variant_rates": rates,
                "minimum_rate": min(rates.values()),
                "maximum_rate": max(rates.values()),
                "context_range": spread,
                "stable_under_context_ablation": spread <= max_stable_range,
                "actionable": False,
                "forecast_horizon": "next_public_utterance_only",
            }
        )
    return {
        "context_variants": sorted(variants),
        "shared_markets": len(markets),
        "max_stable_range": max_stable_range,
        "unstable_markets": sum(
            not row["stable_under_context_ablation"] for row in markets
        ),
        "actionable": False,
        "markets": markets,
    }
