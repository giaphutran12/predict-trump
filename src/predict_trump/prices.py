from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx

DATA_API_TRADES_URL = "https://data-api.polymarket.com/trades"


def _yes_probability(trade: dict[str, Any]) -> float | None:
    try:
        price = float(trade["price"])
    except (KeyError, TypeError, ValueError):
        return None
    outcome = str(trade.get("outcome") or "").strip().casefold()
    outcome_index = trade.get("outcomeIndex")
    if outcome == "yes" or outcome_index == 0:
        return price
    if outcome == "no" or outcome_index == 1:
        return 1 - price
    return None


def calculate_opening_vwap(
    trades: list[dict[str, Any]], *, window_hours: float = 6.0
) -> dict[str, dict[str, Any]]:
    """Calculate Yes-probability VWAP for each condition's first trading window."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        condition_id = str(trade.get("conditionId") or "")
        if condition_id:
            grouped[condition_id].append(trade)

    result: dict[str, dict[str, Any]] = {}
    window_seconds = int(window_hours * 3600)
    for condition_id, condition_trades in grouped.items():
        usable: list[tuple[int, float, float]] = []
        for trade in condition_trades:
            probability = _yes_probability(trade)
            try:
                timestamp = int(trade["timestamp"])
                size = float(trade["size"])
            except (KeyError, TypeError, ValueError):
                continue
            if probability is None or size <= 0 or not 0 <= probability <= 1:
                continue
            usable.append((timestamp, probability, size))
        if not usable:
            continue

        opened_at = min(timestamp for timestamp, _, _ in usable)
        opening_trades = [
            item for item in usable if item[0] <= opened_at + window_seconds
        ]
        total_size = sum(size for _, _, size in opening_trades)
        if total_size <= 0:
            continue
        probability = sum(price * size for _, price, size in opening_trades) / total_size
        result[condition_id] = {
            "opening_yes_probability": round(probability, 8),
            "opening_trade_count": len(opening_trades),
            "opening_window_hours": window_hours,
            "first_trade_timestamp": opened_at,
        }
    return result


def _fetch_event_trades(event_id: str, limit: int, attempts: int = 3) -> list[dict[str, Any]]:
    for attempt in range(attempts):
        try:
            response = httpx.get(
                DATA_API_TRADES_URL,
                params={"eventId": event_id, "limit": limit, "takerOnly": "true"},
                timeout=60,
                headers={"User-Agent": "predict-trump-research/0.1"},
            )
            if response.status_code == 429 or response.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"retryable status {response.status_code}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise TypeError("Polymarket Data API returned a non-list trades payload")
            return [item for item in payload if isinstance(item, dict)]
        except (httpx.HTTPError, ValueError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"failed to fetch trades for event {event_id}") from error
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def enrich_opening_prices(
    rows: list[dict[str, Any]],
    *,
    event_ids: set[str],
    window_hours: float = 6.0,
    max_workers: int = 8,
    trade_limit: int = 10_000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prices_by_condition: dict[str, dict[str, Any]] = {}
    truncated_events: set[str] = set()
    failed_events: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_fetch_event_trades, event_id, trade_limit): event_id
            for event_id in sorted(event_ids)
        }
        for future in as_completed(futures):
            event_id = futures[future]
            try:
                trades = future.result()
            except RuntimeError as error:
                failed_events[event_id] = str(error)
                continue
            # Results are newest-first. A capped response may omit the true opening window.
            if len(trades) >= trade_limit:
                truncated_events.add(event_id)
                continue
            prices_by_condition.update(
                calculate_opening_vwap(trades, window_hours=window_hours)
            )

    enriched: list[dict[str, Any]] = []
    matched = 0
    for row in rows:
        item = dict(row)
        condition_id = str(item.get("condition_id") or "")
        event_id = str(item.get("event_id") or "")
        price = prices_by_condition.get(condition_id) if event_id in event_ids else None
        if price:
            item.update(price)
            matched += 1
        enriched.append(item)

    receipt = {
        "requested_events": len(event_ids),
        "truncated_events": len(truncated_events),
        "failed_events": failed_events,
        "matched_markets": matched,
        "opening_window_hours": window_hours,
        "trade_limit_per_event": trade_limit,
    }
    return enriched, receipt
