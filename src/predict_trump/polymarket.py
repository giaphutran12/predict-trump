from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import httpx

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
SEARCH_PATH = "/public-search"

_QUOTED_PHRASE = re.compile(r'["“]([^"”]+)["”]')
_COUNT_THRESHOLD = re.compile(r"(?P<count>\d+)\+\s*times", re.IGNORECASE)
_TARGET_PREFIX = re.compile(r"^will\s+(?:donald\s+)?trump\s+say\b", re.IGNORECASE)


def _as_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip().replace(" ", "T", 1)
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def search_events(
    query: str,
    *,
    max_pages: int = 20,
    limit_per_type: int = 50,
    timeout_seconds: float = 30.0,
    pause_seconds: float = 0.05,
) -> list[dict[str, Any]]:
    """Fetch and deduplicate public Polymarket events returned by search."""
    if max_pages < 1:
        raise ValueError("max_pages must be at least 1")

    events_by_id: dict[str, dict[str, Any]] = {}
    with httpx.Client(
        base_url=GAMMA_BASE_URL,
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "predict-trump-research/0.1"},
    ) as client:
        for page in range(1, max_pages + 1):
            response = client.get(
                SEARCH_PATH,
                params={
                    "q": query,
                    "keep_closed_markets": 1,
                    "limit_per_type": limit_per_type,
                    "page": page,
                    "search_profiles": "false",
                },
            )
            response.raise_for_status()
            payload = response.json()
            page_events = payload.get("events") or []
            if not isinstance(page_events, list):
                raise TypeError("Polymarket search returned a non-list events field")

            for event in page_events:
                if isinstance(event, dict) and event.get("id") is not None:
                    events_by_id[str(event["id"])] = event

            pagination = payload.get("pagination") or {}
            if not page_events or not pagination.get("hasMore"):
                break
            if pause_seconds:
                time.sleep(pause_seconds)

    return sorted(
        events_by_id.values(),
        key=lambda event: (
            str(event.get("endDate") or ""),
            str(event.get("id") or ""),
        ),
    )


def _resolution(outcomes: list[Any], prices: list[Any]) -> int | None:
    if len(outcomes) != 2 or len(prices) != 2:
        return None
    normalized_outcomes = [str(outcome).strip().lower() for outcome in outcomes]
    if normalized_outcomes != ["yes", "no"]:
        return None
    yes_price = _as_float(prices[0])
    no_price = _as_float(prices[1])
    if yes_price is None or no_price is None:
        return None
    if yes_price >= 0.99 and no_price <= 0.01:
        return 1
    if yes_price <= 0.01 and no_price >= 0.99:
        return 0
    return None


def normalize_market(event: dict[str, Any], market: dict[str, Any]) -> dict[str, Any] | None:
    question = str(market.get("question") or "").strip()
    if not _TARGET_PREFIX.search(question):
        return None

    outcomes = _as_json_list(market.get("outcomes"))
    outcome_prices = _as_json_list(market.get("outcomePrices"))
    resolved_yes = _resolution(outcomes, outcome_prices)
    if resolved_yes is None or not bool(market.get("closed")):
        return None

    event_id = str(event.get("id") or "").strip()
    market_id = str(market.get("id") or "").strip()
    if not event_id or not market_id:
        return None

    token_ids = [str(token) for token in _as_json_list(market.get("clobTokenIds"))]
    quoted_phrases = [phrase.strip() for phrase in _QUOTED_PHRASE.findall(question)]
    phrase_key = "|".join(phrase.casefold() for phrase in quoted_phrases)
    threshold_match = _COUNT_THRESHOLD.search(question)
    threshold = int(threshold_match.group("count")) if threshold_match else 1

    market_opened_at = market.get("startDate") or market.get("createdAt")
    event_ends_at = event.get("endDate") or market.get("endDate")
    opened = _parse_datetime(market_opened_at)
    ended = _parse_datetime(event_ends_at)
    lead_hours = None
    if opened and ended:
        lead_hours = round((ended - opened).total_seconds() / 3600, 3)

    return {
        "event_id": event_id,
        "event_title": str(event.get("title") or "").strip(),
        "event_slug": str(event.get("slug") or "").strip(),
        "event_ends_at": event_ends_at,
        "market_id": market_id,
        "condition_id": str(market.get("conditionId") or "").strip(),
        "market_slug": str(market.get("slug") or "").strip(),
        "market_question": question,
        "market_opened_at": market_opened_at,
        "market_closed_at": market.get("closedTime"),
        "lead_hours": lead_hours,
        "quoted_phrases": quoted_phrases,
        "phrase_key": phrase_key,
        "mention_threshold": threshold,
        "resolved_yes": resolved_yes,
        "yes_token_id": token_ids[0] if token_ids else None,
        "volume_usd": _as_float(market.get("volume")),
        "source": "polymarket_gamma_api",
    }


def normalize_open_market(
    event: dict[str, Any], market: dict[str, Any], *, observed_at: datetime
) -> dict[str, Any] | None:
    question = str(market.get("question") or "").strip()
    if not _TARGET_PREFIX.search(question) or bool(market.get("closed")):
        return None
    outcomes = _as_json_list(market.get("outcomes"))
    prices = _as_json_list(market.get("outcomePrices"))
    if [str(value).strip().lower() for value in outcomes] != ["yes", "no"]:
        return None
    yes_probability = _as_float(prices[0]) if prices else None
    if yes_probability is None or not 0 <= yes_probability <= 1:
        return None
    event_ends_at = event.get("endDate") or market.get("endDate")
    ended = _parse_datetime(event_ends_at)
    if ended is None or ended <= observed_at:
        return None
    event_id = str(event.get("id") or "").strip()
    market_id = str(market.get("id") or "").strip()
    if not event_id or not market_id:
        return None
    token_ids = [str(token) for token in _as_json_list(market.get("clobTokenIds"))]
    quoted_phrases = [phrase.strip() for phrase in _QUOTED_PHRASE.findall(question)]
    threshold_match = _COUNT_THRESHOLD.search(question)
    return {
        "observed_at": observed_at.isoformat(),
        "event_id": event_id,
        "event_title": str(event.get("title") or "").strip(),
        "event_slug": str(event.get("slug") or "").strip(),
        "event_ends_at": event_ends_at,
        "market_id": market_id,
        "condition_id": str(market.get("conditionId") or "").strip(),
        "market_slug": str(market.get("slug") or "").strip(),
        "market_question": question,
        "quoted_phrases": quoted_phrases,
        "phrase_key": "|".join(phrase.casefold() for phrase in quoted_phrases),
        "mention_threshold": int(threshold_match.group("count")) if threshold_match else 1,
        "market_yes_probability": yes_probability,
        "yes_token_id": token_ids[0] if token_ids else None,
        "volume_usd": _as_float(market.get("volume")),
        "source": "polymarket_gamma_api",
        "paper_trading_only": True,
    }


def normalize_open_events(
    events: Iterable[dict[str, Any]], *, observed_at: datetime | None = None
) -> list[dict[str, Any]]:
    effective_observed_at = observed_at or datetime.now(UTC)
    if effective_observed_at.tzinfo is None:
        raise ValueError("observed_at must include a timezone")
    rows: dict[str, dict[str, Any]] = {}
    for event in events:
        markets = event.get("markets") or []
        if not isinstance(markets, list):
            continue
        for market in markets:
            if not isinstance(market, dict):
                continue
            row = normalize_open_market(event, market, observed_at=effective_observed_at)
            if row is not None:
                rows[str(row["market_id"])] = row
    return sorted(
        rows.values(),
        key=lambda row: (
            str(row["event_ends_at"]),
            str(row["event_id"]),
            str(row["market_id"]),
        ),
    )


def normalize_events(
    events: Iterable[dict[str, Any]], *, as_of: datetime | None = None
) -> list[dict[str, Any]]:
    effective_as_of = as_of or datetime.now(UTC)
    if effective_as_of.tzinfo is None:
        raise ValueError("as_of must include a timezone")
    normalized: list[dict[str, Any]] = []
    seen_market_ids: set[str] = set()
    for event in events:
        markets = event.get("markets") or []
        if not isinstance(markets, list):
            continue
        for market in markets:
            if not isinstance(market, dict):
                continue
            item = normalize_market(event, market)
            if item is None or item["market_id"] in seen_market_ids:
                continue
            event_ended_at = _parse_datetime(item.get("event_ends_at"))
            # A parent event still in progress contains early-resolved Yes markets but omits
            # unresolved No siblings. Excluding the whole event avoids survivorship leakage.
            if event_ended_at is None or event_ended_at > effective_as_of:
                continue
            seen_market_ids.add(item["market_id"])
            normalized.append(item)

    return sorted(
        normalized,
        key=lambda item: (
            str(item.get("event_ends_at") or ""),
            str(item.get("event_id") or ""),
            str(item.get("market_id") or ""),
        ),
    )
