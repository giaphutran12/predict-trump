from datetime import UTC, datetime

from predict_trump.polymarket import normalize_events, normalize_market, normalize_open_events


def _event() -> dict:
    return {
        "id": "event-1",
        "title": "What will Trump say at a summit?",
        "slug": "event-1",
        "endDate": "2025-07-15T00:00:00Z",
    }


def _market() -> dict:
    return {
        "id": "market-1",
        "conditionId": "condition-1",
        "slug": "market-1",
        "question": 'Will Trump say "China" 5+ times during the summit?',
        "closed": True,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["1", "0"]',
        "clobTokenIds": '["yes-token", "no-token"]',
        "startDate": "2025-07-11T00:00:00Z",
        "closedTime": "2025-07-15 03:00:00+00",
        "volume": "123.45",
    }


def test_normalizes_resolved_yes_market() -> None:
    normalized = normalize_market(_event(), _market())

    assert normalized is not None
    assert normalized["resolved_yes"] == 1
    assert normalized["quoted_phrases"] == ["China"]
    assert normalized["phrase_key"] == "china"
    assert normalized["mention_threshold"] == 5
    assert normalized["yes_token_id"] == "yes-token"


def test_rejects_unresolved_market() -> None:
    market = _market()
    market["outcomePrices"] = '["0.45", "0.55"]'

    assert normalize_market(_event(), market) is None


def test_rejects_non_mention_question() -> None:
    market = _market()
    market["question"] = "Will Trump win the election?"

    assert normalize_market(_event(), market) is None


def test_excludes_early_resolved_market_from_unfinished_parent_event() -> None:
    event = _event()
    event["endDate"] = "2027-01-01T00:00:00Z"
    event["markets"] = [_market()]

    rows = normalize_events([event], as_of=datetime(2026, 8, 12, tzinfo=UTC))

    assert rows == []


def test_normalizes_open_market_for_paper_snapshot() -> None:
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    event = {
        "id": "event-open",
        "title": "Trump speech",
        "endDate": "2026-01-02T00:00:00Z",
        "markets": [
            {
                "id": "market-open",
                "question": 'Will Trump say "China"?',
                "closed": False,
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.42", "0.58"]',
                "clobTokenIds": '["yes", "no"]',
            }
        ],
    }

    rows = normalize_open_events([event], observed_at=observed_at)

    assert rows[0]["market_yes_probability"] == 0.42
    assert rows[0]["quoted_phrases"] == ["China"]
    assert rows[0]["paper_trading_only"] is True
