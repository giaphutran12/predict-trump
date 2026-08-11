from predict_trump.evaluation import (
    fit_market_blend_weight,
    score_probabilities,
    split_by_event_time,
)


def _row(event_id: str, date: str, market_id: str, label: int) -> dict:
    return {
        "event_id": event_id,
        "event_ends_at": date,
        "market_id": market_id,
        "resolved_yes": label,
        "event_title": event_id,
        "market_question": market_id,
        "phrase_key": market_id,
    }


def test_time_split_keeps_sibling_markets_together() -> None:
    rows = [
        _row("event-1", "2025-01-01T00:00:00Z", "a", 1),
        _row("event-1", "2025-01-01T00:00:00Z", "b", 0),
        _row("event-2", "2025-02-01T00:00:00Z", "c", 1),
        _row("event-2", "2025-02-01T00:00:00Z", "d", 0),
        _row("event-3", "2025-03-01T00:00:00Z", "e", 1),
    ]

    train, evaluation, cutoff = split_by_event_time(rows, train_fraction=0.67)

    assert {row["event_id"] for row in train} == {"event-1", "event-2"}
    assert {row["event_id"] for row in evaluation} == {"event-3"}
    assert cutoff == "2025-03-01T00:00:00Z"


def test_probability_metrics_reward_correct_confidence() -> None:
    good = score_probabilities([1, 0], [0.9, 0.1])
    bad = score_probabilities([1, 0], [0.1, 0.9])

    assert good["brier"] < bad["brier"]
    assert good["log_loss"] < bad["log_loss"]


def test_blend_weight_can_reject_a_weaker_market_probability() -> None:
    weight = fit_market_blend_weight(
        [1, 0],
        [0.6, 0.4],
        [0.9, 0.1],
    )

    assert weight == 0
