import pytest

from predict_trump.market_projection import (
    phrase_occurrences,
    project_market_probability,
    project_next_utterance_mentions,
    sample_resolves_yes,
)


def test_counts_whole_phrase_occurrences_case_insensitively() -> None:
    assert phrase_occurrences("Big trouble. BIG troublemaker. Big trouble.", "big trouble") == 2


def test_resolves_synonym_market_when_either_phrase_appears() -> None:
    market = {
        "quoted_phrases": ["Mental Institution", "Mental Institute"],
        "mention_threshold": 1,
    }
    assert sample_resolves_yes("They came from a mental institute.", market)


def test_projects_probability_and_market_edge() -> None:
    market = {
        "market_id": "one",
        "quoted_phrases": ["Justice"],
        "mention_threshold": 1,
        "market_yes_probability": 0.4,
    }

    projection = project_market_probability(
        ["Justice matters.", "No matching word."], market
    )

    assert projection["model_yes_probability"] == 0.5
    assert projection["edge_vs_market"] == pytest.approx(0.1)
    assert projection["paper_trading_only"] is True


def test_next_utterance_projection_does_not_claim_market_edge() -> None:
    market = {
        "market_id": "one",
        "market_question": "Will Trump say Justice this week?",
        "quoted_phrases": ["Justice"],
        "mention_threshold": 1,
        "market_yes_probability": 0.8,
    }

    projection = project_next_utterance_mentions(
        ["Justice matters.", "No matching word."], market
    )

    assert projection["next_utterance_mention_rate"] == 0.5
    assert projection["market_horizon_not_comparable"] is True
    assert projection["actionable"] is False
    assert "edge_vs_market" not in projection
