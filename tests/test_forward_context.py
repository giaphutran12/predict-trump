from datetime import UTC, datetime

from predict_trump.forward_context import build_forward_context


def test_forward_context_excludes_future_and_market_phrases() -> None:
    context = build_forward_context(
        [
            {
                "created_at": "2026-01-01T00:00:00Z",
                "content": "Earlier post",
                "url": "https://example.com/earlier",
            },
            {
                "created_at": "2026-01-03T00:00:00Z",
                "content": "Future post",
                "url": "https://example.com/future",
            },
        ],
        [
            {
                "title": "Earlier event",
                "summary": "Safe context",
                "published_at": "2026-01-01T00:00:00Z",
                "first_seen_at": "2026-01-01T01:00:00Z",
                "source_url": "https://example.com/event",
                "source_type": "official",
            }
        ],
        [{"event_id": "event", "quoted_phrases": ["Do not prime this phrase"]}],
        cutoff=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assert len(context["generation_context"]["recent_truth_social_posts"]) == 1
    assert context["market_evaluation"]["active_market_rows"] == 1
    assert context["market_evaluation"]["market_phrases_withheld_from_generation_context"]
    assert "Do not prime" not in str(context["generation_context"])
