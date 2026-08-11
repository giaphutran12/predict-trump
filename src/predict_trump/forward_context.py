from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def _instant(value: Any) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("timestamp is required")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def build_forward_context(
    posts: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    active_markets: list[dict[str, Any]],
    *,
    cutoff: datetime,
    max_posts: int = 12,
) -> dict[str, Any]:
    if cutoff.tzinfo is None:
        raise ValueError("cutoff must be timezone-aware")
    if max_posts <= 0:
        raise ValueError("max_posts must be positive")
    cutoff = cutoff.astimezone(UTC)
    eligible_posts = [
        row
        for row in posts
        if str(row.get("content") or "").strip()
        and _instant(row.get("created_at")) <= cutoff
    ]
    eligible_posts.sort(key=lambda row: _instant(row["created_at"]))
    recent_posts = [
        {
            "created_at": row["created_at"],
            "content": row["content"],
            "url": row.get("url"),
        }
        for row in eligible_posts[-max_posts:]
    ]
    eligible_sources = [
        row
        for row in sources
        if _instant(row.get("first_seen_at") or row.get("published_at")) <= cutoff
        and _instant(row.get("published_at")) <= cutoff
    ]
    eligible_sources.sort(key=lambda row: _instant(row["published_at"]))
    current_events = [
        {
            "title": row.get("title"),
            "summary": row.get("summary"),
            "published_at": row.get("published_at"),
            "first_seen_at": row.get("first_seen_at"),
            "source_url": row.get("source_url"),
            "source_type": row.get("source_type"),
        }
        for row in eligible_sources
    ]
    return {
        "cutoff": cutoff.isoformat(),
        "prediction_target": "Donald Trump's next public utterance after the cutoff",
        "generation_context": {
            "recent_truth_social_posts": recent_posts,
            "current_events": current_events,
        },
        "market_evaluation": {
            "active_market_rows": len(active_markets),
            "active_events": len(
                {str(row.get("event_id") or "") for row in active_markets}
            ),
            "market_phrases_withheld_from_generation_context": True,
        },
        "leakage_contract": {
            "all_context_published_by_cutoff": True,
            "mutable_engagement_metrics_excluded": True,
            "market_questions_not_shown_to_generator": True,
        },
    }
