from predict_trump.truth_social import clean_post_text, normalize_truth_posts


def test_normalizes_truth_posts_without_mutable_engagement_counts() -> None:
    posts = [
        {
            "id": "123",
            "created_at": "2026-01-02T03:04:05Z",
            "content": "<p>Hello &amp; goodbye</p>",
            "url": "https://example.com/123",
            "media": [],
            "replies_count": 99,
            "reblogs_count": 88,
            "favourites_count": 77,
        }
    ]

    rows = normalize_truth_posts(
        posts,
        first_seen_at="2026-01-03T00:00:00Z",
        upstream_last_modified="Fri, 02 Jan 2026 04:00:00 GMT",
        snapshot_sha256="abc",
    )

    assert rows[0]["content"] == "Hello & goodbye"
    assert "replies_count" not in rows[0]
    assert "favourites_count" not in rows[0]
    assert clean_post_text("<p>One</p><p>Two</p>") == "One Two"
