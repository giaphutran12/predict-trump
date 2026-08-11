from __future__ import annotations

import hashlib
import html
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .io import write_json, write_jsonl

TRUTH_ARCHIVE_URL = "https://ix.cnn.io/data/truth-social/truth_archive.json"
_HTML_TAG = re.compile(r"<[^>]+>")


def clean_post_text(value: str) -> str:
    without_tags = _HTML_TAG.sub(" ", value)
    return " ".join(html.unescape(without_tags).split())


def normalize_truth_posts(
    posts: list[dict[str, Any]],
    *,
    first_seen_at: str,
    upstream_last_modified: str | None,
    snapshot_sha256: str,
) -> list[dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for post in posts:
        post_id = str(post.get("id") or "")
        created_at = str(post.get("created_at") or "")
        if not post_id or not created_at:
            continue
        normalized[post_id] = {
            "id": post_id,
            "created_at": created_at,
            "published_at": created_at,
            "first_seen_at": first_seen_at,
            "upstream_last_modified": upstream_last_modified,
            "snapshot_sha256": snapshot_sha256,
            "content": clean_post_text(str(post.get("content") or "")),
            "url": post.get("url"),
            "media": post.get("media") or [],
            "source": "cnn_truth_social_archive",
        }
    return sorted(normalized.values(), key=lambda row: (str(row["created_at"]), str(row["id"])))


def collect_truth_social_snapshot(
    *,
    raw_directory: Path,
    output_path: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    retrieved_at = datetime.now(UTC)
    response = httpx.get(TRUTH_ARCHIVE_URL, timeout=180, follow_redirects=True)
    response.raise_for_status()
    raw = response.content
    digest = hashlib.sha256(raw).hexdigest()
    timestamp = retrieved_at.strftime("%Y%m%dT%H%M%SZ")
    raw_directory.mkdir(parents=True, exist_ok=True)
    raw_path = raw_directory / f"truth-archive-{timestamp}-{digest[:12]}.json"
    if not raw_path.exists():
        raw_path.write_bytes(raw)
    payload = response.json()
    if not isinstance(payload, list):
        raise TypeError("Truth Social archive must be a JSON array")
    posts = normalize_truth_posts(
        [post for post in payload if isinstance(post, dict)],
        first_seen_at=retrieved_at.isoformat(),
        upstream_last_modified=response.headers.get("last-modified"),
        snapshot_sha256=digest,
    )
    count = write_jsonl(output_path, posts)
    receipt = {
        "source_url": TRUTH_ARCHIVE_URL,
        "retrieved_at": retrieved_at.isoformat(),
        "upstream_last_modified": response.headers.get("last-modified"),
        "upstream_etag": response.headers.get("etag"),
        "snapshot_sha256": digest,
        "raw_snapshot": str(raw_path),
        "normalized_output": str(output_path),
        "posts": count,
        "min_created_at": posts[0]["created_at"] if posts else None,
        "max_created_at": posts[-1]["created_at"] if posts else None,
        "excluded_fields": ["replies_count", "reblogs_count", "favourites_count"],
    }
    write_json(receipt_path, receipt)
    return receipt
