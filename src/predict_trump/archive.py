from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .io import write_jsonl

ARCHIVE_SITEMAP_URL = "https://trumpwhitehouse.archives.gov/sitemap/sitemap.xml"
_MONTHLY_SITEMAP = re.compile(
    r"https://trumpwhitehouse\.archives\.gov/sitemap/"
    r"sitemap-pt-briefing-statement-(\d{4}-\d{2})\.xml"
)
_ARTICLE_URL = re.compile(
    r"https://trumpwhitehouse\.archives\.gov/briefings-statements/[^\s]+/"
)
_TRUMP_REMARKS_SLUG = re.compile(
    r"/remarks-(?:by-)?president-(?:donald-j-)?trump(?:-|/)", re.IGNORECASE
)
_OTHER_SPEAKER = re.compile(r"^([A-Z][A-Z .’'\-]{1,60}):\s*(.*)$")
_ISSUED_ON = re.compile(r"^Issued on:\s*(.+)$", re.IGNORECASE)


def _tinyfish_fetch(urls: list[str], *, output_format: str) -> dict[str, Any]:
    if not urls:
        return {"results": [], "errors": []}
    result = subprocess.run(
        ["tinyfish", "fetch", "content", "get", *urls, "--format", output_format],
        check=True,
        capture_output=True,
        text=True,
        timeout=max(120, len(urls) * 60),
    )
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise TypeError("TinyFish response must be a JSON object")
    return payload


def _batched(values: list[str], size: int) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def discover_archive_transcript_urls(batch_size: int = 12) -> list[dict[str, Any]]:
    index = _tinyfish_fetch([ARCHIVE_SITEMAP_URL], output_format="markdown")
    index_text = "\n".join(
        str(result.get("text") or "") for result in index.get("results") or []
    )
    sitemap_urls = sorted({match.group(0) for match in _MONTHLY_SITEMAP.finditer(index_text)})
    if not sitemap_urls:
        raise RuntimeError("no briefing-statement sitemaps were discovered")

    articles: dict[str, dict[str, Any]] = {}
    for batch in _batched(sitemap_urls, batch_size):
        payload = _tinyfish_fetch(batch, output_format="markdown")
        for result in payload.get("results") or []:
            sitemap_match = _MONTHLY_SITEMAP.fullmatch(str(result.get("url") or ""))
            if sitemap_match is None:
                continue
            published_month = sitemap_match.group(1)
            text = str(result.get("text") or "")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            for index, line in enumerate(lines):
                if not _ARTICLE_URL.fullmatch(line) or not _TRUMP_REMARKS_SLUG.search(line):
                    continue
                last_modified = lines[index + 1] if index + 1 < len(lines) else None
                articles[line] = {
                    "source_url": line,
                    "published_month": published_month,
                    "sitemap_last_modified": last_modified,
                }
    return sorted(articles.values(), key=lambda row: str(row["source_url"]))


def _text_children(result: dict[str, Any]) -> list[dict[str, Any]]:
    text = result.get("text")
    if not isinstance(text, dict):
        return []
    children = text.get("children")
    return [child for child in children or [] if isinstance(child, dict)]


def _parse_date(children: list[dict[str, Any]]) -> str | None:
    for child in children:
        match = _ISSUED_ON.match(str(child.get("text") or "").strip())
        if not match:
            continue
        try:
            return (
                datetime.strptime(match.group(1), "%B %d, %Y")
                .replace(tzinfo=UTC)
                .date()
                .isoformat()
            )
        except ValueError:
            return None
    return None


def _speaker_line(text: str) -> tuple[str | None, str]:
    normalized = " ".join(text.split())
    if normalized.startswith("THE PRESIDENT:"):
        return "trump", normalized.removeprefix("THE PRESIDENT:").strip()
    if normalized == "Q":
        return "reporter", ""
    if normalized.startswith("Q "):
        return "reporter", normalized[2:].strip()
    match = _OTHER_SPEAKER.match(normalized)
    if match:
        return f"other:{match.group(1).strip().lower()}", match.group(2).strip()
    return None, normalized


def parse_archive_result(result: dict[str, Any]) -> dict[str, Any] | None:
    children = _text_children(result)
    title = next(
        (
            str(child.get("text") or "").strip()
            for child in children
            if child.get("type") == "heading" and child.get("level") == 1
        ),
        str(result.get("title") or "").removesuffix(" – The White House").strip(),
    )
    turns: list[dict[str, str]] = []
    for child in children:
        if child.get("type") != "paragraph":
            continue
        raw_text = str(child.get("text") or "").strip()
        if not raw_text or _ISSUED_ON.match(raw_text):
            continue
        speaker, text = _speaker_line(raw_text)
        if speaker is not None:
            turns.append({"speaker": speaker, "text": text})
        elif turns and raw_text not in {"END", "The White House"}:
            turns[-1]["text"] = f"{turns[-1]['text']} {text}".strip()
    turns = [turn for turn in turns if turn["text"]]
    if not any(turn["speaker"] == "trump" for turn in turns):
        return None
    if not any(turn["speaker"] == "reporter" for turn in turns):
        return None
    return {
        "source_url": result.get("final_url") or result.get("url"),
        "source": "trump_white_house_archive",
        "date": _parse_date(children),
        "title": title,
        "turns": turns,
    }


def collect_archive_transcripts(
    manifest: list[dict[str, Any]], *, output_path: Path, batch_size: int = 8
) -> dict[str, Any]:
    urls = [str(row["source_url"]) for row in manifest]
    transcripts: list[dict[str, Any]] = []
    failures: list[str] = []
    for batch in _batched(urls, batch_size):
        payload = _tinyfish_fetch(batch, output_format="json")
        failures.extend(str(error.get("url") or error) for error in payload.get("errors") or [])
        for result in payload.get("results") or []:
            transcript = parse_archive_result(result)
            if transcript is not None:
                transcripts.append(transcript)
    transcripts.sort(key=lambda row: (str(row.get("date") or ""), str(row["source_url"])))
    count = write_jsonl(output_path, transcripts)
    return {
        "requested": len(urls),
        "transcripts": count,
        "question_turns": sum(
            turn["speaker"] == "reporter"
            for transcript in transcripts
            for turn in transcript["turns"]
        ),
        "trump_turns": sum(
            turn["speaker"] == "trump"
            for transcript in transcripts
            for turn in transcript["turns"]
        ),
        "failures": failures,
        "output": str(output_path),
    }


def enrich_archive_dates(
    corpus: list[dict[str, Any]], manifest: list[dict[str, Any]], *, output_path: Path
) -> dict[str, Any]:
    months = {
        str(row["source_url"]): str(row["published_month"])
        for row in manifest
        if row.get("source_url") and row.get("published_month")
    }
    exact_dates = 0
    month_dates = 0
    missing: list[str] = []
    enriched: list[dict[str, Any]] = []
    for row in corpus:
        value = dict(row)
        if value.get("date"):
            value["date_precision"] = "day"
            exact_dates += 1
        else:
            published_month = months.get(str(value.get("source_url") or ""))
            if published_month:
                value["date"] = f"{published_month}-01"
                value["date_precision"] = "month"
                month_dates += 1
            else:
                missing.append(str(value.get("source_url") or ""))
        if value.get("date"):
            value["chronology_bucket"] = str(value["date"])[:7]
        enriched.append(value)
    enriched.sort(key=lambda row: (str(row.get("date") or ""), str(row.get("source_url") or "")))
    count = write_jsonl(output_path, enriched)
    return {
        "transcripts": count,
        "exact_date": exact_dates,
        "month_precision": month_dates,
        "missing": missing,
        "output": str(output_path),
    }
