from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .io import write_jsonl

WHITE_HOUSE_VIDEOS_URL = "https://www.youtube.com/@WhiteHouse/videos"
_TRUMP_PRIMARY = re.compile(
    r"^(?:\d{2}/\d{2}/\d{2}:\s*)?President\s+(?:Donald\s+J\.\s+)?Trump\b|"
    r"^President\s+Donald\s+Trump's\b|^Donald\s+J\.\s+Trump\b",
    re.IGNORECASE,
)
_MONOLOGUE_TITLE = re.compile(
    r"\b(delivers?|gives?|makes?)\s+(?:an?\s+|the\s+)?(?:special\s+)?"
    r"(?:address|remarks|speech|announcement)|\baddresses\b|\bfull remarks\b|"
    r"\bprovides?\s+(?:an?\s+)?update\b|\binaugural address\b|\brally\b",
    re.IGNORECASE,
)
_DIALOGUE_TITLE = re.compile(
    r"\b(gaggle|bilateral|meeting|press conference|interview|cabinet|signs?)\b",
    re.IGNORECASE,
)


def _run_yt_dlp(arguments: list[str], timeout_seconds: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["yt-dlp", *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )


def discover_white_house_videos(min_duration_seconds: int = 300) -> list[dict[str, Any]]:
    result = _run_yt_dlp(
        ["--flat-playlist", "--dump-single-json", WHITE_HOUSE_VIDEOS_URL],
        timeout_seconds=300,
    )
    payload = json.loads(result.stdout)
    entries = payload.get("entries") or []
    videos: list[dict[str, Any]] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "")
        duration = float(entry.get("duration") or 0)
        video_id = str(entry.get("id") or "")
        if not video_id or duration < min_duration_seconds or not _TRUMP_PRIMARY.search(title):
            continue
        videos.append(
            {
                "video_id": video_id,
                "title": title,
                "duration_seconds": duration,
                "source_url": f"https://www.youtube.com/watch?v={video_id}",
                "channel": "The White House",
                "channel_id": "UCYxRlFDqcWM4y7FfpiAN3KQ",
                "playlist_position": position,
                "likely_monologue": bool(_MONOLOGUE_TITLE.search(title))
                and not bool(_DIALOGUE_TITLE.search(title)),
            }
        )
    return videos


def _caption_path(raw_directory: Path, video_id: str) -> Path | None:
    preferred = raw_directory / f"{video_id}.en-orig.json3"
    if preferred.exists():
        return preferred
    fallback = raw_directory / f"{video_id}.en.json3"
    return fallback if fallback.exists() else None


def _download_one(video: dict[str, Any], raw_directory: Path) -> dict[str, Any]:
    video_id = str(video["video_id"])
    raw_directory.mkdir(parents=True, exist_ok=True)
    existing = _caption_path(raw_directory, video_id)
    info_path = raw_directory / f"{video_id}.info.json"
    if existing and info_path.exists():
        return {"video_id": video_id, "status": "cached", "caption_path": str(existing)}

    output_template = str(raw_directory / "%(id)s")
    _run_yt_dlp(
        [
            "--skip-download",
            "--write-auto-subs",
            "--sub-langs",
            "en-orig,en",
            "--sub-format",
            "json3",
            "--write-info-json",
            "--no-clean-info-json",
            "--output",
            output_template,
            str(video["source_url"]),
        ]
    )
    caption = _caption_path(raw_directory, video_id)
    if caption is None:
        return {"video_id": video_id, "status": "missing_captions"}
    return {"video_id": video_id, "status": "downloaded", "caption_path": str(caption)}


def download_captions(
    videos: list[dict[str, Any]],
    *,
    raw_directory: Path,
    max_workers: int = 4,
    limit: int | None = None,
) -> dict[str, Any]:
    selected = videos[:limit] if limit else videos
    statuses: dict[str, int] = {}
    failures: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_download_one, video, raw_directory): str(video["video_id"])
            for video in selected
        }
        for future in as_completed(futures):
            video_id = futures[future]
            try:
                receipt = future.result()
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                failures[video_id] = type(error).__name__
                continue
            status = str(receipt["status"])
            statuses[status] = statuses.get(status, 0) + 1
    return {"requested": len(selected), "statuses": statuses, "failures": failures}


def _parse_caption(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    segments: list[dict[str, Any]] = []
    for event in payload.get("events") or []:
        if not isinstance(event, dict):
            continue
        text = "".join(
            str(segment.get("utf8") or "")
            for segment in event.get("segs") or []
            if isinstance(segment, dict)
        )
        text = " ".join(text.replace("\n", " ").split())
        if not text:
            continue
        segments.append(
            {
                "start_ms": int(event.get("tStartMs") or 0),
                "duration_ms": int(event.get("dDurationMs") or 0),
                "text": text,
            }
        )
    return segments


def build_corpus(
    videos: list[dict[str, Any]], *, raw_directory: Path, output_path: Path
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for video in videos:
        video_id = str(video["video_id"])
        caption_path = _caption_path(raw_directory, video_id)
        info_path = raw_directory / f"{video_id}.info.json"
        if caption_path is None or not info_path.exists():
            missing.append(video_id)
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        segments = _parse_caption(caption_path)
        transcript_text = " ".join(segment["text"] for segment in segments)
        rows.append(
            {
                **video,
                "upload_date": info.get("upload_date"),
                "timestamp": info.get("timestamp"),
                "description": info.get("description"),
                "caption_language": caption_path.name.split(".")[-2],
                "caption_source": "youtube_automatic_captions",
                "segments": segments,
                "transcript_text": transcript_text,
                "word_count": len(transcript_text.split()),
            }
        )
    rows.sort(key=lambda row: (str(row.get("upload_date") or ""), str(row["video_id"])))
    count = write_jsonl(output_path, rows)
    return {
        "videos": count,
        "monologue_videos": sum(bool(row["likely_monologue"]) for row in rows),
        "words": sum(int(row["word_count"]) for row in rows),
        "missing": missing,
    }


def _chunk_video(
    video: dict[str, Any], *, context_words: int, target_words: int
) -> list[dict[str, Any]]:
    words = str(video.get("transcript_text") or "").split()
    if len(words) < context_words + target_words:
        return []
    examples: list[dict[str, Any]] = []
    for target_start in range(context_words, len(words) - target_words + 1, target_words):
        context = " ".join(words[target_start - context_words : target_start])
        target = " ".join(words[target_start : target_start + target_words])
        examples.append(
            {
                "video_id": video["video_id"],
                "upload_date": video.get("upload_date"),
                "source_url": video["source_url"],
                "title": video["title"],
                "context": context,
                "target": target,
            }
        )
    return examples


def _utterance_record(example: dict[str, Any]) -> dict[str, Any]:
    situation = json.dumps(
        {
            "date": example["upload_date"],
            "event": example["title"],
            "preceding_words": example["context"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Predict Donald Trump's immediate next utterance from the situation and "
                    "preceding words. Output only the continuation."
                ),
            },
            {"role": "user", "content": situation},
            {"role": "assistant", "content": example["target"]},
        ]
    }


def _utterance_manifest(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "video_id": example["video_id"],
        "upload_date": example["upload_date"],
        "source_url": example["source_url"],
    }


def export_next_utterance_sft(
    corpus: list[dict[str, Any]],
    *,
    output_directory: Path,
    train_fraction: float = 0.8,
    context_words: int = 160,
    target_words: int = 48,
) -> dict[str, Any]:
    monologues = [
        row
        for row in corpus
        if row.get("likely_monologue") and row.get("upload_date") and row.get("transcript_text")
    ]
    monologues.sort(key=lambda row: (str(row["upload_date"]), str(row["video_id"])))
    if len(monologues) < 2:
        raise ValueError("at least two captioned monologue videos are required")
    split_index = max(1, min(len(monologues) - 1, int(len(monologues) * train_fraction)))
    train_videos = monologues[:split_index]
    eval_videos = monologues[split_index:]
    train_examples = [
        example
        for video in train_videos
        for example in _chunk_video(
            video, context_words=context_words, target_words=target_words
        )
    ]
    eval_examples = [
        example
        for video in eval_videos
        for example in _chunk_video(
            video, context_words=context_words, target_words=target_words
        )
    ]

    output_directory.mkdir(parents=True, exist_ok=True)
    counts = {
        "train": write_jsonl(
            output_directory / "next-utterance-train.jsonl",
            map(_utterance_record, train_examples),
        ),
        "eval": write_jsonl(
            output_directory / "next-utterance-eval.jsonl",
            map(_utterance_record, eval_examples),
        ),
        "train_manifest": write_jsonl(
            output_directory / "next-utterance-train.manifest.jsonl",
            map(_utterance_manifest, train_examples),
        ),
        "eval_manifest": write_jsonl(
            output_directory / "next-utterance-eval.manifest.jsonl",
            map(_utterance_manifest, eval_examples),
        ),
    }
    return {
        "counts": counts,
        "train_videos": len(train_videos),
        "eval_videos": len(eval_videos),
        "cutoff_upload_date": eval_videos[0]["upload_date"],
        "context_words": context_words,
        "target_words": target_words,
    }
