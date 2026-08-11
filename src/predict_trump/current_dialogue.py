from __future__ import annotations

import json
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .dialogue import dominant_speaker_id, elevenlabs_turns, question_answer_pairs
from .elevenlabs import transcribe_with_diarization
from .io import write_jsonl

_GAGGLE = re.compile(r"\bgaggle", re.IGNORECASE)
_TITLE_DATE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?(?:uary|ruary|ch|il|e|y|ust|tember|ober|ember)?\s+"
    r"(\d{1,2}),\s+(20\d{2})\b",
    re.IGNORECASE,
)
_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def date_from_title(title: str) -> str | None:
    match = _TITLE_DATE.search(title)
    if not match:
        return None
    month = _MONTHS[match.group(1)[:3].lower()]
    return datetime(
        int(match.group(3)), month, int(match.group(2)), tzinfo=UTC
    ).date().isoformat()


def select_gaggle_videos(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        {**video, "date": date_from_title(str(video.get("title") or ""))}
        for video in videos
        if _GAGGLE.search(str(video.get("title") or ""))
    ]
    selected = [video for video in selected if video["date"]]
    selected.sort(key=lambda row: (str(row["date"]), str(row["video_id"])))
    return selected


def _download_audio(video: dict[str, Any], directory: Path) -> Path:
    output_template = str(directory / f"{video['video_id']}.%(ext)s")
    result = subprocess.run(
        [
            "yt-dlp",
            "--no-playlist",
            "--extract-audio",
            "--audio-format",
            "m4a",
            "--output",
            output_template,
            "--print",
            "after_move:filepath",
            str(video["source_url"]),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    paths = [Path(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if not paths or not paths[-1].is_file():
        raise RuntimeError(f"yt-dlp did not produce audio for {video['video_id']}")
    return paths[-1]


def transcribe_gaggles(
    videos: list[dict[str, Any]], *, output_directory: Path, limit: int | None = None
) -> dict[str, Any]:
    selected = select_gaggle_videos(videos)
    if limit:
        selected = selected[:limit]
    output_directory.mkdir(parents=True, exist_ok=True)
    statuses = {"transcribed": 0, "cached": 0, "failed": 0}
    failures: dict[str, str] = {}
    for video in selected:
        video_id = str(video["video_id"])
        output_path = output_directory / f"{video_id}.json"
        if output_path.exists():
            statuses["cached"] += 1
            continue
        try:
            with tempfile.TemporaryDirectory(prefix=f"predict-trump-{video_id}-") as temp:
                audio_path = _download_audio(video, Path(temp))
                transcribe_with_diarization(
                    audio_path,
                    output_path,
                    duration_seconds=float(video["duration_seconds"]),
                )
            statuses["transcribed"] += 1
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            statuses["failed"] += 1
            failures[video_id] = f"{type(error).__name__}: {error}"
    return {"requested": len(selected), "statuses": statuses, "failures": failures}


def build_current_dialogue_corpus(
    videos: list[dict[str, Any]], *, transcript_directory: Path, output_path: Path
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rejected: dict[str, str] = {}
    for video in select_gaggle_videos(videos):
        video_id = str(video["video_id"])
        transcript_path = transcript_directory / f"{video_id}.json"
        if not transcript_path.exists():
            continue
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
        words = [word for word in transcript.get("words") or [] if isinstance(word, dict)]
        trump_speaker = dominant_speaker_id(words)
        word_speakers = [
            str(word["speaker_id"])
            for word in words
            if word.get("type") == "word" and word.get("speaker_id") is not None
        ]
        dominance = word_speakers.count(trump_speaker) / len(word_speakers)
        turns = elevenlabs_turns(transcript, trump_speaker_id=trump_speaker)
        pairs = question_answer_pairs(turns)
        if dominance < 0.5:
            rejected[video_id] = "dominant speaker has less than half of spoken words"
            continue
        if len(pairs) < 3:
            rejected[video_id] = "fewer than three reporter-to-Trump response pairs"
            continue
        rows.append(
            {
                "source_url": video["source_url"],
                "source": "white_house_youtube_elevenlabs_scribe_v2",
                "video_id": video_id,
                "date": video["date"],
                "title": video["title"],
                "trump_speaker_id": trump_speaker,
                "dominant_word_share": dominance,
                "turns": turns,
            }
        )
    rows.sort(key=lambda row: (str(row["date"]), str(row["video_id"])))
    count = write_jsonl(output_path, rows)
    return {
        "videos": count,
        "question_answer_pairs": sum(len(question_answer_pairs(row["turns"])) for row in rows),
        "rejected": rejected,
        "output": str(output_path),
    }
