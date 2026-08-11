import json
from pathlib import Path

from predict_trump.current_dialogue import (
    build_current_dialogue_corpus,
    date_from_title,
    select_gaggle_videos,
)


def test_extracts_title_date_and_sorts_gaggles() -> None:
    videos = [
        {
            "video_id": "two",
            "title": "President Trump Gaggles with Press, Jan. 2, 2026",
        },
        {
            "video_id": "one",
            "title": "President Trump Gaggles with Press, Sep. 30, 2025",
        },
        {"video_id": "skip", "title": "President Trump Delivers Remarks"},
    ]

    assert date_from_title(videos[0]["title"]) == "2026-01-02"
    assert [row["video_id"] for row in select_gaggle_videos(videos)] == ["one", "two"]


def test_builds_only_dialogue_with_enough_pairs(tmp_path: Path) -> None:
    transcript_directory = tmp_path / "transcripts"
    transcript_directory.mkdir()
    words = []
    for index in range(3):
        words.extend(
            [
                {
                    "type": "word",
                    "speaker_id": f"reporter-{index}",
                    "text": "Question?",
                    "start": index * 2,
                    "end": index * 2 + 1,
                },
                {
                    "type": "word",
                    "speaker_id": "trump",
                    "text": "Answer.",
                    "start": index * 2 + 1,
                    "end": index * 2 + 2,
                },
                {
                    "type": "word",
                    "speaker_id": "trump",
                    "text": " More.",
                    "start": index * 2 + 1,
                    "end": index * 2 + 2,
                },
            ]
        )
    (transcript_directory / "video.json").write_text(json.dumps({"words": words}))
    videos = [
        {
            "video_id": "video",
            "title": "President Trump Gaggles with Press, Sep. 30, 2025",
            "source_url": "https://example.com/video",
            "duration_seconds": 60,
        }
    ]

    receipt = build_current_dialogue_corpus(
        videos,
        transcript_directory=transcript_directory,
        output_path=tmp_path / "corpus.jsonl",
    )

    assert receipt["videos"] == 1
    assert receipt["question_answer_pairs"] == 3
