import json
from pathlib import Path

from predict_trump.transcripts import _parse_caption, export_next_utterance_sft


def test_parses_json3_caption_segments(tmp_path: Path) -> None:
    caption = tmp_path / "caption.json3"
    caption.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "tStartMs": 100,
                        "dDurationMs": 900,
                        "segs": [{"utf8": "Hello "}, {"utf8": "world\n"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert _parse_caption(caption) == [
        {"start_ms": 100, "duration_ms": 900, "text": "Hello world"}
    ]


def test_utterance_export_splits_by_whole_video(tmp_path: Path) -> None:
    corpus = [
        {
            "video_id": f"video-{index}",
            "upload_date": f"2026-0{index}-01",
            "source_url": f"https://example.com/{index}",
            "title": f"President Trump Delivers Remarks {index}",
            "likely_monologue": True,
            "transcript_text": " ".join(f"word-{position}" for position in range(80)),
        }
        for index in range(1, 4)
    ]

    receipt = export_next_utterance_sft(
        corpus,
        output_directory=tmp_path,
        train_fraction=0.67,
        context_words=20,
        target_words=10,
    )

    train_manifest = (tmp_path / "next-utterance-train.manifest.jsonl").read_text()
    eval_manifest = (tmp_path / "next-utterance-eval.manifest.jsonl").read_text()
    assert receipt["train_videos"] == 2
    assert "video-3" not in train_manifest
    assert "video-3" in eval_manifest
