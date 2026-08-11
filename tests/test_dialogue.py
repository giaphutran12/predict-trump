from pathlib import Path

from predict_trump.dialogue import (
    dialogue_examples,
    elevenlabs_turns,
    export_current_holdout_sft,
    export_dialogue_sft,
    question_answer_pairs,
)


def test_converts_diarized_words_into_question_answer_pair() -> None:
    transcript = {
        "words": [
            {"type": "word", "speaker_id": "reporter", "text": "Why", "start": 0, "end": 1},
            {
                "type": "spacing",
                "speaker_id": "reporter",
                "text": " ",
                "start": 1,
                "end": 1,
            },
            {"type": "word", "speaker_id": "reporter", "text": "now?", "start": 1, "end": 2},
            {"type": "word", "speaker_id": "trump", "text": "Because", "start": 2, "end": 3},
            {
                "type": "spacing",
                "speaker_id": "trump",
                "text": " ",
                "start": 3,
                "end": 3,
            },
            {"type": "word", "speaker_id": "trump", "text": "we can.", "start": 3, "end": 4},
            {"type": "word", "speaker_id": "trump", "text": " More.", "start": 4, "end": 5},
        ]
    }

    turns = elevenlabs_turns(transcript, trump_speaker_id="trump")

    assert question_answer_pairs(turns) == [
        {"question": "Why now?", "answer": "Because we can. More."}
    ]


def test_other_speaker_clears_reporter_context() -> None:
    turns = [
        {"speaker": "reporter", "text": "Question for the guest?"},
        {"speaker": "other:guest", "text": "Guest answer."},
        {"speaker": "trump", "text": "Unrelated Trump remark."},
    ]

    assert question_answer_pairs(turns) == []


def test_dialogue_export_splits_whole_transcripts(tmp_path: Path) -> None:
    corpus = [
        {
            "source_url": f"https://example.com/{index}",
            "date": f"2020-0{index}-01",
            "chronology_bucket": f"2020-0{index}",
            "title": f"Event {index}",
            "turns": [
                {"speaker": "reporter", "text": f"Question {index}?"},
                {"speaker": "trump", "text": f"Answer {index}."},
            ],
        }
        for index in range(1, 4)
    ]

    receipt = export_dialogue_sft(corpus, output_directory=tmp_path, train_fraction=0.67)

    assert receipt["train_transcripts"] == 2
    assert receipt["eval_transcripts"] == 1
    assert "example.com/3" not in (tmp_path / "dialogue-train.manifest.jsonl").read_text()
    assert "example.com/3" in (tmp_path / "dialogue-eval.manifest.jsonl").read_text()
    assert dialogue_examples(corpus[0])[0]["reporter"] == "Question 1?"


def test_current_holdout_uses_only_later_current_months_for_evaluation(tmp_path: Path) -> None:
    archive = [
        {
            "source_url": "https://example.com/archive",
            "source": "archive",
            "date": "2020-01-01",
            "title": "Archive event",
            "turns": [
                {"speaker": "reporter", "text": "Old question?"},
                {"speaker": "trump", "text": "Old answer."},
            ],
        }
    ]
    current = [
        {
            "source_url": f"https://example.com/current-{month}",
            "source": "current",
            "date": f"2026-{month:02d}-01",
            "title": f"Current event {month}",
            "turns": [
                {"speaker": "reporter", "text": f"Question {month}?"},
                {"speaker": "trump", "text": f"Answer {month}."},
            ],
        }
        for month in range(1, 5)
    ]

    receipt = export_current_holdout_sft(
        archive,
        current,
        output_directory=tmp_path,
        current_train_fraction=0.75,
    )

    assert receipt["cutoff_bucket"] == "2026-04"
    assert receipt["archive_train_transcripts"] == 1
    assert receipt["current_train_transcripts"] == 3
    assert receipt["current_eval_transcripts"] == 1
    assert "current-4" not in (tmp_path / "final-dialogue-train.manifest.jsonl").read_text()
    assert "current-4" in (tmp_path / "final-dialogue-eval.manifest.jsonl").read_text()


def test_current_holdout_removes_exact_train_eval_duplicates(tmp_path: Path) -> None:
    archive = [
        {
            "source_url": "https://example.com/archive",
            "date": "2020-01-01",
            "title": "Archive event",
            "turns": [
                {"speaker": "reporter", "text": "Repeated question?"},
                {"speaker": "trump", "text": "Repeated answer."},
            ],
        }
    ]
    current = [
        {
            "source_url": "https://example.com/current-train",
            "date": "2026-01-01",
            "title": "Train event",
            "turns": [
                {"speaker": "reporter", "text": "Unique train question?"},
                {"speaker": "trump", "text": "Unique train answer."},
            ],
        },
        {
            "source_url": "https://example.com/current-eval",
            "date": "2026-02-01",
            "title": "Eval event",
            "turns": [
                {"speaker": "reporter", "text": "Repeated question?"},
                {"speaker": "trump", "text": "Repeated answer."},
                {"speaker": "reporter", "text": "Unique eval question?"},
                {"speaker": "trump", "text": "Unique eval answer."},
            ],
        },
    ]

    receipt = export_current_holdout_sft(archive, current, output_directory=tmp_path)

    assert receipt["duplicates_removed"]["eval_or_train_eval_overlap"] == 1
    assert receipt["counts"]["eval"] == 1


def test_additional_training_corpus_cannot_move_or_enter_holdout(tmp_path: Path) -> None:
    archive = [
        {
            "source_url": "https://example.com/archive",
            "date": "2020-01-01",
            "title": "Archive",
            "turns": [
                {"speaker": "reporter", "text": "Old question?"},
                {"speaker": "trump", "text": "Old answer."},
            ],
        }
    ]
    current = [
        {
            "source_url": f"https://example.com/current-{month}",
            "date": f"2026-{month:02d}-01",
            "title": f"Current {month}",
            "turns": [
                {"speaker": "reporter", "text": f"Question {month}?"},
                {"speaker": "trump", "text": f"Answer {month}."},
            ],
        }
        for month in range(1, 5)
    ]
    additional = [
        {
            "source_url": "https://example.com/additional-march",
            "date": "2026-03-15",
            "title": "Extra March",
            "turns": [
                {"speaker": "reporter", "text": "Extra early?"},
                {"speaker": "trump", "text": "Extra early answer."},
            ],
        },
        {
            "source_url": "https://example.com/additional-april",
            "date": "2026-04-15",
            "title": "Extra April",
            "turns": [
                {"speaker": "reporter", "text": "Extra late?"},
                {"speaker": "trump", "text": "Extra late answer."},
            ],
        },
    ]

    receipt = export_current_holdout_sft(
        archive,
        current,
        additional_train_corpus=additional,
        output_directory=tmp_path,
        current_train_fraction=0.75,
    )

    assert receipt["cutoff_date"] == "2026-04-01"
    assert receipt["additional_train_transcripts"] == 1
    assert receipt["additional_transcripts_excluded_at_or_after_cutoff"] == 1
    train_manifest = (tmp_path / "final-dialogue-train.manifest.jsonl").read_text()
    eval_manifest = (tmp_path / "final-dialogue-eval.manifest.jsonl").read_text()
    auxiliary_eval_manifest = (
        tmp_path / "final-dialogue-auxiliary-eval.manifest.jsonl"
    ).read_text()
    assert "additional-march" in train_manifest
    assert "additional-april" not in train_manifest
    assert "additional-april" not in eval_manifest
    assert "additional-april" in auxiliary_eval_manifest
    assert receipt["counts"]["auxiliary_eval"] == 1
