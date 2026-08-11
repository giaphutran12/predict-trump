from pathlib import Path

from predict_trump.archive import enrich_archive_dates, parse_archive_result


def test_parses_labeled_archive_question_and_answer() -> None:
    result = {
        "url": "https://trumpwhitehouse.archives.gov/example/",
        "title": "Remarks by President Trump – The White House",
        "text": {
            "type": "document",
            "children": [
                {"type": "heading", "level": 1, "text": "Remarks by President Trump"},
                {"type": "paragraph", "text": "Issued on: September 22, 2020"},
                {"type": "paragraph", "text": "Q    What happens next?"},
                {"type": "paragraph", "text": "THE PRESIDENT:  We will see."},
                {"type": "paragraph", "text": "It will be very interesting."},
                {"type": "paragraph", "text": "END"},
            ],
        },
    }

    parsed = parse_archive_result(result)

    assert parsed is not None
    assert parsed["date"] == "2020-09-22"
    assert parsed["turns"] == [
        {"speaker": "reporter", "text": "What happens next?"},
        {"speaker": "trump", "text": "We will see. It will be very interesting."},
    ]


def test_rejects_speech_without_reporter_turn() -> None:
    result = {
        "url": "https://example.com",
        "text": {
            "type": "document",
            "children": [
                {"type": "paragraph", "text": "THE PRESIDENT: Hello."},
            ],
        },
    }

    assert parse_archive_result(result) is None


def test_enriches_missing_date_from_official_sitemap_month(tmp_path: Path) -> None:
    corpus = [{"source_url": "https://example.com/a", "date": None, "turns": []}]
    manifest = [{"source_url": "https://example.com/a", "published_month": "2019-07"}]

    receipt = enrich_archive_dates(corpus, manifest, output_path=tmp_path / "corpus.jsonl")

    assert receipt["month_precision"] == 1
    assert '"date": "2019-07-01"' in (tmp_path / "corpus.jsonl").read_text()
    assert '"chronology_bucket": "2019-07"' in (tmp_path / "corpus.jsonl").read_text()
