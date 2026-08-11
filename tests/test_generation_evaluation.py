import pytest

from predict_trump.generation_evaluation import (
    combine_evaluation_sets,
    evaluate_generations,
    event_balanced_sample,
    nearest_question_predictions,
    paired_generation_comparison,
    score_generation,
)


def test_combines_evaluation_sets_with_segment_boundaries() -> None:
    records, manifest, receipt = combine_evaluation_sets(
        [
            ("primary", [{"id": 1}], [{"event": "a"}]),
            ("auxiliary", [{"id": 2}, {"id": 3}], [{"event": "b"}, {"event": "c"}]),
        ]
    )

    assert [row["id"] for row in records] == [1, 2, 3]
    assert len(manifest) == 3
    assert receipt["segments"][1]["start_index"] == 1
    assert receipt["segments"][1]["end_index_exclusive"] == 3


def test_event_balanced_sample_spans_chronology_and_limits_event_dominance() -> None:
    records = [{"id": index} for index in range(12)]
    manifest = [
        {
            "date": f"2026-0{event + 1}-01",
            "source_url": f"https://example.com/event-{event}",
        }
        for event, count in enumerate((6, 3, 2, 1))
        for _ in range(count)
    ]

    sampled, sampled_manifest, receipt = event_balanced_sample(
        records, manifest, limit=6
    )

    assert len(sampled) == 6
    assert len(sampled_manifest) == 6
    assert receipt["source_events"] == 4
    assert receipt["date_start"] == "2026-01-01"
    assert receipt["date_end"] == "2026-04-01"
    assert receipt["maximum_records_per_event"] == 2


def test_paired_comparison_can_cluster_bootstrap_by_event() -> None:
    candidate = [
        {"eval_index": index, "reference": "good answer", "prediction": "good answer"}
        for index in range(4)
    ]
    baseline = [
        {"eval_index": index, "reference": "good answer", "prediction": "bad"}
        for index in range(4)
    ]

    report = paired_generation_comparison(
        candidate,
        baseline,
        groups={0: "event-a", 1: "event-a", 2: "event-b", 3: "event-b"},
        bootstrap_samples=100,
    )

    unigram = report["metrics"]["unigram_f1"]
    assert unigram["bootstrap_unit"] == "source_event"
    assert unigram["bootstrap_groups"] == 2


def _record(prompt: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "predict"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def test_exact_generation_scores_one() -> None:
    scores = score_generation("China paid 10 dollars", "China paid 10 dollars")
    assert scores["unigram_f1"] == pytest.approx(1)
    assert scores["content_unigram_f1"] == pytest.approx(1)
    assert scores["bigram_f1"] == pytest.approx(1)
    assert scores["rouge_l_f1"] == pytest.approx(1)
    assert scores["number_recall"] == pytest.approx(1)


def test_retrieval_uses_closest_question() -> None:
    train = [
        _record("question about China tariffs", "China answer"),
        _record("question about the border wall", "Border answer"),
    ]
    evaluation = [_record("reporter asks about China trade tariffs", "Reference")]

    predictions = nearest_question_predictions(train, evaluation)

    assert predictions[0]["prediction"] == "China answer"
    assert evaluate_generations(predictions)["examples"] == 1


def test_paired_comparison_reports_positive_exact_match_delta() -> None:
    candidate = [
        {"eval_index": 0, "reference": "China paid ten", "prediction": "China paid ten"},
        {"eval_index": 1, "reference": "Border is secure", "prediction": "Border is secure"},
    ]
    baseline = [
        {"eval_index": 0, "reference": "China paid ten", "prediction": "Nothing"},
        {"eval_index": 1, "reference": "Border is secure", "prediction": "Different"},
    ]

    report = paired_generation_comparison(
        candidate, baseline, bootstrap_samples=100, seed=1
    )

    assert report["shared_examples"] == 2
    assert report["metrics"]["unigram_f1"]["mean_delta"] > 0
    assert report["metrics"]["unigram_f1"]["wins"] == 2
