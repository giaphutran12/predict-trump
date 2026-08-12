import json

import pytest

from predict_trump.knowledge_graph import (
    TemporalRelationshipGraph,
    augment_records_with_graph,
    build_graph_conditioned_training_set,
    graph_retrieval_ablation,
)
from predict_trump.temporal_retrieval import TemporalBM25Index, retrieval_documents


def _record(prompt: dict, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "predict"},
            {"role": "user", "content": json.dumps(prompt)},
            {"role": "assistant", "content": answer},
        ]
    }


def _graph() -> tuple[TemporalRelationshipGraph, TemporalBM25Index]:
    train = [
        _record(
            {"event": "Meeting with President Xi Jinping", "reporter": "What about China?"},
            "President Xi understands tariffs.",
        ),
        _record(
            {"event": "Trade remarks", "reporter": "What about tariffs?"},
            "China has treated us unfairly.",
        ),
        _record(
            {"event": "Future meeting with President Xi Jinping", "reporter": "What about China?"},
            "President Xi called yesterday.",
        ),
    ]
    manifest = [
        {"date": "2025-01-01", "source_url": "https://example.com/1", "source": "test"},
        {"date": "2025-02-01", "source_url": "https://example.com/2", "source": "test"},
        {"date": "2026-02-01", "source_url": "https://example.com/3", "source": "test"},
    ]
    transcripts = [{"names": ["Xi, Jinping"], "title": "China trade", "subjects": []}]
    graph = TemporalRelationshipGraph.build(train, manifest, transcripts)
    lexical = TemporalBM25Index(retrieval_documents(train, manifest, []))
    return graph, lexical


def test_graph_strictly_excludes_future_relationship_evidence() -> None:
    graph, lexical = _graph()

    results = graph.search(
        "President Xi and China",
        cutoff="2026-01-01T00:00:00+00:00",
        lexical_index=lexical,
    )

    assert results
    assert all(row.document.published_at < "2026-01-01" for row in results)
    assert "https://example.com/3" not in {row.document.source_url for row in results}


def test_graph_context_is_cited_and_preserves_the_reference() -> None:
    graph, lexical = _graph()
    evaluation = [_record({"reporter": "Did President Xi call?"}, "Yes, he did.")]

    augmented, receipt = augment_records_with_graph(
        evaluation,
        [{"date": "2026-01-01"}],
        graph,
        lexical,
        top_k=2,
    )

    prompt = json.loads(augmented[0]["messages"][1]["content"])
    memory = prompt["relationship_memory_before_cutoff"]
    assert augmented[0]["messages"][2]["content"] == "Yes, he did."
    assert memory["query_entities"]
    assert memory["evidence"][0]["source_url"].startswith("https://example.com/")
    assert receipt["evidence_rows"] >= 1


def test_ablation_reports_novel_entity_lift_gate_without_forcing_a_pass() -> None:
    graph, lexical = _graph()
    evaluation = [
        _record({"reporter": "What about tariffs?"}, "President Xi understands.")
    ]

    report = graph_retrieval_ablation(
        evaluation,
        [{"date": "2026-01-01"}],
        graph,
        lexical,
        top_k=2,
    )

    assert report["metrics"]["graph_novel"]["eligible_examples"] == 1
    assert report["metrics"]["graph_novel"]["macro_recall"] == pytest.approx(1)
    assert report["graph_gate"]["passed"] is False


def test_graph_conditioned_training_uses_only_strictly_earlier_evidence() -> None:
    graph, _ = _graph()
    original = [
        _record(
            {"event": document.event, "reporter": document.reporter},
            document.trump_response,
        )
        for document in graph.documents
    ]
    manifest = [
        {
            "date": document.published_at,
            "source": document.source,
            "source_url": document.source_url,
        }
        for document in graph.documents
    ]

    records, rows, receipt = build_graph_conditioned_training_set(
        original,
        manifest,
        graph,
        max_augmented_examples=3,
    )

    conditioned = [
        (record, row)
        for record, row in zip(records, rows, strict=True)
        if row.get("graph_conditioned")
    ]
    assert conditioned
    for record, row in conditioned:
        prompt = json.loads(record["messages"][1]["content"])
        evidence = prompt["relationship_memory_before_cutoff"]["evidence"]
        assert all(item["published_at"] < row["date"] for item in evidence)
    assert receipt["output_examples"] == len(original) + len(conditioned)
