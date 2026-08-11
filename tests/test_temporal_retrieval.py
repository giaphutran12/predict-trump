import json

from predict_trump.temporal_retrieval import (
    RetrievalDocument,
    TemporalBM25Index,
    augment_records_with_retrieval,
)


def _record(prompt: str, answer: str = "Reference") -> dict:
    return {
        "messages": [
            {"role": "system", "content": "predict"},
            {"role": "user", "content": json.dumps({"reporter": prompt})},
            {"role": "assistant", "content": answer},
        ]
    }


def test_temporal_retrieval_excludes_documents_at_or_after_cutoff() -> None:
    documents = [
        RetrievalDocument(
            document_id="old",
            source="truth_social",
            source_url=None,
            published_at="2026-01-01T00:00:00Z",
            text="China tariffs",
            display_text="Old China tariffs",
        ),
        RetrievalDocument(
            document_id="future",
            source="truth_social",
            source_url=None,
            published_at="2026-02-02T00:00:00Z",
            text="China tariffs",
            display_text="Future China tariffs",
        ),
    ]
    index = TemporalBM25Index(documents)

    results = index.search("China tariffs", cutoff="2026-02-01T00:00:00Z")

    assert [document.document_id for _, document in results] == ["old"]


def test_augmentation_preserves_reference_and_adds_sourced_context() -> None:
    document = RetrievalDocument(
        document_id="old",
        source="truth_social",
        source_url="https://example.com/post",
        published_at="2026-01-01T00:00:00Z",
        text="China tariffs",
        display_text="A post about China tariffs",
    )
    records, receipt = augment_records_with_retrieval(
        [_record("What about China tariffs?")],
        [{"date": "2026-02-01"}],
        TemporalBM25Index([document]),
    )

    prompt = json.loads(records[0]["messages"][1]["content"])
    assert records[0]["messages"][2]["content"] == "Reference"
    assert prompt["retrieved_context_before_cutoff"][0]["source"] == "truth_social"
    assert receipt["retrieved_by_source"] == {"truth_social": 1}
