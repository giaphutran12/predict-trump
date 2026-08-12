import json

from predict_trump.temporal_retrieval import (
    RetrievalDocument,
    RetrievalTarget,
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


def test_post_cutoff_append_cannot_change_earlier_bm25_statistics_or_rank() -> None:
    old = [
        RetrievalDocument(
            document_id="old-a",
            source="govinfo_cpd",
            source_url=None,
            published_at="2026-01-01T00:00:00Z",
            text="reciprocal tariff policy",
            display_text="Old A",
            content_sha256="a" * 64,
        ),
        RetrievalDocument(
            document_id="old-b",
            source="govinfo_cpd",
            source_url=None,
            published_at="2026-01-02T00:00:00Z",
            text="tariff negotiation",
            display_text="Old B",
            content_sha256="b" * 64,
        ),
    ]
    future = RetrievalDocument(
        document_id="future",
        source="govinfo_cpd",
        source_url=None,
        published_at="2026-03-01T00:00:00Z",
        text="tariff tariff tariff reciprocal",
        display_text="Future",
        content_sha256="c" * 64,
    )

    before, before_receipt = TemporalBM25Index(old).search_with_receipt(
        "reciprocal tariff", cutoff="2026-02-01T00:00:00Z"
    )
    after, after_receipt = TemporalBM25Index([*old, future]).search_with_receipt(
        "reciprocal tariff", cutoff="2026-02-01T00:00:00Z"
    )

    assert [(score, row.document_id) for score, row in before] == [
        (score, row.document_id) for score, row in after
    ]
    assert before_receipt == after_receipt


def test_evidence_v2_cutoff_is_inclusive_and_requires_system_availability() -> None:
    document = RetrievalDocument(
        document_id="v2",
        source="govinfo_cpd",
        source_url=None,
        published_at="2026-01-01T00:00:00Z",
        public_available_at="2026-01-02T00:00:00Z",
        project_ingested_at="2026-01-03T00:00:00Z",
        text="tariff policy",
        display_text="Tariff policy",
    )
    index = TemporalBM25Index([document])

    assert index.search("tariff", cutoff="2026-01-02T00:00:00Z") == []
    assert [
        row.document_id
        for _, row in index.search(
            "tariff",
            cutoff="2026-01-02T00:00:00Z",
            system_time="2026-01-03T00:00:00Z",
        )
    ] == ["v2"]


def test_evidence_v2_retrieval_applies_valid_and_system_intervals() -> None:
    document = RetrievalDocument(
        document_id="corrected-v2",
        source="govinfo_cpd",
        source_url=None,
        published_at="2026-01-01T00:00:00Z",
        public_available_at="2026-01-01T00:00:00Z",
        project_ingested_at="2026-01-02T00:00:00Z",
        valid_from="2026-01-03T00:00:00Z",
        valid_to="2026-01-05T00:00:00Z",
        system_seen_from="2026-01-04T00:00:00Z",
        system_seen_to="2026-01-06T00:00:00Z",
        text="tariff policy correction",
        display_text="Correction",
    )
    index = TemporalBM25Index([document])

    assert (
        index.search("tariff", cutoff="2026-01-02T00:00:00Z", system_time="2026-01-04T00:00:00Z")
        == []
    )
    assert [
        row.document_id
        for _, row in index.search(
            "tariff", cutoff="2026-01-03T00:00:00Z", system_time="2026-01-04T00:00:00Z"
        )
    ] == ["corrected-v2"]
    assert (
        index.search("tariff", cutoff="2026-01-05T00:00:00Z", system_time="2026-01-04T00:00:00Z")
        == []
    )
    assert (
        index.search("tariff", cutoff="2026-01-04T00:00:00Z", system_time="2026-01-06T00:00:00Z")
        == []
    )


def test_target_aware_filter_rejects_resolution_and_post_decision_action() -> None:
    documents = [
        RetrievalDocument(
            document_id="resolution",
            source="federal_register_presidential_documents",
            source_url=None,
            published_at="2026-01-04T00:00:00Z",
            event_time="2026-01-04T00:00:00Z",
            document_type="official_action",
            text="tariff order signed",
            display_text="Resolution",
        ),
        RetrievalDocument(
            document_id="summary",
            source="govinfo_cpd",
            source_url=None,
            published_at="2026-01-03T00:00:00Z",
            text="the tariff question resolved yes",
            display_text="Summary",
            reveals_outcome=True,
        ),
        RetrievalDocument(
            document_id="post-decision-action",
            source="federal_register_presidential_documents",
            source_url=None,
            published_at="2026-01-05T00:00:00Z",
            event_time="2026-01-05T00:00:00Z",
            document_type="official_action",
            text="tariff implementation action",
            display_text="Post-decision action",
        ),
        RetrievalDocument(
            document_id="post-decision-without-event-time",
            source="federal_register_presidential_documents",
            source_url=None,
            published_at="2026-01-06T00:00:00Z",
            document_type="official_action",
            text="tariff order published",
            display_text="Post-decision publication",
        ),
        RetrievalDocument(
            document_id="safe",
            source="govinfo_cpd",
            source_url=None,
            published_at="2026-01-02T00:00:00Z",
            text="tariff negotiations continue",
            display_text="Safe",
        ),
    ]
    target = RetrievalTarget(
        condition_id="condition",
        decision_boundary="2026-01-04T00:00:00Z",
        resolution_evidence_ids=frozenset({"resolution"}),
    )

    results, receipt = TemporalBM25Index(documents).search_with_receipt(
        "tariff", cutoff="2026-01-10T00:00:00Z", target=target
    )

    assert [row.document_id for _, row in results] == ["safe"]
    assert receipt["excluded_by_reason"] == {
        "POST_DECISION_OFFICIAL_ACTION": 2,
        "SEMANTIC_OUTCOME_SUMMARY": 1,
        "TARGET_RESOLUTION_EVIDENCE": 1,
    }
