from pathlib import Path

import httpx
import pytest

from predict_trump.contracts import OperatorError
from predict_trump.official_sources import (
    discover_federal_register_documents,
    discover_govinfo_cpd_packages,
    federal_register_to_evidence,
    fixture_rows_to_evidence,
)


def test_live_govinfo_discovery_fails_closed_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOVINFO_API_KEY", raising=False)

    with pytest.raises(OperatorError) as caught:
        discover_govinfo_cpd_packages("2026-01-01", "2026-01-02")

    assert caught.value.error_code == "MISSING_CREDENTIAL"


def test_official_source_discovery_rejects_bad_dates_before_request() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for discover in (discover_govinfo_cpd_packages, discover_federal_register_documents):
            with pytest.raises(ValueError, match="YYYY-MM-DD"):
                discover("2026/01/01", "2026-01-02", client=client)
            with pytest.raises(ValueError, match="later"):
                discover("2026-01-03", "2026-01-02", client=client)
    assert requests == []


def test_federal_register_discovery_paginates_and_sorts() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "results": [{"document_number": "B", "publication_date": "2026-01-02"}],
                    "next_page_url": "https://www.federalregister.gov/api/v1/presidential-documents.json?page=2",
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [{"document_number": "A", "publication_date": "2026-01-01"}],
                "next_page_url": None,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows, receipt = discover_federal_register_documents(
            "2026-01-01", "2026-01-02", client=client
        )

    assert [row["document_number"] for row in rows] == ["A", "B"]
    assert receipt["page_chain"] == [1, 2]
    assert requests[0].url.params["conditions[president]"] == "donald-trump"


def test_federal_register_discovery_bounds_repeated_pagination() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [],
                "next_page_url": "https://www.federalregister.gov/api/v1/presidential-documents.json?page=2",
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(ValueError, match="repeated"),
    ):
        discover_federal_register_documents("2026-01-01", "2026-01-02", client=client, max_pages=3)


def test_federal_register_normalization_has_action_timestamps_and_hashes() -> None:
    row = {
        "document_number": "2026-TEST",
        "publication_date": "2026-01-03",
        "signing_date": "2026-01-02",
        "title": "Trade order",
        "abstract": "The order changes tariff policy.",
        "html_url": "https://www.federalregister.gov/documents/2026-TEST",
    }

    evidence = federal_register_to_evidence(
        row,
        retrieved_at="2026-02-01T00:00:00Z",
        project_ingested_at="2026-02-01T00:00:00Z",
    )

    assert evidence.document_type == "official_action"
    assert evidence.event_time == "2026-01-02T23:59:59.999999Z"
    assert evidence.public_available_at == "2026-01-03T23:59:59.999999Z"
    assert len(evidence.content_sha256) == 64


def test_bundled_official_fixtures_normalize_end_to_end() -> None:
    import json

    rows = json.loads(
        Path("src/predict_trump/fixtures/federal-register.json").read_text(encoding="utf-8")
    )
    documents = fixture_rows_to_evidence(
        "federal_register_presidential_documents",
        rows,
        observed_at="2026-08-12T12:00:00Z",
    )

    assert len(documents) == 2
    assert all(item.source_id == "federal_register_presidential_documents" for item in documents)
