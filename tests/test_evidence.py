from pathlib import Path

import pytest

from predict_trump.evidence import EvidenceDocument, parse_instant, write_evidence_artifact
from predict_trump.evidence_index import as_of, rebuild_index
from predict_trump.source_registry import SourceRegistry


def _document(
    *,
    logical_id: str = "doc-1",
    text: str = "Tariff review",
    public_at: str = "2026-01-01T00:00:00Z",
    ingested_at: str = "2026-01-02T00:00:00Z",
    evidence_kind: str = "official_immutable_package",
    valid_to: str | None = None,
    system_to: str | None = None,
    supersedes: str | None = None,
) -> EvidenceDocument:
    return EvidenceDocument.create(
        logical_document_id=logical_id,
        source_id="govinfo_cpd",
        source_url=f"https://www.govinfo.gov/app/details/{logical_id}",
        canonical_url=f"https://www.govinfo.gov/app/details/{logical_id}",
        document_type="statement",
        title="Test document",
        text=text,
        raw_snapshot_sha256="a" * 64,
        license_status="federal_public_record",
        allowed_roles=("trainable_context", "action_evidence"),
        availability_evidence={"kind": evidence_kind},
        public_available_at=public_at,
        project_ingested_at=ingested_at,
        retrieved_at=ingested_at,
        published_at=public_at,
        valid_from=public_at,
        valid_to=valid_to,
        system_seen_from=ingested_at,
        system_seen_to=system_to,
        supersedes_document_id=supersedes,
    )


def test_bitemporal_boundaries_are_inclusive_and_fail_closed() -> None:
    document = _document()

    assert not document.eligible_at(
        valid_time="2025-12-31T23:59:59Z", system_time="2026-01-02T00:00:00Z"
    )
    assert not document.eligible_at(
        valid_time="2026-01-01T00:00:00Z", system_time="2026-01-01T23:59:59Z"
    )
    assert document.eligible_at(
        valid_time="2026-01-01T00:00:00Z", system_time="2026-01-02T00:00:00Z"
    )

    with pytest.raises(ValueError, match="timezone"):
        parse_instant("2026-01-01T12:00:00", field_name="cutoff")


def test_date_only_uses_conservative_end_of_day_boundary() -> None:
    parsed = parse_instant("2024-02-29", field_name="published_at")

    assert parsed.isoformat() == "2024-02-29T23:59:59.999999+00:00"


def test_historical_edit_without_byte_evidence_becomes_forward_only() -> None:
    document = _document(
        public_at="2020-01-01T00:00:00Z",
        ingested_at="2026-01-02T00:00:00Z",
        evidence_kind="source_publication_metadata_only",
    )

    assert document.public_available_at == "2026-01-02T00:00:00Z"
    assert (
        document.availability_evidence["historical_eligibility"]
        == "forward_only_from_project_ingestion"
    )


def test_correction_versions_remain_queryable_at_their_own_cutoffs(tmp_path: Path) -> None:
    old = _document(
        text="Original",
        valid_to="2026-01-05T00:00:00Z",
        system_to="2026-01-06T00:00:00Z",
    )
    corrected = _document(
        text="Corrected",
        public_at="2026-01-05T00:00:00Z",
        ingested_at="2026-01-06T00:00:00Z",
        supersedes=old.document_version_id,
    )

    assert old.eligible_at(valid_time="2026-01-04T00:00:00Z", system_time="2026-01-05T00:00:00Z")
    assert not corrected.eligible_at(
        valid_time="2026-01-04T00:00:00Z", system_time="2026-01-05T00:00:00Z"
    )
    assert corrected.supersedes_document_id == old.document_version_id

    registry = SourceRegistry.load(Path("config/sources.toml"))
    artifact = tmp_path / "evidence.jsonl"
    manifest_path = tmp_path / "evidence.manifest.json"
    manifest = write_evidence_artifact(
        documents=[old, corrected],
        artifact_path=artifact,
        manifest_path=manifest_path,
        registry=registry,
        run_id="test-correction-run",
    )
    index = tmp_path / "index.sqlite"
    rebuild_index(manifest_path=manifest_path, index_path=index)
    rows = as_of(
        index_path=index,
        valid_time="2026-01-04T00:00:00Z",
        system_time="2026-01-05T00:00:00Z",
        corpus_manifest_hash=manifest["manifest_hash"],
    )

    assert [row["text"] for row in rows] == ["Original"]


def test_unknown_evidence_schema_fails_closed() -> None:
    with pytest.raises(ValueError, match="UNKNOWN_SCHEMA_VERSION"):
        EvidenceDocument.from_dict({"schema_version": "99.0"})


def test_deserialized_temporal_fields_are_canonicalized() -> None:
    document = _document(
        text="Canonical",
        public_at="2026-01-05",
        ingested_at="2026-01-06T01:00:00+01:00",
    )

    row = document.to_dict()
    row["public_available_at"] = "2026-01-05"
    row["project_ingested_at"] = "2026-01-06T01:00:00+01:00"
    restored = EvidenceDocument.from_dict(row)

    assert restored.public_available_at == "2026-01-05T23:59:59.999999Z"
    assert restored.project_ingested_at == "2026-01-06T00:00:00Z"
