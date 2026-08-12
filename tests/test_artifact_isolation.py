from dataclasses import replace
from pathlib import Path

import pytest

from predict_trump.contracts import OperatorError
from predict_trump.evidence import EvidenceDocument, write_evidence_artifact
from predict_trump.source_registry import SourceRegistry


def test_discovery_only_text_cannot_enter_trainable_artifact(tmp_path: Path) -> None:
    registry = SourceRegistry.load(Path("config/sources.toml"))
    document = EvidenceDocument.create(
        logical_document_id="app-1",
        source_id="app_documents",
        source_url="https://www.presidency.ucsb.edu/documents/example",
        canonical_url="https://www.presidency.ucsb.edu/documents/example",
        document_type="statement",
        title="Discovery record",
        text="This text must remain isolated.",
        raw_snapshot_sha256="a" * 64,
        license_status="terms_review_required",
        allowed_roles=("discovery_metadata",),
        availability_evidence={"kind": "forward_only"},
        project_ingested_at="2026-01-01T00:00:00Z",
        retrieved_at="2026-01-01T00:00:00Z",
    )

    with pytest.raises(OperatorError) as caught:
        write_evidence_artifact(
            documents=[document],
            artifact_path=tmp_path / "evidence.jsonl",
            manifest_path=tmp_path / "manifest.json",
            registry=registry,
            run_id="isolation-test-run",
        )

    assert caught.value.error_code == "SOURCE_BLOCKED"
    assert not (tmp_path / "evidence.jsonl").exists()


def test_artifact_writer_accepts_declared_non_context_role(tmp_path: Path) -> None:
    loaded = SourceRegistry.load(Path("config/sources.toml"))
    source_id = "federal_register_presidential_documents"
    outcome_only = replace(loaded.sources[source_id], allowed_roles=("outcome",))
    registry = replace(loaded, sources={source_id: outcome_only})
    document = EvidenceDocument.create(
        logical_document_id="outcome-1",
        source_id=source_id,
        source_url="https://www.federalregister.gov/documents/outcome-1",
        canonical_url="https://www.federalregister.gov/documents/outcome-1",
        document_type="official_action",
        title="Outcome evidence",
        text="The authoritative outcome.",
        raw_snapshot_sha256="a" * 64,
        license_status="federal_public_record",
        allowed_roles=("outcome",),
        availability_evidence={"kind": "official_immutable_package"},
        public_available_at="2026-01-01T00:00:00Z",
        project_ingested_at="2026-01-02T00:00:00Z",
        retrieved_at="2026-01-02T00:00:00Z",
    )

    manifest = write_evidence_artifact(
        documents=[document],
        artifact_path=tmp_path / "outcome.jsonl",
        manifest_path=tmp_path / "outcome.manifest.json",
        registry=registry,
        run_id="outcome-only",
    )

    assert manifest["row_count"] == 1
