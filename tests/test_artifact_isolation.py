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
