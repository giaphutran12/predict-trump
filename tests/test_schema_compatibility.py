import json
from pathlib import Path

import pytest

from predict_trump.evidence import EvidenceDocument
from predict_trump.evidence_index import rebuild_index
from predict_trump.migrations import (
    detect_artifact_schema,
    migration_apply,
    migration_check,
)
from predict_trump.source_registry import SourceRegistry


def _legacy_row() -> dict:
    return {
        "source": "govinfo_compilation_of_presidential_documents",
        "package_id": "DCPD-LEGACY",
        "source_url": "https://www.govinfo.gov/app/details/DCPD-LEGACY",
        "date": "2026-01-01",
        "title": "Exchange With Reporters",
        "turns": [
            {"speaker": "reporter", "text": "Question?"},
            {"speaker": "trump", "text": "Answer."},
        ],
    }


def test_v1_migration_is_explicit_and_non_destructive(tmp_path: Path) -> None:
    source = tmp_path / "legacy.jsonl"
    source.write_text(json.dumps(_legacy_row()) + "\n", encoding="utf-8")
    before = source.read_bytes()

    check = migration_check(source)
    receipt = migration_apply(
        source=source,
        destination=tmp_path / "evidence-v2.jsonl",
        receipt_path=tmp_path / "migration-receipt.json",
        registry=SourceRegistry.load(Path("config/sources.toml")),
    )

    assert check["source_schema"] == "legacy-govinfo-dialogue-v1"
    assert receipt["original_retained"] is True
    assert source.read_bytes() == before
    row = json.loads((tmp_path / "evidence-v2.jsonl").read_text().splitlines()[0])
    assert EvidenceDocument.from_dict(row).schema_version == "2.0"
    assert Path(receipt["manifest_path"]).exists()
    assert receipt["manifest_hash"]
    rebuilt = rebuild_index(
        manifest_path=Path(receipt["manifest_path"]),
        index_path=tmp_path / "migrated.sqlite",
    )
    assert rebuilt["rows"] == 1


def test_unknown_schema_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "future.jsonl"
    path.write_text('{"schema_version":"99.0"}\n', encoding="utf-8")

    with pytest.raises(Exception, match="UNKNOWN_SCHEMA_VERSION"):
        detect_artifact_schema(path)


def test_migration_rejects_empty_and_mixed_schema_before_writing(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    destination = tmp_path / "evidence-v2.jsonl"
    receipt_path = tmp_path / "receipt.json"
    registry = SourceRegistry.load(Path("config/sources.toml"))

    with pytest.raises(Exception, match="cannot be migrated"):
        migration_apply(
            source=empty,
            destination=destination,
            receipt_path=receipt_path,
            registry=registry,
        )
    assert not destination.exists()
    assert not receipt_path.exists()

    mixed = tmp_path / "mixed.jsonl"
    evidence = EvidenceDocument.create(
        logical_document_id="v2",
        source_id="govinfo_cpd",
        source_url="https://www.govinfo.gov/v2",
        canonical_url="https://www.govinfo.gov/v2",
        document_type="statement",
        title="v2",
        text="v2",
        raw_snapshot_sha256="a" * 64,
        license_status="federal_public_record",
        allowed_roles=("trainable_context",),
        availability_evidence={"kind": "forward_migration_only"},
        project_ingested_at="2026-01-02T00:00:00Z",
        retrieved_at="2026-01-02T00:00:00Z",
    )
    mixed.write_text(
        json.dumps(_legacy_row()) + "\n" + json.dumps(evidence.to_dict()) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="mixed schemas"):
        detect_artifact_schema(mixed)
