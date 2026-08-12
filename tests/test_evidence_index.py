import json
from pathlib import Path

import pytest

from predict_trump.contracts import OperatorError
from predict_trump.evidence import write_evidence_artifact
from predict_trump.evidence_index import as_of, rebuild_index
from predict_trump.official_sources import fixture_rows_to_evidence
from predict_trump.source_registry import SourceRegistry


def test_sqlite_sidecar_rebuild_is_reproducible(tmp_path: Path) -> None:
    registry = SourceRegistry.load(Path("config/sources.toml"))
    rows = [
        {
            "document_number": "2026-TEST-1",
            "publication_date": "2026-01-03",
            "signing_date": "2026-01-02",
            "title": "Test order",
            "abstract": "A bounded official action.",
            "html_url": "https://www.federalregister.gov/documents/2026-TEST-1",
        }
    ]
    documents = fixture_rows_to_evidence(
        "federal_register_presidential_documents",
        rows,
        observed_at="2026-02-01T00:00:00Z",
    )
    manifest_path = tmp_path / "manifest.json"
    write_evidence_artifact(
        documents=documents,
        artifact_path=tmp_path / "evidence.jsonl",
        manifest_path=manifest_path,
        registry=registry,
        run_id="test-index-run",
    )
    persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert persisted_manifest["artifact_path"] == "evidence.jsonl"

    first = rebuild_index(manifest_path=manifest_path, index_path=tmp_path / "first.sqlite")
    second = rebuild_index(manifest_path=manifest_path, index_path=tmp_path / "second.sqlite")

    assert first["all_rows_query_hash"] == second["all_rows_query_hash"]

    rows_before_equivalent_offset = as_of(
        index_path=tmp_path / "first.sqlite",
        valid_time="2026-01-04T00:59:59+01:00",
        system_time="2026-01-31T19:00:00-05:00",
        corpus_manifest_hash=first["manifest_hash"],
    )
    rows_at_equivalent_offset = as_of(
        index_path=tmp_path / "first.sqlite",
        valid_time="2026-01-04T01:00:00+01:00",
        system_time="2026-01-31T19:00:00-05:00",
        corpus_manifest_hash=first["manifest_hash"],
    )

    assert rows_before_equivalent_offset == []
    assert len(rows_at_equivalent_offset) == 1

    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["registry_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(OperatorError, match="manifest content hash"):
        rebuild_index(manifest_path=manifest_path, index_path=tmp_path / "tampered.sqlite")
