import json
from pathlib import Path

import pytest

from predict_trump.evidence import EvidenceDocument
from predict_trump.migrations import (
    detect_artifact_schema,
    migration_apply,
    migration_check,
)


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
    )

    assert check["source_schema"] == "legacy-govinfo-dialogue-v1"
    assert receipt["original_retained"] is True
    assert source.read_bytes() == before
    row = json.loads((tmp_path / "evidence-v2.jsonl").read_text().splitlines()[0])
    assert EvidenceDocument.from_dict(row).schema_version == "2.0"


def test_unknown_schema_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "future.jsonl"
    path.write_text('{"schema_version":"99.0"}\n', encoding="utf-8")

    with pytest.raises(Exception, match="UNKNOWN_SCHEMA_VERSION"):
        detect_artifact_schema(path)
