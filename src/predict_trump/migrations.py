from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .atomic_io import read_jsonl, write_immutable_json, write_immutable_jsonl
from .contracts import OperatorError, canonical_sha256, sha256_bytes
from .evidence import EvidenceDocument


def detect_artifact_schema(path: Path) -> str:
    first = next(read_jsonl(path), None)
    if first is None:
        return "empty"
    if first.get("schema_version") == "2.0":
        return "evidence-v2"
    if first.get("source") == "govinfo_compilation_of_presidential_documents" and first.get(
        "turns"
    ):
        return "legacy-govinfo-dialogue-v1"
    raise OperatorError(
        error_code="UNKNOWN_SCHEMA_VERSION",
        problem=f"artifact schema is unknown for {path}",
        cause="the first row does not match a supported v1 or v2 golden shape",
        fix="retain the original and add an explicit reader before migration",
        exit_code=5,
        receipt_path=path,
    )


def migration_check(path: Path) -> dict[str, Any]:
    schema = detect_artifact_schema(path)
    input_hash = sha256_bytes(path.read_bytes())
    rows = sum(1 for _ in read_jsonl(path))
    return {
        "migration_schema_version": "v1-to-v2-check-v1",
        "source_path": str(path),
        "source_schema": schema,
        "source_sha256": input_hash,
        "rows": rows,
        "migration_required": schema == "legacy-govinfo-dialogue-v1",
        "in_place_mutation": False,
        "estimated_storage_amplification": 2.0 if schema.startswith("legacy") else 1.0,
    }


def _upcast_govinfo(row: dict[str, Any], *, migrated_at: str) -> EvidenceDocument:
    package_id = str(row.get("package_id") or canonical_sha256(row)[:16])
    text = "\n".join(
        f"{turn.get('speaker')}: {turn.get('text')}" for turn in row.get("turns") or []
    )
    source_url = str(row.get("source_url") or "https://www.govinfo.gov/")
    date = str(row.get("date") or migrated_at)
    return EvidenceDocument.create(
        logical_document_id=package_id,
        source_id="govinfo_cpd",
        source_url=source_url,
        canonical_url=source_url,
        document_type="exchange",
        title=str(row.get("title") or package_id),
        text=text,
        raw_snapshot_sha256=canonical_sha256(row),
        license_status="federal_public_record",
        allowed_roles=("trainable_context", "action_evidence"),
        availability_evidence={
            "kind": "forward_migration_only",
            "historical_eligibility": "forward_only_from_project_ingestion",
        },
        project_ingested_at=migrated_at,
        retrieved_at=migrated_at,
        public_available_at=migrated_at,
        event_time=date,
        published_at=date,
        system_seen_from=migrated_at,
        date_precision=str(row.get("date_precision") or "day"),
        timezone_assumption="UTC conservative end-of-day",
        provenance=({"legacy_schema": "govinfo-dialogue-v1", "package_id": package_id},),
    )


def migration_apply(*, source: Path, destination: Path, receipt_path: Path) -> dict[str, Any]:
    check = migration_check(source)
    if check["source_schema"] == "evidence-v2":
        raise OperatorError(
            error_code="MIGRATION_NOT_REQUIRED",
            problem="artifact is already evidence v2",
            cause="migration would only duplicate the same schema",
            fix="use artifacts inspect instead",
            exit_code=2,
            receipt_path=source,
        )
    migrated_at = datetime.now(UTC).isoformat()
    documents = [_upcast_govinfo(row, migrated_at=migrated_at) for row in read_jsonl(source)]
    output_hash, count = write_immutable_jsonl(destination, (item.to_dict() for item in documents))
    receipt = {
        **check,
        "migration_schema_version": "v1-to-v2-receipt-v1",
        "destination_path": str(destination),
        "destination_sha256": output_hash,
        "destination_rows": count,
        "original_retained": True,
        "rollback": f"continue selecting {source}",
    }
    receipt["receipt_hash"] = canonical_sha256(receipt)
    write_immutable_json(receipt_path, receipt)
    return receipt


def inspect_artifact(path: Path) -> dict[str, Any]:
    if path.suffix == ".jsonl":
        rows = sum(1 for _ in read_jsonl(path))
        schema = detect_artifact_schema(path)
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = 1
        schema = str(value.get("schema_version") or value.get("migration_schema_version") or "json")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_bytes(path.read_bytes()),
        "rows": rows,
        "schema": schema,
    }
