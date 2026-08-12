from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .atomic_io import write_immutable_json, write_immutable_jsonl
from .contracts import (
    CUTOFF_POLICY_VERSION,
    SCHEMA_VERSION,
    UnknownSchemaVersionError,
    canonical_sha256,
)
from .source_registry import SourceRegistry

logger = logging.getLogger(__name__)
DOCUMENT_TYPES = {
    "statement",
    "exchange",
    "pool_report",
    "post",
    "official_action",
    "external_event",
}
HISTORICAL_BYTE_EVIDENCE = {
    "official_immutable_package",
    "contemporaneous_archive_capture",
    "trustworthy_revision_record",
}


def parse_instant(
    value: str | None,
    *,
    field_name: str,
    date_only_timezone: str = "UTC",
) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty timestamp")
    normalized = value.strip()
    if len(normalized) == 10:
        try:
            parsed_date = date.fromisoformat(normalized)
            return datetime.combine(
                parsed_date,
                time(23, 59, 59, 999999),
                tzinfo=ZoneInfo(date_only_timezone),
            ).astimezone(UTC)
        except (ValueError, KeyError) as error:
            raise ValueError(f"{field_name} has an invalid date-only value") from error
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as error:
        raise ValueError(f"{field_name} must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
    return parsed.astimezone(UTC)


def instant_text(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z") if value else None


@dataclass(frozen=True)
class EvidenceDocument:
    logical_document_id: str
    document_version_id: str
    source_id: str
    source_url: str
    canonical_url: str
    document_type: str
    title: str
    text: str
    public_available_at: str
    project_ingested_at: str
    retrieved_at: str
    content_sha256: str
    raw_snapshot_sha256: str
    license_status: str
    allowed_roles: tuple[str, ...]
    availability_evidence: dict[str, Any]
    event_time: str | None = None
    published_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    system_seen_from: str | None = None
    system_seen_to: str | None = None
    corrected_at: str | None = None
    supersedes_document_id: str | None = None
    date_precision: str = "instant"
    timezone_assumption: str | None = None
    speakers: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    provenance: tuple[dict[str, Any], ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        if self.document_type not in DOCUMENT_TYPES:
            raise ValueError(f"unsupported document_type {self.document_type}")
        for name in (
            "logical_document_id",
            "document_version_id",
            "source_id",
            "source_url",
            "canonical_url",
            "title",
            "content_sha256",
            "raw_snapshot_sha256",
            "license_status",
        ):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} is required")
        if not self.allowed_roles:
            raise ValueError("allowed_roles is required")
        parsed = {
            name: parse_instant(getattr(self, name), field_name=name)
            for name in (
                "event_time",
                "published_at",
                "valid_from",
                "valid_to",
                "system_seen_from",
                "system_seen_to",
                "public_available_at",
                "project_ingested_at",
                "retrieved_at",
                "corrected_at",
            )
        }
        if (
            parsed["valid_to"]
            and parsed["valid_from"]
            and parsed["valid_to"] <= parsed["valid_from"]
        ):
            raise ValueError("valid_to must be later than valid_from")
        if (
            parsed["system_seen_to"]
            and parsed["system_seen_from"]
            and parsed["system_seen_to"] <= parsed["system_seen_from"]
        ):
            raise ValueError("system_seen_to must be later than system_seen_from")
        evidence_kind = str(self.availability_evidence.get("kind") or "")
        if not evidence_kind:
            raise ValueError("availability_evidence.kind is required")
        if (
            evidence_kind not in HISTORICAL_BYTE_EVIDENCE
            and parsed["public_available_at"] < parsed["project_ingested_at"]
        ):
            raise ValueError(
                "historical public_available_at requires immutable-package, archive, or revision evidence"
            )

    @classmethod
    def create(
        cls,
        *,
        logical_document_id: str,
        source_id: str,
        source_url: str,
        canonical_url: str,
        document_type: str,
        title: str,
        text: str,
        raw_snapshot_sha256: str,
        license_status: str,
        allowed_roles: tuple[str, ...],
        availability_evidence: dict[str, Any],
        project_ingested_at: str,
        retrieved_at: str,
        public_available_at: str | None = None,
        **values: Any,
    ) -> EvidenceDocument:
        from .contracts import sha256_bytes

        content_hash = sha256_bytes(text.encode("utf-8"))
        evidence_kind = str(availability_evidence.get("kind") or "")
        effective_public = public_available_at or project_ingested_at
        if evidence_kind not in HISTORICAL_BYTE_EVIDENCE:
            effective_public = project_ingested_at
            availability_evidence = {
                **availability_evidence,
                "historical_eligibility": "forward_only_from_project_ingestion",
            }
        version_id = f"{source_id}:{logical_document_id}:{content_hash[:16]}"
        time_fields = {
            name: instant_text(parse_instant(value, field_name=name))
            for name, value in values.items()
            if name
            in {
                "event_time",
                "published_at",
                "valid_from",
                "valid_to",
                "system_seen_from",
                "system_seen_to",
                "corrected_at",
            }
            and value is not None
        }
        values = {**values, **time_fields}
        return cls(
            logical_document_id=logical_document_id,
            document_version_id=version_id,
            source_id=source_id,
            source_url=source_url,
            canonical_url=canonical_url,
            document_type=document_type,
            title=title,
            text=text,
            public_available_at=instant_text(
                parse_instant(effective_public, field_name="public_available_at")
            ),
            project_ingested_at=instant_text(
                parse_instant(project_ingested_at, field_name="project_ingested_at")
            ),
            retrieved_at=instant_text(parse_instant(retrieved_at, field_name="retrieved_at")),
            content_sha256=content_hash,
            raw_snapshot_sha256=raw_snapshot_sha256,
            license_status=license_status,
            allowed_roles=allowed_roles,
            availability_evidence=availability_evidence,
            **values,
        )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> EvidenceDocument:
        version = value.get("schema_version")
        if version != SCHEMA_VERSION:
            raise UnknownSchemaVersionError(f"UNKNOWN_SCHEMA_VERSION {version}")
        fields = dict(value)
        fields.pop("schema_version", None)
        for name in ("allowed_roles", "speakers", "entities", "provenance"):
            if name in fields:
                fields[name] = tuple(fields[name])
        for name in (
            "event_time",
            "published_at",
            "valid_from",
            "valid_to",
            "system_seen_from",
            "system_seen_to",
            "public_available_at",
            "project_ingested_at",
            "retrieved_at",
            "corrected_at",
        ):
            if fields.get(name) is not None:
                fields[name] = instant_text(parse_instant(fields[name], field_name=name))
        return cls(**fields)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def eligible_at(self, *, valid_time: str, system_time: str) -> bool:
        valid = parse_instant(valid_time, field_name="valid_time")
        system = parse_instant(system_time, field_name="system_time")
        public = parse_instant(self.public_available_at, field_name="public_available_at")
        ingested = parse_instant(self.project_ingested_at, field_name="project_ingested_at")
        valid_from = parse_instant(self.valid_from, field_name="valid_from") or public
        system_from = (
            parse_instant(self.system_seen_from, field_name="system_seen_from") or ingested
        )
        valid_to = parse_instant(self.valid_to, field_name="valid_to")
        system_to = parse_instant(self.system_seen_to, field_name="system_seen_to")
        return (
            public <= valid
            and ingested <= system
            and valid_from <= valid
            and system_from <= system
            and (valid_to is None or valid < valid_to)
            and (system_to is None or system < system_to)
        )


def write_evidence_artifact(
    *,
    documents: list[EvidenceDocument],
    artifact_path: Path,
    manifest_path: Path,
    registry: SourceRegistry,
    run_id: str,
) -> dict[str, Any]:
    ordered = sorted(documents, key=lambda item: item.document_version_id)
    seen_versions: set[str] = set()
    for document in ordered:
        if document.document_version_id in seen_versions:
            raise ValueError(f"duplicate document_version_id {document.document_version_id}")
        seen_versions.add(document.document_version_id)
        policy = registry.require(document.source_id)
        for role in document.allowed_roles:
            policy.require_role(role, includes_text=bool(document.text))
        if not set(document.allowed_roles).issubset(policy.allowed_roles):
            raise ValueError(f"{document.source_id} evidence roles exceed registry policy")
    artifact_hash, row_count = write_immutable_jsonl(
        artifact_path, (document.to_dict() for document in ordered)
    )
    manifest = {
        "schema_version": "evidence-manifest-v1",
        "evidence_schema_version": SCHEMA_VERSION,
        "cutoff_policy_version": CUTOFF_POLICY_VERSION,
        "run_id": run_id,
        "artifact_path": os.path.relpath(artifact_path.resolve(), manifest_path.parent.resolve()),
        "artifact_sha256": artifact_hash,
        "row_count": row_count,
        "registry_hash": registry.registry_hash,
        "document_version_ids": [item.document_version_id for item in ordered],
    }
    manifest["manifest_hash"] = canonical_sha256(manifest)
    manifest_file_hash = write_immutable_json(manifest_path, manifest)
    logger.info(
        "evidence_artifact_committed run_id=%s rows=%d artifact_hash=%s manifest_hash=%s path=%s",
        run_id,
        row_count,
        artifact_hash,
        manifest["manifest_hash"],
        artifact_path,
    )
    return {
        **manifest,
        "manifest_file_sha256": manifest_file_hash,
        "manifest_path": str(manifest_path),
    }
