from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from .atomic_io import read_jsonl
from .contracts import OperatorError, canonical_sha256, sha256_bytes
from .evidence import EvidenceDocument, instant_text, parse_instant

logger = logging.getLogger(__name__)


def _manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "evidence-manifest-v1":
        raise OperatorError(
            error_code="UNKNOWN_SCHEMA_VERSION",
            problem=f"unsupported evidence manifest at {path}",
            cause="the manifest schema is missing or unknown",
            fix="use a v1 evidence manifest or run migrate check",
            exit_code=5,
            receipt_path=path,
        )
    expected_hash = str(value.get("manifest_hash") or "")
    unhashed = dict(value)
    unhashed.pop("manifest_hash", None)
    actual_hash = canonical_sha256(unhashed)
    if not expected_hash or expected_hash != actual_hash:
        raise OperatorError(
            error_code="HASH_MISMATCH",
            problem=f"evidence manifest content hash failed for {path}",
            cause=f"expected {expected_hash or '<missing>'} but computed {actual_hash}",
            fix="restore the immutable manifest that matches its embedded hash",
            exit_code=5,
            receipt_path=path,
        )
    return value


def rebuild_index(*, manifest_path: Path, index_path: Path) -> dict[str, Any]:
    manifest = _manifest(manifest_path)
    artifact_path = Path(str(manifest["artifact_path"]))
    if not artifact_path.is_absolute():
        artifact_path = manifest_path.parent / artifact_path
    actual_hash = sha256_bytes(artifact_path.read_bytes())
    if actual_hash != manifest["artifact_sha256"]:
        raise OperatorError(
            error_code="HASH_MISMATCH",
            problem=f"evidence artifact hash failed for {artifact_path}",
            cause=f"expected {manifest['artifact_sha256']} but read {actual_hash}",
            fix="restore the pinned artifact or select its matching manifest",
            exit_code=5,
            receipt_path=manifest_path,
        )
    documents = [EvidenceDocument.from_dict(row) for row in read_jsonl(artifact_path)]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_suffix(f"{index_path.suffix}.tmp")
    temporary_path.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary_path)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=FULL;
            CREATE TABLE evidence (
                document_version_id TEXT PRIMARY KEY,
                logical_document_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                public_available_at TEXT NOT NULL,
                project_ingested_at TEXT NOT NULL,
                valid_from TEXT,
                valid_to TEXT,
                system_seen_from TEXT,
                system_seen_to TEXT,
                content_sha256 TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE INDEX evidence_as_of ON evidence(
                public_available_at, project_ingested_at, source_id
            );
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )
        connection.executemany(
            "INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    item.document_version_id,
                    item.logical_document_id,
                    item.source_id,
                    item.public_available_at,
                    item.project_ingested_at,
                    item.valid_from,
                    item.valid_to,
                    item.system_seen_from,
                    item.system_seen_to,
                    item.content_sha256,
                    json.dumps(item.to_dict(), ensure_ascii=False, sort_keys=True),
                )
                for item in documents
            ],
        )
        connection.execute(
            "INSERT INTO metadata VALUES (?, ?)",
            ("manifest_hash", str(manifest["manifest_hash"])),
        )
        connection.commit()
    finally:
        connection.close()
    temporary_path.replace(index_path)
    query_rows = as_of(
        index_path=index_path,
        valid_time="9999-12-31T23:59:59Z",
        system_time="9999-12-31T23:59:59Z",
        corpus_manifest_hash=str(manifest["manifest_hash"]),
    )
    query_hash = canonical_sha256(query_rows)
    logger.info(
        "evidence_index_rebuilt rows=%d manifest_hash=%s query_hash=%s path=%s",
        len(documents),
        manifest["manifest_hash"],
        query_hash,
        index_path,
    )
    return {
        "index_path": str(index_path),
        "rows": len(documents),
        "manifest_hash": manifest["manifest_hash"],
        "all_rows_query_hash": query_hash,
    }


def as_of(
    *,
    index_path: Path,
    valid_time: str,
    system_time: str,
    corpus_manifest_hash: str,
) -> list[dict[str, Any]]:
    canonical_valid_time = instant_text(parse_instant(valid_time, field_name="valid_time"))
    canonical_system_time = instant_text(parse_instant(system_time, field_name="system_time"))
    connection = sqlite3.connect(index_path)
    try:
        stored = connection.execute(
            "SELECT value FROM metadata WHERE key = 'manifest_hash'"
        ).fetchone()
        if stored is None or stored[0] != corpus_manifest_hash:
            raise OperatorError(
                error_code="HASH_MISMATCH",
                problem="SQLite sidecar does not match the requested corpus manifest",
                cause=f"requested {corpus_manifest_hash}; index stores {stored[0] if stored else None}",
                fix="rebuild the disposable index from the pinned JSONL manifest",
                exit_code=5,
                receipt_path=index_path,
            )
        rows = connection.execute(
            """
            SELECT payload FROM evidence
            WHERE julianday(public_available_at) <= julianday(?)
              AND julianday(project_ingested_at) <= julianday(?)
              AND julianday(COALESCE(valid_from, public_available_at)) <= julianday(?)
              AND (valid_to IS NULL OR julianday(valid_to) > julianday(?))
              AND julianday(COALESCE(system_seen_from, project_ingested_at)) <= julianday(?)
              AND (system_seen_to IS NULL OR julianday(system_seen_to) > julianday(?))
            ORDER BY document_version_id
            """,
            (
                canonical_valid_time,
                canonical_system_time,
                canonical_valid_time,
                canonical_valid_time,
                canonical_system_time,
                canonical_system_time,
            ),
        ).fetchall()
    finally:
        connection.close()
    return [json.loads(row[0]) for row in rows]
