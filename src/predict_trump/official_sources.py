from __future__ import annotations

import html
import json
import logging
import os
import re
from datetime import UTC, datetime
from datetime import date as calendar_date
from typing import Any

import httpx

from .contracts import OperatorError, canonical_json, canonical_sha256, sha256_bytes
from .evidence import EvidenceDocument
from .transport import require_json_object, safe_get, validate_public_https_url

logger = logging.getLogger(__name__)
GOVINFO_API_BASE = "https://api.govinfo.gov"
FEDERAL_REGISTER_API = "https://www.federalregister.gov/api/v1/presidential-documents.json"
_HTML_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def _plain_text(value: str) -> str:
    return _SPACE.sub(" ", html.unescape(_HTML_TAG.sub(" ", value))).strip()


def _validate_date_range(start_date: str, end_date: str) -> None:
    try:
        start = calendar_date.fromisoformat(start_date)
        end = calendar_date.fromisoformat(end_date)
    except ValueError as error:
        raise ValueError("official-source dates must use YYYY-MM-DD") from error
    if start > end:
        raise ValueError("official-source start date cannot be later than end date")


def discover_govinfo_cpd_packages(
    start_date: str,
    end_date: str,
    *,
    page_size: int = 1000,
    max_pages: int = 10_000,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _validate_date_range(start_date, end_date)
    if not 1 <= page_size <= 1000 or max_pages <= 0:
        raise ValueError("page_size must be between 1 and 1000")
    owns_client = client is None
    http = client or httpx.Client(timeout=120)
    api_key = "fixture-key" if client is not None else os.environ.get("GOVINFO_API_KEY")
    if not api_key:
        if owns_client:
            http.close()
        raise OperatorError(
            error_code="MISSING_CREDENTIAL",
            problem="live GovInfo collection requires a GovInfo API key",
            cause="GOVINFO_API_KEY is not available to the collection process",
            fix="provide the credential at execution time or use --fixture for an offline run",
            exit_code=2,
            retryable=False,
        )
    url = f"{GOVINFO_API_BASE}/published/{start_date}/{end_date}"
    params: dict[str, Any] | None = {
        "offsetMark": "*",
        "pageSize": page_size,
        "collection": "CPD",
    }
    packages: dict[str, dict[str, Any]] = {}
    cursor_chain: list[str] = []
    visited_urls: set[str] = set()
    try:
        while url:
            if len(cursor_chain) >= max_pages:
                raise ValueError(f"GovInfo discovery exceeded {max_pages} pages")
            url = validate_public_https_url(url, allowed_hosts={"api.govinfo.gov"})
            if url in visited_urls:
                raise ValueError("GovInfo discovery repeated a pagination cursor")
            visited_urls.add(url)
            response = http.get(
                url,
                params=params,
                headers={"X-Api-Key": api_key},
            )
            response.raise_for_status()
            payload = require_json_object(response)
            rows = payload.get("packages") or []
            if not isinstance(rows, list):
                raise TypeError("GovInfo packages must be a list")
            for package in rows:
                if isinstance(package, dict) and package.get("packageId"):
                    packages[str(package["packageId"])] = package
            next_page = payload.get("nextPage")
            cursor_chain.append(str(next_page or "END"))
            if not next_page:
                break
            url = str(next_page)
            params = None
    finally:
        if owns_client:
            http.close()
    ordered = sorted(
        packages.values(),
        key=lambda row: (str(row.get("dateIssued") or ""), str(row["packageId"])),
    )
    return ordered, {"pages": len(cursor_chain), "cursor_chain": cursor_chain}


def govinfo_package_to_evidence(
    package: dict[str, Any],
    *,
    retrieved_at: str,
    project_ingested_at: str,
) -> EvidenceDocument:
    package_id = str(package.get("packageId") or "").strip()
    if not package_id:
        raise ValueError("GovInfo packageId is required")
    title = str(package.get("title") or "").strip()
    text = _plain_text(str(package.get("text") or package.get("html") or ""))
    if not title or not text:
        raise ValueError("GovInfo package requires title and package text")
    source_url = f"https://www.govinfo.gov/app/details/{package_id}"
    immutable_url = f"https://www.govinfo.gov/content/pkg/{package_id}/html/{package_id}.htm"
    raw_hash = sha256_bytes(canonical_json(package).encode("utf-8"))
    issued = str(package.get("dateIssued") or "")
    return EvidenceDocument.create(
        logical_document_id=package_id,
        source_id="govinfo_cpd",
        source_url=source_url,
        canonical_url=source_url,
        document_type="exchange" if "reporter" in title.casefold() else "statement",
        title=title,
        text=text,
        raw_snapshot_sha256=raw_hash,
        license_status="federal_public_record",
        allowed_roles=("trainable_context", "action_evidence"),
        availability_evidence={
            "kind": "official_immutable_package",
            "field": "dateIssued",
            "url": immutable_url,
        },
        public_available_at=issued,
        project_ingested_at=project_ingested_at,
        retrieved_at=retrieved_at,
        event_time=issued,
        published_at=issued,
        valid_from=issued,
        system_seen_from=project_ingested_at,
        date_precision="day",
        timezone_assumption="UTC conservative end-of-day",
        provenance=({"package_id": package_id, "url": immutable_url},),
    )


def discover_federal_register_documents(
    start_date: str,
    end_date: str,
    *,
    per_page: int = 1000,
    max_pages: int = 10_000,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _validate_date_range(start_date, end_date)
    if not 1 <= per_page <= 1000 or max_pages <= 0:
        raise ValueError("per_page must be between 1 and 1000")
    validate_public_https_url(FEDERAL_REGISTER_API, allowed_hosts={"federalregister.gov"})
    owns_client = client is None
    http = client or httpx.Client(timeout=120)
    page = 1
    url = FEDERAL_REGISTER_API
    params: dict[str, Any] | None = {
        "conditions[president]": "donald-trump",
        "conditions[publication_date][gte]": start_date,
        "conditions[publication_date][lte]": end_date,
        "order": "oldest",
        "per_page": per_page,
        "page": page,
    }
    rows: dict[str, dict[str, Any]] = {}
    pages: list[int] = []
    visited_next_pages: set[str] = set()
    try:
        while True:
            if page > max_pages:
                raise ValueError(f"Federal Register discovery exceeded {max_pages} pages")
            response = http.get(url, params=params)
            response.raise_for_status()
            payload = require_json_object(response)
            results = payload.get("results") or []
            if not isinstance(results, list):
                raise TypeError("Federal Register results must be a list")
            pages.append(page)
            for row in results:
                if isinstance(row, dict) and row.get("document_number"):
                    rows[str(row["document_number"])] = row
            next_page_url = payload.get("next_page_url")
            if not next_page_url:
                break
            next_page = validate_public_https_url(
                str(next_page_url), allowed_hosts={"federalregister.gov"}
            )
            if next_page in visited_next_pages:
                raise ValueError("Federal Register discovery repeated a pagination cursor")
            visited_next_pages.add(next_page)
            page += 1
            url = next_page
            params = None
    finally:
        if owns_client:
            http.close()
    ordered = sorted(
        rows.values(),
        key=lambda row: (str(row.get("publication_date") or ""), str(row["document_number"])),
    )
    return ordered, {"pages": len(pages), "page_chain": pages}


def federal_register_to_evidence(
    document: dict[str, Any],
    *,
    retrieved_at: str,
    project_ingested_at: str,
) -> EvidenceDocument:
    document_number = str(document.get("document_number") or "").strip()
    title = str(document.get("title") or "").strip()
    text = _plain_text(
        str(document.get("body_html") or document.get("abstract") or document.get("raw_text") or "")
    )
    if not document_number or not title or not text:
        raise ValueError("Federal Register document requires number, title, and text")
    source_url = str(
        document.get("html_url") or f"https://www.federalregister.gov/documents/{document_number}"
    )
    publication_date = str(document.get("publication_date") or "")
    signing_date = str(document.get("signing_date") or publication_date)
    raw_hash = sha256_bytes(canonical_json(document).encode("utf-8"))
    return EvidenceDocument.create(
        logical_document_id=document_number,
        source_id="federal_register_presidential_documents",
        source_url=source_url,
        canonical_url=source_url,
        document_type="official_action",
        title=title,
        text=text,
        raw_snapshot_sha256=raw_hash,
        license_status="federal_public_record",
        allowed_roles=("trainable_context", "action_evidence", "outcome"),
        availability_evidence={
            "kind": "official_immutable_package",
            "field": "publication_date",
            "url": source_url,
        },
        public_available_at=publication_date,
        project_ingested_at=project_ingested_at,
        retrieved_at=retrieved_at,
        event_time=signing_date,
        published_at=publication_date,
        valid_from=publication_date,
        system_seen_from=project_ingested_at,
        date_precision="day",
        timezone_assumption="UTC conservative end-of-day",
        provenance=(
            {
                "document_number": document_number,
                "type": document.get("type"),
                "executive_order_number": document.get("executive_order_number"),
            },
        ),
    )


def fixture_rows_to_evidence(
    source_id: str,
    rows: list[dict[str, Any]],
    *,
    observed_at: str | None = None,
) -> list[EvidenceDocument]:
    now = observed_at or datetime.now(UTC).isoformat()
    parser = {
        "govinfo_cpd": govinfo_package_to_evidence,
        "federal_register_presidential_documents": federal_register_to_evidence,
    }.get(source_id)
    if parser is None:
        raise ValueError(f"no evidence parser for source {source_id}")
    documents = [parser(row, retrieved_at=now, project_ingested_at=now) for row in rows]
    logger.info(
        "official_source_normalized source_id=%s input_count=%d output_count=%d",
        source_id,
        len(rows),
        len(documents),
    )
    return documents


def load_fixture_rows(path: str) -> list[dict[str, Any]]:
    from pathlib import Path

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise TypeError("source fixture must be a JSON array of objects")
    return payload


def collect_live_source_rows(
    source_id: str, start_date: str, end_date: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if source_id == "federal_register_presidential_documents":
        return discover_federal_register_documents(start_date, end_date)
    if source_id != "govinfo_cpd":
        raise ValueError(f"no live collector for source {source_id}")
    packages, receipt = discover_govinfo_cpd_packages(start_date, end_date)
    enriched: list[dict[str, Any]] = []
    failures: list[str] = []
    with httpx.Client(timeout=120) as client:
        for package in packages:
            package_id = str(package["packageId"])
            url = f"https://www.govinfo.gov/content/pkg/{package_id}/html/{package_id}.htm"
            try:
                response = safe_get(
                    client,
                    url,
                    allowed_hosts={"govinfo.gov", "www.govinfo.gov"},
                    accepted_mime={"text/html", "text/plain"},
                    max_bytes=10_000_000,
                )
            except (httpx.HTTPError, RuntimeError) as error:
                failures.append(
                    canonical_sha256({"package_id": package_id, "error": type(error).__name__})
                )
                continue
            enriched.append({**package, "html": response.text})
    return enriched, {
        **receipt,
        "requested_packages": len(packages),
        "fetched_packages": len(enriched),
        "failure_count": len(failures),
        "failure_ids": failures,
    }
