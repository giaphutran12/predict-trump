from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import httpx

from .cli_common import add_leaf_common_flags, registry_path, workspace
from .contracts import OperatorError, terminal_receipt
from .runs import RunStore
from .source_registry import SourceRegistry
from .transport import validate_public_https_url

logger = logging.getLogger(__name__)


def _source_status(store: RunStore, source_id: str) -> dict[str, Any]:
    states = []
    if store.root.exists():
        for state_path in store.root.glob("*/state.json"):
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if not isinstance(state, dict):
                    raise TypeError("run state must be a JSON object")
            except (OSError, TypeError, json.JSONDecodeError) as error:
                logger.warning(
                    "source_state_skipped run_id=%s reason_code=%s",
                    state_path.parent.name,
                    type(error).__name__,
                )
                continue
            if state.get("spec", {}).get("source_id") == source_id:
                states.append(state)
    completed = [item for item in states if item.get("status") == "complete"]
    incomplete = [
        item for item in states if item.get("status") in {"running", "partial", "interrupted"}
    ]
    latest = max(completed, key=lambda item: item.get("created_at", ""), default=None)
    current = max(incomplete, key=lambda item: item.get("created_at", ""), default=None)
    terminal_details = latest.get("terminal_details") if latest else None
    if not isinstance(terminal_details, dict):
        terminal_details = {}
    return {
        "collection_status": (
            "incomplete" if current else "collected" if latest else "not_collected"
        ),
        "latest_successful_run": latest.get("run_id") if latest else None,
        "incomplete_run_id": current.get("run_id") if current else None,
        "normalized_row_count": (terminal_details.get("normalized_rows") if latest else None),
        "timestamp_completeness": (
            terminal_details.get("timestamp_completeness") if latest else None
        ),
    }


def list_sources(args: argparse.Namespace) -> dict[str, Any]:
    registry = SourceRegistry.load(registry_path(args))
    store = RunStore(workspace(args))
    rows = []
    for row in registry.rows():
        status = _source_status(store, str(row["source_id"]))
        rows.append(
            {
                **row,
                **status,
                "next_action": (
                    f"predict-trump runs resume {status['incomplete_run_id']}"
                    if status["incomplete_run_id"]
                    else f"predict-trump corpus collect --source {row['source_id']} --dry-run"
                ),
            }
        )
    details: dict[str, Any] = {
        "registry_hash": registry.registry_hash,
        "sources": rows,
        "source_count": len(rows),
    }
    if not getattr(args, "output_json", False):
        fields = (
            "source_id",
            "admission_state",
            "allowed_roles",
            "coverage_range",
            "collection_status",
            "latest_successful_run",
            "incomplete_run_id",
            "normalized_row_count",
            "timestamp_completeness",
            "registry_hash",
            "next_action",
        )
        lines = ["\t".join(fields)]
        for row in rows:
            lines.append(
                "\t".join(
                    str(row.get(field) if row.get(field) is not None else "-") for field in fields
                )
            )
        details["_human_output"] = "\n".join(lines)
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=registry.path,
        next_command="predict-trump corpus demo",
        details=details,
    )


def audit_source(args: argparse.Namespace) -> dict[str, Any]:
    registry = SourceRegistry.load(registry_path(args))
    policy = registry.require(args.source)
    row = next(item for item in registry.rows() if item["source_id"] == policy.source_id)
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=registry.path,
        next_command=f"predict-trump corpus collect --source {policy.source_id} --dry-run",
        details={"source": row, "policy": policy.__dict__, "registry_hash": registry.registry_hash},
    )


def probe_source(args: argparse.Namespace) -> dict[str, Any]:
    registry = SourceRegistry.load(registry_path(args))
    policy = registry.require(args.source)
    url = validate_public_https_url(
        f"https://{policy.canonical_domain}/", allowed_hosts={policy.canonical_domain}
    )
    started = time.monotonic()
    try:
        response = httpx.get(
            url,
            follow_redirects=False,
            timeout=10,
            headers={"User-Agent": "predict-trump-research/0.2"},
        )
    except httpx.HTTPError as error:
        logger.error(
            "source_probe_failed source_id=%s reason_code=%s",
            policy.source_id,
            type(error).__name__,
        )
        raise OperatorError(
            error_code="SOURCE_PROBE_FAILED",
            problem=f"source probe failed for {policy.source_id}",
            cause=type(error).__name__,
            fix="retry the explicit probe or inspect the source's published status",
            exit_code=4,
            retryable=True,
            next_command=f"predict-trump sources probe --source {policy.source_id}",
        ) from error
    latency_ms = round((time.monotonic() - started) * 1000)
    logger.info(
        "source_probe_completed source_id=%s status_code=%d latency_ms=%d",
        policy.source_id,
        response.status_code,
        latency_ms,
    )
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=registry.path,
        next_command=f"predict-trump corpus collect --source {policy.source_id} --dry-run",
        details={
            "source_id": policy.source_id,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "network_used": True,
            "artifact_mutated": False,
        },
    )


def register_sources(subparsers: Any) -> None:
    sources = subparsers.add_parser("sources", help="inspect and audit source admission policies")
    commands = sources.add_subparsers(dest="sources_command", required=True)
    list_parser = commands.add_parser("list", help="list source policy and collection status")
    add_leaf_common_flags(list_parser)
    list_parser.set_defaults(handler=list_sources)
    audit = commands.add_parser("audit", help="show the complete policy for one source")
    audit.add_argument("--source", required=True)
    add_leaf_common_flags(audit)
    audit.set_defaults(handler=audit_source)
    probe = commands.add_parser("probe", help="perform an explicit network reachability probe")
    probe.add_argument("--source", required=True)
    add_leaf_common_flags(probe)
    probe.set_defaults(handler=probe_source)
