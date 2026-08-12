from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .atomic_io import atomic_write_json, write_immutable_json
from .contracts import CHECKPOINT_SCHEMA_VERSION, OperatorError, canonical_sha256, terminal_receipt

logger = logging.getLogger(__name__)
_RUN_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{5,79}$")


def new_run_id(prefix: str = "run") -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{timestamp}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class RunSpec:
    source_id: str
    requested_start: str
    requested_end: str
    registry_hash: str
    adapter_version: str
    destination: str
    input_snapshot_sha256: str | None = None
    checkpoint_schema: str = CHECKPOINT_SCHEMA_VERSION

    @property
    def spec_hash(self) -> str:
        return canonical_sha256(asdict(self))


class RunStore:
    def __init__(self, workspace: Path) -> None:
        self.root = workspace / "artifacts" / "runs"

    def path(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise ValueError("run ID contains unsupported characters or length")
        return self.root / run_id

    def create(
        self, spec: RunSpec, *, run_id: str | None = None, dry_run: bool = False
    ) -> dict[str, Any]:
        effective_id = run_id or new_run_id(spec.source_id)
        run_path = self.path(effective_id)
        state_path = run_path / "state.json"
        state = {
            "run_id": effective_id,
            "status": "validated" if dry_run else "running",
            "spec": asdict(spec),
            "spec_hash": spec.spec_hash,
            "created_at": datetime.now(UTC).isoformat(),
            "checkpoint": {"cursor": None, "completed_ids": [], "batch_count": 0},
            "dry_run": dry_run,
        }
        if dry_run:
            logger.info(
                "run_validated run_id=%s source_id=%s spec_hash=%s reason_code=DRY_RUN",
                effective_id,
                spec.source_id,
                spec.spec_hash,
            )
            return state
        run_path.mkdir(parents=True, exist_ok=False)
        write_immutable_json(run_path / "spec.json", asdict(spec))
        atomic_write_json(state_path, state)
        logger.info(
            "run_started run_id=%s source_id=%s spec_hash=%s state_path=%s",
            effective_id,
            spec.source_id,
            spec.spec_hash,
            state_path,
        )
        return state

    def read(self, run_id: str) -> dict[str, Any]:
        state_path = self.path(run_id) / "state.json"
        if not state_path.exists():
            raise OperatorError(
                error_code="RUN_NOT_FOUND",
                problem=f"run {run_id} does not exist",
                cause=f"no state file exists at {state_path}",
                fix="list artifacts/runs or use the exact run ID from a receipt",
                exit_code=2,
                retryable=False,
            )
        return json.loads(state_path.read_text(encoding="utf-8"))

    def resume(self, run_id: str, expected: RunSpec) -> dict[str, Any]:
        state = self.read(run_id)
        actual = state.get("spec") or {}
        requested = asdict(expected)
        mismatches = {
            key: {"stored": actual.get(key), "requested": value}
            for key, value in requested.items()
            if actual.get(key) != value
        }
        if mismatches:
            raise OperatorError(
                error_code="RESUME_MISMATCH",
                problem=f"run {run_id} is incompatible with the requested collection",
                cause=f"conflicting fields: {', '.join(sorted(mismatches))}",
                fix=f"resume with the stored spec or start a new run; conflicts={json.dumps(mismatches, sort_keys=True)}",
                exit_code=2,
                retryable=False,
                run_id=run_id,
                receipt_path=self.path(run_id) / "state.json",
                next_command=f"predict-trump runs inspect {run_id}",
            )
        if state.get("status") not in {"partial", "interrupted", "running"}:
            raise OperatorError(
                error_code="RESUME_MISMATCH",
                problem=f"run {run_id} is not resumable",
                cause=f"stored status is {state.get('status')}",
                fix="start a new run or inspect the completed receipt",
                exit_code=2,
                retryable=False,
                run_id=run_id,
            )
        logger.info(
            "run_resumed run_id=%s source_id=%s spec_hash=%s completed_count=%d",
            run_id,
            expected.source_id,
            expected.spec_hash,
            len(state.get("checkpoint", {}).get("completed_ids", [])),
        )
        return state

    def compatible_latest(self, expected: RunSpec) -> str:
        candidates = []
        if self.root.exists():
            for state_path in sorted(self.root.glob("*/state.json")):
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if state.get("status") not in {"partial", "interrupted", "running"}:
                    continue
                if state.get("spec_hash") == expected.spec_hash:
                    candidates.append(str(state["run_id"]))
        if len(candidates) != 1:
            raise OperatorError(
                error_code="RESUME_MISMATCH",
                problem="--resume-latest is ambiguous",
                cause=f"found {len(candidates)} compatible incomplete runs",
                fix="supply an explicit run ID",
                exit_code=2,
                retryable=False,
            )
        return candidates[0]

    def checkpoint(
        self,
        run_id: str,
        *,
        cursor: str | None,
        completed_ids: list[str],
        batch_count: int,
    ) -> dict[str, Any]:
        state = self.read(run_id)
        state["checkpoint"] = {
            "cursor": cursor,
            "completed_ids": sorted(set(completed_ids)),
            "batch_count": batch_count,
        }
        atomic_write_json(self.path(run_id) / "state.json", state)
        logger.info(
            "checkpoint_committed run_id=%s batch_count=%d completed_count=%d cursor_hash=%s",
            run_id,
            batch_count,
            len(state["checkpoint"]["completed_ids"]),
            canonical_sha256(cursor),
        )
        return state

    def finish(
        self,
        run_id: str,
        *,
        status: str,
        details: dict[str, Any],
        error_code: str | None = None,
    ) -> dict[str, Any]:
        state = self.read(run_id)
        if status not in {"complete", "partial", "interrupted", "failed"}:
            raise ValueError("unsupported terminal run status")
        terminal_attempt = int(state.get("terminal_attempts") or 0) + 1
        receipt_path = self.path(run_id) / f"receipt-{terminal_attempt:03d}-{status}.json"
        receipt = terminal_receipt(
            run_id=run_id,
            status=status,
            receipt_path=receipt_path,
            error_code=error_code,
            retryable=status in {"partial", "interrupted"},
            next_command=(f"predict-trump runs resume {run_id}" if status != "complete" else None),
            details=details,
        )
        write_immutable_json(receipt_path, receipt)
        state["status"] = status
        state["terminal_receipt"] = str(receipt_path)
        state["terminal_details"] = details
        state["terminal_attempts"] = terminal_attempt
        atomic_write_json(self.path(run_id) / "state.json", state)
        logger.info(
            "run_terminal run_id=%s status=%s error_code=%s receipt_path=%s",
            run_id,
            status,
            error_code,
            receipt_path,
        )
        return receipt


def run_spec_from_state(state: dict[str, Any]) -> RunSpec:
    return RunSpec(**state["spec"])
