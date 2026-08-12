from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "2.0"
CUTOFF_POLICY_VERSION = "inclusive-public-and-system-v1"
CHECKPOINT_SCHEMA_VERSION = "run-checkpoint-v1"

EXIT_SUCCESS = 0
EXIT_USAGE = 2
EXIT_POLICY = 3
EXIT_PARTIAL = 4
EXIT_INTEGRITY = 5
EXIT_INTERRUPTED = 130


class UnknownSchemaVersionError(ValueError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


@dataclass
class OperatorError(Exception):
    error_code: str
    problem: str
    cause: str
    fix: str
    exit_code: int
    status: str = "failed"
    retryable: bool = False
    receipt_path: Path | None = None
    run_id: str | None = None
    next_command: str | None = None

    def __str__(self) -> str:
        receipt = str(self.receipt_path) if self.receipt_path else "not-written"
        return (
            f"{self.error_code}: {self.problem}\n"
            f"Cause: {self.cause}\n"
            f"Fix: {self.fix}\n"
            f"Receipt: {receipt}"
        )

    def as_receipt(self) -> dict[str, Any]:
        return terminal_receipt(
            run_id=self.run_id,
            status=self.status,
            receipt_path=self.receipt_path,
            error_code=self.error_code,
            retryable=self.retryable,
            next_command=self.next_command,
            details={
                "problem": self.problem,
                "cause": self.cause,
                "fix": self.fix,
            },
        )


def terminal_receipt(
    *,
    run_id: str | None,
    status: str,
    receipt_path: Path | str | None,
    error_code: str | None = None,
    retryable: bool = False,
    next_command: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reserved = {
        "error_code",
        "run_id",
        "status",
        "receipt_path",
        "retryable",
        "next_command",
    }
    collisions = reserved.intersection(details or {})
    if collisions:
        raise ValueError(f"receipt details cannot overwrite reserved keys: {sorted(collisions)}")
    return {
        "error_code": error_code,
        "run_id": run_id,
        "status": status,
        "receipt_path": str(receipt_path) if receipt_path else None,
        "retryable": retryable,
        "next_command": next_command,
        **(details or {}),
    }
