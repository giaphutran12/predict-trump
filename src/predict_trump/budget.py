from __future__ import annotations

import fcntl
import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_POLICY_PATH = Path("config/budget.json")
DEFAULT_LEDGER_PATH = Path("artifacts/spend-ledger.jsonl")


@contextmanager
def _ledger_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(f"{path.suffix}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class BudgetPolicy:
    hard_cap_usd: float
    max_first_training_job_usd: float
    max_transcription_pilot_usd: float
    max_inference_evaluation_usd: float
    rates: dict[str, float]

    @classmethod
    def load(cls, path: Path = DEFAULT_POLICY_PATH) -> BudgetPolicy:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("mode") != "paper_trading_only":
            raise RuntimeError("budget policy must remain paper_trading_only")
        if payload.get("real_money_trading_enabled") is not False:
            raise RuntimeError("real-money trading must remain disabled")
        return cls(
            hard_cap_usd=float(payload["hard_cap_usd"]),
            max_first_training_job_usd=float(payload["max_first_training_job_usd"]),
            max_transcription_pilot_usd=float(payload["max_transcription_pilot_usd"]),
            max_inference_evaluation_usd=float(payload["max_inference_evaluation_usd"]),
            rates={key: float(value) for key, value in payload["rates"].items()},
        )


def ledger_committed_usd(path: Path = DEFAULT_LEDGER_PATH) -> float:
    if not path.exists():
        return 0.0
    legacy_total = 0.0
    commitments: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise TypeError(f"{path}:{line_number} must contain a JSON object")
            commitment_id = entry.get("commitment_id")
            if commitment_id:
                commitments[str(commitment_id)] = entry
            else:
                actual = entry.get("actual_usd")
                legacy_total += float(actual if actual is not None else entry["estimated_usd"])
    committed_total = sum(
        float(
            entry["actual_usd"]
            if entry.get("status") == "finalized" and entry.get("actual_usd") is not None
            else entry["estimated_usd"]
        )
        for entry in commitments.values()
    )
    return legacy_total + committed_total


def open_reservation(
    *,
    provider: str,
    operation: str,
    metadata_key: str,
    metadata_value: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any] | None:
    if not ledger_path.exists():
        return None
    commitments: dict[str, dict[str, Any]] = {}
    with _ledger_lock(ledger_path), ledger_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            commitment_id = entry.get("commitment_id")
            if commitment_id:
                commitments[str(commitment_id)] = entry
    matches = [
        entry
        for entry in commitments.values()
        if entry.get("status") == "reserved"
        and entry.get("provider") == provider
        and entry.get("operation") == operation
        and str((entry.get("metadata") or {}).get(metadata_key)) == metadata_value
    ]
    if not matches:
        return None
    matches.sort(key=lambda entry: str(entry.get("timestamp") or ""))
    return matches[-1]


def _authorize_spend_unlocked(
    *,
    estimated_usd: float,
    operation_cap_usd: float,
    policy: BudgetPolicy,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> float:
    if estimated_usd < 0:
        raise ValueError("estimated spend cannot be negative")
    if estimated_usd > operation_cap_usd:
        raise RuntimeError(
            f"estimated spend ${estimated_usd:.4f} exceeds operation cap "
            f"${operation_cap_usd:.2f}"
        )
    committed = ledger_committed_usd(ledger_path)
    if committed + estimated_usd > policy.hard_cap_usd:
        raise RuntimeError(
            f"estimated total ${committed + estimated_usd:.4f} exceeds hard cap "
            f"${policy.hard_cap_usd:.2f}"
        )
    return committed


def authorize_spend(
    *,
    estimated_usd: float,
    operation_cap_usd: float,
    policy: BudgetPolicy,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> float:
    with _ledger_lock(ledger_path):
        return _authorize_spend_unlocked(
            estimated_usd=estimated_usd,
            operation_cap_usd=operation_cap_usd,
            policy=policy,
            ledger_path=ledger_path,
        )


def _append_receipt_unlocked(
    *,
    provider: str,
    operation: str,
    estimated_usd: float,
    actual_usd: float | None,
    units: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    commitment_id: str | None = None,
    status: str = "finalized",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    receipt = {
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": provider,
        "operation": operation,
        "estimated_usd": round(estimated_usd, 6),
        "actual_usd": round(actual_usd, 6) if actual_usd is not None else None,
        "units": units,
        "metadata": metadata or {},
        "commitment_id": commitment_id,
        "status": status,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")
    return receipt


def append_receipt(
    *,
    provider: str,
    operation: str,
    estimated_usd: float,
    actual_usd: float | None,
    units: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    commitment_id: str | None = None,
    status: str = "finalized",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    with _ledger_lock(ledger_path):
        return _append_receipt_unlocked(
            provider=provider,
            operation=operation,
            estimated_usd=estimated_usd,
            actual_usd=actual_usd,
            units=units,
            metadata=metadata,
            commitment_id=commitment_id,
            status=status,
            ledger_path=ledger_path,
        )


def reserve_spend(
    *,
    provider: str,
    operation: str,
    estimated_usd: float,
    operation_cap_usd: float,
    units: dict[str, Any],
    policy: BudgetPolicy,
    metadata: dict[str, Any] | None = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    with _ledger_lock(ledger_path):
        _authorize_spend_unlocked(
            estimated_usd=estimated_usd,
            operation_cap_usd=operation_cap_usd,
            policy=policy,
            ledger_path=ledger_path,
        )
        return _append_receipt_unlocked(
            provider=provider,
            operation=operation,
            estimated_usd=estimated_usd,
            actual_usd=None,
            units=units,
            metadata=metadata,
            commitment_id=str(uuid.uuid4()),
            status="reserved",
            ledger_path=ledger_path,
        )


def finalize_spend(
    reservation: dict[str, Any],
    *,
    actual_usd: float,
    units: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    return append_receipt(
        provider=str(reservation["provider"]),
        operation=str(reservation["operation"]),
        estimated_usd=float(reservation["estimated_usd"]),
        actual_usd=actual_usd,
        units=units,
        metadata=metadata,
        commitment_id=str(reservation["commitment_id"]),
        status="finalized",
        ledger_path=ledger_path,
    )
