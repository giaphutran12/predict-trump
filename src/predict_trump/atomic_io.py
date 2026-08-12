from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .contracts import OperatorError, canonical_json, sha256_bytes


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return sha256_bytes(payload)


def atomic_write_json(path: Path, value: Any) -> str:
    payload = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    return atomic_write_bytes(path, payload)


def jsonl_payload(values: Iterable[dict[str, Any]]) -> tuple[bytes, int]:
    lines: list[str] = []
    for value in values:
        lines.append(canonical_json(value))
    payload = (("\n".join(lines) + "\n") if lines else "").encode("utf-8")
    return payload, len(lines)


def atomic_write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> tuple[str, int]:
    payload, count = jsonl_payload(values)
    return atomic_write_bytes(path, payload), count


def _write_once_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        _fsync_directory(path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)
    return sha256_bytes(payload)


def write_immutable_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> tuple[str, int]:
    payload, count = jsonl_payload(values)
    expected_hash = sha256_bytes(payload)
    try:
        return _write_once_bytes(path, payload), count
    except FileExistsError:
        actual_hash = sha256_bytes(path.read_bytes())
        if actual_hash == expected_hash:
            return actual_hash, count
        raise OperatorError(
            error_code="HASH_MISMATCH",
            problem=f"immutable artifact already exists at {path}",
            cause=f"existing hash {actual_hash} differs from requested hash {expected_hash}",
            fix="write a new versioned artifact instead of overwriting this one",
            exit_code=5,
            receipt_path=path,
        ) from None


def write_immutable_json(path: Path, value: Any) -> str:
    payload = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    expected_hash = sha256_bytes(payload)
    try:
        return _write_once_bytes(path, payload)
    except FileExistsError:
        actual_hash = sha256_bytes(path.read_bytes())
        if actual_hash == expected_hash:
            return actual_hash
        raise OperatorError(
            error_code="HASH_MISMATCH",
            problem=f"immutable artifact already exists at {path}",
            cause=f"existing hash {actual_hash} differs from requested hash {expected_hash}",
            fix="choose a new run ID or verify the existing artifact",
            exit_code=5,
            receipt_path=path,
        ) from None


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} must contain a JSON object")
            yield value


@contextmanager
def single_writer_lock(path: Path, owner_id: str) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = None
    for attempt in range(2):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError as error:
            stale_same_owner = False
            try:
                lock = json.loads(path.read_text(encoding="utf-8"))
                lock_pid = int(lock["pid"])
                if str(lock["owner_id"]) == owner_id:
                    try:
                        os.kill(lock_pid, 0)
                    except ProcessLookupError:
                        stale_same_owner = True
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                stale_same_owner = False
            if stale_same_owner and attempt == 0:
                path.unlink(missing_ok=True)
                continue
            raise OperatorError(
                error_code="CONCURRENT_WRITER",
                problem=f"another writer owns {path}",
                cause="the single-writer lock already exists",
                fix=f"inspect {path} and resume the owning run after it stops",
                exit_code=4,
                status="partial",
                retryable=True,
                receipt_path=path,
                run_id=owner_id,
            ) from error
    if descriptor is None:
        raise RuntimeError("failed to acquire writer lock")
    try:
        os.write(
            descriptor,
            canonical_json({"owner_id": owner_id, "pid": os.getpid()}).encode("utf-8"),
        )
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        path.unlink(missing_ok=True)
