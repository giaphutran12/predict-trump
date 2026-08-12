import os
from pathlib import Path

import pytest

from predict_trump.atomic_io import atomic_write_bytes, single_writer_lock, write_immutable_json
from predict_trump.contracts import OperatorError, terminal_receipt


def test_atomic_write_does_not_commit_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "artifact.json"

    def fail_replace(source: Path, destination: Path) -> None:
        del source, destination
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        atomic_write_bytes(target, b"payload")

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_immutable_artifact_refuses_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_immutable_json(path, {"value": 1})

    with pytest.raises(OperatorError, match="immutable artifact"):
        write_immutable_json(path, {"value": 2})


def test_immutable_artifact_loses_race_without_overwriting_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    real_link = os.link

    def competing_link(source: Path, destination: Path) -> None:
        if not destination.exists():
            winner = tmp_path / "winner.json"
            winner.write_text('{"value": "winner"}\n', encoding="utf-8")
            real_link(winner, destination)
        raise FileExistsError(destination)

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(OperatorError) as caught:
        write_immutable_json(path, {"value": "loser"})

    assert caught.value.error_code == "HASH_MISMATCH"
    assert path.read_text() == '{"value": "winner"}\n'


def test_single_writer_lock_rejects_second_owner(tmp_path: Path) -> None:
    lock = tmp_path / "writer.lock"

    with (
        single_writer_lock(lock, "owner-one"),
        pytest.raises(OperatorError) as caught,
        single_writer_lock(lock, "owner-two"),
    ):
        pass

    assert caught.value.error_code == "CONCURRENT_WRITER"
    assert not lock.exists()


def test_same_run_recovers_stale_dead_process_lock(tmp_path: Path) -> None:
    lock = tmp_path / "writer.lock"
    lock.write_text('{"owner_id":"same-run","pid":99999999}', encoding="utf-8")

    with single_writer_lock(lock, "same-run"):
        assert lock.exists()

    assert not lock.exists()


def test_terminal_receipt_rejects_reserved_detail_keys() -> None:
    with pytest.raises(ValueError, match="reserved keys"):
        terminal_receipt(
            run_id="real-run",
            status="complete",
            receipt_path=None,
            details={"run_id": "spoofed-run"},
        )
