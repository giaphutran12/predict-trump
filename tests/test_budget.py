import json
from pathlib import Path

import pytest

from predict_trump.budget import (
    BudgetPolicy,
    append_receipt,
    authorize_spend,
    finalize_spend,
    ledger_committed_usd,
    open_reservation,
    reserve_spend,
)
from predict_trump.elevenlabs import estimate_scribe_cost


def _policy() -> BudgetPolicy:
    return BudgetPolicy(
        hard_cap_usd=100,
        max_first_training_job_usd=10,
        max_transcription_pilot_usd=1,
        max_inference_evaluation_usd=2,
        rates={"elevenlabs_scribe_v2_usd_per_hour": 0.22},
    )


def test_scribe_estimate_uses_audio_duration() -> None:
    assert estimate_scribe_cost(1800, _policy()) == pytest.approx(0.11)


def test_authorization_counts_estimates_when_actual_is_unknown(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    append_receipt(
        provider="test",
        operation="first",
        estimated_usd=0.75,
        actual_usd=None,
        units={},
        ledger_path=ledger,
    )
    assert authorize_spend(
        estimated_usd=0.2,
        operation_cap_usd=1,
        policy=_policy(),
        ledger_path=ledger,
    ) == pytest.approx(0.75)


def test_authorization_refuses_operation_cap(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="operation cap"):
        authorize_spend(
            estimated_usd=1.01,
            operation_cap_usd=1,
            policy=_policy(),
            ledger_path=tmp_path / "ledger.jsonl",
        )


def test_receipt_contains_no_secret_fields(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    append_receipt(
        provider="test",
        operation="safe",
        estimated_usd=0.1,
        actual_usd=0.09,
        units={"tokens": 10},
        ledger_path=ledger,
    )
    payload = json.loads(ledger.read_text())
    assert "api_key" not in payload


def test_finalized_reservation_is_not_double_counted(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    reservation = reserve_spend(
        provider="test",
        operation="evaluation",
        estimated_usd=0.5,
        operation_cap_usd=1,
        units={},
        policy=_policy(),
        ledger_path=ledger,
    )
    assert ledger_committed_usd(ledger) == pytest.approx(0.5)
    finalize_spend(reservation, actual_usd=0.2, units={}, ledger_path=ledger)
    assert ledger_committed_usd(ledger) == pytest.approx(0.2)


def test_finds_only_still_open_matching_reservation(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    reservation = reserve_spend(
        provider="fireworks",
        operation="supervised_fine_tuning",
        estimated_usd=0.5,
        operation_cap_usd=1,
        units={},
        policy=_policy(),
        metadata={"job_id": "job-1"},
        ledger_path=ledger,
    )

    assert (
        open_reservation(
            provider="fireworks",
            operation="supervised_fine_tuning",
            metadata_key="job_id",
            metadata_value="job-1",
            ledger_path=ledger,
        )
        == reservation
    )
    finalize_spend(reservation, actual_usd=0.5, units={}, ledger_path=ledger)
    assert (
        open_reservation(
            provider="fireworks",
            operation="supervised_fine_tuning",
            metadata_key="job_id",
            metadata_value="job-1",
            ledger_path=ledger,
        )
        is None
    )
