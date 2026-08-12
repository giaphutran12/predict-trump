import json
from pathlib import Path

import pytest

from predict_trump.cohort import (
    ShadowCohort,
    authoritative_outcome,
    eligible_outcomes,
    enumerate_active_targets,
    information_matched_price,
    load_constitution,
    normalize_target,
    timing_receipt,
)
from predict_trump.contracts import OperatorError


def _market(index: int) -> dict:
    return {
        "id": f"market-{index}",
        "conditionId": f"condition-{index}",
        "event_id": f"event-{index}",
        "question": f"Will Trump sign tariff order {index} by August 20?",
        "description": "Resolves from a signed Federal Register order.",
        "endDate": "2026-08-20T00:00:00Z",
        "active": True,
        "closed": False,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["0.40", "0.60"]',
    }


def test_exhaustive_target_manifest_is_stable_under_reordering_and_repaging() -> None:
    rows = [_market(index) for index in range(4)]

    first, first_receipt = enumerate_active_targets(
        lambda offset, limit: rows[offset : offset + limit],
        first_observed_at="2026-08-13T00:00:00Z",
        page_size=2,
    )
    reordered = [rows[2], rows[0], rows[3], rows[1]]
    second, second_receipt = enumerate_active_targets(
        lambda offset, limit: reordered[offset : offset + limit],
        first_observed_at="2026-08-13T00:00:00Z",
        page_size=3,
    )

    assert first == second
    assert first_receipt["target_manifest_hash"] == second_receipt["target_manifest_hash"]
    assert first_receipt["ranked_search_used"] is False
    assert all(target["classification_receipt_hash"] for target in first)


def test_target_discovery_rejects_non_progress_and_conflicting_duplicates() -> None:
    page = [_market(index) for index in range(2)]
    with pytest.raises(ValueError, match="no progress"):
        enumerate_active_targets(
            lambda offset, limit: page,
            first_observed_at="2026-08-13T00:00:00Z",
            page_size=2,
        )

    conflicting = {**page[0], "description": "conflicting rules"}
    with pytest.raises(ValueError, match="conflict"):
        enumerate_active_targets(
            lambda offset, limit: page if offset == 0 else [conflicting],
            first_observed_at="2026-08-13T00:00:00Z",
            page_size=2,
        )


def test_target_identity_changes_when_authoritative_rules_change() -> None:
    market = _market(1)
    original = normalize_target(market, first_observed_at="2026-08-13T00:00:00Z")
    market["description"] = "Corrected rule from a signed and published order."
    corrected = normalize_target(market, first_observed_at="2026-08-13T00:00:00Z")

    assert original["condition_id"] == corrected["condition_id"]
    assert original["target_version_id"] != corrected["target_version_id"]
    assert original["logical_proposition_id"] == corrected["logical_proposition_id"]


def test_market_close_does_not_make_outcome_trainable_before_finalized_at() -> None:
    target = normalize_target(_market(1), first_observed_at="2026-08-13T00:00:00Z")
    outcome = authoritative_outcome(
        target=target,
        outcome_value=1,
        finalized_at="2026-08-16T00:00:00Z",
        resolution_source_url="https://www.federalregister.gov/documents/test",
        resolution_snapshot_sha256="a" * 64,
        observed_at="2026-08-16T00:05:00Z",
    )

    assert eligible_outcomes([outcome], forecast_cutoff="2026-08-15T23:59:59Z") == []
    assert eligible_outcomes([outcome], forecast_cutoff="2026-08-16T00:00:00Z") == [outcome]
    assert "market_closed_at" not in outcome


def test_non_authoritative_outcome_shape_fails_closed() -> None:
    with pytest.raises(ValueError, match="authoritative outcome missing fields"):
        eligible_outcomes(
            [
                {
                    "condition_id": "condition-1",
                    "outcome_value": 1,
                    "finalized_at": "2026-08-16T00:00:00Z",
                }
            ],
            forecast_cutoff="2026-08-17T00:00:00Z",
        )


def test_authoritative_outcomes_require_https_without_credentials() -> None:
    target = normalize_target(_market(1), first_observed_at="2026-08-13T00:00:00Z")
    for url in (
        "http://www.federalregister.gov/documents/test",
        "https://user:pass@www.federalregister.gov/documents/test",
    ):
        with pytest.raises(ValueError, match="HTTPS"):
            authoritative_outcome(
                target=target,
                outcome_value=1,
                finalized_at="2026-08-16T00:00:00Z",
                resolution_source_url=url,
                resolution_snapshot_sha256="a" * 64,
                observed_at="2026-08-16T00:05:00Z",
            )


def test_information_matched_price_never_uses_later_snapshot() -> None:
    snapshots = [
        {
            "condition_id": "condition-1",
            "observed_at": "2026-08-13T00:00:00Z",
            "yes_probability": 0.4,
        },
        {
            "condition_id": "condition-1",
            "observed_at": "2026-08-13T00:10:00Z",
            "yes_probability": 0.9,
        },
    ]

    selected = information_matched_price(
        snapshots,
        condition_id="condition-1",
        forecast_cutoff="2026-08-13T00:05:00Z",
    )

    assert selected["yes_probability"] == 0.4


def test_timing_receipt_invalidates_late_issue() -> None:
    receipt = timing_receipt(
        scheduled_cutoff="2026-08-13T00:00:00Z",
        forecast_started_at="2026-08-13T00:00:05Z",
        forecast_issued_at="2026-08-13T00:02:00Z",
        market_snapshot_at="2026-08-13T00:00:10Z",
        corpus_snapshot_at="2026-08-13T00:00:10Z",
        persisted_snapshot_hash="a" * 64,
    )

    assert receipt["valid_for_scoring"] is False
    assert receipt["status"] == "audit_only"


def test_timing_receipt_rejects_snapshot_observed_after_issue() -> None:
    receipt = timing_receipt(
        scheduled_cutoff="2026-08-13T00:00:00Z",
        forecast_started_at="2026-08-13T00:00:05Z",
        forecast_issued_at="2026-08-13T00:00:30Z",
        market_snapshot_at="2026-08-13T00:00:31Z",
        corpus_snapshot_at="2026-08-13T00:00:10Z",
        persisted_snapshot_hash="a" * 64,
    )

    assert receipt["valid_for_scoring"] is False


def test_timing_receipt_marks_poll_after_fifteen_minutes_missed() -> None:
    receipt = timing_receipt(
        scheduled_cutoff="2026-08-13T00:00:00Z",
        forecast_started_at="2026-08-13T00:16:00Z",
        forecast_issued_at="2026-08-13T00:16:10Z",
        market_snapshot_at="2026-08-13T00:16:05Z",
        corpus_snapshot_at="2026-08-13T00:16:05Z",
        persisted_snapshot_hash="a" * 64,
    )

    assert receipt["status"] == "missed"
    assert receipt["reason_code"] == "MISSED_POLL_WINDOW"


def test_shadow_lifecycle_is_idempotent_and_never_opens_scored_cohort(tmp_path: Path) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    state = cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    fixture = json.loads(Path("tests/fixtures/cohort-smoke/poll.json").read_text())

    first = cohort.poll(fixture, scheduled_cutoff="2026-08-13T00:00:00Z")
    before_status = cohort.state_path.read_bytes()
    status = cohort.status()
    after_status = cohort.state_path.read_bytes()
    second = cohort.poll(fixture, scheduled_cutoff="2026-08-13T00:00:00Z")

    assert first["target_count"] == 1
    assert first["scored"] is False
    assert second["idempotent_replay"] is True
    assert status["read_only"] is True
    assert before_status == after_status
    assert state["mode"] == "shadow"
    assert state["closes_at"] == "2026-11-11T00:00:00Z"
    assert state["fixed_scoring_at"] == "2026-12-26T00:00:00Z"
    with pytest.raises(OperatorError, match="scored cohort"):
        cohort.scored_open()
    with pytest.raises(OperatorError) as reinit_error:
        cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    assert reinit_error.value.error_code == "COHORT_ALREADY_INITIALIZED"


def test_shadow_poll_can_use_exhaustive_live_page_contract_without_ranked_search(
    tmp_path: Path,
) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    rows = [_market(1), _market(2)]
    calls = []

    def fetch_page(offset: int, limit: int) -> list[dict]:
        calls.append((offset, limit))
        return rows[offset : offset + limit]

    poll = cohort.poll(
        None,
        scheduled_cutoff="2026-08-13T00:00:00Z",
        fetch_page=fetch_page,
    )

    assert calls == [(0, 100)]
    assert poll["target_count"] == 2
    assert Path(poll["market_snapshot_path"]).exists()
    assert Path(poll["target_manifest_path"]).exists()
    assert Path(poll["price_snapshot_path"]).exists()
    price_snapshot = json.loads(Path(poll["price_snapshot_path"]).read_text())
    assert price_snapshot["prices"][0]["yes_probability"] == 0.4
    assert poll["scored"] is False


def test_shadow_price_coverage_counts_distinct_eligible_conditions(tmp_path: Path) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    market = _market(1)

    poll = cohort.poll({"markets": [market, market]}, scheduled_cutoff="2026-08-13T00:00:00Z")

    assert poll["price_count"] == 1
    assert poll["missing_price_count"] == 0


def test_shadow_poll_after_close_is_audit_only(tmp_path: Path) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    poll = cohort.poll({"markets": []}, scheduled_cutoff="2026-11-11T00:00:00Z")

    assert poll["status"] == "audit_only"
    assert poll["timing"]["reason_code"] == "COHORT_CLOSED"
    assert cohort.status()["status"] == "closed_shadow"


def test_shadow_target_correction_appends_version_with_supersession_lineage(
    tmp_path: Path,
) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    original_market = _market(1)
    corrected_market = {**original_market, "description": "Corrected signed-order rule."}

    first = cohort.poll({"markets": [original_market]}, scheduled_cutoff="2026-08-13T00:00:00Z")
    second = cohort.poll({"markets": [corrected_market]}, scheduled_cutoff="2026-08-14T00:00:00Z")
    first_target = json.loads(Path(first["target_manifest_path"]).read_text())["targets"][0]
    second_target = json.loads(Path(second["target_manifest_path"]).read_text())["targets"][0]

    assert second_target["target_version_id"] != first_target["target_version_id"]
    assert second_target["logical_proposition_id"] == first_target["logical_proposition_id"]
    assert second_target["supersedes_target_version_id"] == first_target["target_version_id"]
    assert second_target["first_observed_at"] == first_target["first_observed_at"]
    assert (
        second_target["classification_receipt_hash"] == first_target["classification_receipt_hash"]
    )


def test_shadow_records_authoritative_outcomes_as_isolated_unscored_artifact(
    tmp_path: Path,
) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    poll = cohort.poll({"markets": [_market(1)]}, scheduled_cutoff="2026-08-13T00:00:00Z")
    target = json.loads(Path(poll["target_manifest_path"]).read_text())["targets"][0]
    outcome = authoritative_outcome(
        target=target,
        outcome_value=1,
        finalized_at="2026-08-16T00:00:00Z",
        resolution_source_url="https://www.federalregister.gov/documents/test",
        resolution_snapshot_sha256="a" * 64,
        observed_at="2026-08-16T00:05:00Z",
    )

    receipt = cohort.record_outcomes([outcome])

    assert receipt["scored"] is False
    assert Path(receipt["outcome_path"]).exists()
    assert receipt["outcome_count"] == 1

    with pytest.raises(OperatorError) as duplicate_error:
        cohort.record_outcomes([outcome, outcome])

    assert duplicate_error.value.error_code == "OUTCOME_DUPLICATE"

    conflicting = {**outcome, "outcome_value": 0}
    with pytest.raises(OperatorError) as error:
        cohort.record_outcomes([conflicting])

    assert error.value.error_code == "OUTCOME_CONFLICT"


def test_record_outcomes_fails_if_bound_target_manifest_is_missing(tmp_path: Path) -> None:
    cohort = ShadowCohort(tmp_path)
    constitution = load_constitution(Path("config/evaluation.toml"))
    cohort.init(manifest={"opened_at": "2026-08-13T00:00:00Z"}, constitution=constitution)
    poll = cohort.poll({"markets": [_market(1)]}, scheduled_cutoff="2026-08-13T00:00:00Z")
    target = json.loads(Path(poll["target_manifest_path"]).read_text())["targets"][0]
    Path(poll["target_manifest_path"]).unlink()
    outcome = authoritative_outcome(
        target=target,
        outcome_value=1,
        finalized_at="2026-08-16T00:00:00Z",
        resolution_source_url="https://www.federalregister.gov/documents/test",
        resolution_snapshot_sha256="a" * 64,
        observed_at="2026-08-16T00:05:00Z",
    )

    with pytest.raises(OperatorError) as error:
        cohort.record_outcomes([outcome])

    assert error.value.error_code == "COHORT_ARTIFACT_MISSING"
