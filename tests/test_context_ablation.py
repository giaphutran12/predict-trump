import json
from pathlib import Path

from predict_trump.context_ablation import (
    SparseModelConstitution,
    run_matched_sparse_ablation,
)
from predict_trump.evidence import parse_instant
from predict_trump.temporal_retrieval import RetrievalDocument


def _target(index: int, cutoff: str) -> dict:
    return {
        "condition_id": f"condition-{index}",
        "target_version_id": f"target-{index}",
        "logical_proposition_id": f"logical-{index}",
        "evaluation_cluster_id": f"cluster-{index}",
        "question": f"Will Trump sign order {index}?",
        "action_family": "executive_policy",
        "horizon_bucket": "next_7_days",
        "forecast_cutoff": cutoff,
        "decision_boundary": cutoff,
    }


def _outcome(index: int, value: int, finalized_at: str) -> dict:
    return {
        "outcome_schema_version": "target-outcome-v1",
        "target_version_id": f"target-{index}",
        "condition_id": f"condition-{index}",
        "logical_proposition_id": f"logical-{index}",
        "evaluation_cluster_id": f"cluster-{index}",
        "outcome_value": value,
        "finalized_at": finalized_at,
        "resolution_source_url": f"https://www.federalregister.gov/documents/{index}",
        "resolution_snapshot_sha256": f"{index}" * 64,
        "outcome_observed_at": finalized_at,
    }


def test_matched_ablation_uses_identical_rows_and_finalized_labels() -> None:
    targets = [
        _target(1, "2026-01-01T00:00:00Z"),
        _target(2, "2026-01-03T00:00:00Z"),
        _target(3, "2026-01-05T00:00:00Z"),
        _target(4, "2026-01-07T00:00:00Z"),
    ]
    outcomes = [
        _outcome(1, 1, "2026-01-02T00:00:00Z"),
        _outcome(2, 0, "2026-01-04T00:00:00Z"),
        _outcome(3, 1, "2026-01-06T00:00:00Z"),
        _outcome(4, 0, "2026-01-08T00:00:00Z"),
    ]
    evidence = [
        RetrievalDocument(
            document_id="evidence-1",
            source="govinfo_cpd",
            source_url=None,
            published_at="2025-12-20T00:00:00Z",
            text="executive order policy",
            display_text="executive order policy",
        )
    ]

    report = run_matched_sparse_ablation(
        targets=targets,
        outcomes=outcomes,
        evidence_documents=evidence,
        constitution=SparseModelConstitution(bootstrap_samples=100),
    )

    assert report["matched_contract"]["same_training_rows"] is True
    assert report["matched_contract"]["label_available_at_field"] == "finalized_at"
    assert report["matched_contract"]["market_closed_at_used_for_label_availability"] is False
    assert report["spend_gate_open"] is False
    row = next(item for item in report["rows"] if item["condition_id"] == "condition-4")
    assert row["eligible_training_condition_ids"] == [
        "condition-1",
        "condition-2",
        "condition-3",
    ]


def test_later_finalized_label_cannot_change_earlier_forecast() -> None:
    targets = [
        _target(1, "2026-01-01T00:00:00Z"),
        _target(2, "2026-01-03T00:00:00Z"),
        _target(3, "2026-01-05T00:00:00Z"),
        _target(4, "2026-01-07T00:00:00Z"),
    ]
    base_outcomes = [
        _outcome(1, 1, "2026-01-02T00:00:00Z"),
        _outcome(2, 0, "2026-01-04T00:00:00Z"),
        _outcome(4, 0, "2026-01-08T00:00:00Z"),
    ]
    later_label = _outcome(3, 1, "2026-02-01T00:00:00Z")
    constitution = SparseModelConstitution(bootstrap_samples=100)

    before = run_matched_sparse_ablation(
        targets=targets,
        outcomes=base_outcomes,
        evidence_documents=[],
        constitution=constitution,
    )
    after = run_matched_sparse_ablation(
        targets=targets,
        outcomes=[*base_outcomes, later_label],
        evidence_documents=[],
        constitution=constitution,
    )
    before_row = next(item for item in before["rows"] if item["condition_id"] == "condition-4")
    after_row = next(item for item in after["rows"] if item["condition_id"] == "condition-4")

    assert before_row["training_row_hash"] == after_row["training_row_hash"]
    assert before_row["base_probability"] == after_row["base_probability"]
    assert before_row["retrieval_probability"] == after_row["retrieval_probability"]


def test_unresolved_targets_are_counted_bounded_and_excluded_from_proper_scores() -> None:
    targets = [
        _target(1, "2026-01-01T00:00:00Z"),
        _target(2, "2026-01-03T00:00:00Z"),
    ]

    report = run_matched_sparse_ablation(
        targets=targets,
        outcomes=[_outcome(1, 1, "2026-01-02T00:00:00Z")],
        evidence_documents=[],
        constitution=SparseModelConstitution(bootstrap_samples=100),
    )

    coverage = report["target_coverage"]
    assert coverage["resolved_targets"] == 1
    assert coverage["unresolved_targets"] == 1
    assert coverage["unresolved_excluded_from_proper_scores"] is True
    assert coverage["unresolved_bounds"]["best_case_brier_delta"] is not None
    assert [row["condition_id"] for row in report["rows"]] == ["condition-1"]
    assert [row["condition_id"] for row in report["unresolved_rows"]] == ["condition-2"]
    assert report["research_gate"]["sufficient_sample"] is False
    assert report["research_gate"]["passed"] is False


def test_demo_negative_labels_finalize_at_or_after_decision_boundary() -> None:
    fixture = json.loads(
        Path("src/predict_trump/fixtures/ablation.json").read_text(encoding="utf-8")
    )
    targets = {target["condition_id"]: target for target in fixture["targets"]}

    for outcome in fixture["outcomes"]:
        if outcome["outcome_value"] == 0:
            target = targets[outcome["condition_id"]]
            assert parse_instant(
                outcome["finalized_at"], field_name="finalized_at"
            ) >= parse_instant(target["decision_boundary"], field_name="decision_boundary")
