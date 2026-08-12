import json
from datetime import UTC, datetime

import pytest

from predict_trump.action_forecasting import (
    ACTION_BASELINE_VERSION,
    EXPERTS,
    _cutoff_safe_prior_predictions,
    _prediction_payload,
    adaptive_horizon,
    aggregate_expert_predictions,
    build_action_ontology,
    build_action_slates,
    build_expert_prompt_records,
    classify_action_question,
    evaluate_action_baseline,
    normalize_action_events,
)
from predict_trump.cli import build_parser
from predict_trump.fireworks_action import (
    _require_offline_gate,
    _validate_action_expert_records,
    run_action_experts,
)


def _market(
    market_id: str,
    question: str,
    *,
    closed: bool,
    yes: bool = True,
    end: str = "2026-01-10T00:00:00Z",
) -> dict:
    return {
        "id": market_id,
        "question": question,
        "closed": closed,
        "active": not closed,
        "startDate": "2026-01-01T00:00:00Z",
        "endDate": end,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": (
            '["1", "0"]' if closed and yes else '["0", "1"]' if closed else '["0.4", "0.6"]'
        ),
        "volume": "1000",
        "liquidity": "200",
        "description": "Resolves from an official announcement.",
    }


def _event(event_id: str, market: dict, *, end: str = "2026-01-10T00:00:00Z") -> dict:
    return {
        "id": event_id,
        "title": market["question"],
        "endDate": end,
        "markets": [market],
    }


def test_action_classifier_keeps_controlled_actions_and_rejects_outcomes() -> None:
    assert classify_action_question("Will Trump meet with Xi before Friday?")["action_family"] == (
        "diplomacy"
    )
    assert classify_action_question("Will Trump sign the tax bill this week?")["action_family"] == (
        "executive_policy"
    )
    assert classify_action_question("Will Trump win the election?") is None
    assert classify_action_question("Will Nikki Haley endorse Trump?") is None


def test_action_market_normalization_separates_resolved_and_open() -> None:
    events = [
        _event("past", _market("resolved", "Will Trump sign the tax bill?", closed=True)),
        _event(
            "future",
            _market(
                "open",
                "Will Trump meet with Xi before September?",
                closed=False,
                end="2026-09-01T00:00:00Z",
            ),
            end="2026-09-01T00:00:00Z",
        ),
        _event("noise", _market("outcome", "Will Trump win the election?", closed=True)),
    ]

    resolved, opened, receipt = normalize_action_events(
        events,
        observed_at=datetime(2026, 8, 12, tzinfo=UTC),
    )

    assert [row["market_id"] for row in resolved] == ["resolved"]
    assert [row["market_id"] for row in opened] == ["open"]
    assert receipt["actor_action_markets"] == 2
    assert opened[0]["paper_trading_only"] is True


def test_action_market_uses_child_market_deadline_before_parent_event_deadline() -> None:
    market = _market(
        "child",
        "Will Trump meet with Xi before September?",
        closed=False,
        end="2026-08-31T00:00:00Z",
    )
    market["description"] = (
        'Resolves "Yes" through August 31, 2026, 11:59 PM ET. Otherwise resolves "No".'
    )
    event = _event("parent", market, end="2026-12-31T00:00:00Z")

    _, opened, _ = normalize_action_events(
        [event],
        observed_at=datetime(2026, 8, 12, tzinfo=UTC),
    )

    assert opened[0]["event_ends_at"] == "2026-09-01T03:59:00+00:00"
    assert opened[0]["market_api_ends_at"] == "2026-08-31T00:00:00Z"
    assert opened[0]["deadline_source"] == "resolution_rules_et"
    assert opened[0]["horizon_bucket"] == "beyond_30_days"


def test_adaptive_horizon_shortens_when_a_hot_event_is_imminent() -> None:
    cutoff = datetime(2026, 8, 12, 12, tzinfo=UTC)

    imminent = adaptive_horizon(
        cutoff=cutoff,
        current_events=[
            {
                "title": "President Trump scheduled to address Iran tonight",
                "published_at": "2026-08-12T11:00:00+00:00",
            }
        ],
    )
    month = adaptive_horizon(cutoff=cutoff, current_events=[])

    assert imminent["bucket"] == "next_4_hours"
    assert imminent["basis"] == "evidence_urgency"
    assert month["bucket"] == "next_30_days"

    expired = adaptive_horizon(
        cutoff=cutoff,
        deadline="2026-08-12T11:00:00+00:00",
    )
    assert expired["bucket"] == "expired"
    assert expired["hours"] == -1


def test_action_ontology_and_baseline_are_chronological() -> None:
    rows = []
    for index in range(10):
        row = {
            "event_id": f"event-{index}",
            "event_ends_at": f"2026-{index + 1:02d}-01T00:00:00Z",
            "market_closed_at": f"2026-{index + 1:02d}-02T00:00:00Z",
            "market_opened_at": f"2025-{index + 1:02d}-01T00:00:00Z",
            "market_id": f"market-{index}",
            "market_question": "Will Trump sign an executive order?",
            "action_family": "executive_policy" if index % 2 else "diplomacy",
            "primary_expert": "executive_policy" if index % 2 else "diplomacy_security",
            "horizon_bucket": "next_7_days",
            "resolved_yes": index % 3 == 0,
            "lead_hours": 24,
            "volume_usd": 100 + index,
        }
        rows.append(row)

    ontology = build_action_ontology(rows)
    empty_ontology = build_action_ontology([])
    report = evaluate_action_baseline(rows, train_fraction=0.8)

    assert ontology["markets"] == 10
    assert empty_ontology["markets"] == 0
    assert empty_ontology["families"] == {}
    assert set(ontology["families"]) == {"diplomacy", "executive_policy"}
    assert report["evaluation_scope"] == "major_action_markets_only"
    assert report["resolved_rows"] == 10
    assert report["train_events"] == 8
    assert report["evaluation_events"] == 2
    assert set(report["metrics"]) == {
        "coin_flip",
        "cutoff_safe_climatology",
        "cutoff_safe_action_family_prior",
        "cutoff_safe_family_horizon_prior",
    }
    assert report["cutoff_safety"]["all_forecasts_cutoff_safe"] is True
    assert set(report["promotion_gates"]) == {
        "action_ontology",
        "horizon_as_probability_feature",
    }


def test_major_action_baseline_excludes_speech_and_post_signal_markets() -> None:
    rows = []
    for index in range(10):
        family = "executive_policy" if index < 8 else "speech_content"
        rows.append(
            {
                "event_id": f"event-{index}",
                "event_ends_at": f"2026-{index + 1:02d}-01T00:00:00Z",
                "market_closed_at": f"2026-{index + 1:02d}-02T00:00:00Z",
                "market_opened_at": f"2025-{index + 1:02d}-01T00:00:00Z",
                "market_id": f"market-{index}",
                "action_family": family,
                "horizon_bucket": "next_7_days",
                "resolved_yes": index % 2,
            }
        )

    major = evaluate_action_baseline(rows)
    all_signals = evaluate_action_baseline(rows, include_signal_markets=True)

    assert major["resolved_rows"] == 8
    assert all_signals["resolved_rows"] == 10


def test_cutoff_safe_prior_ignores_labels_resolved_after_market_opened() -> None:
    rows = [
        {
            "event_id": "known",
            "event_ends_at": "2026-01-01T00:00:00Z",
            "market_closed_at": "2026-01-02T00:00:00Z",
            "market_id": "known-market",
            "market_opened_at": "2025-12-01T00:00:00Z",
            "action_family": "diplomacy",
            "horizon_bucket": "next_7_days",
            "resolved_yes": 1,
        },
        {
            "event_id": "future-label",
            "event_ends_at": "2026-03-01T00:00:00Z",
            "market_closed_at": "2026-03-02T00:00:00Z",
            "market_id": "future-market",
            "market_opened_at": "2026-01-01T00:00:00Z",
            "action_family": "diplomacy",
            "horizon_bucket": "next_7_days",
            "resolved_yes": 0,
        },
        {
            "event_id": "target",
            "event_ends_at": "2026-04-01T00:00:00Z",
            "market_closed_at": "2026-04-02T00:00:00Z",
            "market_id": "target-market",
            "market_opened_at": "2026-02-01T00:00:00Z",
            "action_family": "diplomacy",
            "horizon_bucket": "next_7_days",
            "resolved_yes": 0,
        },
    ]

    predictions, receipt = _cutoff_safe_prior_predictions(
        rows,
        [rows[-1]],
        keys=("action_family",),
        prior_strength=8,
        history_window_events=100,
    )

    assert predictions == [1.0]
    assert receipt["minimum_history_rows"] == 1
    assert receipt["eligibility_rule"] == "market_closed_at <= market_opened_at"


def test_cutoff_safe_prior_caps_history_by_latest_distinct_events() -> None:
    rows = [
        {
            "event_id": f"event-{index}",
            "market_closed_at": f"2026-01-0{index + 1}T00:00:00Z",
            "market_id": f"market-{index}",
            "resolved_yes": label,
            "action_family": "diplomacy",
        }
        for index, label in enumerate([1, 0, 0])
    ]
    target = {
        "event_id": "target",
        "market_id": "target-market",
        "market_opened_at": "2026-02-01T00:00:00Z",
        "resolved_yes": 0,
        "action_family": "diplomacy",
    }

    predictions, receipt = _cutoff_safe_prior_predictions(
        rows,
        [target],
        keys=("action_family",),
        prior_strength=2,
        history_window_events=2,
    )

    assert predictions == [0.0]
    assert receipt["maximum_history_events"] == 2
    assert receipt["maximum_history_rows"] == 2


@pytest.mark.parametrize(
    ("history_closed_at", "target_opened_at", "message"),
    [
        (None, "2026-02-01T00:00:00Z", "requires market_closed_at"),
        ("not-a-time", "2026-02-01T00:00:00Z", "requires market_closed_at"),
        ("2026-01-01T00:00:00Z", None, "requires market_opened_at"),
        ("2026-01-01T00:00:00Z", "not-a-time", "requires market_opened_at"),
    ],
)
def test_cutoff_safe_prior_rejects_missing_or_invalid_cutoff_fields(
    history_closed_at: str | None,
    target_opened_at: str | None,
    message: str,
) -> None:
    history = {
        "event_id": "history",
        "market_id": "history-market",
        "market_closed_at": history_closed_at,
        "resolved_yes": 1,
        "action_family": "diplomacy",
    }
    target = {
        "event_id": "target",
        "market_id": "target-market",
        "market_opened_at": target_opened_at,
        "resolved_yes": 0,
        "action_family": "diplomacy",
    }

    with pytest.raises(ValueError, match=message):
        _cutoff_safe_prior_predictions(
            [history],
            [target],
            keys=("action_family",),
            prior_strength=8,
            history_window_events=100,
        )


def test_action_baseline_handles_minimum_two_event_corpus() -> None:
    rows = [
        {
            "event_id": f"event-{index}",
            "event_ends_at": f"2026-0{index + 1}-01T00:00:00Z",
            "market_closed_at": f"2026-0{index + 1}-02T00:00:00Z",
            "market_opened_at": f"2025-0{index + 1}-01T00:00:00Z",
            "market_id": f"market-{index}",
            "action_family": "diplomacy",
            "horizon_bucket": "next_7_days",
            "resolved_yes": index,
        }
        for index in range(2)
    ]

    report = evaluate_action_baseline(rows)

    assert report["evaluation_rows"] == 1
    assert report["development_validation"]["status"] == "not_run"


def test_action_baseline_never_learns_from_outer_holdout_labels() -> None:
    rows = []
    labels = [1, 1, 1, 0, 0]
    for index, label in enumerate(labels):
        month = index + 1
        rows.append(
            {
                "event_id": f"event-{index}",
                "event_ends_at": f"2026-{month:02d}-20T00:00:00Z",
                "market_closed_at": f"2026-{month:02d}-21T00:00:00Z",
                "market_opened_at": f"2026-{month:02d}-01T00:00:00Z",
                "market_id": f"market-{index}",
                "action_family": "diplomacy",
                "horizon_bucket": "next_7_days",
                "resolved_yes": label,
            }
        )

    report = evaluate_action_baseline(rows, train_fraction=0.6)

    assert report["evaluation_rows"] == 2
    assert report["metrics"]["cutoff_safe_climatology"]["brier"] == pytest.approx(1, abs=1e-5)
    assert report["metrics"]["cutoff_safe_action_family_prior"]["brier"] == pytest.approx(
        1, abs=1e-5
    )


def test_action_baseline_rejects_non_positive_prior_strength() -> None:
    with pytest.raises(ValueError, match="prior_strength must be positive"):
        evaluate_action_baseline([], prior_strength=0)


def test_slates_support_independent_actions_and_withhold_prices_from_most_experts() -> None:
    active = [
        {
            "market_id": "one",
            "observed_at": "2026-08-12T00:00:00+00:00",
            "market_question": "Will Trump meet with Xi before Friday?",
            "action_key": "diplomacy:meet with xi",
            "action_family": "diplomacy",
            "primary_expert": "diplomacy_security",
            "event_ends_at": "2026-08-14T00:00:00Z",
            "resolution_rules": "Official meeting.",
            "market_yes_probability": 0.4,
            "volume_usd": 1000,
            "liquidity_usd": 200,
        },
        {
            "market_id": "two",
            "observed_at": "2026-08-12T00:00:00+00:00",
            "market_question": "Will Trump sign the tax bill before Friday?",
            "action_key": "executive_policy:sign the tax bill",
            "action_family": "executive_policy",
            "primary_expert": "executive_policy",
            "event_ends_at": "2026-08-14T00:00:00Z",
            "resolution_rules": "Official signing.",
            "market_yes_probability": 0.3,
            "volume_usd": 900,
            "liquidity_usd": 100,
        },
    ]
    context = {
        "cutoff": "2026-08-12T00:00:00+00:00",
        "generation_context": {"current_events": [], "recent_truth_social_posts": []},
    }

    slates = build_action_slates(active, context)
    prompts = build_expert_prompt_records(slates)
    legacy_prompts = build_expert_prompt_records(slates, prompt_version="v1")

    assert len(slates) == 1
    assert slates[0]["outcome_ids"][-1] == "no_major_action"
    assert len(prompts) == len(EXPERTS)
    non_market_prompt = next(row for row in prompts if row["expert_id"] == "behavioral_memory")
    market_prompt = next(row for row in prompts if row["expert_id"] == "market_calibration")
    assert "withheld_from_non_market_expert" in non_market_prompt["messages"][1]["content"]
    assert '"market_yes_probability": 0.4' in market_prompt["messages"][1]["content"]
    assert "assigned expert_id is behavioral_memory" in non_market_prompt["messages"][0]["content"]
    assert "do not normalize them to sum to 1" in non_market_prompt["messages"][0]["content"]
    assert prompts[0]["prompt_version"] == "v3"
    assert len(prompts[0]["prompt_sha256"]) == 64
    assert prompts[0]["input_cutoff_safe"] is True
    assert "assigned expert_id" not in legacy_prompts[0]["messages"][0]["content"]
    assert slates[0]["input_audit"]["cutoff_safe"] is True


def test_slates_reject_market_snapshots_newer_than_the_context_cutoff() -> None:
    active = [
        {
            "market_id": "late",
            "observed_at": "2026-08-12T01:00:00+00:00",
            "market_question": "Will Trump meet with Xi before Friday?",
            "action_key": "diplomacy:meet with xi",
            "action_family": "diplomacy",
            "primary_expert": "diplomacy_security",
            "event_ends_at": "2026-08-14T00:00:00Z",
            "resolution_rules": "Official meeting.",
            "market_yes_probability": 0.4,
            "volume_usd": 1000,
            "liquidity_usd": 200,
        }
    ]
    context = {
        "cutoff": "2026-08-12T00:00:00+00:00",
        "generation_context": {"current_events": [], "recent_truth_social_posts": []},
    }

    assert build_action_slates(active, context) == []
    audit_slates = build_action_slates(
        active,
        context,
        allow_post_cutoff_markets_for_audit=True,
    )
    assert audit_slates[0]["input_audit"]["cutoff_safe"] is False
    assert audit_slates[0]["input_audit"]["post_cutoff_market_count"] == 1


def test_expert_aggregation_preserves_one_distribution_and_no_action() -> None:
    slate = {
        "slate_id": "slate:one",
        "horizon": "next_24_hours",
        "outcome_ids": ["action:one", "action:two", "no_major_action"],
        "candidates": [
            {
                "candidate_id": "action:one",
                "question": "Will Trump meet with Xi?",
                "market_yes_probability": 0.1,
            },
            {
                "candidate_id": "action:two",
                "question": "Will Trump sign the bill?",
                "market_yes_probability": 0.4,
            },
        ],
        "input_audit": {"cutoff_safe": True, "deadline_semantics_valid": True},
    }
    prompts = [
        row
        for row in build_expert_prompt_records([slate], prompt_version="v2")
        if row["expert_id"] in {"behavioral_memory", "market_calibration"}
    ]
    prompt_hashes = {row["expert_id"]: row["prompt_sha256"] for row in prompts}
    predictions = [
        {
            "slate_id": "slate:one",
            "expert_id": "behavioral_memory",
            "prediction": (
                '{"slate_id":"slate:one","expert_id":"diplomacy_security",'
                '"confidence":0.8,"probabilities":{"action:one":0.5,'
                '"action:two":0.2,"no_major_action":0.3}}'
            ),
            "confidence": 0.8,
            "prompt_sha256": prompt_hashes["behavioral_memory"],
            "prompt_version": "v2",
        },
        {
            "slate_id": "slate:one",
            "expert_id": "market_calibration",
            "distribution": {"action:one": 0.2, "action:two": 0.4, "no_major_action": 0.4},
            "confidence": 1,
            "prompt_sha256": prompt_hashes["market_calibration"],
            "prompt_version": "v2",
        },
    ]

    report = aggregate_expert_predictions([slate], prompts, predictions)[0]

    assert sum(row["probability"] for row in report["ranked_outcomes"]) == pytest.approx(1)
    assert report["none_of_listed_actions_probability"] > 0
    assert set(report["experts"]) == {"behavioral_memory", "market_calibration"}
    assert report["paper_trading_only"] is True
    assert report["order_placed"] is False
    assert report["candidate_universe_exhaustive"] is False
    action_one = next(row for row in report["ranked_outcomes"] if row["outcome_id"] == "action:one")
    assert action_one["question"] == "Will Trump meet with Xi?"
    assert action_one["ensemble_minus_market"] is None
    assert action_one["probabilities_directly_comparable"] is False
    assert report["expert_audit"]["identity_drift_count"] == 1
    assert report["market_comparison"]["comparable_contract"] is False
    assert report["prompt_audit"]["valid"] is True
    assert report["valid_forward_forecast"] is True


def test_independent_market_probabilities_are_not_forced_to_sum_to_one() -> None:
    slate = {
        "slate_id": "slate:independent",
        "horizon": "next_30_days",
        "outcome_ids": ["action:one", "action:two", "no_major_action"],
        "candidates": [
            {
                "candidate_id": "action:one",
                "question": "Will Trump meet with Xi?",
                "market_yes_probability": 0.3,
            },
            {
                "candidate_id": "action:two",
                "question": "Will Trump meet with Putin?",
                "market_yes_probability": 0.2,
            },
        ],
        "input_audit": {"cutoff_safe": True, "deadline_semantics_valid": True},
    }
    prompts = [
        row
        for row in build_expert_prompt_records([slate], prompt_version="v3")
        if row["expert_id"] in {"behavioral_memory", "market_calibration"}
    ]
    prompt_hashes = {row["expert_id"]: row["prompt_sha256"] for row in prompts}
    predictions = [
        {
            "slate_id": "slate:independent",
            "expert_id": "behavioral_memory",
            "prediction": (
                '{"slate_id":"slate:independent","expert_id":"behavioral_memory",'
                '"candidate_probabilities":{"action:one":0.7,"action:two":0.6},'
                '"none_of_listed_actions_probability":0.1}'
            ),
            "prompt_sha256": prompt_hashes["behavioral_memory"],
            "prompt_version": "v3",
        },
        {
            "slate_id": "slate:independent",
            "expert_id": "market_calibration",
            "prediction": (
                '{"slate_id":"slate:independent","expert_id":"market_calibration",'
                '"candidate_probabilities":{"action:one":0.5,"action:two":0.4},'
                '"none_of_listed_actions_probability":0.2}'
            ),
            "prompt_sha256": prompt_hashes["market_calibration"],
            "prompt_version": "v3",
        },
    ]

    report = aggregate_expert_predictions([slate], prompts, predictions)[0]

    assert report["probability_contract"] == "independent_occurrence_by_deadline"
    assert sum(row["probability"] for row in report["ranked_outcomes"]) > 1
    assert report["winner"]["outcome_id"] == "action:one"
    assert report["market_comparison"]["comparable_contract"] is True
    assert report["entropy"] is None


def test_aggregation_rejects_prompt_hash_drift() -> None:
    slate = {
        "slate_id": "slate:hash",
        "horizon": "next_7_days",
        "outcome_ids": ["action:one", "no_major_action"],
        "candidates": [],
        "input_audit": {"cutoff_safe": True, "deadline_semantics_valid": True},
    }
    prompts = [
        row
        for row in build_expert_prompt_records([slate], prompt_version="v2")
        if row["expert_id"] == "behavioral_memory"
    ]
    predictions = [
        {
            "slate_id": "slate:hash",
            "expert_id": "behavioral_memory",
            "prompt_sha256": "stale",
            "distribution": {"action:one": 0.5, "no_major_action": 0.5},
        }
    ]

    with pytest.raises(ValueError, match="prompt hash mismatch"):
        aggregate_expert_predictions([slate], prompts, predictions, minimum_experts=1)


def test_v3_aggregation_rejects_legacy_shape_and_missing_none_probability() -> None:
    slate = {
        "slate_id": "slate:v3",
        "horizon": "next_7_days",
        "outcome_ids": ["action:one", "no_major_action"],
        "candidates": [],
        "input_audit": {"cutoff_safe": True, "deadline_semantics_valid": True},
    }
    prompt = next(
        row
        for row in build_expert_prompt_records([slate], prompt_version="v3")
        if row["expert_id"] == "behavioral_memory"
    )
    base = {
        "slate_id": "slate:v3",
        "expert_id": "behavioral_memory",
        "prompt_sha256": prompt["prompt_sha256"],
        "prompt_version": "v3",
    }
    legacy = {
        **base,
        "distribution": {"action:one": 0.5, "no_major_action": 0.5},
    }
    missing_none = {
        **base,
        "prediction": (
            '{"slate_id":"slate:v3","expert_id":"behavioral_memory",'
            '"candidate_probabilities":{"action:one":0.5}}'
        ),
    }

    with pytest.raises(ValueError, match="legacy probability contract"):
        aggregate_expert_predictions([slate], [prompt], [legacy], minimum_experts=1)
    with pytest.raises(ValueError, match="omitted none_of_listed_actions_probability"):
        aggregate_expert_predictions([slate], [prompt], [missing_none], minimum_experts=1)


def test_prediction_payload_keeps_model_confidence_over_request_metadata() -> None:
    payload = _prediction_payload(
        {
            "slate_id": "slate:confidence",
            "expert_id": "behavioral_memory",
            "confidence": 0.1,
            "prediction": (
                '{"slate_id":"slate:confidence","expert_id":"behavioral_memory",'
                '"confidence":0.8,"probabilities":{}}'
            ),
        }
    )

    assert payload["confidence"] == 0.8


def test_paid_action_experts_fail_closed_without_a_passing_offline_gate(tmp_path) -> None:
    missing = tmp_path / "missing.json"
    failed = tmp_path / "failed.json"
    wrong_scope = tmp_path / "wrong-scope.json"
    legacy_passing = tmp_path / "legacy-passing.json"
    failed.write_text(
        f'{{"baseline_version":"{ACTION_BASELINE_VERSION}",'
        '"evaluation_scope":"major_action_markets_only",'
        '"cutoff_safety":{"all_forecasts_cutoff_safe":true,'
        '"forecast_time_field":"market_opened_at",'
        '"label_available_at_field":"market_closed_at",'
        '"eligibility_rule":"market_closed_at <= market_opened_at",'
        '"history_window_events":100,"history_scope":"outer_training_events_only"},'
        '"promotion_gates":{"action_ontology":{"metric":"brier",'
        '"requirement":"cutoff_safe_action_family_prior beats cutoff_safe_climatology",'
        '"passed":false}}}',
        encoding="utf-8",
    )
    wrong_scope.write_text(
        f'{{"baseline_version":"{ACTION_BASELINE_VERSION}",'
        '"evaluation_scope":"all_action_and_behavioral_signal_markets",'
        '"cutoff_safety":{"all_forecasts_cutoff_safe":true,'
        '"forecast_time_field":"market_opened_at",'
        '"label_available_at_field":"market_closed_at",'
        '"eligibility_rule":"market_closed_at <= market_opened_at",'
        '"history_window_events":100,"history_scope":"outer_training_events_only"},'
        '"promotion_gates":{"action_ontology":{"metric":"brier",'
        '"requirement":"cutoff_safe_action_family_prior beats cutoff_safe_climatology",'
        '"passed":true}}}',
        encoding="utf-8",
    )
    legacy_passing.write_text(
        '{"evaluation_scope":"major_action_markets_only",'
        '"promotion_gates":{"action_ontology":{"metric":"brier","passed":true}}}',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="requires an offline baseline"):
        _require_offline_gate(missing)
    with pytest.raises(RuntimeError, match="action ontology gate failed"):
        _require_offline_gate(failed)
    with pytest.raises(RuntimeError, match="major_action_markets_only"):
        _require_offline_gate(wrong_scope)
    with pytest.raises(RuntimeError, match=f"baseline version {ACTION_BASELINE_VERSION}"):
        _require_offline_gate(legacy_passing)


def _passing_action_baseline_report() -> dict:
    return {
        "baseline_version": ACTION_BASELINE_VERSION,
        "evaluation_scope": "major_action_markets_only",
        "cutoff_safety": {
            "all_forecasts_cutoff_safe": True,
            "forecast_time_field": "market_opened_at",
            "label_available_at_field": "market_closed_at",
            "eligibility_rule": "market_closed_at <= market_opened_at",
            "history_window_events": 100,
            "history_scope": "outer_training_events_only",
        },
        "promotion_gates": {
            "action_ontology": {
                "metric": "brier",
                "requirement": (
                    "cutoff_safe_action_family_prior beats cutoff_safe_climatology"
                ),
                "passed": True,
            }
        },
    }


def test_paid_action_experts_accept_verified_cutoff_safe_gate(tmp_path) -> None:
    baseline = tmp_path / "passing.json"
    report = _passing_action_baseline_report()
    baseline.write_text(json.dumps(report), encoding="utf-8")

    assert _require_offline_gate(baseline) == report


@pytest.mark.parametrize(
    ("section", "replacement", "message"),
    [
        ("cutoff_safety", {}, "cutoff-safe baseline receipt"),
        (
            "promotion_gates",
            {"action_ontology": {"metric": "log_loss", "passed": True}},
            "action ontology gate contract",
        ),
    ],
)
def test_paid_action_experts_reject_malformed_gate_receipts(
    tmp_path,
    section: str,
    replacement: dict,
    message: str,
) -> None:
    baseline = tmp_path / f"malformed-{section}.json"
    report = _passing_action_baseline_report()
    report[section] = replacement
    baseline.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(RuntimeError, match=message):
        _require_offline_gate(baseline)


def test_action_baseline_cli_forwards_history_window_setting() -> None:
    args = build_parser().parse_args(
        ["action-baseline", "--history-window-events", "17"]
    )

    assert args.history_window_events == 17


def test_paid_action_experts_reject_unsafe_or_mutated_prompts() -> None:
    safe_slate = {
        "slate_id": "slate:paid",
        "horizon": "next_7_days",
        "outcome_ids": ["action:one", "no_major_action"],
        "candidates": [],
        "input_audit": {"cutoff_safe": True, "deadline_semantics_valid": True},
    }
    safe = build_expert_prompt_records([safe_slate])[:1]
    unsafe = [{**safe[0], "input_cutoff_safe": False}]
    mutated = [{**safe[0], "messages": [{"role": "user", "content": "changed"}]}]

    _validate_action_expert_records(safe)
    with pytest.raises(RuntimeError, match="cutoff-safe prompt inputs"):
        _validate_action_expert_records(unsafe)
    with pytest.raises(RuntimeError, match="exact prompt SHA-256"):
        _validate_action_expert_records(mutated)


def test_paid_action_expert_limit_must_be_positive(tmp_path) -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        run_action_experts(
            [{}],
            predictions_output=tmp_path / "predictions.jsonl",
            report_output=tmp_path / "report.json",
            limit=0,
        )
