from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _date_key(value: Any) -> tuple[int, str]:
    if not isinstance(value, str) or not value:
        return (1, "")
    candidate = value.replace(" ", "T", 1).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return (1, value)
    return (0, parsed.isoformat())


def split_by_event_time(
    rows: Iterable[dict[str, Any]], train_fraction: float = 0.8
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be between 0.5 and 1")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["event_id"])].append(row)
    if len(grouped) < 2:
        raise ValueError("at least two distinct events are required")

    ordered_event_ids = sorted(
        grouped,
        key=lambda event_id: (
            _date_key(grouped[event_id][0].get("event_ends_at")),
            event_id,
        ),
    )
    split_index = max(1, min(len(ordered_event_ids) - 1, int(len(ordered_event_ids) * train_fraction)))
    train_ids = set(ordered_event_ids[:split_index])
    eval_ids = set(ordered_event_ids[split_index:])
    train = [row for event_id in ordered_event_ids if event_id in train_ids for row in grouped[event_id]]
    evaluation = [
        row for event_id in ordered_event_ids if event_id in eval_ids for row in grouped[event_id]
    ]
    cutoff = str(grouped[ordered_event_ids[split_index]][0].get("event_ends_at") or "")
    return train, evaluation, cutoff


def _clip_probability(value: float) -> float:
    return min(1 - 1e-6, max(1e-6, float(value)))


def score_probabilities(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("labels and probabilities must be non-empty and have equal length")
    clipped = [_clip_probability(value) for value in probabilities]
    brier = sum((probability - label) ** 2 for label, probability in zip(labels, clipped)) / len(labels)
    log_loss = -sum(
        label * math.log(probability) + (1 - label) * math.log(1 - probability)
        for label, probability in zip(labels, clipped)
    ) / len(labels)
    accuracy = sum((probability >= 0.5) == bool(label) for label, probability in zip(labels, clipped)) / len(labels)
    return {
        "brier": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "accuracy_at_0_5": round(accuracy, 6),
    }


def fit_market_blend_weight(
    labels: list[int],
    market_probabilities: list[float],
    model_probabilities: list[float],
    *,
    grid_steps: int = 100,
) -> float:
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive")
    if not labels or len(labels) != len(market_probabilities) or len(labels) != len(
        model_probabilities
    ):
        raise ValueError("labels and probabilities must be non-empty and have equal length")
    return min(
        (step / grid_steps for step in range(grid_steps + 1)),
        key=lambda market_weight: sum(
            (
                market_weight * market_probability
                + (1 - market_weight) * model_probability
                - label
            )
            ** 2
            for label, market_probability, model_probability in zip(
                labels, market_probabilities, model_probabilities, strict=True
            )
        ),
    )


def _text(row: dict[str, Any]) -> str:
    return f"{row.get('event_title', '')} [SEP] {row.get('market_question', '')}"


def _question_model_predictions(
    train: list[dict[str, Any]], evaluation: list[dict[str, Any]]
) -> list[float]:
    labels = [int(row["resolved_yes"]) for row in train]
    if len(set(labels)) < 2:
        return [sum(labels) / len(labels)] * len(evaluation)

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    min_df=2,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=25_000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced",
                    max_iter=1_000,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit([_text(row) for row in train], labels)
    return model.predict_proba([_text(row) for row in evaluation])[:, 1].tolist()


def _rolling_phrase_predictions(
    train: list[dict[str, Any]], evaluation: list[dict[str, Any]], prior_strength: float = 6.0
) -> list[float]:
    base_yes = sum(int(row["resolved_yes"]) for row in train)
    base_rate = base_yes / len(train)
    phrase_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for row in train:
        phrase = str(row.get("phrase_key") or "")
        if phrase:
            phrase_totals[phrase][0] += int(row["resolved_yes"])
            phrase_totals[phrase][1] += 1

    predictions: list[float] = []
    grouped_eval: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluation:
        grouped_eval[str(row["event_id"])].append(row)
    ordered_ids = sorted(
        grouped_eval,
        key=lambda event_id: (_date_key(grouped_eval[event_id][0].get("event_ends_at")), event_id),
    )

    row_prediction: dict[str, float] = {}
    for event_id in ordered_ids:
        event_rows = grouped_eval[event_id]
        for row in event_rows:
            phrase = str(row.get("phrase_key") or "")
            yes_count, total = phrase_totals.get(phrase, [0, 0])
            probability = (yes_count + prior_strength * base_rate) / (total + prior_strength)
            row_prediction[str(row["market_id"])] = probability
        # Update only after the entire event is scored, so sibling markets cannot leak labels.
        for row in event_rows:
            phrase = str(row.get("phrase_key") or "")
            if phrase:
                phrase_totals[phrase][0] += int(row["resolved_yes"])
                phrase_totals[phrase][1] += 1

    predictions.extend(row_prediction[str(row["market_id"])] for row in evaluation)
    return predictions


def evaluate(rows: list[dict[str, Any]], train_fraction: float = 0.8) -> dict[str, Any]:
    train, evaluation, cutoff = split_by_event_time(rows, train_fraction=train_fraction)
    train_labels = [int(row["resolved_yes"]) for row in train]
    eval_labels = [int(row["resolved_yes"]) for row in evaluation]
    train_rate = sum(train_labels) / len(train_labels)

    predictions = {
        "coin_flip": [0.5] * len(evaluation),
        "train_climatology": [train_rate] * len(evaluation),
        "rolling_phrase_history": _rolling_phrase_predictions(train, evaluation),
        "question_text_logistic": _question_model_predictions(train, evaluation),
    }
    metrics: dict[str, Any] = {
        name: score_probabilities(eval_labels, probabilities)
        for name, probabilities in predictions.items()
    }

    opening_indices = [
        index
        for index, row in enumerate(evaluation)
        if row.get("opening_yes_probability") is not None
    ]
    matched_market_subset: dict[str, Any] | None = None
    market_blend_holdout: dict[str, Any] | None = None
    if opening_indices:
        opening_labels = [eval_labels[index] for index in opening_indices]
        opening_probabilities = [
            float(evaluation[index]["opening_yes_probability"]) for index in opening_indices
        ]
        metrics["market_opening_6h_vwap"] = {
            **score_probabilities(opening_labels, opening_probabilities),
            "rows": len(opening_indices),
            "coverage": round(len(opening_indices) / len(evaluation), 6),
        }
        matched_market_subset = {
            "rows": len(opening_indices),
            "metrics": {
                "market_opening_6h_vwap": score_probabilities(
                    opening_labels, opening_probabilities
                ),
                **{
                    name: score_probabilities(
                        opening_labels, [values[index] for index in opening_indices]
                    )
                    for name, values in predictions.items()
                },
            },
        }
        event_end_by_id = {
            str(evaluation[index]["event_id"]): evaluation[index].get("event_ends_at")
            for index in opening_indices
        }
        priced_event_ids = sorted(
            event_end_by_id,
            key=lambda event_id: (_date_key(event_end_by_id[event_id]), event_id),
        )
        if len(priced_event_ids) >= 2:
            calibration_event_count = max(1, len(priced_event_ids) // 2)
            calibration_events = set(priced_event_ids[:calibration_event_count])
            calibration_indices = [
                index
                for index in opening_indices
                if str(evaluation[index]["event_id"]) in calibration_events
            ]
            test_indices = [index for index in opening_indices if index not in calibration_indices]
            calibration_labels = [eval_labels[index] for index in calibration_indices]
            calibration_market = [
                float(evaluation[index]["opening_yes_probability"])
                for index in calibration_indices
            ]
            test_labels = [eval_labels[index] for index in test_indices]
            test_market = [
                float(evaluation[index]["opening_yes_probability"]) for index in test_indices
            ]
            blends: dict[str, Any] = {}
            for name, values in predictions.items():
                market_weight = fit_market_blend_weight(
                    calibration_labels,
                    calibration_market,
                    [values[index] for index in calibration_indices],
                )
                blended_test = [
                    market_weight * market_probability
                    + (1 - market_weight) * values[index]
                    for index, market_probability in zip(
                        test_indices, test_market, strict=True
                    )
                ]
                blends[name] = {
                    "market_weight": market_weight,
                    "model_weight": round(1 - market_weight, 6),
                    "test_metrics": score_probabilities(test_labels, blended_test),
                }
            market_blend_holdout = {
                "contract": "fit weight on earlier priced events, score later priced events",
                "calibration_events": len(calibration_events),
                "calibration_rows": len(calibration_indices),
                "test_events": len(priced_event_ids) - len(calibration_events),
                "test_rows": len(test_indices),
                "market_only_test_metrics": score_probabilities(test_labels, test_market),
                "blends": blends,
            }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "contract": {
            "split": "chronological_by_whole_event",
            "train_fraction": train_fraction,
            "cutoff_event_end": cutoff,
            "paper_trading_only": True,
            "market_price_baseline_status": (
                "available" if opening_indices else "pending_public_trade_reconstruction"
            ),
            "unfinished_parent_events_excluded": True,
        },
        "data": {
            "rows": len(rows),
            "events": len({str(row["event_id"]) for row in rows}),
            "train_rows": len(train),
            "train_events": len({str(row["event_id"]) for row in train}),
            "eval_rows": len(evaluation),
            "eval_events": len({str(row["event_id"]) for row in evaluation}),
            "train_yes_rate": round(train_rate, 6),
            "eval_yes_rate": round(sum(eval_labels) / len(eval_labels), 6),
        },
        "metrics": metrics,
        "matched_market_subset": matched_market_subset,
        "market_blend_holdout": market_blend_holdout,
    }
