from __future__ import annotations

import re
from collections import Counter
from itertools import pairwise
from statistics import fmean
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
_NUMBER = re.compile(
    r"\b(?:\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.IGNORECASE
)
_PROPER = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


def _tokens(text: str) -> list[str]:
    return [token.lower().replace("’", "'") for token in _TOKEN.findall(text)]


def _counter_f1(reference: list[Any], prediction: list[Any]) -> float:
    if not reference or not prediction:
        return 0.0
    overlap = sum((Counter(reference) & Counter(prediction)).values())
    precision = overlap / len(prediction)
    recall = overlap / len(reference)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _lcs_length(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def _set_recall(reference: set[str], prediction: set[str]) -> float | None:
    if not reference:
        return None
    return len(reference & prediction) / len(reference)


def score_generation(reference: str, prediction: str) -> dict[str, float | None]:
    reference_tokens = _tokens(reference)
    prediction_tokens = _tokens(prediction)
    reference_content = [
        token for token in reference_tokens if len(token) > 2 and token not in ENGLISH_STOP_WORDS
    ]
    prediction_content = [
        token for token in prediction_tokens if len(token) > 2 and token not in ENGLISH_STOP_WORDS
    ]
    reference_bigrams = list(pairwise(reference_tokens))
    prediction_bigrams = list(pairwise(prediction_tokens))
    lcs = _lcs_length(reference_tokens, prediction_tokens)
    rouge_precision = lcs / len(prediction_tokens) if prediction_tokens else 0.0
    rouge_recall = lcs / len(reference_tokens) if reference_tokens else 0.0
    rouge_l_f1 = (
        2 * rouge_precision * rouge_recall / (rouge_precision + rouge_recall)
        if rouge_precision + rouge_recall
        else 0.0
    )
    reference_numbers = {match.group(0).lower() for match in _NUMBER.finditer(reference)}
    prediction_numbers = {match.group(0).lower() for match in _NUMBER.finditer(prediction)}
    reference_entities = {match.group(0).lower() for match in _PROPER.finditer(reference)}
    prediction_entities = {match.group(0).lower() for match in _PROPER.finditer(prediction)}
    return {
        "unigram_f1": _counter_f1(reference_tokens, prediction_tokens),
        "content_unigram_f1": _counter_f1(reference_content, prediction_content),
        "bigram_f1": _counter_f1(reference_bigrams, prediction_bigrams),
        "rouge_l_f1": rouge_l_f1,
        "number_recall": _set_recall(reference_numbers, prediction_numbers),
        "proper_name_recall": _set_recall(reference_entities, prediction_entities),
        "reference_words": float(len(reference_tokens)),
        "prediction_words": float(len(prediction_tokens)),
    }


def evaluate_generations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [
        score_generation(str(row["reference"]), str(row["prediction"])) for row in rows
    ]
    if not scored:
        raise ValueError("at least one generation is required")
    metrics: dict[str, float] = {}
    for key in scored[0]:
        values = [float(row[key]) for row in scored if row[key] is not None]
        if values:
            metrics[key] = fmean(values)
    return {"examples": len(rows), "metrics": metrics}


def _evenly_spaced_indices(length: int, count: int) -> list[int]:
    if not 0 < count <= length:
        raise ValueError("count must be between one and length")
    if count == length:
        return list(range(length))
    if count == 1:
        return [length // 2]
    return [round(index * (length - 1) / (count - 1)) for index in range(count)]


def event_balanced_sample(
    records: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Select a deterministic, chronology-spanning sample with near-equal event quotas."""
    if len(records) != len(manifest):
        raise ValueError("records and manifest must have equal lengths")
    if not records:
        raise ValueError("records and manifest cannot be empty")
    if limit <= 0:
        raise ValueError("limit must be positive")
    limit = min(limit, len(records))

    grouped: dict[str, list[int]] = {}
    for index, row in enumerate(manifest):
        group = str(
            row.get("source_url")
            or f"{row.get('date', '')}|{row.get('event', '')}"
        )
        grouped.setdefault(group, []).append(index)
    ordered_groups = sorted(
        grouped,
        key=lambda group: (
            str(manifest[grouped[group][0]].get("date") or ""),
            grouped[group][0],
        ),
    )

    quotas = {group: 0 for group in ordered_groups}
    remaining = limit
    while remaining:
        eligible = [group for group in ordered_groups if quotas[group] < len(grouped[group])]
        if not eligible:
            break
        take = min(remaining, len(eligible))
        chosen = [eligible[index] for index in _evenly_spaced_indices(len(eligible), take)]
        for group in chosen:
            quotas[group] += 1
        remaining -= take

    selected_indices: list[int] = []
    for group in ordered_groups:
        quota = quotas[group]
        if not quota:
            continue
        selected_indices.extend(
            grouped[group][position]
            for position in _evenly_spaced_indices(len(grouped[group]), quota)
        )
    selected_indices.sort()
    sampled_records = [records[index] for index in selected_indices]
    sampled_manifest = [manifest[index] for index in selected_indices]
    dates = [str(row.get("date")) for row in sampled_manifest if row.get("date")]
    receipt = {
        "input_records": len(records),
        "sampled_records": len(sampled_records),
        "source_events": sum(quota > 0 for quota in quotas.values()),
        "date_start": min(dates) if dates else None,
        "date_end": max(dates) if dates else None,
        "minimum_records_per_event": min((quota for quota in quotas.values() if quota), default=0),
        "maximum_records_per_event": max(quotas.values(), default=0),
        "selection": "deterministic_event_balanced_chronology_spanning",
    }
    return sampled_records, sampled_manifest, receipt


def combine_evaluation_sets(
    sets: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not sets:
        raise ValueError("at least one evaluation set is required")
    combined_records: list[dict[str, Any]] = []
    combined_manifest: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for name, records, manifest in sets:
        if len(records) != len(manifest):
            raise ValueError(f"records and manifest length mismatch for {name}")
        start = len(combined_records)
        combined_records.extend(records)
        combined_manifest.extend(manifest)
        segments.append(
            {
                "name": name,
                "start_index": start,
                "end_index_exclusive": len(combined_records),
                "records": len(records),
            }
        )
    return combined_records, combined_manifest, {
        "records": len(combined_records),
        "segments": segments,
    }


def paired_generation_comparison(
    candidate_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    *,
    groups: dict[int, str] | None = None,
    bootstrap_samples: int = 10_000,
    seed: int = 614,
) -> dict[str, Any]:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    candidate_by_index = {int(row["eval_index"]): row for row in candidate_rows}
    baseline_by_index = {int(row["eval_index"]): row for row in baseline_rows}
    shared_indices = sorted(candidate_by_index.keys() & baseline_by_index.keys())
    if not shared_indices:
        raise ValueError("candidate and baseline have no shared evaluation indices")
    candidate_scores: list[dict[str, float | None]] = []
    baseline_scores: list[dict[str, float | None]] = []
    for index in shared_indices:
        candidate = candidate_by_index[index]
        baseline = baseline_by_index[index]
        if str(candidate["reference"]) != str(baseline["reference"]):
            raise ValueError(f"reference mismatch at evaluation index {index}")
        candidate_scores.append(
            score_generation(str(candidate["reference"]), str(candidate["prediction"]))
        )
        baseline_scores.append(
            score_generation(str(baseline["reference"]), str(baseline["prediction"]))
        )
    rng = np.random.default_rng(seed)
    metrics: dict[str, Any] = {}
    quality_metrics = (
        "unigram_f1",
        "content_unigram_f1",
        "bigram_f1",
        "rouge_l_f1",
        "number_recall",
        "proper_name_recall",
    )
    for key in quality_metrics:
        paired = [
            (index, float(candidate[key]), float(baseline[key]))
            for index, candidate, baseline in zip(
                shared_indices, candidate_scores, baseline_scores, strict=True
            )
            if candidate[key] is not None and baseline[key] is not None
        ]
        if not paired:
            continue
        candidate_values = np.asarray([value[1] for value in paired])
        baseline_values = np.asarray([value[2] for value in paired])
        differences = candidate_values - baseline_values
        if groups is None:
            sample_indices = rng.integers(
                0, len(differences), size=(bootstrap_samples, len(differences))
            )
            bootstrap_deltas = differences[sample_indices].mean(axis=1)
            bootstrap_unit = "example"
            group_count = len(differences)
        else:
            missing = [index for index, _, _ in paired if index not in groups]
            if missing:
                raise ValueError(f"missing bootstrap groups for indices: {missing[:5]}")
            labels = [groups[index] for index, _, _ in paired]
            unique_labels = list(dict.fromkeys(labels))
            group_sums = np.asarray(
                [
                    sum(
                        difference
                        for difference, label in zip(differences, labels, strict=True)
                        if label == group
                    )
                    for group in unique_labels
                ]
            )
            group_sizes = np.asarray([labels.count(group) for group in unique_labels])
            group_indices = rng.integers(
                0,
                len(unique_labels),
                size=(bootstrap_samples, len(unique_labels)),
            )
            bootstrap_deltas = (
                group_sums[group_indices].sum(axis=1)
                / group_sizes[group_indices].sum(axis=1)
            )
            bootstrap_unit = "source_event"
            group_count = len(unique_labels)
        metrics[key] = {
            "examples": len(paired),
            "bootstrap_unit": bootstrap_unit,
            "bootstrap_groups": group_count,
            "candidate_mean": float(candidate_values.mean()),
            "baseline_mean": float(baseline_values.mean()),
            "mean_delta": float(differences.mean()),
            "delta_ci_95": [
                float(np.quantile(bootstrap_deltas, 0.025)),
                float(np.quantile(bootstrap_deltas, 0.975)),
            ],
            "bootstrap_probability_candidate_better": float(
                np.mean(bootstrap_deltas > 0)
            ),
            "wins": int(np.sum(differences > 0)),
            "ties": int(np.sum(differences == 0)),
            "losses": int(np.sum(differences < 0)),
        }
    return {
        "shared_examples": len(shared_indices),
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "metrics": metrics,
    }


def nearest_question_predictions(
    train_records: list[dict[str, Any]], eval_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not train_records or not eval_records:
        raise ValueError("train and eval records are required")

    def prompt(record: dict[str, Any]) -> str:
        return str(record["messages"][1]["content"])

    train_prompts = [prompt(record) for record in train_records]
    eval_prompts = [prompt(record) for record in eval_records]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    train_matrix = vectorizer.fit_transform(train_prompts)
    eval_matrix = vectorizer.transform(eval_prompts)
    similarities = eval_matrix @ train_matrix.T
    nearest = np.asarray(similarities.argmax(axis=1)).reshape(-1)
    rows: list[dict[str, Any]] = []
    for eval_index, train_index in enumerate(nearest):
        train_record = train_records[int(train_index)]
        eval_record = eval_records[eval_index]
        rows.append(
            {
                "eval_index": eval_index,
                "nearest_train_index": int(train_index),
                "reference": str(eval_record["messages"][2]["content"]),
                "prediction": str(train_record["messages"][2]["content"]),
            }
        )
    return rows
