from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .cohort import eligible_outcomes
from .contracts import canonical_sha256
from .evidence import parse_instant
from .temporal_retrieval import (
    RetrievalDocument,
    RetrievalTarget,
    TemporalBM25Index,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SparseModelConstitution:
    version: str = "matched-sparse-action-v1"
    tokenizer: str = "sklearn_tfidf_word_unigrams_bigrams"
    token_pattern: str = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9'-]+\b"
    ngram_range: tuple[int, int] = (1, 2)
    lowercase: bool = True
    minimum_document_frequency: int = 1
    regularization_c: float = 1.0
    solver: str = "liblinear"
    maximum_iterations: int = 1000
    random_seed: int = 614
    missing_value_policy: str = "empty_string"
    bootstrap_samples: int = 10_000
    bootstrap_seed: int = 614
    minimum_resolved_contracts: int = 50
    minimum_evaluation_clusters: int = 20

    @property
    def constitution_hash(self) -> str:
        return canonical_sha256(asdict(self))


def _feature_text(target: dict[str, Any]) -> str:
    classification = target.get("classification") or {}
    family = str(target.get("action_family") or classification.get("action_family") or "unknown")
    horizon = str(target.get("horizon_bucket") or "unknown")
    return f"{target.get('question', '')} [ACTION={family}] [HORIZON={horizon}]"


def _retrieval_target(target: dict[str, Any]) -> RetrievalTarget:
    return RetrievalTarget(
        condition_id=str(target["condition_id"]),
        decision_boundary=str(target.get("decision_boundary") or target["forecast_cutoff"]),
        resolution_evidence_ids=frozenset(
            str(item) for item in target.get("resolution_evidence_ids") or []
        ),
        semantic_outcome_terms=tuple(
            str(item) for item in target.get("semantic_outcome_terms") or []
        ),
    )


def _retrieved_text(
    target: dict[str, Any], index: TemporalBM25Index, *, top_k: int, lookback_days: int
) -> tuple[str, dict[str, Any]]:
    results, receipt = index.search_with_receipt(
        str(target.get("question") or ""),
        cutoff=str(target["forecast_cutoff"]),
        top_k=top_k,
        lookback_days=lookback_days,
        target=_retrieval_target(target),
        system_time=str(target.get("system_cutoff") or target["forecast_cutoff"]),
    )
    return "\n".join(document.display_text for _, document in results), receipt


def _fit_pair(
    *,
    base_train: list[str],
    retrieval_train: list[str],
    labels: list[int],
    base_target: str,
    retrieval_target: str,
    constitution: SparseModelConstitution,
) -> tuple[float, float, dict[str, Any]]:
    if len(base_train) != len(retrieval_train) or len(base_train) != len(labels):
        raise ValueError("matched arms require identical training rows and labels")
    if not labels:
        return 0.5, 0.5, {"fit_mode": "cold_start", "vocabulary_size": 0}
    if len(set(labels)) < 2:
        probability = (sum(labels) + 1) / (len(labels) + 2)
        return (
            probability,
            probability,
            {
                "fit_mode": "single_class_smoothed_prior",
                "vocabulary_size": 0,
            },
        )
    vectorizer = TfidfVectorizer(
        lowercase=constitution.lowercase,
        token_pattern=constitution.token_pattern,
        ngram_range=constitution.ngram_range,
        min_df=constitution.minimum_document_frequency,
    )
    vectorizer.fit(retrieval_train)
    base_matrix = vectorizer.transform(base_train)
    retrieval_matrix = vectorizer.transform(retrieval_train)
    base_model = LogisticRegression(
        C=constitution.regularization_c,
        solver=constitution.solver,
        max_iter=constitution.maximum_iterations,
        random_state=constitution.random_seed,
    )
    retrieval_model = LogisticRegression(
        C=constitution.regularization_c,
        solver=constitution.solver,
        max_iter=constitution.maximum_iterations,
        random_state=constitution.random_seed,
    )
    base_model.fit(base_matrix, labels)
    retrieval_model.fit(retrieval_matrix, labels)
    base_probability = float(base_model.predict_proba(vectorizer.transform([base_target]))[0, 1])
    retrieval_probability = float(
        retrieval_model.predict_proba(vectorizer.transform([retrieval_target]))[0, 1]
    )
    vocabulary_hash = canonical_sha256(sorted(vectorizer.vocabulary_.items()))
    return (
        base_probability,
        retrieval_probability,
        {
            "fit_mode": "logistic_regression",
            "vocabulary_size": len(vectorizer.vocabulary_),
            "vocabulary_hash": vocabulary_hash,
        },
    )


def _brier(label: int, probability: float) -> float:
    return (probability - label) ** 2


def _log_loss(label: int, probability: float) -> float:
    clipped = min(1 - 1e-12, max(1e-12, probability))
    return -(label * math.log(clipped) + (1 - label) * math.log(1 - clipped))


def _cluster_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["evaluation_cluster_id"])].append(row)
    base_brier = []
    retrieval_brier = []
    base_log = []
    retrieval_log = []
    for cluster_rows in grouped.values():
        base_brier.append(sum(item["base_brier"] for item in cluster_rows) / len(cluster_rows))
        retrieval_brier.append(
            sum(item["retrieval_brier"] for item in cluster_rows) / len(cluster_rows)
        )
        base_log.append(sum(item["base_log_loss"] for item in cluster_rows) / len(cluster_rows))
        retrieval_log.append(
            sum(item["retrieval_log_loss"] for item in cluster_rows) / len(cluster_rows)
        )
    return {
        "base_brier": float(np.mean(base_brier)),
        "retrieval_brier": float(np.mean(retrieval_brier)),
        "brier_delta_retrieval_minus_base": float(np.mean(retrieval_brier) - np.mean(base_brier)),
        "base_log_loss": float(np.mean(base_log)),
        "retrieval_log_loss": float(np.mean(retrieval_log)),
        "clusters": len(grouped),
    }


def _cluster_bootstrap(rows: list[dict[str, Any]], *, samples: int, seed: int) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["evaluation_cluster_id"])].append(
            float(row["retrieval_brier"] - row["base_brier"])
        )
    cluster_ids = sorted(grouped)
    deltas = np.array([np.mean(grouped[cluster_id]) for cluster_id in cluster_ids])
    generator = np.random.default_rng(seed)
    sampled = generator.integers(0, len(deltas), size=(samples, len(deltas)))
    means = deltas[sampled].mean(axis=1)
    return {
        "samples": samples,
        "seed": seed,
        "unit": "evaluation_cluster_id",
        "brier_delta_interval_95": [
            float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)),
        ],
    }


def _unresolved_brier_bounds(
    scored: list[dict[str, Any]], unresolved: list[dict[str, Any]]
) -> dict[str, Any]:
    resolved_deltas = [float(row["retrieval_brier"] - row["base_brier"]) for row in scored]
    unresolved_options = []
    for row in unresolved:
        base_probability = float(row["base_probability"])
        retrieval_probability = float(row["retrieval_probability"])
        unresolved_options.append(
            [
                _brier(0, retrieval_probability) - _brier(0, base_probability),
                _brier(1, retrieval_probability) - _brier(1, base_probability),
            ]
        )
    denominator = len(resolved_deltas) + len(unresolved_options)
    if denominator == 0:
        return {
            "unit": "condition_id_diagnostic_only",
            "best_case_brier_delta": None,
            "worst_case_brier_delta": None,
        }
    return {
        "unit": "condition_id_diagnostic_only",
        "best_case_brier_delta": (
            sum(resolved_deltas) + sum(min(options) for options in unresolved_options)
        )
        / denominator,
        "worst_case_brier_delta": (
            sum(resolved_deltas) + sum(max(options) for options in unresolved_options)
        )
        / denominator,
    }


def run_matched_sparse_ablation(
    *,
    targets: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    evidence_documents: list[RetrievalDocument],
    top_k: int = 6,
    lookback_days: int = 3650,
    constitution: SparseModelConstitution | None = None,
) -> dict[str, Any]:
    model = constitution or SparseModelConstitution()
    outcome_by_condition = {str(row["condition_id"]): row for row in outcomes}
    ordered_targets = sorted(
        targets,
        key=lambda row: (
            parse_instant(str(row["forecast_cutoff"]), field_name="forecast_cutoff"),
            str(row["condition_id"]),
        ),
    )
    index = TemporalBM25Index(evidence_documents)
    context_by_condition: dict[str, tuple[str, dict[str, Any]]] = {}
    for target in ordered_targets:
        context_by_condition[str(target["condition_id"])] = _retrieved_text(
            target, index, top_k=top_k, lookback_days=lookback_days
        )
    scored: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for target in ordered_targets:
        condition_id = str(target["condition_id"])
        target_outcome = outcome_by_condition.get(condition_id)
        if target_outcome:
            for identity_field in (
                "target_version_id",
                "logical_proposition_id",
                "evaluation_cluster_id",
            ):
                if str(target_outcome[identity_field]) != str(target[identity_field]):
                    raise ValueError(f"outcome {identity_field} mismatch for {condition_id}")
        cutoff = str(target["forecast_cutoff"])
        available = {
            str(row["condition_id"]): row
            for row in eligible_outcomes(outcomes, forecast_cutoff=cutoff)
            if str(row["condition_id"]) != condition_id
        }
        history_targets = [
            row
            for row in ordered_targets
            if str(row["condition_id"]) in available
            and parse_instant(str(row["forecast_cutoff"]), field_name="forecast_cutoff")
            < parse_instant(cutoff, field_name="forecast_cutoff")
        ]
        base_train = [_feature_text(row) for row in history_targets]
        retrieval_train = [
            f"{_feature_text(row)}\n{context_by_condition[str(row['condition_id'])][0]}"
            for row in history_targets
        ]
        labels = [
            int(available[str(row["condition_id"])]["outcome_value"]) for row in history_targets
        ]
        base_target = _feature_text(target)
        retrieval_target = f"{base_target}\n{context_by_condition[condition_id][0]}"
        base_probability, retrieval_probability, fit_receipt = _fit_pair(
            base_train=base_train,
            retrieval_train=retrieval_train,
            labels=labels,
            base_target=base_target,
            retrieval_target=retrieval_target,
            constitution=model,
        )
        common_row = {
            "condition_id": condition_id,
            "evaluation_cluster_id": target["evaluation_cluster_id"],
            "forecast_cutoff": cutoff,
            "eligible_training_condition_ids": [
                str(row["condition_id"]) for row in history_targets
            ],
            "training_row_hash": canonical_sha256(
                [str(row["condition_id"]) for row in history_targets]
            ),
            "base_probability": base_probability,
            "retrieval_probability": retrieval_probability,
            "retrieval_receipt": context_by_condition[condition_id][1],
            "fit_receipt": fit_receipt,
        }
        if target_outcome is None:
            unresolved.append({**common_row, "status": "unresolved_excluded_from_proper_scores"})
            continue
        label = int(target_outcome["outcome_value"])
        scored.append(
            {
                **common_row,
                "label_finalized_at": target_outcome["finalized_at"],
                "label": label,
                "base_brier": _brier(label, base_probability),
                "retrieval_brier": _brier(label, retrieval_probability),
                "base_log_loss": _log_loss(label, base_probability),
                "retrieval_log_loss": _log_loss(label, retrieval_probability),
            }
        )
    if not scored:
        raise ValueError("ablation has no targets with authoritative outcomes")
    metrics = _cluster_metrics(scored)
    bootstrap = _cluster_bootstrap(
        scored, samples=model.bootstrap_samples, seed=model.bootstrap_seed
    )
    upper = bootstrap["brier_delta_interval_95"][1]
    sufficient_sample = (
        len(scored) >= model.minimum_resolved_contracts
        and metrics["clusters"] >= model.minimum_evaluation_clusters
    )
    report = {
        "ablation_schema_version": "matched-sparse-ablation-v1",
        "model_constitution": asdict(model),
        "model_constitution_hash": model.constitution_hash,
        "arms": {
            "control": "question_plus_frozen_ontology_fields",
            "enriched": "identical_sparse_model_plus_cutoff_safe_official_retrieval",
        },
        "matched_contract": {
            "same_targets": True,
            "same_training_rows": True,
            "same_labels": True,
            "same_vocabulary_contract": True,
            "same_hyperparameters": True,
            "label_available_at_field": "finalized_at",
            "market_closed_at_used_for_label_availability": False,
            "paid_inference": False,
        },
        "targets": len(scored),
        "target_coverage": {
            "eligible_targets": len(ordered_targets),
            "resolved_targets": len(scored),
            "unresolved_targets": len(unresolved),
            "resolved_fraction": len(scored) / len(ordered_targets),
            "unresolved_excluded_from_proper_scores": True,
            "unresolved_bounds": _unresolved_brier_bounds(scored, unresolved),
        },
        "metrics": metrics,
        "bootstrap": bootstrap,
        "research_gate": {
            "required_brier_improvement": 0.005,
            "minimum_resolved_contracts": model.minimum_resolved_contracts,
            "minimum_evaluation_clusters": model.minimum_evaluation_clusters,
            "sufficient_sample": sufficient_sample,
            "passed": (
                sufficient_sample
                and metrics["brier_delta_retrieval_minus_base"] <= -0.005
                and upper < 0
            ),
        },
        "spend_gate_open": False,
        "rows": scored,
        "unresolved_rows": unresolved,
    }
    report["report_hash"] = canonical_sha256(report)
    logger.info(
        "matched_ablation_completed targets=%d clusters=%d brier_delta=%.6f report_hash=%s",
        report["targets"],
        metrics["clusters"],
        metrics["brier_delta_retrieval_minus_base"],
        report["report_hash"],
    )
    return report
