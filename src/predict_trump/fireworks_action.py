from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from .action_forecasting import (
    ACTION_BASELINE_HISTORY_WINDOW_EVENTS,
    ACTION_BASELINE_VERSION,
    ACTION_EXPERT_PROMPT_VERSIONS,
    ACTION_ONTOLOGY_GATE_REQUIREMENT,
    _prompt_sha256,
)
from .budget import BudgetPolicy, finalize_spend, reserve_spend
from .fireworks import load_local_environment
from .fireworks_inference import (
    DEFAULT_MODEL,
    DEFAULT_SERVICE_TIER,
    FIREWORKS_CHAT_URL,
    actual_inference_cost,
    estimate_kimi_inference_cost,
)
from .io import write_json, write_jsonl

logger = logging.getLogger(__name__)


def _validate_action_expert_records(records: list[dict[str, Any]]) -> None:
    for row in records:
        slate_id = str(row.get("slate_id") or "")
        expert_id = str(row.get("expert_id") or "")
        if row.get("prompt_version") not in ACTION_EXPERT_PROMPT_VERSIONS:
            raise ValueError(
                f"action expert prompt has an invalid version for {slate_id}/{expert_id}"
            )
        if row.get("input_cutoff_safe") is not True:
            logger.error(
                "action expert inference blocked because prompt input is not cutoff-safe slate=%s "
                "expert=%s",
                slate_id,
                expert_id,
            )
            raise RuntimeError("action expert inference requires cutoff-safe prompt inputs")
        if row.get("input_deadline_semantics_valid") is not True:
            logger.error(
                "action expert inference blocked because deadline semantics are invalid slate=%s "
                "expert=%s",
                slate_id,
                expert_id,
            )
            raise RuntimeError("action expert inference requires valid deadline semantics")
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise TypeError(f"action expert prompt has no messages for {slate_id}/{expert_id}")
        expected_hash = str(row.get("prompt_sha256") or "")
        if not expected_hash or _prompt_sha256(messages) != expected_hash:
            logger.error(
                "action expert inference blocked because prompt hash is invalid slate=%s expert=%s",
                slate_id,
                expert_id,
            )
            raise RuntimeError("action expert inference requires an exact prompt SHA-256 binding")
    logger.info("validated action expert prompt inputs records=%d", len(records))


def _require_offline_gate(path: Path) -> dict[str, Any]:
    if not path.exists():
        logger.error(
            "action expert inference blocked because baseline report is missing path=%s", path
        )
        raise RuntimeError(f"action expert inference requires an offline baseline report at {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    gate = (report.get("promotion_gates") or {}).get("action_ontology") or {}
    cutoff_safety = report.get("cutoff_safety") or {}
    if report.get("baseline_version") != ACTION_BASELINE_VERSION:
        logger.error(
            "action expert inference blocked because baseline version is invalid version=%s",
            report.get("baseline_version"),
        )
        raise RuntimeError(
            f"action expert inference requires baseline version {ACTION_BASELINE_VERSION}"
        )
    if report.get("evaluation_scope") != "major_action_markets_only":
        logger.error(
            "action expert inference blocked because baseline scope is invalid scope=%s",
            report.get("evaluation_scope"),
        )
        raise RuntimeError(
            "action expert inference requires the major_action_markets_only baseline scope"
        )
    if not (
        cutoff_safety.get("all_forecasts_cutoff_safe") is True
        and cutoff_safety.get("forecast_time_field") == "market_opened_at"
        and cutoff_safety.get("label_available_at_field") == "market_closed_at"
        and cutoff_safety.get("eligibility_rule") == "market_closed_at <= market_opened_at"
        and cutoff_safety.get("history_window_events") == ACTION_BASELINE_HISTORY_WINDOW_EVENTS
        and cutoff_safety.get("history_scope") == "outer_training_events_only"
    ):
        logger.error(
            "action expert inference blocked because baseline cutoff receipt is invalid receipt=%s",
            cutoff_safety,
        )
        raise RuntimeError(
            "action expert inference requires the verified cutoff-safe baseline receipt"
        )
    if not (
        gate.get("metric") == "brier"
        and gate.get("requirement") == ACTION_ONTOLOGY_GATE_REQUIREMENT
    ):
        logger.error(
            "action expert inference blocked because baseline gate contract is invalid gate=%s",
            gate,
        )
        raise RuntimeError(
            "action expert inference requires the verified action ontology gate contract"
        )
    if gate.get("passed") is not True:
        logger.error(
            "action expert inference blocked because offline gate failed scope=%s metric=%s",
            report.get("evaluation_scope"),
            gate.get("metric"),
        )
        raise RuntimeError(
            "action expert inference blocked because the action ontology gate failed"
        )
    logger.info(
        "action expert offline gate passed scope=%s metric=%s",
        report.get("evaluation_scope"),
        gate.get("metric"),
    )
    return report


def _post_with_retries(
    client: httpx.Client,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> httpx.Response:
    response: httpx.Response | None = None
    for attempt in range(5):
        response = client.post(FIREWORKS_CHAT_URL, headers=headers, json=payload)
        if response.status_code not in {429, 502, 503, 504}:
            return response
        logger.warning(
            "action expert inference retry status=%d attempt=%d",
            response.status_code,
            attempt + 1,
        )
        if attempt < 4:
            time.sleep(2**attempt)
    if response is None:
        raise RuntimeError("action expert inference failed before receiving a response")
    return response


def run_action_experts(
    records: list[dict[str, Any]],
    *,
    predictions_output: Path,
    report_output: Path,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 700,
    limit: int | None = None,
    service_tier: str = DEFAULT_SERVICE_TIER,
    baseline_report_path: Path = Path("artifacts/action-baseline.json"),
) -> dict[str, Any]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    selected = records[:limit] if limit is not None else records
    if not selected:
        raise ValueError("at least one action expert prompt is required")
    _validate_action_expert_records(selected)
    _require_offline_gate(baseline_report_path)
    inference_records = [{"messages": row["messages"]} for row in selected]
    policy = BudgetPolicy.load()
    estimate = estimate_kimi_inference_cost(
        inference_records,
        max_tokens=max_tokens,
        policy=policy,
        service_tier=service_tier,
        model=model,
    )
    reservation = reserve_spend(
        provider="fireworks",
        operation="serverless_action_experts",
        estimated_usd=estimate["usd"],
        operation_cap_usd=policy.max_inference_evaluation_usd,
        units={
            "estimated_input_tokens": estimate["input_tokens"],
            "max_output_tokens": estimate["output_tokens"],
        },
        policy=policy,
        metadata={
            "model": model,
            "expert_prompts": len(selected),
            "service_tier": service_tier,
        },
    )
    logger.info(
        "reserved action expert inference prompts=%d estimated_usd=%.6f model=%s",
        len(selected),
        estimate["usd"],
        model,
    )

    load_local_environment()
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        finalize_spend(
            reservation,
            actual_usd=0,
            units={"prompt_tokens": 0, "completion_tokens": 0},
            metadata={"error_type": "MissingKey", "completed_prompts": 0},
        )
        raise RuntimeError("FIREWORKS_API_KEY is missing from the process environment")

    predictions: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    try:
        with httpx.Client(timeout=180) as client:
            for row in selected:
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": row["messages"],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "context_length_exceeded_behavior": "error",
                }
                if service_tier == "priority":
                    payload["service_tier"] = "priority"
                response = _post_with_retries(
                    client,
                    headers={"Authorization": f"Bearer {api_key}"},
                    payload=payload,
                )
                if response.is_error:
                    try:
                        error_payload = response.json()
                    except ValueError:
                        error_payload = {}
                    message = str(
                        error_payload.get("message")
                        or (error_payload.get("error") or {}).get("message")
                        or "no provider message"
                    )
                    raise RuntimeError(
                        f"Fireworks rejected action expert inference "
                        f"({response.status_code}): {message[:500]}"
                    )
                result = response.json()
                usage = result.get("usage") or {}
                row_prompt_tokens = int(usage.get("prompt_tokens") or 0)
                row_completion_tokens = int(usage.get("completion_tokens") or 0)
                prompt_tokens += row_prompt_tokens
                completion_tokens += row_completion_tokens
                predictions.append(
                    {
                        "slate_id": row["slate_id"],
                        "expert_id": row["expert_id"],
                        "prompt_version": row.get("prompt_version"),
                        "prompt_sha256": row.get("prompt_sha256"),
                        "model": model,
                        "prediction": str(result["choices"][0]["message"]["content"]),
                        "prompt_tokens": row_prompt_tokens,
                        "completion_tokens": row_completion_tokens,
                    }
                )
    except Exception as error:
        actual_usd = actual_inference_cost(
            prompt_tokens,
            completion_tokens,
            policy,
            service_tier,
            model,
        )
        finalize_spend(
            reservation,
            actual_usd=actual_usd,
            units={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            metadata={
                "model": model,
                "service_tier": service_tier,
                "completed_prompts": len(predictions),
                "error_type": type(error).__name__,
            },
        )
        if predictions:
            write_jsonl(predictions_output, predictions)
        logger.error(
            "action expert inference failed completed=%d total=%d reason=%s actual_usd=%.6f",
            len(predictions),
            len(selected),
            type(error).__name__,
            actual_usd,
        )
        raise

    actual_usd = actual_inference_cost(
        prompt_tokens,
        completion_tokens,
        policy,
        service_tier,
        model,
    )
    receipt = finalize_spend(
        reservation,
        actual_usd=actual_usd,
        units={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        metadata={
            "model": model,
            "service_tier": service_tier,
            "completed_prompts": len(predictions),
        },
    )
    written = write_jsonl(predictions_output, predictions)
    report = {
        "model": model,
        "service_tier": service_tier,
        "expert_prompts": written,
        "estimated_usd": estimate["usd"],
        "actual_usd": actual_usd,
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        "predictions_output": str(predictions_output),
        "receipt": receipt,
    }
    write_json(report_output, report)
    logger.info(
        "completed action expert inference prompts=%d actual_usd=%.6f output=%s",
        written,
        actual_usd,
        predictions_output,
    )
    return report
