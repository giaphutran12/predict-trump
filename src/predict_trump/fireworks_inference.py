from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from .budget import BudgetPolicy, finalize_spend, reserve_spend
from .fireworks import load_local_environment
from .generation_evaluation import evaluate_generations
from .io import write_json, write_jsonl

FIREWORKS_CHAT_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
DEFAULT_MODEL = "accounts/fireworks/models/kimi-k2p6"
KIMI_K3_MODEL = "accounts/fireworks/models/kimi-k3"
DEFAULT_SERVICE_TIER = "priority"


def inference_rate_prefix(model: str, service_tier: str) -> str:
    if model == DEFAULT_MODEL:
        return (
            "fireworks_kimi_k2p6_priority"
            if service_tier == "priority"
            else "fireworks_kimi_k2p6"
        )
    if model == KIMI_K3_MODEL and service_tier == "standard":
        return "fireworks_kimi_k3"
    raise ValueError(f"no conservative inference price is registered for {model} on {service_tier}")


def estimate_kimi_inference_cost(
    records: list[dict[str, Any]],
    *,
    max_tokens: int,
    policy: BudgetPolicy,
    service_tier: str = DEFAULT_SERVICE_TIER,
    model: str = DEFAULT_MODEL,
) -> dict[str, float]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    input_characters = sum(
        len(str(message.get("content") or ""))
        for record in records
        for message in record.get("messages", [])[:2]
    )
    estimated_input_tokens = input_characters / 3
    estimated_output_tokens = len(records) * max_tokens
    rate_prefix = inference_rate_prefix(model, service_tier)
    input_rate = policy.rates[f"{rate_prefix}_input_usd_per_million_tokens"]
    output_rate = policy.rates[f"{rate_prefix}_output_usd_per_million_tokens"]
    estimated_usd = (
        estimated_input_tokens * input_rate + estimated_output_tokens * output_rate
    ) / 1_000_000
    return {
        "input_tokens": estimated_input_tokens,
        "output_tokens": float(estimated_output_tokens),
        "usd": estimated_usd,
    }


def actual_inference_cost(
    prompt_tokens: int,
    completion_tokens: int,
    policy: BudgetPolicy,
    service_tier: str,
    model: str,
) -> float:
    rate_prefix = inference_rate_prefix(model, service_tier)
    input_rate = policy.rates[f"{rate_prefix}_input_usd_per_million_tokens"]
    output_rate = policy.rates[f"{rate_prefix}_output_usd_per_million_tokens"]
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


def _post_with_retries(
    client: httpx.Client, *, headers: dict[str, str], payload: dict[str, Any]
) -> httpx.Response:
    for attempt in range(6):
        response = client.post(FIREWORKS_CHAT_URL, headers=headers, json=payload)
        if response.status_code not in {429, 502, 503, 504}:
            return response
        if attempt < 5:
            time.sleep(2**attempt)
    return response


def run_fireworks_evaluation(
    records: list[dict[str, Any]],
    *,
    predictions_output: Path,
    report_output: Path,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 160,
    limit: int | None = 100,
    service_tier: str = DEFAULT_SERVICE_TIER,
) -> dict[str, Any]:
    selected = records[:limit] if limit else records
    if not selected:
        raise ValueError("at least one evaluation record is required")
    policy = BudgetPolicy.load()
    estimate = estimate_kimi_inference_cost(
        selected,
        max_tokens=max_tokens,
        policy=policy,
        service_tier=service_tier,
        model=model,
    )
    reservation = reserve_spend(
        provider="fireworks",
        operation="serverless_base_evaluation",
        estimated_usd=estimate["usd"],
        operation_cap_usd=policy.max_inference_evaluation_usd,
        units={
            "estimated_input_tokens": estimate["input_tokens"],
            "max_output_tokens": estimate["output_tokens"],
        },
        policy=policy,
        metadata={"model": model, "examples": len(selected), "service_tier": service_tier},
    )

    load_local_environment()
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is missing from the process environment")
    predictions: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    try:
        with httpx.Client(timeout=120) as client:
            for index, record in enumerate(selected):
                messages = record.get("messages") or []
                request_payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages[:2],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "context_length_exceeded_behavior": "error",
                }
                if service_tier == "priority":
                    request_payload["service_tier"] = "priority"
                response = _post_with_retries(
                    client,
                    headers={"Authorization": f"Bearer {api_key}"},
                    payload=request_payload,
                )
                if response.is_error:
                    try:
                        error_payload = response.json()
                    except ValueError:
                        error_payload = {}
                    message = str(
                        error_payload.get("message")
                        or (error_payload.get("error") or {}).get("message")
                        or "no validation message returned"
                    )
                    raise RuntimeError(
                        f"Fireworks rejected inference ({response.status_code}): {message[:500]}"
                    )
                payload = response.json()
                usage = payload.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                predictions.append(
                    {
                        "eval_index": index,
                        "model": model,
                        "reference": str(messages[2]["content"]),
                        "prediction": str(payload["choices"][0]["message"]["content"]),
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                    }
                )
    except Exception as error:
        partial_usd = actual_inference_cost(
            prompt_tokens, completion_tokens, policy, service_tier, model
        )
        finalize_spend(
            reservation,
            actual_usd=partial_usd,
            units={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            metadata={
                "model": model,
                "service_tier": service_tier,
                "completed_examples": len(predictions),
                "error_type": type(error).__name__,
            },
        )
        if predictions:
            write_jsonl(predictions_output, predictions)
        raise

    actual_usd = actual_inference_cost(
        prompt_tokens, completion_tokens, policy, service_tier, model
    )
    final_receipt = finalize_spend(
        reservation,
        actual_usd=actual_usd,
        units={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        metadata={"model": model, "examples": len(predictions), "service_tier": service_tier},
    )
    count = write_jsonl(predictions_output, predictions)
    report = {
        **evaluate_generations(predictions),
        "model": model,
        "service_tier": service_tier,
        "estimated_usd": estimate["usd"],
        "actual_usd": actual_usd,
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        "receipt": final_receipt,
    }
    write_json(report_output, report)
    return {"predictions": count, **report}
