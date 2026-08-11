from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from .budget import BudgetPolicy, finalize_spend, reserve_spend
from .fireworks import load_local_environment
from .fireworks_inference import (
    DEFAULT_MODEL,
    FIREWORKS_CHAT_URL,
    actual_inference_cost,
    estimate_kimi_inference_cost,
)
from .io import write_jsonl

_SYSTEM_PROMPT = (
    "Predict Donald Trump's next public utterance after the stated cutoff. Use only the supplied "
    "situation. Produce a plausible verbatim utterance, not analysis. Output only what he says."
)


def forward_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    prompt = {
        "cutoff": context["cutoff"],
        "prediction_target": context["prediction_target"],
        "situation": context["generation_context"],
        "leakage_contract": context["leakage_contract"],
    }
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False, sort_keys=True)},
    ]


def run_forward_sampling(
    context: dict[str, Any],
    *,
    output_path: Path,
    model: str = DEFAULT_MODEL,
    samples: int = 64,
    max_tokens: int = 160,
    temperature: float = 0.8,
    service_tier: str = "standard",
) -> dict[str, Any]:
    if not 1 <= samples <= 128:
        raise ValueError("samples must be between 1 and 128")
    if not 0 < temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    messages = forward_messages(context)
    policy = BudgetPolicy.load()
    estimate = estimate_kimi_inference_cost(
        [{"messages": messages}] * samples,
        max_tokens=max_tokens,
        policy=policy,
        service_tier=service_tier,
        model=model,
    )
    reservation = reserve_spend(
        provider="fireworks",
        operation="serverless_forward_sampling",
        estimated_usd=estimate["usd"],
        operation_cap_usd=policy.max_inference_evaluation_usd,
        units={"samples": samples, "max_tokens_per_sample": max_tokens},
        policy=policy,
        metadata={
            "model": model,
            "cutoff": context["cutoff"],
            "service_tier": service_tier,
        },
    )
    load_local_environment()
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        finalize_spend(reservation, actual_usd=0, units={}, metadata={"error": "missing_key"})
        raise RuntimeError("FIREWORKS_API_KEY is missing from the process environment")
    request_payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "none",
        "context_length_exceeded_behavior": "error",
    }
    if service_tier == "priority":
        request_payload["service_tier"] = "priority"
    prompt_tokens = 0
    completion_tokens = 0
    rows: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=300) as client:
            while len(rows) < samples:
                chunk_size = min(32, samples - len(rows))
                response = client.post(
                    FIREWORKS_CHAT_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={**request_payload, "n": chunk_size},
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
                        f"Fireworks rejected forward sampling ({response.status_code}): "
                        f"{message[:500]}"
                    )
                payload = response.json()
                usage = payload.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                for choice in payload.get("choices") or []:
                    rows.append(
                        {
                            "sample_index": len(rows),
                            "cutoff": context["cutoff"],
                            "forecast_horizon": "next_public_utterance_only",
                            "model": model,
                            "prediction": str(choice["message"]["content"]),
                            "paper_trading_only": True,
                        }
                    )
        if len(rows) != samples:
            raise RuntimeError(f"expected {samples} samples, received {len(rows)}")
    except Exception as error:
        actual_usd = actual_inference_cost(
            prompt_tokens, completion_tokens, policy, service_tier, model
        )
        finalize_spend(
            reservation,
            actual_usd=actual_usd,
            units={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            metadata={"error_type": type(error).__name__, "model": model},
        )
        raise
    actual_usd = actual_inference_cost(
        prompt_tokens, completion_tokens, policy, service_tier, model
    )
    receipt = finalize_spend(
        reservation,
        actual_usd=actual_usd,
        units={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        metadata={"model": model, "samples": samples, "cutoff": context["cutoff"]},
    )
    count = write_jsonl(output_path, rows)
    return {
        "samples": count,
        "model": model,
        "cutoff": context["cutoff"],
        "forecast_horizon": "next_public_utterance_only",
        "actual_usd": actual_usd,
        "output": str(output_path),
        "receipt": receipt,
    }
