from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .budget import BudgetPolicy, finalize_spend, reserve_spend
from .fireworks import FIREWORKS_API_BASE, load_local_environment
from .fireworks_inference import FIREWORKS_CHAT_URL
from .generation_evaluation import evaluate_generations
from .io import write_json, write_jsonl


def estimate_h100_window_cost(max_runtime_minutes: float, policy: BudgetPolicy) -> float:
    if max_runtime_minutes <= 0:
        raise ValueError("max_runtime_minutes must be positive")
    return max_runtime_minutes / 60 * policy.rates["fireworks_h100_usd_per_hour"]


def _request_with_retries(
    client: httpx.Client,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    deadline: float,
) -> httpx.Response:
    for attempt in range(6):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("deployment evaluation exceeded its bounded runtime")
        response = client.post(
            FIREWORKS_CHAT_URL,
            headers=headers,
            json=payload,
            timeout=max(1, min(120, remaining)),
        )
        if response.status_code not in {429, 502, 503, 504}:
            return response
        if attempt < 5:
            time.sleep(min(2**attempt, max(0, deadline - time.monotonic())))
    return response


def _safe_deployment(deployment: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deployment.get(key)
        for key in (
            "name",
            "displayName",
            "baseModel",
            "state",
            "status",
            "acceleratorCount",
            "acceleratorType",
            "replicaCount",
            "desiredReplicaCount",
        )
    }


def run_tuned_evaluation(
    records: list[dict[str, Any]],
    *,
    model: str,
    predictions_output: Path,
    report_output: Path,
    limit: int = 100,
    max_tokens: int = 160,
    max_runtime_minutes: float = 15,
) -> dict[str, Any]:
    selected = records[:limit]
    if not selected:
        raise ValueError("at least one evaluation record is required")
    if not model.startswith("accounts/") or "/models/" not in model:
        raise ValueError("model must be a fully qualified Fireworks model name")
    policy = BudgetPolicy.load()
    estimated_usd = estimate_h100_window_cost(max_runtime_minutes, policy)
    reservation = reserve_spend(
        provider="fireworks",
        operation="dedicated_tuned_evaluation",
        estimated_usd=estimated_usd,
        operation_cap_usd=policy.max_inference_evaluation_usd,
        units={"max_runtime_minutes": max_runtime_minutes, "h100_count": 1},
        policy=policy,
        metadata={"model": model, "examples": len(selected)},
    )
    load_local_environment()
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        finalize_spend(reservation, actual_usd=0, units={}, metadata={"error": "missing_key"})
        raise RuntimeError("FIREWORKS_API_KEY is missing from the process environment")
    headers = {"Authorization": f"Bearer {api_key}"}
    deployment: dict[str, Any] | None = None
    deployment_path: str | None = None
    deployment_account_id: str | None = None
    deployment_created_at: float | None = None
    ready_at: float | None = None
    predictions: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    error: Exception | None = None
    started_at = time.monotonic()
    try:
        with httpx.Client(base_url=FIREWORKS_API_BASE, headers=headers, timeout=120) as api:
            accounts = api.get("/accounts")
            accounts.raise_for_status()
            account_rows = accounts.json().get("accounts") or []
            if len(account_rows) != 1:
                raise RuntimeError(f"expected one Fireworks account, found {len(account_rows)}")
            account_id = str(account_rows[0]["name"]).removeprefix("accounts/")
            deployment_account_id = account_id
            display_name = f"trump-eval-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
            create = api.post(
                f"/accounts/{account_id}/deployments",
                json={
                    "baseModel": model,
                    "displayName": display_name,
                    "description": "Bounded paper-only Trump model evaluation",
                    "minReplicaCount": 1,
                    "maxReplicaCount": 1,
                    "acceleratorCount": 1,
                    "acceleratorType": "NVIDIA_H100_80GB",
                },
            )
            create.raise_for_status()
            deployment = create.json()
            deployment_created_at = time.monotonic()
            deployment_path = str(deployment["name"]).removeprefix(f"accounts/{account_id}/")
            deployment_deadline = deployment_created_at + max_runtime_minutes * 60
            while str(deployment.get("state")) not in {"READY", "FAILED"}:
                if time.monotonic() >= deployment_deadline:
                    raise TimeoutError("deployment did not become ready within the bounded window")
                time.sleep(10)
                status = api.get(f"/accounts/{account_id}/{deployment_path}")
                status.raise_for_status()
                deployment = status.json()
            if deployment.get("state") != "READY":
                raise RuntimeError(f"deployment failed: {deployment.get('status')}")
            ready_at = time.monotonic()
            inference_model = str(deployment["name"])
            with httpx.Client(timeout=120) as inference:
                for index, record in enumerate(selected):
                    if time.monotonic() >= deployment_deadline:
                        raise TimeoutError("tuned evaluation exceeded its bounded runtime")
                    messages = record.get("messages") or []
                    response = _request_with_retries(
                        inference,
                        headers=headers,
                        payload={
                            "model": inference_model,
                            "messages": messages[:2],
                            "max_tokens": max_tokens,
                            "temperature": 0,
                            "reasoning_effort": "none",
                        },
                        deadline=deployment_deadline,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    usage = payload.get("usage") or {}
                    prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    completion_tokens += int(usage.get("completion_tokens") or 0)
                    predictions.append(
                        {
                            "eval_index": index,
                            "model": model,
                            "deployment": inference_model,
                            "reference": str(messages[2]["content"]),
                            "prediction": str(payload["choices"][0]["message"]["content"]),
                            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            "completion_tokens": int(usage.get("completion_tokens") or 0),
                        }
                    )
    except (httpx.HTTPError, KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as caught:
        error = caught
    finally:
        deleted = False
        if deployment_path and deployment_account_id:
            try:
                with httpx.Client(
                    base_url=FIREWORKS_API_BASE, headers=headers, timeout=120
                ) as cleanup:
                    response = cleanup.delete(
                        f"/accounts/{deployment_account_id}/{deployment_path}",
                        params={"ignoreChecks": "true"},
                    )
                    deleted = response.status_code in {200, 404}
                    if not deleted and error is None:
                        response.raise_for_status()
            except httpx.HTTPError as cleanup_error:
                if error is None:
                    error = cleanup_error
        deployment_seconds = (
            time.monotonic() - deployment_created_at
            if deployment_created_at is not None
            else 0
        )
        ready_seconds = time.monotonic() - ready_at if ready_at is not None else 0
        actual_usd = (
            deployment_seconds / 3600 * policy.rates["fireworks_h100_usd_per_hour"]
        )
        receipt = finalize_spend(
            reservation,
            actual_usd=actual_usd,
            units={
                "deployment_seconds": round(deployment_seconds, 3),
                "ready_seconds": round(ready_seconds, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            metadata={
                "model": model,
                "completed_examples": len(predictions),
                "deployment_deleted": deleted,
                "error_type": type(error).__name__ if error else None,
                "wall_seconds": round(time.monotonic() - started_at, 3),
            },
        )
    if predictions:
        write_jsonl(predictions_output, predictions)
    if error is not None:
        raise error
    report = {
        **evaluate_generations(predictions),
        "model": model,
        "actual_usd": actual_usd,
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        "deployment": _safe_deployment(deployment or {}),
        "receipt": receipt,
    }
    write_json(report_output, report)
    return {"predictions": len(predictions), **report}
