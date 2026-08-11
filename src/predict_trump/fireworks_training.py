from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Self

import httpx

from .budget import BudgetPolicy, finalize_spend, open_reservation, reserve_spend
from .fireworks import FIREWORKS_API_BASE, load_local_environment

DEFAULT_BASE_MODEL = "accounts/fireworks/models/qwen3-8b"
_SFT_RATE_BY_MODEL = {
    "accounts/fireworks/models/qwen3-8b": "fireworks_sft_upto_16b_usd_per_million_tokens",
    "accounts/fireworks/models/qwen3-14b": "fireworks_sft_upto_16b_usd_per_million_tokens",
    "accounts/fireworks/models/qwen3p5-9b": "fireworks_sft_upto_16b_usd_per_million_tokens",
    "accounts/fireworks/models/qwen3-32b": "fireworks_sft_16p1_to_80b_usd_per_million_tokens",
    "accounts/fireworks/models/qwen3p5-27b": "fireworks_sft_16p1_to_80b_usd_per_million_tokens",
    "accounts/fireworks/models/qwen3p6-27b": "fireworks_sft_16p1_to_80b_usd_per_million_tokens",
    "accounts/fireworks/models/llama-v3p3-70b-instruct": (
        "fireworks_sft_16p1_to_80b_usd_per_million_tokens"
    ),
    "accounts/fireworks/models/qwen3p5-122b-a10b": (
        "fireworks_sft_80p1_to_300b_usd_per_million_tokens"
    ),
    "accounts/fireworks/models/kimi-k3": "fireworks_sft_over_300b_usd_per_million_tokens",
}


def estimate_sft_cost(
    token_count: int,
    epochs: int,
    policy: BudgetPolicy,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
) -> float:
    if token_count <= 0 or epochs <= 0:
        raise ValueError("token_count and epochs must be positive")
    rate_key = _SFT_RATE_BY_MODEL.get(base_model)
    if rate_key is None:
        raise ValueError(f"no conservative SFT price tier is registered for {base_model}")
    rate = policy.rates[rate_key]
    return token_count * epochs * rate / 1_000_000


class FireworksTrainingClient:
    def __init__(self) -> None:
        load_local_environment()
        api_key = os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise RuntimeError("FIREWORKS_API_KEY is missing from the process environment")
        self.client = httpx.Client(
            base_url=FIREWORKS_API_BASE,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=120,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def account_id(self) -> str:
        response = self.client.get("/accounts")
        response.raise_for_status()
        accounts = response.json().get("accounts") or []
        if len(accounts) != 1:
            raise RuntimeError(f"expected one Fireworks account, found {len(accounts)}")
        name = str(accounts[0]["name"])
        return name.removeprefix("accounts/")

    def upload_dataset(self, path: Path, *, prefix: str = "trump-dialogue") -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        dataset_id = f"{prefix}-{digest}"
        account_id = self.account_id()
        dataset_path = f"/accounts/{account_id}/datasets/{dataset_id}"
        existing = self.client.get(dataset_path)
        if existing.status_code == 200 and existing.json().get("state") == "READY":
            return existing.json()
        if existing.status_code not in {200, 404}:
            existing.raise_for_status()

        if existing.status_code == 404:
            example_count = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)
            create = self.client.post(
                f"/accounts/{account_id}/datasets",
                json={
                    "datasetId": dataset_id,
                    "dataset": {
                        "displayName": dataset_id,
                        "exampleCount": str(example_count),
                        "userUploaded": {},
                        "format": "CHAT",
                    },
                },
            )
            create.raise_for_status()
        with path.open("rb") as handle:
            upload = self.client.post(
                f"{dataset_path}:upload",
                files={"file": (path.name, handle, "application/jsonl")},
            )
        upload.raise_for_status()
        validate = self.client.post(f"{dataset_path}:validateUpload")
        if validate.is_error:
            current = self.client.get(dataset_path)
            current.raise_for_status()
            if current.json().get("state") == "READY":
                return current.json()
            validate.raise_for_status()
        for _ in range(30):
            status = self.client.get(dataset_path)
            status.raise_for_status()
            payload = status.json()
            if payload.get("state") == "READY":
                return payload
            if (payload.get("status") or {}).get("code") not in {None, "OK"}:
                raise RuntimeError(f"dataset validation failed: {payload.get('status')}")
            time.sleep(2)
        raise TimeoutError("Fireworks dataset did not become READY within 60 seconds")

    def launch_sft(
        self,
        *,
        dataset: str,
        evaluation_dataset: str,
        estimated_token_count: int,
        output_model_id: str,
        job_id: str,
        epochs: int = 2,
        base_model: str = DEFAULT_BASE_MODEL,
    ) -> dict[str, Any]:
        policy = BudgetPolicy.load()
        estimated_usd = estimate_sft_cost(
            estimated_token_count,
            epochs,
            policy,
            base_model=base_model,
        )
        reservation = reserve_spend(
            provider="fireworks",
            operation="supervised_fine_tuning",
            estimated_usd=estimated_usd,
            operation_cap_usd=policy.max_first_training_job_usd,
            units={"dataset_tokens": estimated_token_count, "epochs": epochs},
            policy=policy,
            metadata={"base_model": base_model, "job_id": job_id},
        )
        account_id = self.account_id()
        output_model = (
            output_model_id
            if output_model_id.startswith("accounts/")
            else f"accounts/{account_id}/models/{output_model_id}"
        )
        response = self.client.post(
            f"/accounts/{account_id}/supervisedFineTuningJobs",
            params={"supervisedFineTuningJobId": job_id},
            json={
                "dataset": dataset,
                "evaluationDataset": evaluation_dataset,
                "displayName": job_id,
                "outputModel": output_model,
                "baseModel": base_model,
                "epochs": epochs,
                "maxContextLength": 2048,
                "loraRank": 16,
                "evalAutoCarveout": False,
                "purpose": "PURPOSE_PILOT",
            },
        )
        if response.is_error:
            finalize_spend(
                reservation,
                actual_usd=0,
                units={"dataset_tokens": 0, "epochs": 0},
                metadata={"launch_failed_http_status": response.status_code},
            )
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
                f"Fireworks rejected SFT launch ({response.status_code}): {message[:1000]}"
            )
        return response.json()

    def get_sft_job(self, job_id: str) -> dict[str, Any]:
        account_id = self.account_id()
        response = self.client.get(
            f"/accounts/{account_id}/supervisedFineTuningJobs/{job_id}"
        )
        response.raise_for_status()
        return response.json()

    def reconcile_sft_job(self, job_id: str) -> dict[str, Any]:
        job = self.get_sft_job(job_id)
        state = str(job.get("state") or "")
        terminal_states = {
            "JOB_STATE_COMPLETED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EARLY_STOPPED",
            "JOB_STATE_EXPIRED",
        }
        reservation = open_reservation(
            provider="fireworks",
            operation="supervised_fine_tuning",
            metadata_key="job_id",
            metadata_value=job_id,
        )
        receipt = None
        if reservation is not None and state in terminal_states:
            receipt = finalize_spend(
                reservation,
                actual_usd=float(reservation["estimated_usd"]),
                units=reservation.get("units") or {},
                metadata={
                    "job_id": job_id,
                    "state": state,
                    "reconciliation": "conservative provider-token estimate",
                },
            )
        return {
            "name": job.get("name"),
            "displayName": job.get("displayName"),
            "state": state,
            "status": job.get("status"),
            "outputModel": job.get("outputModel"),
            "baseModel": job.get("baseModel"),
            "epochs": job.get("epochs"),
            "jobProgress": job.get("jobProgress"),
            "estimatedCost": job.get("estimatedCost"),
            "receipt": receipt,
        }
