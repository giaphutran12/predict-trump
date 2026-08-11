from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from .evaluation import split_by_event_time
from .io import write_jsonl

FIREWORKS_API_BASE = "https://api.fireworks.ai/v1"
SYSTEM_PROMPT = (
    "Forecast whether Donald Trump will satisfy the exact mention condition. "
    "Use only the supplied pre-event fields. Return strict JSON with one key, outcome, "
    "whose value is YES or NO."
)


def load_local_environment(path: Path = Path(".env.local")) -> None:
    load_dotenv(path, override=False)


def check_authentication() -> bool:
    load_local_environment()
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is missing from the process environment")
    response = httpx.get(
        f"{FIREWORKS_API_BASE}/accounts",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
    )
    return response.status_code == 200


def _training_record(row: dict[str, Any]) -> dict[str, Any]:
    prompt_fields = {
        "event_title": row.get("event_title"),
        "market_question": row.get("market_question"),
        "market_opened_at": row.get("market_opened_at"),
        "event_ends_at": row.get("event_ends_at"),
        "lead_hours": row.get("lead_hours"),
        "quoted_phrases": row.get("quoted_phrases"),
        "mention_threshold": row.get("mention_threshold"),
    }
    outcome = "YES" if int(row["resolved_yes"]) == 1 else "NO"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(prompt_fields, ensure_ascii=False, sort_keys=True),
            },
            {"role": "assistant", "content": json.dumps({"outcome": outcome})},
        ]
    }


def _manifest_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_id": row.get("event_id"),
        "event_ends_at": row.get("event_ends_at"),
        "market_id": row.get("market_id"),
        "resolved_yes": row.get("resolved_yes"),
    }


def export_sft(
    rows: list[dict[str, Any]], output_directory: Path, train_fraction: float = 0.8
) -> dict[str, Any]:
    train, evaluation, cutoff = split_by_event_time(rows, train_fraction=train_fraction)
    output_directory.mkdir(parents=True, exist_ok=True)
    counts = {
        "train": write_jsonl(output_directory / "train.jsonl", map(_training_record, train)),
        "eval": write_jsonl(output_directory / "eval.jsonl", map(_training_record, evaluation)),
        "train_manifest": write_jsonl(
            output_directory / "train.manifest.jsonl", map(_manifest_record, train)
        ),
        "eval_manifest": write_jsonl(
            output_directory / "eval.manifest.jsonl", map(_manifest_record, evaluation)
        ),
    }
    return {"cutoff_event_end": cutoff, "counts": counts}
