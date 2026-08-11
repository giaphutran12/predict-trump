from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from .budget import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_POLICY_PATH,
    BudgetPolicy,
    finalize_spend,
    reserve_spend,
)
from .fireworks import load_local_environment
from .io import write_json

ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"


def estimate_scribe_cost(duration_seconds: float, policy: BudgetPolicy) -> float:
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    hourly_rate = policy.rates["elevenlabs_scribe_v2_usd_per_hour"]
    return duration_seconds / 3600 * hourly_rate


def transcribe_with_diarization(
    audio_path: Path,
    output_path: Path,
    *,
    duration_seconds: float,
    policy_path: Path = DEFAULT_POLICY_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    policy = BudgetPolicy.load(policy_path)
    estimated_usd = estimate_scribe_cost(duration_seconds, policy)
    reservation = reserve_spend(
        provider="elevenlabs",
        operation="scribe_v2_diarization",
        estimated_usd=estimated_usd,
        operation_cap_usd=policy.max_transcription_pilot_usd,
        units={"audio_seconds": duration_seconds},
        policy=policy,
        metadata={"input": audio_path.name, "output": str(output_path)},
        ledger_path=ledger_path,
    )

    load_local_environment()
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is missing from the process environment")
    try:
        with audio_path.open("rb") as audio:
            response = httpx.post(
                ELEVENLABS_STT_URL,
                headers={"xi-api-key": api_key},
                files={"file": (audio_path.name, audio, "audio/mp4")},
                data={
                    "model_id": "scribe_v2",
                    "diarize": "true",
                    "timestamps_granularity": "word",
                    "tag_audio_events": "false",
                },
                timeout=600,
            )
        response.raise_for_status()
    except Exception as error:
        finalize_spend(
            reservation,
            actual_usd=estimated_usd,
            units={"audio_seconds": duration_seconds},
            metadata={"error_type": type(error).__name__, "reconciliation": "conservative"},
            ledger_path=ledger_path,
        )
        raise
    transcript = response.json()
    write_json(output_path, transcript)
    receipt = finalize_spend(
        reservation,
        actual_usd=estimated_usd,
        units={"audio_seconds": duration_seconds},
        metadata={"reconciliation": "duration-based estimate"},
        ledger_path=ledger_path,
    )
    return {
        "output": str(output_path),
        "language_code": transcript.get("language_code"),
        "speaker_count": len(
            {
                word.get("speaker_id")
                for word in transcript.get("words") or []
                if isinstance(word, dict) and word.get("speaker_id") is not None
            }
        ),
        "estimated_usd": estimated_usd,
        "committed_before_usd": None,
        "receipt": receipt,
    }
