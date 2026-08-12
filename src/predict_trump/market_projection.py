from __future__ import annotations

import math
import re
from typing import Any

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def _tokens(text: str) -> list[str]:
    return [token.lower().replace("’", "'") for token in _TOKEN.findall(text)]


def phrase_occurrences(text: str, phrase: str) -> int:
    tokens = _tokens(text)
    phrase_tokens = _tokens(phrase)
    if not phrase_tokens or len(phrase_tokens) > len(tokens):
        return 0
    width = len(phrase_tokens)
    return sum(
        tokens[index : index + width] == phrase_tokens for index in range(len(tokens) - width + 1)
    )


def sample_resolves_yes(sample: str, market: dict[str, Any]) -> bool:
    phrases = [str(value) for value in market.get("quoted_phrases") or [] if str(value).strip()]
    if not phrases:
        raise ValueError("market requires at least one quoted phrase")
    threshold = int(market.get("mention_threshold") or 1)
    return any(phrase_occurrences(sample, phrase) >= threshold for phrase in phrases)


def _wilson_interval(successes: int, samples: int, z: float = 1.96) -> list[float]:
    probability = successes / samples
    denominator = 1 + z**2 / samples
    center = (probability + z**2 / (2 * samples)) / denominator
    margin = (
        z
        / denominator
        * math.sqrt(probability * (1 - probability) / samples + z**2 / (4 * samples**2))
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def project_market_probability(samples: list[str], market: dict[str, Any]) -> dict[str, Any]:
    if not samples:
        raise ValueError("at least one generated sample is required")
    successes = sum(sample_resolves_yes(sample, market) for sample in samples)
    probability = successes / len(samples)
    return {
        "market_id": market.get("market_id"),
        "samples": len(samples),
        "yes_samples": successes,
        "model_yes_probability": probability,
        "wilson_ci_95": _wilson_interval(successes, len(samples)),
        "market_yes_probability": market.get("market_yes_probability"),
        "edge_vs_market": (
            probability - float(market["market_yes_probability"])
            if market.get("market_yes_probability") is not None
            else None
        ),
        "paper_trading_only": True,
    }


def project_next_utterance_mentions(samples: list[str], market: dict[str, Any]) -> dict[str, Any]:
    if not samples:
        raise ValueError("at least one generated sample is required")
    successes = sum(sample_resolves_yes(sample, market) for sample in samples)
    return {
        "market_id": market.get("market_id"),
        "market_question": market.get("market_question"),
        "quoted_phrases": market.get("quoted_phrases"),
        "samples": len(samples),
        "next_utterance_yes_samples": successes,
        "next_utterance_mention_rate": successes / len(samples),
        "wilson_ci_95": _wilson_interval(successes, len(samples)),
        "market_window_probability": market.get("market_yes_probability"),
        "forecast_horizon": "next_public_utterance_only",
        "market_horizon_not_comparable": True,
        "paper_trading_only": True,
        "actionable": False,
    }
