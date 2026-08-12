from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from .evaluation import score_probabilities, split_by_event_time

logger = logging.getLogger(__name__)

ACTION_ONTOLOGY_VERSION = "trump-action-ontology-v1"
ACTION_BASELINE_VERSION = "trump-action-baseline-v2"
ACTION_BASELINE_HISTORY_WINDOW_EVENTS = 100
ACTION_ONTOLOGY_GATE_REQUIREMENT = "cutoff_safe_action_family_prior beats cutoff_safe_climatology"
ACTION_SLATE_VERSION = "trump-next-major-action-v1"
ACTION_EXPERT_PROMPT_VERSIONS = {"v1", "v2", "v3"}
MAJOR_ACTION_FAMILIES = {
    "announcement",
    "campaign_political",
    "commercial_media",
    "diplomacy",
    "executive_policy",
    "legal_financial",
    "military_security",
    "personnel_clemency",
    "public_appearance",
}

EXPERTS: dict[str, dict[str, Any]] = {
    "behavioral_memory": {
        "weight": 1.2,
        "role": (
            "Judge what Trump is most likely to do from his dated prior statements, recurring "
            "behavior, relationships, and contradictions. Prefer cited evidence over resemblance."
        ),
    },
    "speech_social": {
        "weight": 1.0,
        "role": (
            "Judge public speech, interviews, rallies, announcements, and social posts. Focus on "
            "the scheduled communication channel and recent message repetition."
        ),
    },
    "executive_policy": {
        "weight": 1.0,
        "role": (
            "Judge executive orders, legislation, tariffs, regulation, appointments, removals, "
            "pardons, and other official presidential actions."
        ),
    },
    "diplomacy_security": {
        "weight": 1.0,
        "role": (
            "Judge meetings, calls, visits, negotiations, sanctions, deployments, strikes, and "
            "other foreign-policy or national-security actions."
        ),
    },
    "political_legal": {
        "weight": 0.9,
        "role": (
            "Judge campaign, endorsement, legal, financial, and coalition-management actions. "
            "Separate actions Trump controls from outcomes controlled by courts or other people."
        ),
    },
    "market_calibration": {
        "weight": 1.1,
        "role": (
            "Act as the base-rate and prediction-market calibration expert. Use market prices, "
            "historical action frequencies, deadlines, and exact resolution wording."
        ),
    },
}

_ACTOR_PREFIXES = (
    re.compile(r"^will\s+(?:president\s+)?(?:donald\s+)?trump\s+", re.IGNORECASE),
    re.compile(r"^did\s+(?:president\s+)?(?:donald\s+)?trump\s+", re.IGNORECASE),
    re.compile(r"^(?:president\s+)?(?:donald\s+)?trump\s+", re.IGNORECASE),
)
_OUTCOME_ONLY = re.compile(
    r"^(?:win|lose|lead|trail|poll|become|remain|survive|die|resign|"
    r"be\s+(?:president|speaker|convicted|acquitted|arrested|indicted|impeached|removed|"
    r"ahead|behind|alive|sentenced)|get\s+(?:convicted|arrested|indicted|impeached))\b",
    re.IGNORECASE,
)
_FAMILY_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "social_post",
        "speech_social",
        re.compile(r"\b(?:tweet|post|retruth|truth\s+social|share\s+online)\b", re.IGNORECASE),
    ),
    (
        "speech_content",
        "speech_social",
        re.compile(
            r"\b(?:say|mention|use\s+the\s+(?:word|phrase)|talk\s+about|comment\s+on)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "military_security",
        "diplomacy_security",
        re.compile(
            r"\b(?:strike|attack|bomb|invade|deploy|send\s+troops|military\s+action|"
            r"blockade|intercept|seize)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diplomacy",
        "diplomacy_security",
        re.compile(r"\b(?:meet|call|speak\s+with|visit|host|negotiate|summit)\b", re.IGNORECASE),
    ),
    (
        "personnel_clemency",
        "executive_policy",
        re.compile(
            r"\b(?:pardons?|commutes?|fires?|removes?|dismisses?|appoints?|nominates?|"
            r"names?|picks?|replaces?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "executive_policy",
        "executive_policy",
        re.compile(
            r"\b(?:signs?|veto(?:es)?|issues?|orders?|bans?|repeals?|ends?|cuts?|raises?|"
            r"imposes?|enacts?|approves?|declassif(?:y|ies)|releases?|publishes?|withdraws?|"
            r"recognizes?|sanctions?|tariffs?|executive\s+orders?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "announcement",
        "speech_social",
        re.compile(r"\b(?:announce|reveal|declare|confirm|unveil)\b", re.IGNORECASE),
    ),
    (
        "campaign_political",
        "political_legal",
        re.compile(r"\b(?:endorse|campaign|support|oppose|run\s+for|fundraise)\b", re.IGNORECASE),
    ),
    (
        "legal_financial",
        "political_legal",
        re.compile(
            r"\b(?:testify|plead|pay|post\s+bond|make\s+bond|settle|sue|appeal)\b", re.IGNORECASE
        ),
    ),
    (
        "public_appearance",
        "speech_social",
        re.compile(
            r"\b(?:attend|show\s+up|appear|debate|interview|stream|rally|speak\s+(?:at|on)|"
            r"be\s+(?:at|in\s+attendance))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "commercial_media",
        "political_legal",
        re.compile(r"\b(?:launch|buy|sell|acquire|license|publish\s+a\s+book)\b", re.IGNORECASE),
    ),
)
_TOKEN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)?", re.IGNORECASE)
_DEADLINE_SUFFIX = re.compile(
    r"\b(?:by|before|on|during|after|this|next|in)\s+(?:today|tomorrow|tonight|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|the\s+end|"
    r"\w+\s+\d{1,2}|\d{4}|\d+\s+(?:hours?|days?|weeks?|months?)).*$",
    re.IGNORECASE,
)
_HOT_WORDS = re.compile(
    r"\b(?:breaking|imminent|tonight|today|within\s+hours|address|speech|scheduled|"
    r"emergency|ultimatum|deadline|war|strike|attack)\b",
    re.IGNORECASE,
)
_ET_RULE_DEADLINE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|"
    r"December)\s+(\d{1,2}),\s+(\d{4}),\s+(\d{1,2}):(\d{2})\s+(AM|PM)\s+ET\b",
    re.IGNORECASE,
)
_SCHEDULED_ACTION_DATE = re.compile(
    r"\bscheduled\s+for\s+(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+(\d{1,2}),\s+(\d{4})\b",
    re.IGNORECASE,
)


def _as_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _instant(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip().replace(" ", "T", 1).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def _resolution_rule_deadline(value: str) -> datetime | None:
    deadlines = []
    for match in _ET_RULE_DEADLINE.finditer(value):
        local = datetime.strptime(
            " ".join(match.groups()),
            "%B %d %Y %I %M %p",
        ).replace(tzinfo=ZoneInfo("America/New_York"))
        deadlines.append(local.astimezone(UTC))
    return max(deadlines) if deadlines else None


def _scheduled_action_date(value: str) -> str | None:
    match = _SCHEDULED_ACTION_DATE.search(value)
    if match is None:
        return None
    return (
        datetime.strptime(" ".join(match.groups()), "%B %d %Y")
        .replace(tzinfo=UTC)
        .date()
        .isoformat()
    )


def _binary_resolution(market: dict[str, Any]) -> tuple[int | None, float | None]:
    outcomes = [str(item).strip().lower() for item in _as_json_list(market.get("outcomes"))]
    prices = [_as_float(item) for item in _as_json_list(market.get("outcomePrices"))]
    if outcomes != ["yes", "no"] or len(prices) != 2 or any(item is None for item in prices):
        return None, None
    yes_probability = float(prices[0])
    if not 0 <= yes_probability <= 1:
        return None, None
    if bool(market.get("closed")) and yes_probability >= 0.99 and float(prices[1]) <= 0.01:
        return 1, yes_probability
    if bool(market.get("closed")) and yes_probability <= 0.01 and float(prices[1]) >= 0.99:
        return 0, yes_probability
    return None, yes_probability


def _actor_predicate(question: str) -> str | None:
    cleaned = " ".join(question.strip().rstrip("?").split())
    for prefix in _ACTOR_PREFIXES:
        match = prefix.match(cleaned)
        if match:
            predicate = cleaned[match.end() :].strip()
            return predicate if predicate and not _OUTCOME_ONLY.match(predicate) else None
    return None


def classify_action_question(question: str) -> dict[str, Any] | None:
    predicate = _actor_predicate(question)
    if predicate is None:
        return None
    for family, expert, pattern in _FAMILY_RULES:
        match = pattern.search(predicate)
        if match:
            canonical = _DEADLINE_SUFFIX.sub("", predicate).strip(" ,.-").casefold()
            tokens = _TOKEN.findall(canonical)[:16]
            action_key = f"{family}:{' '.join(tokens)}"
            return {
                "action_family": family,
                "primary_expert": expert,
                "action_predicate": predicate,
                "action_key": action_key,
                "matched_action": match.group(0).casefold(),
                "is_major_action": family in MAJOR_ACTION_FAMILIES,
            }
    return None


def adaptive_horizon(
    *,
    cutoff: datetime,
    deadline: Any = None,
    current_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if cutoff.tzinfo is None:
        raise ValueError("cutoff must be timezone-aware")
    cutoff = cutoff.astimezone(UTC)
    deadline_at = _instant(deadline)
    basis = "market_deadline"
    hours: float | None = None
    if deadline_at is not None:
        hours = (deadline_at - cutoff).total_seconds() / 3600
        if hours <= 0:
            return {
                "bucket": "expired",
                "hours": round(hours, 3),
                "basis": basis,
                "deadline_at": deadline_at.isoformat(),
            }
    else:
        basis = "evidence_urgency"
        events = current_events or []
        scheduled_hours = []
        hot_recent = False
        recent = False
        for event in events:
            scheduled = _instant(event.get("scheduled_for") or event.get("event_starts_at"))
            if scheduled is not None and scheduled >= cutoff:
                scheduled_hours.append((scheduled - cutoff).total_seconds() / 3600)
            published = _instant(event.get("first_seen_at") or event.get("published_at"))
            text = f"{event.get('title', '')} {event.get('summary', '')}"
            if published is not None:
                age_hours = max(0.0, (cutoff - published).total_seconds() / 3600)
                recent = recent or age_hours <= 24
                hot_recent = hot_recent or (age_hours <= 6 and bool(_HOT_WORDS.search(text)))
        if scheduled_hours:
            hours = min(scheduled_hours)
            basis = "scheduled_event"
        elif hot_recent:
            hours = 4
        elif recent:
            hours = 24 * 7
        else:
            hours = 24 * 30

    if hours <= 4:
        bucket = "next_4_hours"
    elif hours <= 24:
        bucket = "next_24_hours"
    elif hours <= 24 * 7:
        bucket = "next_7_days"
    elif hours <= 24 * 14:
        bucket = "next_14_days"
    elif hours <= 24 * 30:
        bucket = "next_30_days"
    else:
        bucket = "beyond_30_days"
    return {
        "bucket": bucket,
        "hours": round(hours, 3),
        "basis": basis,
        "deadline_at": deadline_at.isoformat() if deadline_at else None,
    }


def normalize_action_market(
    event: dict[str, Any],
    market: dict[str, Any],
    *,
    observed_at: datetime,
) -> dict[str, Any] | None:
    question = str(market.get("question") or "").strip()
    action = classify_action_question(question)
    if action is None:
        return None
    event_id = str(event.get("id") or "").strip()
    market_id = str(market.get("id") or "").strip()
    if not event_id or not market_id:
        return None
    resolved_yes, yes_probability = _binary_resolution(market)
    if yes_probability is None:
        return None
    status = "resolved" if resolved_yes is not None else "open"
    if bool(market.get("closed")) and status != "resolved":
        return None
    if not bool(market.get("closed")) and not bool(market.get("active", True)):
        return None
    market_opened_at = market.get("startDate") or market.get("createdAt")
    market_api_ends_at = market.get("endDate") or event.get("endDate") or market.get("closedTime")
    description = str(market.get("description") or event.get("description") or "").strip()
    rule_deadline = _resolution_rule_deadline(description)
    event_ends_at = rule_deadline.isoformat() if rule_deadline else market_api_ends_at
    opened = _instant(market_opened_at)
    ended = _instant(event_ends_at)
    lead_hours = (
        round((ended - opened).total_seconds() / 3600, 3)
        if opened is not None and ended is not None
        else None
    )
    horizon = adaptive_horizon(
        cutoff=opened or observed_at,
        deadline=event_ends_at,
    )
    return {
        "observed_at": observed_at.isoformat(),
        "status": status,
        "event_id": event_id,
        "event_title": str(event.get("title") or "").strip(),
        "event_slug": str(event.get("slug") or "").strip(),
        "event_ends_at": event_ends_at,
        "market_api_ends_at": market_api_ends_at,
        "deadline_source": "resolution_rules_et" if rule_deadline else "polymarket_api",
        "scheduled_action_date": _scheduled_action_date(description),
        "market_id": market_id,
        "market_slug": str(market.get("slug") or "").strip(),
        "market_question": question,
        "market_opened_at": market_opened_at,
        "market_closed_at": market.get("closedTime"),
        "resolution_rules": description,
        "resolved_yes": resolved_yes,
        "market_yes_probability": yes_probability if status == "open" else None,
        "lead_hours": lead_hours,
        "horizon_bucket": horizon["bucket"],
        "mutually_exclusive_group": event_id
        if bool(event.get("negRisk") or market.get("negRisk"))
        else None,
        "volume_usd": _as_float(market.get("volume")) or 0.0,
        "liquidity_usd": _as_float(market.get("liquidity")) or 0.0,
        "source": "polymarket_gamma_api",
        "paper_trading_only": True,
        **action,
    }


def normalize_action_events(
    events: list[dict[str, Any]],
    *,
    observed_at: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    effective_observed_at = observed_at or datetime.now(UTC)
    if effective_observed_at.tzinfo is None:
        raise ValueError("observed_at must be timezone-aware")
    resolved: dict[str, dict[str, Any]] = {}
    opened: dict[str, dict[str, Any]] = {}
    raw_markets = 0
    actor_action_markets = 0
    for event in events:
        markets = event.get("markets") or []
        if not isinstance(markets, list):
            continue
        for market in markets:
            if not isinstance(market, dict):
                continue
            raw_markets += 1
            row = normalize_action_market(event, market, observed_at=effective_observed_at)
            if row is None:
                continue
            actor_action_markets += 1
            ended = _instant(row.get("event_ends_at"))
            if row["status"] == "resolved":
                if ended is None or ended > effective_observed_at:
                    continue
                resolved[str(row["market_id"])] = row
            elif ended is not None and ended > effective_observed_at:
                opened[str(row["market_id"])] = row
    resolved_rows = sorted(
        resolved.values(),
        key=lambda row: (str(row.get("event_ends_at") or ""), str(row["market_id"])),
    )
    open_rows = sorted(
        opened.values(),
        key=lambda row: (str(row.get("event_ends_at") or ""), -float(row["volume_usd"])),
    )
    receipt = {
        "observed_at": effective_observed_at.astimezone(UTC).isoformat(),
        "events": len(events),
        "raw_markets": raw_markets,
        "actor_action_markets": actor_action_markets,
        "resolved_action_markets": len(resolved_rows),
        "open_action_markets": len(open_rows),
        "ontology_version": ACTION_ONTOLOGY_VERSION,
        "paper_trading_only": True,
    }
    logger.info(
        "normalized Trump action markets events=%d raw=%d recognized=%d resolved=%d open=%d",
        len(events),
        raw_markets,
        actor_action_markets,
        len(resolved_rows),
        len(open_rows),
    )
    return resolved_rows, open_rows, receipt


def build_action_ontology(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        logger.info("built empty action ontology")
        return {
            "ontology_version": ACTION_ONTOLOGY_VERSION,
            "markets": 0,
            "events": 0,
            "major_action_markets": 0,
            "families": {},
            "horizon_counts": {},
        }
    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        family_rows[str(row["action_family"])].append(row)
    families: dict[str, Any] = {}
    for family, items in sorted(family_rows.items()):
        labels = [int(row["resolved_yes"]) for row in items if row.get("resolved_yes") is not None]
        lead_hours = [
            float(row["lead_hours"]) for row in items if row.get("lead_hours") is not None
        ]
        examples = sorted(items, key=lambda row: float(row.get("volume_usd") or 0), reverse=True)[
            :3
        ]
        families[family] = {
            "markets": len(items),
            "resolved_markets": len(labels),
            "resolved_yes_rate": round(sum(labels) / len(labels), 6) if labels else None,
            "median_lead_hours": round(median(lead_hours), 3) if lead_hours else None,
            "volume_usd": round(sum(float(row.get("volume_usd") or 0) for row in items), 2),
            "primary_experts": sorted({str(row["primary_expert"]) for row in items}),
            "examples": [str(row["market_question"]) for row in examples],
        }
    report = {
        "ontology_version": ACTION_ONTOLOGY_VERSION,
        "markets": len(rows),
        "events": len({str(row["event_id"]) for row in rows}),
        "major_action_markets": sum(bool(row.get("is_major_action")) for row in rows),
        "families": families,
        "horizon_counts": dict(sorted(Counter(str(row["horizon_bucket"]) for row in rows).items())),
    }
    logger.info(
        "built action ontology markets=%d events=%d families=%d",
        report["markets"],
        report["events"],
        len(families),
    )
    return report


def _cutoff_safe_history_rows(
    resolved: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    *,
    history_window_events: int,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Build each market's history from outcomes known when that market opened."""
    if history_window_events <= 0:
        raise ValueError("history_window_events must be positive")

    history: list[tuple[datetime, str, str, dict[str, Any]]] = []
    for row in resolved:
        resolved_at = _instant(row.get("market_closed_at"))
        if resolved_at is None:
            raise ValueError(
                "cutoff-safe action baseline requires market_closed_at on every resolved row"
            )
        history.append(
            (
                resolved_at,
                str(row.get("event_id") or ""),
                str(row.get("market_id") or ""),
                row,
            )
        )
    history.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

    histories: list[list[dict[str, Any]]] = []
    history_row_counts: list[int] = []
    history_event_counts: list[int] = []
    cold_start_rows = 0
    for target in evaluation:
        forecast_cutoff = _instant(target.get("market_opened_at"))
        if forecast_cutoff is None:
            raise ValueError(
                "cutoff-safe action baseline requires market_opened_at on every evaluation row"
            )

        target_market_id = str(target.get("market_id") or "")
        eligible = [
            item for item in history if item[0] <= forecast_cutoff and item[2] != target_market_id
        ]
        selected_event_ids: set[str] = set()
        for _, event_id, _, _ in eligible:
            selected_event_ids.add(event_id)
            if len(selected_event_ids) >= history_window_events:
                break
        eligible_rows = [item[3] for item in eligible if item[1] in selected_event_ids]
        histories.append(eligible_rows)
        history_row_counts.append(len(eligible_rows))
        history_event_counts.append(len(selected_event_ids))
        cold_start_rows += not eligible_rows

    receipt = {
        "forecast_time_field": "market_opened_at",
        "label_available_at_field": "market_closed_at",
        "eligibility_rule": "market_closed_at <= market_opened_at",
        "history_window_events": history_window_events,
        "forecast_rows": len(evaluation),
        "cold_start_rows": cold_start_rows,
        "minimum_history_rows": min(history_row_counts),
        "median_history_rows": round(median(history_row_counts), 3),
        "maximum_history_rows": max(history_row_counts),
        "minimum_history_events": min(history_event_counts),
        "maximum_history_events": max(history_event_counts),
        "all_forecasts_cutoff_safe": True,
    }
    return histories, receipt


def _prior_predictions_from_histories(
    histories: list[list[dict[str, Any]]],
    evaluation: list[dict[str, Any]],
    *,
    keys: tuple[str, ...],
    prior_strength: float,
) -> list[float]:
    predictions: list[float] = []
    for eligible_rows, target in zip(histories, evaluation, strict=True):
        if not eligible_rows:
            predictions.append(0.5)
            continue
        base_rate = sum(int(row["resolved_yes"]) for row in eligible_rows) / len(eligible_rows)
        target_key = tuple(str(target.get(field) or "") for field in keys)
        matching = [
            row
            for row in eligible_rows
            if tuple(str(row.get(field) or "") for field in keys) == target_key
        ]
        predictions.append(
            (sum(int(row["resolved_yes"]) for row in matching) + prior_strength * base_rate)
            / (len(matching) + prior_strength)
        )
    return predictions


def _cutoff_safe_prior_predictions(
    resolved: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    *,
    keys: tuple[str, ...],
    prior_strength: float,
    history_window_events: int,
) -> tuple[list[float], dict[str, Any]]:
    """Forecast each market using only outcomes known when that market opened."""
    histories, receipt = _cutoff_safe_history_rows(
        resolved,
        evaluation,
        history_window_events=history_window_events,
    )
    return (
        _prior_predictions_from_histories(
            histories,
            evaluation,
            keys=keys,
            prior_strength=prior_strength,
        ),
        receipt,
    )


def _cutoff_safe_metrics(
    resolved: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    *,
    prior_strength: float,
    history_window_events: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = [int(row["resolved_yes"]) for row in evaluation]
    histories, receipt = _cutoff_safe_history_rows(
        resolved,
        evaluation,
        history_window_events=history_window_events,
    )
    climatology = _prior_predictions_from_histories(
        histories,
        evaluation,
        keys=(),
        prior_strength=prior_strength,
    )
    action_family = _prior_predictions_from_histories(
        histories,
        evaluation,
        keys=("action_family",),
        prior_strength=prior_strength,
    )
    family_horizon = _prior_predictions_from_histories(
        histories,
        evaluation,
        keys=("action_family", "horizon_bucket"),
        prior_strength=prior_strength,
    )
    return (
        {
            "coin_flip": score_probabilities(labels, [0.5] * len(evaluation)),
            "cutoff_safe_climatology": score_probabilities(labels, climatology),
            "cutoff_safe_action_family_prior": score_probabilities(labels, action_family),
            "cutoff_safe_family_horizon_prior": score_probabilities(labels, family_horizon),
        },
        receipt,
    )


def evaluate_action_baseline(
    rows: list[dict[str, Any]],
    *,
    train_fraction: float = 0.8,
    prior_strength: float = 8.0,
    history_window_events: int = ACTION_BASELINE_HISTORY_WINDOW_EVENTS,
    include_signal_markets: bool = False,
) -> dict[str, Any]:
    if prior_strength <= 0:
        raise ValueError("prior_strength must be positive")
    resolved = [
        row
        for row in rows
        if row.get("resolved_yes") is not None
        and (
            include_signal_markets
            or bool(
                row.get(
                    "is_major_action",
                    str(row.get("action_family") or "") in MAJOR_ACTION_FAMILIES,
                )
            )
        )
    ]
    train, evaluation, cutoff = split_by_event_time(resolved, train_fraction=train_fraction)
    train_labels = [int(row["resolved_yes"]) for row in train]
    eval_labels = [int(row["resolved_yes"]) for row in evaluation]
    base_rate = sum(train_labels) / len(train_labels)

    def prior_predictions(keys: tuple[str, ...]) -> list[float]:
        counts: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0])
        for row in train:
            key = tuple(str(row.get(field) or "") for field in keys)
            counts[key][0] += int(row["resolved_yes"])
            counts[key][1] += 1
        return [
            (
                counts[tuple(str(row.get(field) or "") for field in keys)][0]
                + prior_strength * base_rate
            )
            / (counts[tuple(str(row.get(field) or "") for field in keys)][1] + prior_strength)
            for row in evaluation
        ]

    legacy_static_predictions = {
        "coin_flip": [0.5] * len(evaluation),
        "train_climatology": [base_rate] * len(evaluation),
        "action_family_prior": prior_predictions(("action_family",)),
        "family_horizon_prior": prior_predictions(("action_family", "horizon_bucket")),
    }
    legacy_static_metrics = {
        name: score_probabilities(eval_labels, values)
        for name, values in legacy_static_predictions.items()
    }
    metrics, cutoff_safety = _cutoff_safe_metrics(
        train,
        evaluation,
        prior_strength=prior_strength,
        history_window_events=history_window_events,
    )
    cutoff_safety["history_scope"] = "outer_training_events_only"
    train_event_count = len({str(row["event_id"]) for row in train})
    if train_event_count >= 2:
        development_train, development_evaluation, development_cutoff = split_by_event_time(
            train, train_fraction=train_fraction
        )
        development_metrics, development_cutoff_safety = _cutoff_safe_metrics(
            development_train,
            development_evaluation,
            prior_strength=prior_strength,
            history_window_events=history_window_events,
        )
        development_validation = {
            "status": "completed",
            "selection_scope": "outer_training_period_only",
            "train_rows": len(development_train),
            "evaluation_rows": len(development_evaluation),
            "cutoff": development_cutoff,
            "metrics": development_metrics,
            "cutoff_safety": development_cutoff_safety,
        }
    else:
        development_validation = {
            "status": "not_run",
            "selection_scope": "outer_training_period_only",
            "reason": "at least two outer-training events are required",
            "train_rows": len(train),
            "evaluation_rows": 0,
            "cutoff": None,
            "metrics": None,
            "cutoff_safety": None,
        }
    train_label_times = [_instant(row.get("market_closed_at")) for row in train]
    unavailable_static_label_counts = [
        sum(bool(label_time and label_time > forecast_cutoff) for label_time in train_label_times)
        for row in evaluation
        if (forecast_cutoff := _instant(row.get("market_opened_at"))) is not None
    ]
    rows_with_unavailable_static_labels = sum(
        count > 0 for count in unavailable_static_label_counts
    )
    report = {
        "baseline_version": ACTION_BASELINE_VERSION,
        "ontology_version": ACTION_ONTOLOGY_VERSION,
        "evaluation_scope": (
            "all_action_and_behavioral_signal_markets"
            if include_signal_markets
            else "major_action_markets_only"
        ),
        "input_rows": len(rows),
        "resolved_rows": len(resolved),
        "train_rows": len(train),
        "evaluation_rows": len(evaluation),
        "train_events": len({str(row["event_id"]) for row in train}),
        "evaluation_events": len({str(row["event_id"]) for row in evaluation}),
        "cutoff": cutoff,
        "train_yes_rate": round(base_rate, 6),
        "metrics": metrics,
        "legacy_static_metrics_not_for_promotion": legacy_static_metrics,
        "cutoff_safety": {
            **cutoff_safety,
            "evaluation_rows_with_unavailable_static_training_labels": (
                rows_with_unavailable_static_labels
            ),
            "maximum_unavailable_static_training_labels": max(unavailable_static_label_counts),
            "static_split_prior_leakage_risk_detected": (rows_with_unavailable_static_labels > 0),
        },
        "development_validation": development_validation,
        "promotion_gates": {
            "action_ontology": {
                "metric": "brier",
                "requirement": ACTION_ONTOLOGY_GATE_REQUIREMENT,
                "passed": metrics["cutoff_safe_action_family_prior"]["brier"]
                < metrics["cutoff_safe_climatology"]["brier"],
            },
            "horizon_as_probability_feature": {
                "metric": "brier",
                "requirement": (
                    "cutoff_safe_family_horizon_prior beats both cutoff-safe action family "
                    "and climatology"
                ),
                "passed": metrics["cutoff_safe_family_horizon_prior"]["brier"]
                < min(
                    metrics["cutoff_safe_action_family_prior"]["brier"],
                    metrics["cutoff_safe_climatology"]["brier"],
                ),
            },
        },
    }
    logger.info(
        "evaluated action baseline train=%d eval=%d cutoff=%s gate=%s",
        len(train),
        len(evaluation),
        cutoff,
        report["promotion_gates"],
    )
    return report


def _evidence_id(prefix: str, value: str) -> str:
    return f"{prefix}:{hashlib.sha256(value.encode()).hexdigest()[:12]}"


def _prompt_sha256(messages: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_action_slates(
    active_markets: list[dict[str, Any]],
    context: dict[str, Any],
    *,
    relationship_evidence: dict[str, list[dict[str, Any]]] | None = None,
    max_candidates_per_horizon: int = 6,
    allow_post_cutoff_markets_for_audit: bool = False,
    allow_legacy_api_deadlines_for_audit: bool = False,
) -> list[dict[str, Any]]:
    if max_candidates_per_horizon <= 0:
        raise ValueError("max_candidates_per_horizon must be positive")
    cutoff = _instant(context.get("cutoff"))
    if cutoff is None:
        raise ValueError("context needs a valid cutoff")
    generation_context = context.get("generation_context") or {}
    current_events = list(generation_context.get("current_events") or [])
    recent_posts = list(generation_context.get("recent_truth_social_posts") or [])
    by_horizon: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    rejected_market_snapshots = 0
    for market in active_markets:
        is_major_action = bool(
            market.get(
                "is_major_action",
                str(market.get("action_family") or "") in MAJOR_ACTION_FAMILIES,
            )
        )
        if not is_major_action:
            continue
        market_observed_at = _instant(market.get("observed_at"))
        if market_observed_at is None or market_observed_at > cutoff:
            rejected_market_snapshots += 1
            if not allow_post_cutoff_markets_for_audit:
                continue
        resolution_rules = str(market.get("resolution_rules") or "")
        rule_deadline = _resolution_rule_deadline(resolution_rules)
        api_deadline_raw = market.get("market_api_ends_at") or market.get("event_ends_at")
        api_deadline = _instant(api_deadline_raw)
        canonical_deadline = rule_deadline or _instant(market.get("event_ends_at")) or api_deadline
        if canonical_deadline is None:
            continue
        deadline_mismatch = api_deadline is not None and api_deadline != canonical_deadline
        horizon_deadline = (
            api_deadline
            if allow_legacy_api_deadlines_for_audit and api_deadline is not None
            else canonical_deadline
        )
        horizon = adaptive_horizon(
            cutoff=cutoff,
            deadline=horizon_deadline.isoformat(),
            current_events=current_events,
        )
        if horizon["bucket"] in {"expired", "beyond_30_days"}:
            continue
        key = str(market["action_key"])
        existing = by_horizon[horizon["bucket"]].get(key)
        if existing is None or float(market.get("volume_usd") or 0) > float(
            existing.get("volume_usd") or 0
        ):
            by_horizon[horizon["bucket"]][key] = {
                **market,
                "adaptive_horizon": horizon,
                "canonical_resolution_deadline_at": canonical_deadline.isoformat(),
                "api_deadline_at": api_deadline_raw,
                "legacy_horizon_deadline_at": (
                    api_deadline_raw
                    if allow_legacy_api_deadlines_for_audit and api_deadline is not None
                    else canonical_deadline.isoformat()
                ),
                "deadline_mismatch": deadline_mismatch,
            }

    evidence_events = [
        {
            "evidence_id": _evidence_id(
                "event", str(row.get("source_url") or row.get("title") or index)
            ),
            "title": row.get("title"),
            "summary": row.get("summary"),
            "published_at": row.get("published_at"),
            "first_seen_at": row.get("first_seen_at"),
            "source_url": row.get("source_url"),
        }
        for index, row in enumerate(current_events[-8:])
    ]
    evidence_posts = [
        {
            "evidence_id": _evidence_id("post", str(row.get("url") or row.get("created_at"))),
            "created_at": row.get("created_at"),
            "content": row.get("content"),
            "url": row.get("url"),
        }
        for row in recent_posts[-6:]
    ]

    slates: list[dict[str, Any]] = []
    for horizon, candidates_by_key in sorted(by_horizon.items()):
        ranked = sorted(
            candidates_by_key.values(),
            key=lambda row: (
                float(row.get("volume_usd") or 0),
                float(row.get("liquidity_usd") or 0),
                str(row.get("market_id") or ""),
            ),
            reverse=True,
        )[:max_candidates_per_horizon]
        candidates = []
        graph_evidence: list[dict[str, Any]] = []
        for row in ranked:
            candidate_id = _evidence_id("action", str(row["action_key"]))
            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "market_id": row.get("market_id"),
                    "market_observed_at": row.get("observed_at"),
                    "question": row.get("market_question"),
                    "action_family": row.get("action_family"),
                    "primary_expert": row.get("primary_expert"),
                    "deadline_at": row.get("canonical_resolution_deadline_at"),
                    "api_deadline_at": row.get("api_deadline_at"),
                    "legacy_horizon_deadline_at": row.get("legacy_horizon_deadline_at"),
                    "deadline_source": (
                        "resolution_rules_et"
                        if _resolution_rule_deadline(str(row.get("resolution_rules") or ""))
                        else str(row.get("deadline_source") or "polymarket_api")
                    ),
                    "scheduled_action_date": row.get("scheduled_action_date")
                    or _scheduled_action_date(str(row.get("resolution_rules") or "")),
                    "deadline_mismatch": bool(row.get("deadline_mismatch")),
                    "resolution_rules": row.get("resolution_rules"),
                    "market_yes_probability": row.get("market_yes_probability"),
                    "volume_usd": row.get("volume_usd"),
                }
            )
            for evidence in (relationship_evidence or {}).get(str(row["market_id"]), []):
                evidence_key = "|".join(
                    str(evidence.get(key) or "")
                    for key in ("source_url", "published_at", "event", "trump_response")
                )
                graph_evidence.append(
                    {
                        "evidence_id": _evidence_id("relationship", evidence_key),
                        "candidate_id": candidate_id,
                        **evidence,
                    }
                )
        outcome_ids = [row["candidate_id"] for row in candidates] + ["no_major_action"]
        slate_id = _evidence_id("slate", f"{cutoff.isoformat()}|{horizon}|{'|'.join(outcome_ids)}")
        market_observed_times = [
            _instant(candidate.get("market_observed_at")) for candidate in candidates
        ]
        missing_market_observed_at = sum(value is None for value in market_observed_times)
        post_cutoff_markets = sum(
            value is not None and value > cutoff for value in market_observed_times
        )
        known_market_observed_times = [
            value for value in market_observed_times if value is not None
        ]
        legacy_deadline_horizon_count = sum(
            bool(candidate.get("deadline_mismatch"))
            and candidate.get("legacy_horizon_deadline_at") != candidate.get("deadline_at")
            for candidate in candidates
        )
        slates.append(
            {
                "slate_version": ACTION_SLATE_VERSION,
                "slate_id": slate_id,
                "cutoff": cutoff.isoformat(),
                "horizon": horizon,
                "target": (
                    "Which listed Polymarket-compatible actions will Donald Trump take in this "
                    "horizon? Estimate every candidate independently."
                ),
                "exclusivity_contract": (
                    "Candidates may co-occur. no_major_action means none of the listed actions, "
                    "not that Trump takes no other action."
                ),
                "candidates": candidates,
                "outcome_ids": outcome_ids,
                "input_audit": {
                    "cutoff_safe": missing_market_observed_at == 0 and post_cutoff_markets == 0,
                    "missing_market_observed_at": missing_market_observed_at,
                    "post_cutoff_market_count": post_cutoff_markets,
                    "latest_market_observed_at": (
                        max(known_market_observed_times).isoformat()
                        if known_market_observed_times
                        else None
                    ),
                    "deadline_semantics_valid": legacy_deadline_horizon_count == 0,
                    "legacy_deadline_horizon_count": legacy_deadline_horizon_count,
                },
                "evidence": {
                    "current_events": evidence_events,
                    "recent_trump_posts": evidence_posts,
                    "relationship_history": graph_evidence[:24],
                },
                "expert_ids": list(EXPERTS),
                "paper_trading_only": True,
            }
        )
    logger.info(
        "built action slates slates=%d candidates=%d graph_evidence=%d",
        len(slates),
        sum(len(row["candidates"]) for row in slates),
        sum(len(row["evidence"]["relationship_history"]) for row in slates),
    )
    if rejected_market_snapshots:
        logger.warning(
            "action market snapshots newer than cutoff count=%d allowed_for_audit=%s",
            rejected_market_snapshots,
            allow_post_cutoff_markets_for_audit,
        )
    return slates


def build_expert_prompt_records(
    slates: list[dict[str, Any]], *, prompt_version: str = "v3"
) -> list[dict[str, Any]]:
    if prompt_version not in ACTION_EXPERT_PROMPT_VERSIONS:
        raise ValueError(f"unknown action expert prompt version: {prompt_version}")
    records: list[dict[str, Any]] = []
    for slate in slates:
        for expert_id, expert in EXPERTS.items():
            prompt_slate = json.loads(json.dumps(slate))
            if prompt_version == "v1":
                prompt_slate.pop("input_audit", None)
                for candidate in prompt_slate.get("candidates", []):
                    candidate.pop("market_observed_at", None)
                    candidate["deadline_at"] = candidate.pop(
                        "legacy_horizon_deadline_at", candidate.get("deadline_at")
                    )
                    for key in (
                        "api_deadline_at",
                        "deadline_source",
                        "scheduled_action_date",
                        "deadline_mismatch",
                    ):
                        candidate.pop(key, None)
                for evidence in prompt_slate.get("evidence", {}).get("relationship_history", []):
                    evidence.pop("evidence_id", None)
            if prompt_version in {"v1", "v2"}:
                prompt_slate["target"] = (
                    "Which listed Polymarket-compatible action will be Donald Trump's first "
                    "qualifying action in this horizon? Choose no_major_action when none of the "
                    "listed actions occurs."
                )
                prompt_slate["exclusivity_contract"] = (
                    "Exactly one outcome wins inside this candidate slate. no_major_action means "
                    "none of the listed actions, not that Trump takes no other action."
                )
            if prompt_version == "v3":
                prompt_slate["target"] = (
                    "Estimate each listed action's independent probability of occurring by its "
                    "deadline. Separately estimate the probability that none occurs."
                )
                prompt_slate["exclusivity_contract"] = (
                    "Candidates are not mutually exclusive and their probabilities must not be "
                    "normalized to sum to one."
                )
            if expert_id != "market_calibration":
                for candidate in prompt_slate["candidates"]:
                    candidate["market_yes_probability"] = "withheld_from_non_market_expert"
            identity_instruction = (
                f"Your assigned expert_id is {expert_id}. Return that exact expert_id. "
                if prompt_version in {"v2", "v3"}
                else ""
            )
            if prompt_version == "v3":
                output_contract = (
                    "Return one JSON object only, with keys slate_id, expert_id, confidence, "
                    "candidate_probabilities, none_of_listed_actions_probability, "
                    "cited_evidence_ids, and reason_codes. candidate_probabilities must contain "
                    "every candidate_id exactly once. Every probability must be from 0 to 1. "
                    "Candidates may co-occur, so do not normalize them to sum to 1. "
                )
            else:
                output_contract = (
                    "Return one JSON object only, with keys slate_id, expert_id, confidence, "
                    "probabilities, cited_evidence_ids, and reason_codes. probabilities must "
                    "contain every outcome_id exactly once, use numbers from 0 to 1, and sum to 1. "
                )
            system = (
                "You are one specialist in a behavioral forecasting ensemble. "
                f"{identity_instruction}{expert['role']} {output_contract}Do not invent evidence. "
                "Do not recommend or place a trade."
            )
            messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(prompt_slate, ensure_ascii=False, sort_keys=True),
                },
            ]
            prompt_sha256 = _prompt_sha256(messages)
            records.append(
                {
                    "slate_id": slate["slate_id"],
                    "expert_id": expert_id,
                    "prompt_version": prompt_version,
                    "prompt_sha256": prompt_sha256,
                    "input_cutoff_safe": (slate.get("input_audit") or {}).get("cutoff_safe")
                    is True,
                    "input_deadline_semantics_valid": (slate.get("input_audit") or {}).get(
                        "deadline_semantics_valid"
                    )
                    is True,
                    "messages": messages,
                }
            )
    logger.info(
        "built expert prompts records=%d slates=%d version=%s",
        len(records),
        len(slates),
        prompt_version,
    )
    return records


def _prediction_payload(row: dict[str, Any]) -> dict[str, Any]:
    if isinstance(row.get("distribution"), dict):
        return row
    raw = str(row.get("prediction") or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid expert JSON for {row.get('expert_id')}: {error.msg}") from error
    if not isinstance(payload, dict):
        raise TypeError("expert prediction must decode to an object")
    requested_slate_id = str(row.get("slate_id") or "")
    requested_expert_id = str(row.get("expert_id") or "")
    reported_expert_id = str(payload.get("expert_id") or "")
    if requested_expert_id and reported_expert_id != requested_expert_id:
        logger.warning(
            "expert response identity corrected requested=%s reported=%s slate=%s",
            requested_expert_id,
            reported_expert_id,
            requested_slate_id,
        )
    return {
        **payload,
        "slate_id": requested_slate_id or payload.get("slate_id"),
        "expert_id": requested_expert_id or reported_expert_id,
        "reported_expert_id": reported_expert_id,
        "prompt_sha256": row.get("prompt_sha256") or payload.get("prompt_sha256"),
        "prompt_version": row.get("prompt_version") or payload.get("prompt_version"),
    }


def aggregate_expert_predictions(
    slates: list[dict[str, Any]],
    prompts: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    minimum_experts: int = 2,
    allow_legacy_unhashed_predictions_for_audit: bool = False,
    allow_invalid_inputs_for_audit: bool = False,
) -> list[dict[str, Any]]:
    if minimum_experts < 1:
        raise ValueError("minimum_experts must be positive")
    slate_by_id = {str(row["slate_id"]): row for row in slates}
    prompt_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for prompt in prompts:
        key = (str(prompt.get("slate_id") or ""), str(prompt.get("expert_id") or ""))
        if key in prompt_by_key:
            raise ValueError(f"duplicate expert prompt: {key}")
        prompt_by_key[key] = prompt
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        payload = _prediction_payload(row)
        slate_id = str(payload.get("slate_id") or row.get("slate_id") or "")
        expert_id = str(payload.get("expert_id") or row.get("expert_id") or "")
        if slate_id not in slate_by_id:
            raise ValueError(f"unknown slate_id: {slate_id}")
        if expert_id not in EXPERTS:
            raise ValueError(f"unknown expert_id: {expert_id}")
        prompt = prompt_by_key.get((slate_id, expert_id))
        if prompt is None:
            raise ValueError(f"missing expert prompt for {slate_id}/{expert_id}")
        expected_prompt_hash = str(prompt.get("prompt_sha256") or "")
        if not expected_prompt_hash:
            raise ValueError(f"expert prompt has no SHA-256 binding for {slate_id}/{expert_id}")
        prompt_messages = prompt.get("messages")
        if not isinstance(prompt_messages, list):
            raise TypeError(f"expert prompt has no messages for {slate_id}/{expert_id}")
        if _prompt_sha256(prompt_messages) != expected_prompt_hash:
            raise ValueError(f"expert prompt artifact hash mismatch for {slate_id}/{expert_id}")
        prediction_prompt_hash = str(payload.get("prompt_sha256") or "")
        if not prediction_prompt_hash:
            if not allow_legacy_unhashed_predictions_for_audit:
                raise ValueError(f"expert prediction has no prompt hash for {slate_id}/{expert_id}")
            prompt_verified_at_request = False
        elif prediction_prompt_hash != expected_prompt_hash:
            raise ValueError(f"expert prediction prompt hash mismatch for {slate_id}/{expert_id}")
        else:
            prompt_verified_at_request = True
        expected_prompt_version = str(prompt.get("prompt_version") or "")
        prediction_prompt_version = str(payload.get("prompt_version") or "")
        if not expected_prompt_version:
            raise ValueError(f"expert prompt has no version for {slate_id}/{expert_id}")
        if not prediction_prompt_version:
            if not allow_legacy_unhashed_predictions_for_audit:
                raise ValueError(
                    f"expert prediction has no prompt version for {slate_id}/{expert_id}"
                )
            prompt_version_verified_at_request = False
        elif prediction_prompt_version != expected_prompt_version:
            raise ValueError(
                f"expert prediction prompt version mismatch for {slate_id}/{expert_id}"
            )
        else:
            prompt_version_verified_at_request = True
        expected = set(slate_by_id[slate_id]["outcome_ids"])
        candidate_probabilities = payload.get("candidate_probabilities")
        if expected_prompt_version == "v3" and not isinstance(candidate_probabilities, dict):
            raise ValueError(f"{expert_id} returned a legacy probability contract for {slate_id}")
        if expected_prompt_version in {"v1", "v2"} and isinstance(candidate_probabilities, dict):
            raise ValueError(
                f"{expert_id} returned an independent probability contract for {slate_id}"
            )
        if isinstance(candidate_probabilities, dict):
            expected_candidates = expected - {"no_major_action"}
            if set(candidate_probabilities) != expected_candidates:
                raise ValueError(f"{expert_id} candidates do not match slate {slate_id}")
            numeric = {key: float(value) for key, value in candidate_probabilities.items()}
            raw_none_probability = payload.get("none_of_listed_actions_probability")
            if raw_none_probability is None or isinstance(raw_none_probability, bool):
                raise ValueError(
                    f"{expert_id} omitted none_of_listed_actions_probability for {slate_id}"
                )
            parsed_none_probability = _as_float(raw_none_probability)
            if parsed_none_probability is None:
                raise ValueError(
                    f"{expert_id} returned invalid none_of_listed_actions_probability for "
                    f"{slate_id}"
                )
            none_probability = parsed_none_probability
            if any(not 0 <= value <= 1 for value in [*numeric.values(), none_probability]):
                raise ValueError(f"{expert_id} returned invalid independent probabilities")
            probabilities = {**numeric, "no_major_action": none_probability}
            probability_contract = "independent_occurrence_by_deadline"
        else:
            distribution = payload.get("probabilities") or payload.get("distribution")
            if not isinstance(distribution, dict):
                raise TypeError(f"{expert_id} probabilities must be an object")
            if set(distribution) != expected:
                raise ValueError(f"{expert_id} outcomes do not match slate {slate_id}")
            numeric = {key: float(value) for key, value in distribution.items()}
            if any(not 0 <= value <= 1 for value in numeric.values()) or sum(numeric.values()) <= 0:
                raise ValueError(f"{expert_id} returned invalid probabilities")
            total = sum(numeric.values())
            probabilities = {key: value / total for key, value in numeric.items()}
            probability_contract = "exclusive_first_listed_action"
        slate = slate_by_id[slate_id]
        valid_evidence_ids = {
            str(evidence.get("evidence_id") or "")
            for section in slate.get("evidence", {}).values()
            for evidence in section
            if evidence.get("evidence_id")
        }
        cited_evidence_ids = [str(item) for item in payload.get("cited_evidence_ids") or []]
        invalid_evidence_ids = sorted(set(cited_evidence_ids) - valid_evidence_ids)
        evidence_validity = (
            (len(cited_evidence_ids) - len(invalid_evidence_ids)) / len(cited_evidence_ids)
            if cited_evidence_ids
            else 1.0
        )
        identity_drift = bool(
            payload.get("reported_expert_id") and payload["reported_expert_id"] != expert_id
        )
        if invalid_evidence_ids:
            logger.warning(
                "expert cited unknown evidence expert=%s slate=%s invalid_count=%d",
                expert_id,
                slate_id,
                len(invalid_evidence_ids),
            )
        grouped[slate_id].append(
            {
                "expert_id": expert_id,
                "confidence": min(1.0, max(0.0, float(payload.get("confidence", 1.0)))),
                "probabilities": probabilities,
                "probability_contract": probability_contract,
                "prompt_verified_at_request": prompt_verified_at_request,
                "prompt_version_verified_at_request": prompt_version_verified_at_request,
                "cited_evidence_ids": cited_evidence_ids,
                "invalid_evidence_ids": invalid_evidence_ids,
                "evidence_validity": evidence_validity,
                "identity_drift": identity_drift,
                "reason_codes": payload.get("reason_codes") or [],
            }
        )

    reports: list[dict[str, Any]] = []
    for slate_id, slate in slate_by_id.items():
        expert_rows = grouped.get(slate_id, [])
        unique_experts = {row["expert_id"] for row in expert_rows}
        if len(unique_experts) < minimum_experts:
            raise ValueError(
                f"slate {slate_id} has {len(unique_experts)} experts; {minimum_experts} required"
            )
        probability_contracts = {str(row["probability_contract"]) for row in expert_rows}
        if len(probability_contracts) != 1:
            raise ValueError(f"slate {slate_id} mixes incompatible probability contracts")
        probability_contract = next(iter(probability_contracts))
        input_audit = slate.get("input_audit") or {}
        cutoff_safe = input_audit.get("cutoff_safe") is True
        deadline_semantics_valid = input_audit.get("deadline_semantics_valid") is True
        if (not cutoff_safe or not deadline_semantics_valid) and not allow_invalid_inputs_for_audit:
            raise ValueError(f"slate {slate_id} failed its cutoff-safety audit")
        totals = {outcome_id: 0.0 for outcome_id in slate["outcome_ids"]}
        weights = 0.0
        values: dict[str, list[float]] = defaultdict(list)
        for row in expert_rows:
            audit_weight = (0.75 if row["identity_drift"] else 1.0) * max(
                0.25, float(row["evidence_validity"])
            )
            weight = (
                float(EXPERTS[row["expert_id"]]["weight"])
                * max(0.1, float(row["confidence"]))
                * audit_weight
            )
            weights += weight
            for outcome_id, probability in row["probabilities"].items():
                totals[outcome_id] += weight * probability
                values[outcome_id].append(probability)
        pooled = {key: value / weights for key, value in totals.items()}
        rankable = (
            {key: value for key, value in pooled.items() if key != "no_major_action"}
            if probability_contract == "independent_occurrence_by_deadline"
            else pooled
        )
        ranked = sorted(rankable.items(), key=lambda item: (item[1], item[0]), reverse=True)
        disagreement = {
            key: round(max(items) - min(items), 6) if items else 0.0
            for key, items in values.items()
        }
        entropy = (
            -sum(value * math.log(value) for value in pooled.values() if value > 0)
            if probability_contract == "exclusive_first_listed_action"
            else None
        )
        candidate_by_id = {
            str(candidate["candidate_id"]): candidate for candidate in slate.get("candidates", [])
        }
        ranked_outcomes = []
        market_gaps = []
        for outcome_id, probability in ranked:
            candidate = candidate_by_id.get(outcome_id)
            market_probability = (
                float(candidate["market_yes_probability"])
                if candidate and isinstance(candidate.get("market_yes_probability"), (int, float))
                else None
            )
            comparable_market_contract = (
                probability_contract == "independent_occurrence_by_deadline"
            )
            ensemble_minus_market = (
                probability - market_probability
                if market_probability is not None and comparable_market_contract
                else None
            )
            if ensemble_minus_market is not None:
                market_gaps.append(abs(ensemble_minus_market))
            ranked_outcomes.append(
                {
                    "outcome_id": outcome_id,
                    "question": (
                        candidate.get("question")
                        if candidate
                        else "None of the listed actions occurs in this horizon"
                    ),
                    "probability": probability,
                    "market_yes_probability": market_probability,
                    "ensemble_minus_market": ensemble_minus_market,
                    "probabilities_directly_comparable": comparable_market_contract,
                    "expert_range": disagreement[outcome_id],
                }
            )
        identity_drift_count = sum(bool(row["identity_drift"]) for row in expert_rows)
        invalid_evidence_citations = sum(len(row["invalid_evidence_ids"]) for row in expert_rows)
        max_expert_range = max(disagreement.values(), default=0.0)
        max_market_gap = max(market_gaps, default=0.0)
        prompt_verified_count = sum(bool(row["prompt_verified_at_request"]) for row in expert_rows)
        legacy_unhashed_count = len(expert_rows) - prompt_verified_count
        prompt_version_verified_count = sum(
            bool(row["prompt_version_verified_at_request"]) for row in expert_rows
        )
        legacy_unversioned_count = len(expert_rows) - prompt_version_verified_count
        valid_forward_forecast = (
            cutoff_safe
            and deadline_semantics_valid
            and legacy_unhashed_count == 0
            and legacy_unversioned_count == 0
        )
        reports.append(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "slate_id": slate_id,
                "horizon": slate["horizon"],
                "probability_contract": probability_contract,
                "winner": ranked_outcomes[0],
                "ranked_outcomes": ranked_outcomes,
                "none_of_listed_actions_probability": pooled["no_major_action"],
                "candidate_universe_exhaustive": False,
                "experts": sorted(unique_experts),
                "expert_audit": {
                    "identity_drift_count": identity_drift_count,
                    "invalid_evidence_citations": invalid_evidence_citations,
                    "experts_with_all_citations_valid": sum(
                        not row["invalid_evidence_ids"] for row in expert_rows
                    ),
                    "max_expert_probability_range": max_expert_range,
                },
                "input_audit": input_audit,
                "prompt_audit": {
                    "verified_at_request_count": prompt_verified_count,
                    "legacy_unhashed_count": legacy_unhashed_count,
                    "version_verified_at_request_count": prompt_version_verified_count,
                    "legacy_unversioned_count": legacy_unversioned_count,
                    "valid": legacy_unhashed_count == 0 and legacy_unversioned_count == 0,
                },
                "market_comparison": {
                    "comparable_contract": probability_contract
                    == "independent_occurrence_by_deadline",
                    "max_absolute_probability_gap": max_market_gap
                    if probability_contract == "independent_occurrence_by_deadline"
                    else None,
                    "interpretation": (
                        "unvalidated disagreement, not a trading edge"
                        if probability_contract == "independent_occurrence_by_deadline"
                        else "not comparable: ensemble predicts first action while market predicts "
                        "occurrence by deadline"
                    ),
                },
                "calibration_warning": (
                    "High expert disagreement or response-audit drift; collect outcomes before "
                    "trusting this ensemble."
                    if max_expert_range >= 0.25
                    or identity_drift_count
                    or invalid_evidence_citations
                    else "Forward outcomes are still required before this ensemble is trusted."
                ),
                "entropy": entropy,
                "valid_forward_forecast": valid_forward_forecast,
                "validated_edge": False,
                "paper_action": (
                    "observe_only" if valid_forward_forecast else "observe_invalid_audit_only"
                ),
                "actionable": False,
                "paper_trading_only": True,
                "order_placed": False,
            }
        )
    logger.info(
        "aggregated expert predictions slates=%d predictions=%d minimum_experts=%d",
        len(reports),
        len(predictions),
        minimum_experts,
    )
    return reports
