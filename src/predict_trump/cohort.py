from __future__ import annotations

import json
import logging
import re
import string
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from .action_forecasting import ACTION_ONTOLOGY_VERSION, classify_action_question
from .atomic_io import atomic_write_json, single_writer_lock, write_immutable_json
from .contracts import (
    OperatorError,
    UnknownSchemaVersionError,
    canonical_sha256,
    terminal_receipt,
)
from .evidence import parse_instant

logger = logging.getLogger(__name__)
ACTIVE_MARKETS_ENDPOINT = "https://gamma-api.polymarket.com/markets"
AUTHORITATIVE_OUTCOME_HOSTS = {
    "federalregister.gov",
    "www.federalregister.gov",
    "govinfo.gov",
    "www.govinfo.gov",
}
_NON_WORD = re.compile(r"[^a-z0-9]+")


def load_constitution(path: Path) -> dict[str, Any]:
    value = tomllib.loads(path.read_text(encoding="utf-8"))
    if value.get("version") != "trump-longitudinal-evaluation-v1":
        raise ValueError("unknown evaluation constitution version")
    value["constitution_hash"] = canonical_sha256(value)
    return value


def _list_value(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _normalized_proposition(question: str) -> str:
    return _NON_WORD.sub(" ", question.casefold()).strip()


def normalize_target(
    market: dict[str, Any],
    *,
    first_observed_at: str,
    ontology_version: str = ACTION_ONTOLOGY_VERSION,
) -> dict[str, Any] | None:
    question = str(market.get("question") or "").strip()
    action = classify_action_question(question)
    if action is None or not action.get("is_major_action"):
        return None
    if bool(market.get("closed")) or not bool(market.get("active", True)):
        return None
    outcomes = [str(item).casefold() for item in _list_value(market.get("outcomes"))]
    if outcomes != ["yes", "no"]:
        return None
    condition_id = str(market.get("conditionId") or market.get("condition_id") or "").strip()
    market_id = str(market.get("id") or market.get("market_id") or "").strip()
    deadline = str(market.get("endDate") or market.get("deadline_at") or "").strip()
    rules = str(market.get("description") or market.get("resolution_rules") or "").strip()
    if not condition_id or not market_id or not deadline or not rules:
        return None
    observed = parse_instant(first_observed_at, field_name="first_observed_at")
    deadline_at = parse_instant(deadline, field_name="deadline_at")
    if deadline_at <= observed or deadline_at > observed + timedelta(days=30):
        return None
    normalized = _normalized_proposition(question)
    logical_id = canonical_sha256(
        {"proposition": normalized, "deadline_at": deadline_at.isoformat()}
    )
    cluster_seed = str(
        market.get("event_id")
        or market.get("eventId")
        or market.get("negRiskMarketID")
        or logical_id
    )
    target_version_id = canonical_sha256(
        {
            "condition_id": condition_id,
            "logical_proposition_id": logical_id,
            "rules": rules,
            "deadline_at": deadline_at.isoformat(),
        }
    )
    classification_receipt_hash = canonical_sha256(
        {
            "question": question,
            "ontology_version": ontology_version,
            "classification": action,
        }
    )
    return {
        "target_schema_version": "target-v1",
        "target_version_id": target_version_id,
        "condition_id": condition_id,
        "market_id": market_id,
        "logical_proposition_id": logical_id,
        "evaluation_cluster_id": canonical_sha256({"cluster": cluster_seed}),
        "question": question,
        "normalized_proposition": normalized,
        "resolution_rules": rules,
        "decision_boundary": deadline_at.isoformat().replace("+00:00", "Z"),
        "forecast_cutoff": observed.isoformat().replace("+00:00", "Z"),
        "first_observed_at": observed.isoformat().replace("+00:00", "Z"),
        "ontology_version": ontology_version,
        "classification": action,
        "classification_receipt_hash": classification_receipt_hash,
        "status": "eligible_shadow_target",
    }


PageFetcher = Callable[[int, int], list[dict[str, Any]]]


def enumerate_active_targets(
    fetch_page: PageFetcher,
    *,
    first_observed_at: str,
    page_size: int = 100,
    max_pages: int = 10_000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if page_size <= 0 or max_pages <= 0:
        raise ValueError("page_size and max_pages must be positive")
    offset = 0
    raw: dict[str, dict[str, Any]] = {}
    cursor_chain: list[dict[str, int]] = []
    while True:
        if len(cursor_chain) >= max_pages:
            raise ValueError(f"active-market pagination exceeded {max_pages} pages")
        page = fetch_page(offset, page_size)
        if not isinstance(page, list):
            raise TypeError("active-market page must be a list")
        cursor_chain.append({"offset": offset, "count": len(page)})
        before_count = len(raw)
        for market in page:
            if not isinstance(market, dict):
                continue
            condition_id = str(
                market.get("conditionId") or market.get("condition_id") or ""
            ).strip()
            if condition_id:
                prior = raw.get(condition_id)
                if prior is not None and canonical_sha256(prior) != canonical_sha256(market):
                    raise ValueError(
                        f"active-market pages conflict for condition_id {condition_id}"
                    )
                raw[condition_id] = market
        if len(page) < page_size:
            break
        if len(raw) == before_count:
            raise ValueError("active-market pagination made no progress")
        offset += page_size
    targets = [
        target
        for market in raw.values()
        if (target := normalize_target(market, first_observed_at=first_observed_at)) is not None
    ]
    targets.sort(key=lambda row: (row["condition_id"], row["target_version_id"]))
    receipt = {
        "target_endpoint": ACTIVE_MARKETS_ENDPOINT,
        "sampling_frame": "exhaustive_active_market_endpoint",
        "ranked_search_used": False,
        "cursor_chain": cursor_chain,
        "raw_conditions": len(raw),
        "eligible_targets": len(targets),
        "target_manifest_hash": canonical_sha256(targets),
    }
    logger.info(
        "active_targets_enumerated raw_conditions=%d eligible_targets=%d manifest_hash=%s",
        len(raw),
        len(targets),
        receipt["target_manifest_hash"],
    )
    return targets, receipt


def fetch_active_market_page(offset: int, limit: int) -> list[dict[str, Any]]:
    response = httpx.get(
        ACTIVE_MARKETS_ENDPOINT,
        params={"active": "true", "closed": "false", "limit": limit, "offset": offset},
        timeout=60,
        headers={"User-Agent": "predict-trump-research/0.2"},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise TypeError("Polymarket active-market endpoint returned a non-list")
    return [item for item in payload if isinstance(item, dict)]


def authoritative_outcome(
    *,
    target: dict[str, Any],
    outcome_value: int,
    finalized_at: str,
    resolution_source_url: str,
    resolution_snapshot_sha256: str,
    observed_at: str,
) -> dict[str, Any]:
    if outcome_value not in {0, 1}:
        raise ValueError("outcome_value must be 0 or 1")
    finalized = parse_instant(finalized_at, field_name="finalized_at")
    observed = parse_instant(observed_at, field_name="outcome_observed_at")
    if observed < finalized:
        raise ValueError("outcome cannot be observed before authoritative finalization")
    _validate_resolution_provenance(resolution_source_url, resolution_snapshot_sha256)
    return {
        "outcome_schema_version": "target-outcome-v1",
        "target_version_id": target["target_version_id"],
        "condition_id": target["condition_id"],
        "logical_proposition_id": target["logical_proposition_id"],
        "evaluation_cluster_id": target["evaluation_cluster_id"],
        "outcome_value": outcome_value,
        "finalized_at": finalized.isoformat().replace("+00:00", "Z"),
        "resolution_source_url": resolution_source_url,
        "resolution_snapshot_sha256": resolution_snapshot_sha256,
        "outcome_observed_at": observed.isoformat().replace("+00:00", "Z"),
        "trainable_at_field": "finalized_at",
    }


def _validate_resolution_provenance(url: str, snapshot_hash: str) -> None:
    parsed = httpx.URL(url)
    if (
        parsed.scheme != "https"
        or parsed.userinfo
        or parsed.host not in AUTHORITATIVE_OUTCOME_HOSTS
    ):
        raise ValueError("authoritative outcome requires an HTTPS resolution source")
    if len(snapshot_hash) != 64 or any(
        character not in string.hexdigits for character in snapshot_hash
    ):
        raise ValueError("authoritative outcome requires a SHA-256 resolution snapshot")


def eligible_outcomes(
    outcomes: list[dict[str, Any]], *, forecast_cutoff: str
) -> list[dict[str, Any]]:
    cutoff = parse_instant(forecast_cutoff, field_name="forecast_cutoff")
    eligible = []
    for outcome in outcomes:
        required = {
            "outcome_schema_version",
            "target_version_id",
            "condition_id",
            "logical_proposition_id",
            "evaluation_cluster_id",
            "outcome_value",
            "finalized_at",
            "resolution_source_url",
            "resolution_snapshot_sha256",
            "outcome_observed_at",
        }
        missing = sorted(required - outcome.keys())
        if missing:
            raise ValueError(f"authoritative outcome missing fields: {', '.join(missing)}")
        if outcome["outcome_schema_version"] != "target-outcome-v1":
            raise UnknownSchemaVersionError("UNKNOWN_SCHEMA_VERSION for target outcome")
        if int(outcome["outcome_value"]) not in {0, 1}:
            raise ValueError("authoritative outcome value must be 0 or 1")
        snapshot_hash = str(outcome["resolution_snapshot_sha256"])
        _validate_resolution_provenance(str(outcome["resolution_source_url"]), snapshot_hash)
        finalized_at = outcome.get("finalized_at")
        finalized = parse_instant(str(finalized_at), field_name="finalized_at")
        observed = parse_instant(
            str(outcome["outcome_observed_at"]), field_name="outcome_observed_at"
        )
        if observed < finalized:
            raise ValueError("authoritative outcome cannot be observed before finalization")
        if finalized <= cutoff:
            eligible.append(outcome)
    return sorted(eligible, key=lambda row: (row["finalized_at"], row["condition_id"]))


def information_matched_price(
    snapshots: list[dict[str, Any]], *, condition_id: str, forecast_cutoff: str
) -> dict[str, Any] | None:
    cutoff = parse_instant(forecast_cutoff, field_name="forecast_cutoff")
    eligible = [
        row
        for row in snapshots
        if str(row.get("condition_id")) == condition_id
        and row.get("observed_at")
        and parse_instant(str(row["observed_at"]), field_name="observed_at") <= cutoff
        and isinstance(row.get("yes_probability"), (int, float))
        and 0 <= float(row["yes_probability"]) <= 1
    ]
    if not eligible:
        return None
    selected = max(
        eligible,
        key=lambda row: parse_instant(str(row["observed_at"]), field_name="observed_at"),
    )
    return {
        **selected,
        "comparator": "latest_valid_at_or_before_forecast_cutoff",
        "forecast_cutoff": forecast_cutoff,
    }


def _market_price_snapshot(
    markets: list[dict[str, Any]], *, observed_at: str
) -> tuple[list[dict[str, Any]], int]:
    snapshots: list[dict[str, Any]] = []
    missing = 0
    for market in markets:
        condition_id = str(market.get("conditionId") or market.get("condition_id") or "").strip()
        prices = _list_value(market.get("outcomePrices"))
        outcomes = [str(item).casefold() for item in _list_value(market.get("outcomes"))]
        try:
            yes_index = outcomes.index("yes")
            probability = float(prices[yes_index])
        except (ValueError, TypeError, IndexError):
            missing += 1
            continue
        if not condition_id or not 0 <= probability <= 1:
            missing += 1
            continue
        snapshots.append(
            {
                "market_price_schema_version": "information-matched-price-v1",
                "condition_id": condition_id,
                "observed_at": observed_at,
                "yes_probability": probability,
            }
        )
    return sorted(snapshots, key=lambda row: row["condition_id"]), missing


def timing_receipt(
    *,
    scheduled_cutoff: str,
    forecast_started_at: str,
    forecast_issued_at: str,
    market_snapshot_at: str,
    corpus_snapshot_at: str,
    persisted_snapshot_hash: str,
) -> dict[str, Any]:
    scheduled = parse_instant(scheduled_cutoff, field_name="scheduled_cutoff")
    started = parse_instant(forecast_started_at, field_name="forecast_started_at")
    issued = parse_instant(forecast_issued_at, field_name="forecast_issued_at")
    market = parse_instant(market_snapshot_at, field_name="market_snapshot_at")
    corpus = parse_instant(corpus_snapshot_at, field_name="corpus_snapshot_at")
    observation_delay = (issued - scheduled).total_seconds()
    snapshot_skew = max((issued - market).total_seconds(), (issued - corpus).total_seconds())
    missed_window = observation_delay > 900
    valid = (
        scheduled <= started <= issued
        and 0 <= observation_delay <= 900
        and market <= issued
        and corpus <= issued
        and snapshot_skew <= 60
        and bool(persisted_snapshot_hash)
    )
    return {
        "scheduled_cutoff": scheduled.isoformat().replace("+00:00", "Z"),
        "forecast_started_at": started.isoformat().replace("+00:00", "Z"),
        "forecast_issued_at": issued.isoformat().replace("+00:00", "Z"),
        "market_snapshot_at": market.isoformat().replace("+00:00", "Z"),
        "corpus_snapshot_at": corpus.isoformat().replace("+00:00", "Z"),
        "persisted_snapshot_hash": persisted_snapshot_hash,
        "observation_delay_seconds": observation_delay,
        "snapshot_to_issue_seconds": snapshot_skew,
        "valid_for_scoring": valid,
        "status": "valid" if valid else "missed" if missed_window else "audit_only",
        "reason_code": (
            None if valid else "MISSED_POLL_WINDOW" if missed_window else "FORECAST_TIMING_INVALID"
        ),
    }


class ShadowCohort:
    def __init__(self, workspace: Path) -> None:
        self.root = workspace / "artifacts" / "cohorts" / "shadow-v1"
        self.state_path = self.root / "state.json"

    def init(self, *, manifest: dict[str, Any], constitution: dict[str, Any]) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            raise OperatorError(
                error_code="COHORT_ALREADY_INITIALIZED",
                problem="shadow cohort state already exists",
                cause=f"state is already persisted at {self.state_path}",
                fix="inspect cohort status or choose a new workspace",
                exit_code=2,
                receipt_path=self.state_path,
            )
        opened = parse_instant(
            str(manifest.get("opened_at") or datetime.now(UTC).isoformat()),
            field_name="opened_at",
        )
        opened_at = opened.isoformat().replace("+00:00", "Z")
        closes_at = opened + timedelta(days=int(constitution["cohort_duration_days"]))
        scoring_at = closes_at + timedelta(days=int(constitution["score_delay_days"]))
        state = {
            "cohort_schema_version": "shadow-cohort-v1",
            "cohort_id": canonical_sha256(
                {"opened_at": opened_at, "constitution_hash": constitution["constitution_hash"]}
            ),
            "mode": "shadow",
            "scored": False,
            "opened_at": opened_at,
            "closes_at": closes_at.isoformat().replace("+00:00", "Z"),
            "fixed_scoring_at": scoring_at.isoformat().replace("+00:00", "Z"),
            "constitution_hash": constitution["constitution_hash"],
            "manifest_hash": canonical_sha256(manifest),
            "polls": {},
            "model_frozen": False,
            "status": "open_shadow",
        }
        write_immutable_json(self.state_path, state)
        logger.info(
            "shadow_cohort_initialized cohort_id=%s manifest_hash=%s path=%s",
            state["cohort_id"],
            state["manifest_hash"],
            self.state_path,
        )
        return state

    def _read(self) -> dict[str, Any]:
        if not self.state_path.exists():
            raise OperatorError(
                error_code="COHORT_NOT_INITIALIZED",
                problem="shadow cohort does not exist",
                cause=f"no state file exists at {self.state_path}",
                fix="run predict-trump cohort shadow init first",
                exit_code=2,
                next_command="predict-trump cohort shadow init",
            )
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def status(self) -> dict[str, Any]:
        state = self._read()
        return {**state, "state_path": str(self.state_path), "read_only": True}

    def _bind_target_corrections(
        self,
        state: dict[str, Any],
        targets: list[dict[str, Any]],
        *,
        observed_at: str,
    ) -> None:
        prior_by_condition: dict[str, dict[str, Any]] = {}
        prior_polls = sorted(
            state.get("polls", {}).values(),
            key=lambda row: str(row.get("scheduled_cutoff") or ""),
        )
        for prior_poll in prior_polls:
            path_value = prior_poll.get("target_manifest_path")
            if not path_value or not Path(str(path_value)).exists():
                continue
            manifest = json.loads(Path(str(path_value)).read_text(encoding="utf-8"))
            for prior in manifest.get("targets") or []:
                prior_by_condition[str(prior["condition_id"])] = prior
        for target in targets:
            prior = prior_by_condition.get(str(target["condition_id"]))
            if not prior:
                continue
            for field in (
                "classification",
                "classification_receipt_hash",
                "first_observed_at",
                "ontology_version",
            ):
                target[field] = prior[field]
            if prior.get("target_version_id") != target["target_version_id"]:
                target["supersedes_target_version_id"] = prior["target_version_id"]
                target["correction_detected_at"] = observed_at

    def poll(
        self,
        fixture: dict[str, Any] | None,
        *,
        scheduled_cutoff: str,
        fetch_page: PageFetcher = fetch_active_market_page,
    ) -> dict[str, Any]:
        cohort_id = str(self._read()["cohort_id"])
        with single_writer_lock(self.root / ".state.lock", cohort_id):
            return self._poll_unlocked(
                fixture,
                scheduled_cutoff=scheduled_cutoff,
                fetch_page=fetch_page,
            )

    def _poll_unlocked(
        self,
        fixture: dict[str, Any] | None,
        *,
        scheduled_cutoff: str,
        fetch_page: PageFetcher,
    ) -> dict[str, Any]:
        state = self._read()
        scheduled = parse_instant(scheduled_cutoff, field_name="scheduled_cutoff")
        closes_at = parse_instant(str(state["closes_at"]), field_name="closes_at")
        cadence_valid = scheduled.hour == 0 and scheduled.minute == 0 and scheduled.second == 0
        lifecycle_reason = (
            "COHORT_CLOSED"
            if scheduled >= closes_at
            else "POLL_CADENCE_INVALID"
            if not cadence_valid
            else None
        )
        idempotency_key = canonical_sha256(
            {"cohort_id": state["cohort_id"], "scheduled_cutoff": scheduled_cutoff}
        )
        existing = state["polls"].get(idempotency_key)
        if existing:
            logger.info(
                "shadow_poll_idempotent cohort_id=%s poll_id=%s target_count=%d",
                state["cohort_id"],
                idempotency_key,
                existing["target_count"],
            )
            return {**existing, "idempotent_replay": True}
        if fixture is not None:
            rows = fixture.get("markets") or []
            if not isinstance(rows, list):
                raise TypeError("cohort fixture markets must be a list")
            targets, discovery = enumerate_active_targets(
                lambda offset, limit: rows[offset : offset + limit],
                first_observed_at=scheduled_cutoff,
                page_size=max(1, min(100, len(rows) or 1)),
            )
            issued_at = str(fixture.get("forecast_issued_at") or scheduled_cutoff)
            started_at = str(fixture.get("forecast_started_at") or scheduled_cutoff)
            snapshot_at = str(fixture.get("snapshot_at") or scheduled_cutoff)
        else:
            started_at = datetime.now(UTC).isoformat()
            rows = []

            def capture_page(offset: int, limit: int) -> list[dict[str, Any]]:
                page = fetch_page(offset, limit)
                rows.extend(page)
                return page

            targets, discovery = enumerate_active_targets(
                capture_page,
                first_observed_at=scheduled_cutoff,
            )
            snapshot_at = datetime.now(UTC).isoformat()
            issued_at = datetime.now(UTC).isoformat()
        price_observed_after_cutoff = (
            parse_instant(snapshot_at, field_name="snapshot_at") > scheduled
        )
        self._bind_target_corrections(
            state,
            targets,
            observed_at=scheduled_cutoff,
        )
        discovery["target_manifest_hash"] = canonical_sha256(targets)
        snapshot_hash = canonical_sha256(rows)
        price_snapshots, _ = _market_price_snapshot(rows, observed_at=snapshot_at)
        eligible_condition_ids = {str(target["condition_id"]) for target in targets}
        price_by_condition = {
            str(price["condition_id"]): price
            for price in price_snapshots
            if str(price["condition_id"]) in eligible_condition_ids
        }
        price_snapshots = [price_by_condition[key] for key in sorted(price_by_condition)]
        missing_price_count = len(eligible_condition_ids - price_by_condition.keys())
        price_snapshot_hash = canonical_sha256(price_snapshots)
        timing = timing_receipt(
            scheduled_cutoff=scheduled_cutoff,
            forecast_started_at=started_at,
            forecast_issued_at=issued_at,
            market_snapshot_at=snapshot_at,
            corpus_snapshot_at=snapshot_at,
            persisted_snapshot_hash=snapshot_hash,
        )
        if lifecycle_reason:
            timing["valid_for_scoring"] = False
            timing["status"] = "audit_only"
            timing["reason_code"] = lifecycle_reason
        snapshot_path = self.root / "market-snapshots" / f"{idempotency_key}.json"
        target_path = self.root / "target-manifests" / f"{idempotency_key}.json"
        snapshot_file_hash = write_immutable_json(
            snapshot_path,
            {
                "market_snapshot_schema_version": "active-market-snapshot-v1",
                "poll_id": idempotency_key,
                "observed_at": snapshot_at,
                "market_snapshot_hash": snapshot_hash,
                "rows": rows,
            },
        )
        price_path = self.root / "price-snapshots" / f"{idempotency_key}.json"
        price_file_hash = write_immutable_json(
            price_path,
            {
                "price_snapshot_schema_version": "information-matched-price-snapshot-v1",
                "poll_id": idempotency_key,
                "observed_at": snapshot_at,
                "price_snapshot_hash": price_snapshot_hash,
                "price_count": len(price_snapshots),
                "missing_price_count": missing_price_count,
                "prices": price_snapshots,
            },
        )
        target_file_hash = write_immutable_json(
            target_path,
            {
                "target_manifest_schema_version": "shadow-target-manifest-v1",
                "poll_id": idempotency_key,
                "target_manifest_hash": discovery["target_manifest_hash"],
                "discovery_receipt": discovery,
                "targets": targets,
            },
        )
        poll = {
            "poll_id": idempotency_key,
            "cohort_id": state["cohort_id"],
            "scheduled_cutoff": scheduled_cutoff,
            "target_count": len(targets),
            "target_manifest_hash": discovery["target_manifest_hash"],
            "market_snapshot_hash": snapshot_hash,
            "market_snapshot_path": str(snapshot_path),
            "market_snapshot_file_sha256": snapshot_file_hash,
            "price_snapshot_hash": price_snapshot_hash,
            "price_snapshot_path": str(price_path),
            "price_snapshot_file_sha256": price_file_hash,
            "price_count": len(price_snapshots),
            "missing_price_count": missing_price_count,
            "target_manifest_path": str(target_path),
            "target_manifest_file_sha256": target_file_hash,
            "timing": timing,
            "scored": False,
            "prediction_type": "shadow_information_matched_market_probability",
            "information_matched_at_or_before_cutoff": not price_observed_after_cutoff,
            "status": "complete" if timing["valid_for_scoring"] else timing["status"],
        }
        if price_observed_after_cutoff:
            poll["prediction_type"] = "shadow_post_cutoff_market_snapshot_audit_only"
            poll["status"] = "audit_only"
            poll["timing"]["valid_for_scoring"] = False
            poll["timing"]["status"] = "audit_only"
            poll["timing"]["reason_code"] = "PRICE_SNAPSHOT_AFTER_CUTOFF"
        poll_path = self.root / "polls" / f"{idempotency_key}.json"
        write_immutable_json(poll_path, poll)
        state["polls"][idempotency_key] = poll
        if lifecycle_reason == "COHORT_CLOSED":
            state["status"] = "closed_shadow"
        atomic_write_json(self.state_path, state)
        logger.info(
            "shadow_poll_committed cohort_id=%s poll_id=%s target_count=%d snapshot_hash=%s path=%s",
            state["cohort_id"],
            idempotency_key,
            len(targets),
            snapshot_hash,
            poll_path,
        )
        return {**poll, "poll_path": str(poll_path), "idempotent_replay": False}

    def freeze_model(self, manifest: dict[str, Any]) -> dict[str, Any]:
        cohort_id = str(self._read()["cohort_id"])
        with single_writer_lock(self.root / ".state.lock", cohort_id):
            return self._freeze_model_unlocked(manifest)

    def _freeze_model_unlocked(self, manifest: dict[str, Any]) -> dict[str, Any]:
        state = self._read()
        required = {
            "model_code_hash",
            "training_data_hash",
            "source_set_hash",
            "feature_contract_hash",
            "hyperparameters_hash",
            "target_rules_hash",
        }
        missing = sorted(required - manifest.keys())
        if missing:
            raise OperatorError(
                error_code="MODEL_FREEZE_INCOMPLETE",
                problem="model freeze manifest is incomplete",
                cause=f"missing fields: {', '.join(missing)}",
                fix="supply every frozen model and data hash",
                exit_code=3,
            )
        freeze_path = self.root / "model-freeze.json"
        freeze_hash = write_immutable_json(freeze_path, manifest)
        state["model_frozen"] = True
        state["model_freeze_hash"] = freeze_hash
        atomic_write_json(self.state_path, state)
        return {"status": "frozen", "model_freeze_hash": freeze_hash, "path": str(freeze_path)}

    def record_outcomes(self, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
        cohort_id = str(self._read()["cohort_id"])
        with single_writer_lock(self.root / ".state.lock", cohort_id):
            return self._record_outcomes_unlocked(outcomes)

    def _record_outcomes_unlocked(self, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
        state = self._read()
        target_version_ids: set[str] = set()
        for poll in state.get("polls", {}).values():
            path_value = poll.get("target_manifest_path")
            if not path_value:
                continue
            target_manifest_path = Path(str(path_value))
            if not target_manifest_path.exists():
                raise OperatorError(
                    error_code="COHORT_ARTIFACT_MISSING",
                    problem="a persisted poll is missing its target manifest",
                    cause=f"target manifest does not exist at {target_manifest_path}",
                    fix="restore the immutable manifest before recording outcomes",
                    exit_code=5,
                    receipt_path=target_manifest_path,
                )
            manifest = json.loads(target_manifest_path.read_text(encoding="utf-8"))
            target_version_ids.update(
                str(target["target_version_id"]) for target in manifest.get("targets") or []
            )

        existing_by_target: dict[str, dict[str, Any]] = {}
        for outcome_path in sorted((self.root / "outcomes").glob("outcomes-*.json")):
            manifest = json.loads(outcome_path.read_text(encoding="utf-8"))
            for existing in manifest.get("outcomes") or []:
                target_version_id = str(existing["target_version_id"])
                prior = existing_by_target.get(target_version_id)
                if prior is not None and canonical_sha256(prior) != canonical_sha256(existing):
                    raise OperatorError(
                        error_code="OUTCOME_CONFLICT",
                        problem="stored authoritative outcomes conflict for one target version",
                        cause=f"multiple values exist for target version {target_version_id}",
                        fix="quarantine the conflicting manifests and repair provenance before continuing",
                        exit_code=5,
                        retryable=False,
                    )
                existing_by_target[target_version_id] = existing

        seen_in_request: dict[str, dict[str, Any]] = {}
        for outcome in outcomes:
            eligible_outcomes([outcome], forecast_cutoff=str(outcome["outcome_observed_at"]))
            target_version_id = str(outcome["target_version_id"])
            if target_version_id not in target_version_ids:
                raise OperatorError(
                    error_code="OUTCOME_TARGET_MISMATCH",
                    problem="authoritative outcome does not join to a shadow target version",
                    cause=f"unknown target version {target_version_id}",
                    fix="poll and persist the target version before recording its outcome",
                    exit_code=5,
                    retryable=False,
                )
            if target_version_id in seen_in_request:
                raise OperatorError(
                    error_code="OUTCOME_DUPLICATE",
                    problem="one outcome request contains a duplicate target version",
                    cause=f"target version {target_version_id} appears more than once",
                    fix="submit exactly one authoritative outcome per target version",
                    exit_code=5,
                    retryable=False,
                )
            prior = existing_by_target.get(target_version_id)
            if prior is not None and canonical_sha256(prior) != canonical_sha256(outcome):
                raise OperatorError(
                    error_code="OUTCOME_CONFLICT",
                    problem="authoritative outcome conflicts with a value already recorded",
                    cause=f"different values were supplied for target version {target_version_id}",
                    fix="submit the authoritative correction as explicit lineage, not an overwrite",
                    exit_code=5,
                    retryable=False,
                )
            seen_in_request[target_version_id] = outcome
        ordered = sorted(
            outcomes,
            key=lambda row: (str(row["condition_id"]), str(row["target_version_id"])),
        )
        artifact_hash = canonical_sha256(ordered)
        path = self.root / "outcomes" / f"outcomes-{artifact_hash[:20]}.json"
        file_hash = write_immutable_json(
            path,
            {
                "outcome_manifest_schema_version": "authoritative-outcomes-v1",
                "cohort_id": state["cohort_id"],
                "outcome_manifest_hash": artifact_hash,
                "outcomes": ordered,
            },
        )
        logger.info(
            "shadow_outcomes_committed cohort_id=%s outcome_count=%d manifest_hash=%s path=%s",
            state["cohort_id"],
            len(ordered),
            artifact_hash,
            path,
        )
        return {
            "cohort_id": state["cohort_id"],
            "outcome_count": len(ordered),
            "outcome_manifest_hash": artifact_hash,
            "outcome_path": str(path),
            "outcome_file_sha256": file_hash,
            "scored": False,
        }

    def scored_open(self) -> None:
        state = self._read()
        cause = (
            "model freeze is incomplete"
            if not state.get("model_frozen")
            else "this implementation is authorized for shadow enrollment only"
        )
        raise OperatorError(
            error_code="SCORED_COHORT_FORBIDDEN",
            problem="scored cohort enrollment is closed",
            cause=cause,
            fix="retain shadow mode until the project owner authorizes Release 2.5",
            exit_code=3,
            retryable=False,
        )


def fixture_status(path: Path) -> dict[str, Any]:
    status_path = path / "status.json" if path.is_dir() else path
    value = json.loads(status_path.read_text(encoding="utf-8"))
    details = {key: item for key, item in value.items() if key != "status"}
    return terminal_receipt(
        run_id=value.get("cohort_id"),
        status=str(value.get("status") or "fixture"),
        receipt_path=status_path,
        next_command="predict-trump corpus demo",
        details={**details, "read_only": True, "fixture": True},
    )
