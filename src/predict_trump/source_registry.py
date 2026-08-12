from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import OperatorError, canonical_sha256

logger = logging.getLogger(__name__)
ADMISSION_STATES = {"admitted", "context_only", "discovery_only", "blocked"}
TRAINABLE_ROLES = {"trainable_context", "action_evidence", "target", "outcome"}


@dataclass(frozen=True)
class SourcePolicy:
    source_id: str
    display_name: str
    canonical_domain: str
    adapter: str
    admission_state: str
    expected_range: str
    access_method: str
    terms_url: str
    license_label: str
    allowed_roles: tuple[str, ...]
    canonical_priority: int
    required_timestamps: tuple[str, ...]
    correction_policy: str
    rate_limit: str
    overlap_group: str
    notes: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SourcePolicy:
        required = {
            "source_id",
            "display_name",
            "canonical_domain",
            "adapter",
            "admission_state",
            "expected_range",
            "access_method",
            "terms_url",
            "license_label",
            "allowed_roles",
            "canonical_priority",
            "required_timestamps",
            "correction_policy",
            "rate_limit",
            "overlap_group",
            "notes",
        }
        missing = sorted(required - value.keys())
        if missing:
            raise ValueError(f"source policy missing fields: {', '.join(missing)}")
        state = str(value["admission_state"])
        if state not in ADMISSION_STATES:
            raise ValueError(f"unknown admission state {state}")
        if not isinstance(value["allowed_roles"], list) or not isinstance(
            value["required_timestamps"], list
        ):
            raise TypeError("allowed_roles and required_timestamps must be TOML arrays")
        roles = tuple(str(item) for item in value["allowed_roles"])
        timestamps = tuple(str(item) for item in value["required_timestamps"])
        if not roles:
            raise ValueError(f"{value['source_id']} must declare allowed_roles")
        if not timestamps:
            raise ValueError(f"{value['source_id']} must declare required_timestamps")
        if not str(value["terms_url"]).startswith("https://"):
            raise ValueError(f"{value['source_id']} must declare an HTTPS terms URL")
        return cls(
            source_id=str(value["source_id"]),
            display_name=str(value["display_name"]),
            canonical_domain=str(value["canonical_domain"]),
            adapter=str(value["adapter"]),
            admission_state=state,
            expected_range=str(value["expected_range"]),
            access_method=str(value["access_method"]),
            terms_url=str(value["terms_url"]),
            license_label=str(value["license_label"]),
            allowed_roles=roles,
            canonical_priority=int(value["canonical_priority"]),
            required_timestamps=timestamps,
            correction_policy=str(value["correction_policy"]),
            rate_limit=str(value["rate_limit"]),
            overlap_group=str(value["overlap_group"]),
            notes=str(value["notes"]),
        )

    def require_role(self, role: str, *, includes_text: bool) -> None:
        if self.admission_state == "blocked":
            raise OperatorError(
                error_code="SOURCE_BLOCKED",
                problem=f"source {self.source_id} is blocked",
                cause=f"registry admission state is {self.admission_state}",
                fix="use an admitted source or record a reviewed policy update",
                exit_code=3,
                retryable=False,
                next_command="predict-trump sources list",
            )
        if role not in self.allowed_roles:
            raise OperatorError(
                error_code="SOURCE_BLOCKED",
                problem=f"source {self.source_id} cannot be used as {role}",
                cause=f"allowed roles are {', '.join(self.allowed_roles)}",
                fix="select an allowed role or update the reviewed source policy",
                exit_code=3,
                retryable=False,
            )
        if includes_text and self.admission_state == "discovery_only":
            raise OperatorError(
                error_code="SOURCE_BLOCKED",
                problem=f"source {self.source_id} text is discovery-only",
                cause="discovery sources may persist link metadata but not normalized text",
                fix="collect metadata only or use an admitted source",
                exit_code=3,
                retryable=False,
            )
        if (
            includes_text
            and role in TRAINABLE_ROLES
            and self.admission_state
            not in {
                "admitted",
                "context_only",
            }
        ):
            raise OperatorError(
                error_code="SOURCE_BLOCKED",
                problem=f"source {self.source_id} is not admitted for text",
                cause=f"registry admission state is {self.admission_state}",
                fix="complete the source admission review first",
                exit_code=3,
                retryable=False,
            )


@dataclass(frozen=True)
class SourceRegistry:
    version: str
    sources: dict[str, SourcePolicy]
    registry_hash: str
    path: Path

    @classmethod
    def load(cls, path: Path) -> SourceRegistry:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
        version = str(payload.get("version") or "")
        rows = payload.get("sources")
        defaults = payload.get("defaults") or {}
        if version != "1" or not isinstance(rows, list):
            raise ValueError("source registry must have version 1 and [[sources]] rows")
        if not isinstance(defaults, dict):
            raise TypeError("source registry defaults must be a table")
        sources: dict[str, SourcePolicy] = {}
        for raw in rows:
            if not isinstance(raw, dict):
                raise TypeError("each source registry row must be a table")
            policy = SourcePolicy.from_dict({**defaults, **raw})
            if policy.source_id in sources:
                raise ValueError(f"duplicate source_id {policy.source_id}")
            sources[policy.source_id] = policy
        if not sources:
            raise ValueError("source registry cannot be empty")
        registry_hash = canonical_sha256(
            {
                "version": version,
                "defaults": defaults,
                "sources": [{**defaults, **raw} for raw in rows],
            }
        )
        logger.info(
            "source_registry_loaded source_count=%d registry_hash=%s path=%s",
            len(sources),
            registry_hash,
            path,
        )
        return cls(version=version, sources=sources, registry_hash=registry_hash, path=path)

    def require(self, source_id: str) -> SourcePolicy:
        try:
            return self.sources[source_id]
        except KeyError as error:
            raise OperatorError(
                error_code="SOURCE_BLOCKED",
                problem=f"source {source_id} is missing from the registry",
                cause="sources must be declared before collection",
                fix="add a reviewed registry row or choose a listed source",
                exit_code=3,
                retryable=False,
            ) from error

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "source_id": policy.source_id,
                "display_name": policy.display_name,
                "admission_state": policy.admission_state,
                "allowed_roles": list(policy.allowed_roles),
                "coverage_range": policy.expected_range,
                "adapter": policy.adapter,
                "registry_hash": self.registry_hash,
            }
            for policy in sorted(self.sources.values(), key=lambda item: item.source_id)
        ]
