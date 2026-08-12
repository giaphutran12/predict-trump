from pathlib import Path

import pytest

from predict_trump.contracts import OperatorError
from predict_trump.source_registry import SourcePolicy, SourceRegistry

REGISTRY = Path("config/sources.toml")


def test_registry_contains_complete_reviewed_blueprint() -> None:
    registry = SourceRegistry.load(REGISTRY)

    assert len(registry.sources) == 42
    assert registry.sources["govinfo_cpd"].admission_state == "admitted"
    assert registry.sources["federal_register_presidential_documents"].canonical_priority == 5
    assert registry.sources["app_documents"].admission_state == "discovery_only"
    assert registry.sources["factbase"].admission_state == "blocked"


def test_registry_blocks_text_from_discovery_and_blocked_sources() -> None:
    registry = SourceRegistry.load(REGISTRY)

    with pytest.raises(OperatorError, match="discovery-only"):
        registry.sources["app_documents"].require_role("discovery_metadata", includes_text=True)
    with pytest.raises(OperatorError, match="blocked"):
        registry.sources["factbase"].require_role("discovery_metadata", includes_text=False)


def test_registry_allows_declared_context_only_role_and_rejects_missing_source() -> None:
    registry = SourceRegistry.load(REGISTRY)

    registry.sources["whitehouse_archive"].require_role("trainable_context", includes_text=True)
    with pytest.raises(OperatorError, match="missing from the registry"):
        registry.require("undeclared_source")


def test_registry_rejects_missing_policy_fields(tmp_path: Path) -> None:
    path = tmp_path / "sources.toml"
    path.write_text(
        'version = "1"\n[[sources]]\nsource_id = "broken"\ndisplay_name = "Broken"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing fields"):
        SourceRegistry.load(path)


def test_source_policy_rejects_strings_instead_of_role_arrays() -> None:
    registry = SourceRegistry.load(REGISTRY)
    value = registry.sources["govinfo_cpd"].__dict__.copy()
    value["allowed_roles"] = "trainable_context"

    with pytest.raises(TypeError, match="TOML arrays"):
        SourcePolicy.from_dict(value)
