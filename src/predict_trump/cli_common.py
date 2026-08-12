from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_registry_path() -> Path:
    return project_root() / "config" / "sources.toml"


def default_constitution_path() -> Path:
    return project_root() / "config" / "evaluation.toml"


def add_leaf_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", dest="output_json", action="store_true", default=argparse.SUPPRESS
    )
    parser.add_argument("--workspace", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS)


def workspace(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "workspace", Path.cwd())).resolve()


def registry_path(args: argparse.Namespace) -> Path:
    value = getattr(args, "config", None)
    return Path(value).resolve() if value else default_registry_path()


def load_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def load_json_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TypeError(f"{path} must contain a JSON array of objects")
    return value
