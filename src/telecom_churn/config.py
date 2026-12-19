"""Configuration and logging helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    """Load the central YAML configuration."""
    config_path = path or ROOT / "configs" / "config.yaml"
    with config_path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def project_path(value: str | Path) -> Path:
    """Resolve a project-relative path without machine-specific constants."""
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

