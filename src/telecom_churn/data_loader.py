"""Load and profile the IBM Telco Customer Churn data."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import load_config, project_path


def default_data_path() -> Path:
    return project_path(load_config()["paths"]["raw_data"])


def load_data(path: Path | str | None = None) -> pd.DataFrame:
    source = Path(path) if path else default_data_path()
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset bulunamadı: {source}. scripts/download_data.py çalıştırın."
        )
    return pd.read_csv(source)


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def profile_data(frame: pd.DataFrame) -> dict:
    return {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "duplicates": int(frame.duplicated().sum()),
        "missing": frame.isna().sum().astype(int).to_dict(),
        "unique": frame.nunique(dropna=False).astype(int).to_dict(),
        "memory_bytes": int(frame.memory_usage(deep=True).sum()),
        "churn_counts": frame["Churn"].value_counts(dropna=False).astype(int).to_dict(),
    }
