"""Leakage-safe cleaning, splitting and preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COLUMN = "customerID"


@dataclass(frozen=True)
class DataSplits:
    x_train: pd.DataFrame
    x_validation: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned[TARGET] = cleaned[TARGET].map({"No": 0, "Yes": 1})
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return cleaned


def split_data(frame: pd.DataFrame, random_state: int = 42) -> DataSplits:
    cleaned = clean_data(frame)
    x = cleaned.drop(columns=[TARGET])
    y = cleaned[TARGET].astype(int)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, stratify=y, random_state=random_state
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return DataSplits(x_train, x_validation, x_test, y_train, y_validation, y_test)


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    values = frame.drop(columns=[ID_COLUMN], errors="ignore")
    numeric = values.select_dtypes(include=np.number).columns.tolist()
    categorical = values.select_dtypes(exclude=np.number).columns.tolist()
    return numeric, categorical


def build_preprocessor(frame: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    numeric, categorical = feature_columns(frame)
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
