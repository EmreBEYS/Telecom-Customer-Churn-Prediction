"""Consistent academic visualizations for exploratory analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .eda import categorical_tests

sns.set_theme(style="whitegrid", palette="colorblind")


def _save(fig: plt.Figure, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight")
    fig.savefig(target.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def generate_eda_figures(frame: pd.DataFrame, output: Path) -> list[Path]:
    """Generate the 20 requested training-only EDA figures."""
    specs = [
        ("01_churn_distribution", "Churn", "count"),
        ("02_tenure_histogram", "tenure", "hist"),
        ("03_monthly_charges", "MonthlyCharges", "hist"),
        ("04_total_charges", "TotalCharges", "hist"),
        ("05_contract_churn", "Contract", "rate"),
        ("06_internet_churn", "InternetService", "rate"),
        ("07_tech_support_churn", "TechSupport", "rate"),
        ("08_payment_method_churn", "PaymentMethod", "rate"),
        ("09_senior_churn", "SeniorCitizen", "rate"),
        ("10_gender_churn", "gender", "rate"),
        ("11_security_churn", "OnlineSecurity", "rate"),
        ("12_monthly_boxplot", "MonthlyCharges", "box"),
        ("13_tenure_boxplot", "tenure", "box"),
        ("14_numeric_correlation", "numeric", "corr"),
        ("15_tenure_monthly_scatter", "scatter", "scatter"),
        ("16_services_churn", "TotalServices", "rate"),
        ("17_paperless_churn", "PaperlessBilling", "rate"),
        ("18_missing_values", "missing", "missing"),
        ("19_categorical_effects", "effects", "effects"),
        ("20_tenure_groups_churn", "TenureGroup", "rate"),
    ]
    data = frame.copy()
    data["TenureGroup"] = pd.cut(data["tenure"], [-1, 12, 24, 36, 48, 60, float("inf")])
    service_cols = [
        c
        for c in [
            "PhoneService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        if c in data
    ]
    data["TotalServices"] = (data[service_cols] == "Yes").sum(axis=1)
    churn_numeric = data["Churn"].replace({"No": 0, "Yes": 1})
    paths = []
    for name, column, kind in specs:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        if kind == "hist":
            sns.histplot(data=data, x=column, hue="Churn", kde=True, ax=ax)
        elif kind == "box":
            sns.boxplot(data=data, x="Churn", y=column, ax=ax)
        elif kind == "corr":
            sns.heatmap(
                data.select_dtypes("number").corr(method="spearman"), annot=True, fmt=".2f", ax=ax
            )
        elif kind == "scatter":
            sns.scatterplot(
                data=data, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.5, ax=ax
            )
        elif kind == "missing":
            data.isna().sum().sort_values().plot.barh(ax=ax)
        elif kind == "effects":
            categorical_tests(data.assign(Churn=churn_numeric)).set_index("feature")[
                "cramers_v"
            ].plot.barh(ax=ax)
        elif kind == "rate":
            data.assign(_churn=churn_numeric).groupby(column, observed=False)[
                "_churn"
            ].mean().plot.bar(ax=ax)
            ax.yaxis.set_major_formatter(lambda value, _: f"%{value * 100:.0f}")
        else:
            sns.countplot(data=data, x=column, hue="Churn", ax=ax)
        ax.set_title(name.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=25)
        target = output / f"{name}.png"
        _save(fig, target)
        paths.append(target)
    return paths
