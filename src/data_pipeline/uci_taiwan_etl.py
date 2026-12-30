"""Read-only source ETL for UCI Default of Credit Card Clients.

Outputs are derived files under data/processed/uci_taiwan; source workbook is
never edited.  The ETL preserves identical predictor profiles as separate rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/external/uci_default_credit_card/default of credit card clients.xls"
OUT = ROOT / "data/processed/uci_taiwan"
CAT = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY = [f"PAY_AMT{i}" for i in range(1, 7)]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
RAW = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *STATUS, *BILL, *PAY]
TARGET_SOURCE = "default payment next month"


def read_source(path: Path = SOURCE) -> pd.DataFrame:
    df = pd.read_excel(path, header=1, engine="xlrd").rename(columns={TARGET_SOURCE: "TARGET"})
    expected = {"ID", "TARGET", *RAW}
    if set(df.columns) != expected:
        raise ValueError(f"UCI columns mismatch: missing={sorted(expected-set(df.columns))}; extra={sorted(set(df.columns)-expected)}")
    validate_source(df)
    return df


def validate_source(df: pd.DataFrame) -> dict[str, Any]:
    expected = {"ID", "TARGET", *RAW}
    if set(df.columns) != expected:
        raise ValueError("Unexpected UCI source schema")
    if len(df) != 30_000:
        raise ValueError(f"Expected 30000 observations, got {len(df)}")
    if df.isna().any().any():
        raise ValueError("Missing source cells require review; no automatic row deletion")
    if not df.ID.is_unique:
        raise ValueError("UCI ID must be unique")
    if set(df.TARGET.unique()) != {0, 1}:
        raise ValueError("TARGET must contain exactly binary values 0 and 1")
    if df.drop(columns="ID").duplicated().sum() != 35:
        raise ValueError("Unexpected duplicate-profile count; review source version")
    return {"rows": len(df), "columns": len(df.columns), "id_unique": True,
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_profiles_excluding_id": int(df.drop(columns="ID").duplicated().sum()),
            "target_counts": {str(k): int(v) for k, v in df.TARGET.value_counts().sort_index().items()}}


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    den = pd.to_numeric(b, errors="coerce").astype(float).where(lambda x: x.abs() > 1.0)
    out = pd.to_numeric(a, errors="coerce").astype(float) / den
    return out.replace([np.inf, -np.inf], np.nan)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the 67 model inputs in the artifact's fitted column order."""
    x = df[RAW].copy()
    bills, pays, limit = x[BILL], x[PAY], x["LIMIT_BAL"]
    for c in BILL:
        x[c.lower()+"_to_limit"] = safe_div(x[c], limit)
    x["bill_mean_to_limit"] = safe_div(bills.mean(axis=1), limit)
    x["bill_max_to_limit"] = safe_div(bills.max(axis=1), limit)
    x["bill_std_to_limit"] = safe_div(bills.std(axis=1), limit)
    for i, c in enumerate(PAY):
        x[c.lower()+"_to_limit"] = safe_div(x[c], limit)
        x[c.lower()+"_to_same_index_bill"] = safe_div(x[c], x[f"BILL_AMT{i+1}"])
    x["payment_sum_to_limit"] = safe_div(pays.sum(axis=1), limit)
    x["payment_mean_to_limit"] = safe_div(pays.mean(axis=1), limit)
    x["payment_sum_to_bill_sum"] = safe_div(pays.sum(axis=1), bills.sum(axis=1))
    st = x[STATUS]
    x["positive_delay_month_count"] = (st > 0).sum(axis=1)
    x["max_positive_delay_months"] = st.clip(lower=0).max(axis=1)
    x["latest_positive_delay_months"] = x.PAY_0.clip(lower=0)
    x["latest_minus_oldest_status"] = x.PAY_0 - x.PAY_6
    x["any_delay_indicator"] = (st > 0).any(axis=1).astype("int8")
    for i in range(1, 6):
        x[f"bill_change_{i}_{i+1}"] = x[f"BILL_AMT{i}"] - x[f"BILL_AMT{i+1}"]
        x[f"bill_change_ratio_{i}_{i+1}"] = safe_div(x[f"bill_change_{i}_{i+1}"], x[f"BILL_AMT{i+1}"])
    for i in range(1, 6):
        x[f"payment_change_{i}_{i+1}"] = x[f"PAY_AMT{i}"] - x[f"PAY_AMT{i+1}"]
    return x


def artifact_feature_order() -> list[str]:
    """Read expected input order from the serialized pipeline, not a duplicate list."""
    import joblib
    model = joblib.load(ROOT / "models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib")
    return list(model.feature_names_in_)


def run(output_dir: Path = OUT) -> dict[str, Any]:
    df = read_source()
    features = engineer(df)
    ordered = artifact_feature_order()
    if len(ordered) != 67 or list(features.columns) != ordered:
        raise ValueError("Engineered feature order does not exactly match RF-B artifact")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    feature_path = output_dir / "uci_taiwan_features.csv"
    target_path = output_dir / "uci_taiwan_target.csv"
    profile_path = output_dir / "uci_taiwan_clients.csv"
    month_path = output_dir / "uci_taiwan_monthly_history.csv"
    features.assign(ID=df.ID).to_csv(feature_path, index=False)
    df[["ID", "TARGET"]].to_csv(target_path, index=False)
    df[["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]].to_csv(profile_path, index=False)
    month_rows = []
    # UCI chronology: April..September 2005 maps to suffixes 6..1.
    for month, suffix in enumerate(range(6, 0, -1), start=4):
        for _, row in df.iterrows():
            month_rows.append((int(row.ID), month, f"2005-{month:02d}", int(row[f"PAY_{suffix}" if suffix != 1 else "PAY_0"]), int(row[f"BILL_AMT{suffix}" ]), int(row[f"PAY_AMT{suffix}"])))
    pd.DataFrame(month_rows, columns=["ID", "month_index", "period_label", "payment_status", "bill_amount", "payment_amount"]).to_csv(month_path, index=False)
    report = validate_source(df)
    report.update({"source": str(SOURCE.relative_to(ROOT)), "source_sha256": source_hash,
                   "feature_count": len(ordered), "features": ordered,
                   "derived_rows": {p.name: sum(1 for _ in p.open(encoding="utf-8"))-1 for p in [feature_path,target_path,profile_path,month_path]},
                   "transformations": "row-local deterministic ratios/trends; no TARGET inputs; source workbook untouched"})
    (output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
