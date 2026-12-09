"""Prepare the synthetic Smart Banking tables without deleting outliers.

Run from any working directory with ``python notebooks/prepare_week3.py``.
Alternative input/output directories make the pipeline safe to verify in a temp
folder without overwriting the existing data/processed artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "clients", "financial_profiles", "credit_applications", "credit_history",
    "repayments", "bureau_monthly", "assets", "insurance", "decision_scenarios",
]
SINGLE_CLIENT_TABLES = [
    "clients", "financial_profiles", "credit_applications", "assets", "insurance", "decision_scenarios",
]


def prepare(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    tables: dict[str, pd.DataFrame] = {}
    for name in FILES:
        path = raw_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Fichier introuvable : {path}")
        frame = pd.read_csv(path, low_memory=False)
        duplicate_count = int(frame.duplicated().sum())
        if duplicate_count:
            frame = frame.drop_duplicates().copy()
        if "SK_ID_CURR" not in frame.columns:
            raise ValueError(f"SK_ID_CURR absent de {name}.csv")
        tables[name] = frame
        print(f"{name}: {len(frame):,} lignes; doublons exacts retirés: {duplicate_count}")

    for name in SINGLE_CLIENT_TABLES:
        frame = tables[name]
        if frame["SK_ID_CURR"].isna().any() or frame["SK_ID_CURR"].duplicated().any():
            raise ValueError(f"Clé client absente ou non unique dans {name}")

    client_ids = set(tables["clients"]["SK_ID_CURR"])
    foreign_keys = []
    for name in FILES:
        if name == "clients":
            continue
        orphan_count = int((~tables[name]["SK_ID_CURR"].isin(client_ids)).sum())
        foreign_keys.append({"table": name, "orphan_client_rows": orphan_count})
        print(f"{name}: références client sans parent = {orphan_count}")
        if orphan_count:
            raise ValueError(f"{orphan_count} références sans client dans {name}")

    date_columns = {
        "credit_applications": ["APPLICATION_DATE"],
        "credit_history": ["CREDIT_START_DATE"],
        "repayments": ["DUE_DATE", "PAYMENT_DATE"],
        "bureau_monthly": ["MONTH_DATE"],
    }
    invalid_dates = []
    for name, columns in date_columns.items():
        for column in columns:
            if column not in tables[name].columns:
                raise ValueError(f"{column} absent de {name}")
            original_non_null = int(tables[name][column].notna().sum())
            tables[name][column] = pd.to_datetime(tables[name][column], errors="coerce")
            invalid = original_non_null - int(tables[name][column].notna().sum())
            invalid_dates.append({"table": name, "column": column, "invalid_non_null_dates": invalid})
            if invalid:
                raise ValueError(f"{invalid} dates invalides dans {name}.{column}")

    applications = tables["credit_applications"]
    if "TARGET" not in applications:
        raise ValueError("TARGET absent de credit_applications")
    target = pd.to_numeric(applications["TARGET"], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("TARGET doit être binaire et sans valeur manquante")
    base = applications.merge(
        tables["financial_profiles"], on="SK_ID_CURR", how="left", validate="one_to_one",
    )
    if base["MONTHLY_INCOME_MAD"].isna().any():
        raise ValueError("Des demandes n'ont pas de profil financier correspondant")
    excluded = {"SK_ID_CURR", "APPLICATION_DATE", "TARGET", "TARGET_LABEL"}
    feature_cols = [column for column in base.columns if column not in excluded]
    X = base[feature_cols].copy()
    y = target.astype("int8").rename("TARGET")

    # No repayment, bureau or credit-history records are joined here: their
    # event-time filtering must be implemented before they are considered.
    output_dir.mkdir(parents=True, exist_ok=True)
    base.to_csv(output_dir / "applications_financial_base.csv", index=False)
    X.to_csv(output_dir / "X_candidate.csv", index=False)
    y.to_frame().to_csv(output_dir / "y_target.csv", index=False)
    quality = pd.DataFrame([
        {"table": name, "rows": len(frame), "columns": len(frame.columns),
         "missing_cells": int(frame.isna().sum().sum()),
         "exact_duplicate_rows_after_dedup": int(frame.duplicated().sum())}
        for name, frame in tables.items()
    ])
    quality.to_csv(output_dir / "quality_summary.csv", index=False)
    return {
        "base_rows": int(base.shape[0]), "base_columns": int(base.shape[1]),
        "feature_count": len(feature_cols), "target_rate": float(y.mean()),
        "foreign_key_checks": foreign_keys, "date_checks": invalid_dates,
        "missing_cells_by_table": {name: int(frame.isna().sum().sum()) for name, frame in tables.items()},
        "output_dir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    result = prepare(args.raw_dir, args.output_dir)
    print(f"\nExports créés dans {args.output_dir}")
    print(f"Base candidate: {result['base_rows']:,} × {result['base_columns']} | "
          f"X: {result['base_rows']:,} × {result['feature_count']} | "
          f"TARGET=1: {result['target_rate']:.2%}")


if __name__ == "__main__":
    main()
