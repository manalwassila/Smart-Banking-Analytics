from __future__ import annotations

import tempfile
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sqlparse

from src.data_pipeline.audit_data import audit
from src.data_pipeline.build_data_dictionary import build_dictionary
from src.data_pipeline.import_to_postgres import TABLE_ORDER, schema_columns, schema_types, validate_files
from src.ml.train_model import (
    BASELINE_FEATURES,
    FORBIDDEN_FEATURES,
    build_models,
    calculate_metrics,
    chronological_split,
    load_modeling_data,
)
from notebooks.prepare_week3 import prepare


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def test_all_nine_csv_tables_match_reference_schema_and_relations() -> None:
    report = validate_files(RAW)
    assert list(report["tables"]) == TABLE_ORDER
    assert len(schema_columns()) == 9
    ddl = re.sub(r"--.*", "", (ROOT / "database" / "schema.sql").read_text(encoding="utf-8"))
    assert ddl.upper().count("PRIMARY KEY") == 9
    assert ddl.upper().count("FOREIGN KEY") == 8
    assert ddl.upper().count("CREATE INDEX IF NOT EXISTS") == 11
    assert schema_types()["repayments"]["is_late_payment"] == "BOOLEAN"
    statements = [sqlparse.format(item, strip_comments=True).strip()
                  for item in sqlparse.split(ddl) if sqlparse.format(item, strip_comments=True).strip()]
    assert sum(statement.upper().startswith("CREATE TABLE IF NOT EXISTS") for statement in statements) == 9
    assert not any(statement.upper().startswith(("DROP ", "TRUNCATE ", "DELETE ", "UPDATE ")) for statement in statements)
    assert sum(table["rows"] for table in report["tables"].values()) == 1_282_500
    assert all(table.get("orphan_client_rows", 0) == 0 for table in report["tables"].values())


def test_data_dictionary_covers_every_source_column() -> None:
    import csv

    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "data_dictionary.csv"
        count = build_dictionary(RAW, target)
        with target.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
    expected = sum(len(pd.read_csv(RAW / f"{table}.csv", nrows=0).columns) for table in TABLE_ORDER)
    assert count == expected == len(rows)
    assert all(row["description"] and row["type_sql"] != "Type non trouvé dans le schéma de référence" for row in rows)
    assert all(row["usage_baseline"] for row in rows)
    expense_ratio = next(row for row in rows if row["variable"] == "HOUSEHOLD_EXPENSE_RATIO")
    assert expense_ratio["usage_baseline"].startswith("Exclu du baseline")


def test_quality_audit_writes_reports_without_touching_source_data() -> None:
    with tempfile.TemporaryDirectory() as temp:
        report = audit(RAW, Path(temp))
        assert report["target"]["distribution"]["1"]["count"] == 9438
        assert report["financial_checks"]["monthly_income_nonpositive_rows"] == 3
        assert all(link["orphan_rows"] == 0 for link in report["relationships"])
        assert (Path(temp) / "data_audit.json").is_file()
        assert (Path(temp) / "target_distribution.png").is_file()


def test_household_expense_ratio_matches_total_commitments_over_household_income() -> None:
    profiles = pd.read_csv(RAW / "financial_profiles.csv")
    expected = (profiles["TOTAL_MONTHLY_COMMITMENTS_MAD"] /
                profiles["HOUSEHOLD_MONTHLY_INCOME_MAD"]).round(4)
    assert expected.equals(profiles["HOUSEHOLD_EXPENSE_RATIO"])
    assert np.array_equal(
        profiles["TOTAL_MONTHLY_COMMITMENTS_MAD"],
        profiles["MONTHLY_EXPENSES_MAD"] + profiles["OTHER_MONTHLY_PAYMENTS_MAD"],
    )
    assert "HOUSEHOLD_EXPENSE_RATIO" not in BASELINE_FEATURES

    with tempfile.TemporaryDirectory() as temp:
        report = audit(RAW, Path(temp))
    check = report["formula_checks"][
        "household_expense_ratio_vs_commitments_over_household_income"
    ]
    assert check["validated_as_formula"] is True
    assert check["within_1e-4"] == 50_000


def test_preparation_pipeline_runs_to_temporary_output() -> None:
    with tempfile.TemporaryDirectory() as temp:
        result = prepare(RAW, Path(temp))
        assert result["base_rows"] == 50_000
        assert result["feature_count"] == 22
        assert abs(result["target_rate"] - 0.18876) < 1e-9
        for filename in ["applications_financial_base.csv", "X_candidate.csv", "y_target.csv", "quality_summary.csv"]:
            assert (Path(temp) / filename).is_file()


def test_model_features_are_explicit_and_exclude_target_and_identifiers() -> None:
    X, y, dates = load_modeling_data(RAW)
    assert X.columns.tolist() == BASELINE_FEATURES
    assert not set(X.columns) & FORBIDDEN_FEATURES
    assert "INTEREST_RATE_ANNUAL_PCT" not in X
    assert "DEBT_TO_INCOME_RATIO" not in X
    assert len(X) == len(y) == len(dates) == 50_000


def test_chronological_split_is_disjoint_and_keeps_same_date_together() -> None:
    dates = pd.Series(pd.date_range("2024-01-01", periods=20).repeat(10))
    y = pd.Series(np.tile([0, 1], 100), name="TARGET")
    X = pd.DataFrame({"amount": np.arange(len(y)), "category": np.where(y == 1, "b", "a")})
    splits = chronological_split(X, y, dates)
    assert [len(splits[key]["y"]) for key in ("train", "validation", "test")] == [120, 40, 40]
    assert splits["train"]["dates"].max() < splits["validation"]["dates"].min()
    assert splits["validation"]["dates"].max() < splits["test"]["dates"].min()
    for split in splits.values():
        assert split["y"].nunique() == 2


def test_three_pipelines_fit_predict_and_reload() -> None:
    rng = np.random.default_rng(7)
    y = pd.Series(np.tile([0, 1], 80), name="TARGET")
    X = pd.DataFrame({
        "amount": rng.normal(size=len(y)),
        "income": rng.lognormal(mean=8, sigma=0.4, size=len(y)),
        "type": np.where(np.arange(len(y)) % 3, "personnel", "auto"),
    })
    models = build_models(X.iloc[:120], y.iloc[:120], random_state=17)
    assert set(models) == {"logistic_regression", "random_forest", "xgboost"}
    with tempfile.TemporaryDirectory() as temp:
        for name, model in models.items():
            model.fit(X.iloc[:120], y.iloc[:120])
            probabilities = model.predict_proba(X.iloc[120:])[:, 1]
            assert probabilities.shape == (40,)
            assert np.isfinite(probabilities).all()
            assert ((probabilities >= 0) & (probabilities <= 1)).all()
            path = Path(temp) / f"{name}.joblib"
            joblib.dump(model, path)
            reloaded = joblib.load(path)
            np.testing.assert_allclose(probabilities, reloaded.predict_proba(X.iloc[120:])[:, 1])


def test_metrics_are_consistent_with_confusion_matrix() -> None:
    y = pd.Series([0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.7, 0.4, 0.8, 0.9])
    metrics = calculate_metrics(y, scores, threshold=0.5)
    assert metrics["confusion_matrix_labels_0_1"] == [[1, 1], [1, 2]]
    assert metrics["accuracy"] == 0.6
    assert abs(metrics["recall_default"] - 2 / 3) < 1e-9
    assert metrics["true_negatives"] + metrics["false_positives"] == 2
    assert metrics["false_negatives"] + metrics["true_positives"] == 3
