"""Offline contract tests for the Power BI integration assets."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_bi_views_cover_required_subjects_and_keep_sources_immutable():
    sql = (ROOT / "dashboard/sql/bi_analytics.sql").read_text(encoding="utf-8").lower()
    for view in (
        "dim_client", "fact_credit_application", "fact_credit_prediction",
        "fact_model_metrics", "fact_repayment", "fact_credit_history",
        "fact_bureau_monthly", "fact_prediction_explanation",
        "v_portfolio_overview", "v_repayment_monthly",
    ):
        assert f"view bi.{view}" in sql
    assert "drop table" not in sql
    assert "truncate" not in sql
    assert "delete from" not in sql


def test_week5_validation_comparison_has_real_three_model_baseline_and_optimized_rows():
    frame = pd.read_csv(ROOT / "reports/week5/before_after_validation.csv")
    assert set(frame["model"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert set(frame["version"]) == {"baseline_week4", "optimized_week5"}
    assert len(frame) == 6
    assert frame["recall_default"].between(0, 1).all()
    assert frame["roc_auc"].between(0, 1).all()


def test_bi_docs_state_prediction_coverage_and_shap_scope():
    model = (ROOT / "dashboard/model/semantic_model.md").read_text(encoding="utf-8").lower()
    assert "15 492" in model and "50 000" in model
    assert "60 lignes" in model
    dax = (ROOT / "dashboard/dax/measures.dax").read_text(encoding="utf-8").lower()
    assert "distinctcount" in dax
    assert "divide(" in dax

