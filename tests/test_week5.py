"""Focused contract tests for the week-5 model/service/offline persistence."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml.model_artifacts import ProbabilityCalibration
from src.ml.train_week5 import metric_record, temporal_cv_folds
from src.ml.prediction_service import CreditRiskService
from src.ml.store_week5_results import make_payload

ROOT = Path(__file__).resolve().parents[1]


def test_temporal_cv_folds_are_forward_and_disjoint():
    dates = pd.Series(pd.date_range("2024-01-01", periods=60, freq="D").repeat(2))
    folds = temporal_cv_folds(dates, n_splits=3)
    for train, valid in folds:
        assert max(train) < len(dates)
        assert len(set(train) & set(valid)) == 0
        assert dates.iloc[train].max() < dates.iloc[valid].min()


@pytest.mark.parametrize("method", ["none", "sigmoid", "isotonic"])
def test_calibration_returns_bounded_probabilities(method):
    p = np.linspace(.05, .95, 100)
    y = pd.Series((p > .55).astype(int))
    calibrator = ProbabilityCalibration.fit(method, p, y)
    out = calibrator.transform(p)
    assert np.isfinite(out).all()
    assert ((out >= 0) & (out <= 1)).all()


def test_metric_confusion_counts_and_f2_are_consistent():
    y = pd.Series([0, 0, 1, 1])
    metrics = metric_record(y, np.array([.1, .7, .4, .9]), .5)
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (1, 1, 1, 1)
    assert metrics["f2_default"] == pytest.approx(0.5)
    assert metrics["false_positive_rate"] == pytest.approx(.5)
    assert metrics["false_negative_rate"] == pytest.approx(.5)


def test_saved_final_pipeline_and_service_are_usable():
    model_path = ROOT / "models/week5/final_model.joblib"
    assert model_path.exists(), "Exécuter train_week5.py avant les tests d'intégration semaine 5"
    model = joblib.load(model_path)
    X = pd.read_csv(ROOT / "reports/week5/validation_predictions.csv").loc[:4, model.features]
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (5, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        model.predict_proba(X.assign(TARGET=0))
    service = CreditRiskService(model_path)
    response = service.predict(X.iloc[[0]].to_dict(orient="records")[0])
    assert 0 <= response["probability_default"] <= 1
    assert response["risk_level"] in {"faible", "intermédiaire", "élevé"}
    assert response["decision_support_only"] is True
    assert response["predicted_default"] == int(response["probability_default"] >= model.threshold)
    assert model.version.startswith("week5-1.0.0-")
    assert model.hyperparameters
    assert model.risk_level(.05) == "faible"
    assert model.risk_level(.20) == "intermédiaire"
    assert model.risk_level(.40) == "élevé"
    invalid = X.iloc[0].to_dict()
    invalid["AMOUNT_REQUESTED_MAD"] = -1
    with pytest.raises(ValueError, match="strictement positif"):
        service.predict(invalid)


def test_shap_service_returns_original_feature_names():
    model = joblib.load(ROOT / "models/week5/final_model.joblib")
    row = pd.read_csv(ROOT / "reports/week5/validation_predictions.csv").loc[:0, model.features]
    response = CreditRiskService().predict(row.iloc[0].to_dict(), explain=True)
    assert response["explanation"]
    assert {item["feature"] for item in response["explanation"]} == set(model.features)


def test_locked_split_and_calibration_are_validation_only():
    config = json.loads((ROOT / "reports/week5/week5_config.json").read_text(encoding="utf-8"))
    assert config["search"]["outer_split"] == "same week4 chronological 60/20/20"
    assert config["search"]["random_state"] == 42
    assert config["validation_windows"]["calibration"]["rows"] > 0
    assert config["validation_windows"]["model_selection_threshold"]["rows"] > 0
    assert config["split"]["train"]["date_end"] < config["split"]["validation"]["date_start"]
    assert config["split"]["validation"]["date_end"] < config["split"]["test"]["date_start"]
    assert config["final_test"]["test_previously_consulted_week4"] is True
    assert config["validation_false_positive_rate_cap"] == .20


def test_postgres_payload_validates_offline_without_connection():
    payload = make_payload()
    assert payload["model"]["version"].startswith("week5-1.0.0-")
    assert {m["partition"] for m in payload["metrics"]} == {"validation", "test"}
    assert len(payload["predictions"]["validation"]) > 0
    assert len(payload["predictions"]["test"]) > 0


def test_week5_sql_is_additive_and_defines_expected_tables():
    sql = (ROOT / "database/week5_ml_schema.sql").read_text(encoding="utf-8").upper()
    assert "DROP TABLE" not in sql and "TRUNCATE" not in sql and "DELETE FROM" not in sql
    for table in ("ML_MODELS", "MODEL_METRICS", "CREDIT_PREDICTIONS", "PREDICTION_EXPLANATIONS"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql


def test_service_reports_when_database_is_unconfigured(monkeypatch):
    # Keep the test deterministic when a developer has a local .env file.
    monkeypatch.setenv("DATABASE_URL", "")
    model = joblib.load(ROOT / "models/week5/final_model.joblib")
    row = pd.read_csv(ROOT / "reports/week5/validation_predictions.csv").loc[:0, model.features]
    response = CreditRiskService().predict(row.iloc[0].to_dict(), application_id=987654321)
    assert response["storage"] == {"stored": False, "reason": "DATABASE_URL absent"}
