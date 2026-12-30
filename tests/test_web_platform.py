"""Regression checks for the local web scoring and finance components."""
from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
import pytest

from src.web.finance import calculate_finances, max_principal, monthly_payment

ROOT = Path(__file__).resolve().parents[1]


def sample_features():
    background = pd.read_csv(ROOT / "models/week5/shap_background.csv")
    model = __import__("joblib").load(ROOT / "models/week5/final_model.joblib")
    return background.loc[0, model.features].to_dict()


def test_monthly_payment_zero_interest_and_roundtrip():
    assert monthly_payment(12_000, 0, 12) == pytest.approx(1_000)
    amount = max_principal(1_000, 0, 12)
    assert amount == pytest.approx(12_000)
    assert monthly_payment(amount, 0, 12) == pytest.approx(1_000)


@pytest.mark.parametrize("amount,rate,months", [(-1, 5, 12), (100, -1, 12), (100, 5, 0), (100, float("inf"), 12)])
def test_payment_rejects_invalid_inputs(amount, rate, months):
    with pytest.raises(ValueError):
        monthly_payment(amount, rate, months)


def test_finance_formula_uses_only_documented_monthly_debt_payment():
    features = sample_features()
    features.update({"MONTHLY_INCOME_MAD": 10_000, "ADDITIONAL_MONTHLY_INCOME_MAD": 0,
                     "MONTHLY_EXPENSES_MAD": 3_000, "OTHER_MONTHLY_PAYMENTS_MAD": 1_000,
                     "EXISTING_DEBT_MAD": 50_000, "MONTHLY_FAMILY_EXPENSES_MAD": 2_000,
                     "AMOUNT_REQUESTED_MAD": 24_000, "CREDIT_TERM_MONTHS": 24})
    result = calculate_finances(features, {"annual_rate_pct": 0}, 0.1)
    assert result["disposable_income_mad"] == 6_000
    assert result["current_dti_pct"] == 10
    assert result["existing_debt_stock_informational_mad"] == 50_000
    assert result["family_expenses_informational_mad"] == 2_000
    assert result["estimated_monthly_payment_mad"] == 1_000
    assert result["human_review_required"] is True
    assert "non validées" in result["policy_assumptions"]["status"]


def test_input_contract_rejects_target_and_missing_model_features():
    from src.web.app import validate_features
    features = sample_features()
    with pytest.raises(ValueError):
        validate_features({**features, "TARGET": 0})
    with pytest.raises(ValueError):
        validate_features({k:v for k,v in features.items() if k != "CREDIT_TYPE"})


def test_synthetic_form_accepts_loaded_source_values_and_negative_account_balance():
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    assert 'name="AMOUNT_REQUESTED_MAD" type="number" min="1" step="any"' in html
    assert 'name="MONTHLY_INCOME_MAD" type="number" min="0" step="any"' in html
    assert 'name="AVG_ACCOUNT_BALANCE_MAD" type="number" step="any"' in html
    assert 'name="AVG_ACCOUNT_BALANCE_MAD" type="number" min="0"' not in html


def test_negative_average_account_balance_is_valid_overdraft_feature():
    from src.web.app import validate_features
    features = sample_features()
    features["AVG_ACCOUNT_BALANCE_MAD"] = -250.0
    assert validate_features(features)["AVG_ACCOUNT_BALANCE_MAD"] == -250.0


def test_live_analysis_uses_all_three_saved_models_and_real_shap():
    from src.web.app import run_analysis
    features = sample_features()
    features["AMOUNT_REQUESTED_MAD"] = max(1, float(features["AMOUNT_REQUESTED_MAD"]))
    features["CREDIT_TERM_MONTHS"] = max(1, int(features["CREDIT_TERM_MONTHS"]))
    result = run_analysis({"features": features, "financial_context": {"annual_rate_pct": 0}, "explain": True})
    assert {m["model"] for m in result["models"]} == {"logistic_regression", "random_forest", "xgboost"}
    assert all(0 <= m["probability_default"] <= 1 for m in result["models"])
    assert 0 <= result["final_model"]["probability_default"] <= 1
    assert result["final_model"]["explanation"]
    assert all("contribution" in row for row in result["final_model"]["explanation"])
    assert result["demographics_used_for_scoring"] is False
    assert result["finance"]["human_review_required"] is True


def test_synthetic_client_response_does_not_expose_target():
    from src.web.app import client_frame, client_payload
    frame = client_frame()
    row = frame.iloc[0]
    result = client_payload(row)
    assert "TARGET" not in result["features"]
    assert "TARGET_LABEL" not in result["features"]
    assert "TARGET" not in result["profile"]
    assert len(result["features"]) == 12


def test_history_storage_is_explicitly_session_only_without_database(monkeypatch):
    from src.web.storage import load_history, persist_analysis

    # An empty override prevents loading a developer's local .env during tests.
    monkeypatch.setenv("DATABASE_URL", "")
    result = {"analysis_id": "00000000-0000-0000-0000-000000000001", "client_id": None}
    assert persist_analysis(result, "analysis") == {
        "stored": False, "status": "not_configured", "reason": "DATABASE_URL absent"
    }
    assert load_history()["status"] == "not_configured"


def test_malformed_database_url_degrades_without_exposing_configuration(monkeypatch):
    from src.web.storage import load_history, persist_analysis

    monkeypatch.setenv("DATABASE_URL", "not-a-valid-database-url")
    result = {"analysis_id": "00000000-0000-0000-0000-000000000002", "client_id": None}
    persisted = persist_analysis(result, "analysis")
    history = load_history()
    assert persisted["status"] == "unavailable"
    assert "not-a-valid-database-url" not in str(persisted)
    assert history["status"] == "unavailable"
    assert "not-a-valid-database-url" not in str(history)


def test_local_http_flow_searches_scores_and_lists_session_history(monkeypatch):
    from src.web.app import Handler, _reports

    monkeypatch.setenv("DATABASE_URL", "")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/api/health", timeout=20) as response:
            health = json.load(response)
        assert health["status"] == "ok"
        assert set(health["loaded_models"]) == {"logistic_regression", "random_forest", "xgboost"}
        assert health["postgresql_storage"] == "not_configured"

        with urlopen(base + "/api/clients?q=100001", timeout=20) as response:
            clients = json.load(response)["clients"]
        client = next(item for item in clients if item["client_id"] == 100001)
        assert "TARGET" not in client["features"]

        payload = {"client_id": client["client_id"], "features": sample_features(),
                   "financial_context": {"annual_rate_pct": 0}, "explain": False}
        request = Request(base + "/api/analyze", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=120) as response:
            analysis = json.load(response)
        assert {item["model"] for item in analysis["models"]} == {
            "logistic_regression", "random_forest", "xgboost"
        }
        assert analysis["persistence"]["status"] == "not_configured"

        with urlopen(base + "/api/reports/" + analysis["analysis_id"], timeout=20) as response:
            report = json.load(response)
        assert report["analysis_id"] == analysis["analysis_id"]
        with urlopen(base + "/api/history", timeout=20) as response:
            history = json.load(response)
        assert history["session_only"] is True
        assert analysis["analysis_id"] in {item["analysis_id"] for item in history["reports"]}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        _reports.clear()

