"""Regression checks for the local web scoring and finance components."""
from __future__ import annotations

import json
from pathlib import Path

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

