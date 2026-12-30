"""Opt-in wrapper for the Week 8 PIT candidate; it never changes the active service."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
from src.ml.prediction_service import CreditRiskService
from src.ml.week8_pit_features import build_week8_pit_features

ROOT=Path(__file__).resolve().parents[2]

class Week8PITCandidateService:
    def __init__(self, model_path: Path=ROOT/'models/week8_optimized/week8_pit_candidate.joblib',
                 background_path: Path=ROOT/'models/week8_optimized/shap_background.csv'):
        self.scoring=CreditRiskService(model_path=model_path,background_path=background_path)

    def predict(self, application_features: dict[str,Any] | pd.Series | pd.DataFrame,
        application_date: Any, *, credit_history: pd.DataFrame | None=None,
        bureau_monthly: pd.DataFrame | None=None, repayments: pd.DataFrame | None=None,
        client_id: int | None=None, explain: bool=False, context: str='simulation',
        persist: bool=False) -> dict[str,Any]:
        frame=build_week8_pit_features(application_features,application_date,
            credit_history=credit_history,bureau_monthly=bureau_monthly,repayments=repayments,
            client_id=client_id)
        return self.scoring.predict(frame,explain=explain,application_id=client_id if persist else None,context=context)
