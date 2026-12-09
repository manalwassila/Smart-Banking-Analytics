"""Reusable, human-in-the-loop credit-risk scoring service; no web API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import json
import os

ROOT = Path(__file__).resolve().parents[2]


class CreditRiskService:
    """Score application-time inputs and optionally add approximate SHAP factors."""
    def __init__(self, model_path: Path = ROOT / "models/week5/final_model.joblib",
                 background_path: Path = ROOT / "models/week5/shap_background.csv",
                 risk_thresholds: tuple[float, float] | None = None):
        self.model = joblib.load(model_path)
        if risk_thresholds is not None:
            low, high = risk_thresholds
            if not 0 < low < high < 1:
                raise ValueError("Les seuils de risque doivent vérifier 0 < faible < intermédiaire < 1")
            self.model.risk_thresholds = (float(low), float(high))
        self.background_path = background_path
        self.codebook_path = model_path.parent / "shap_category_codes.json"
        self._explainer = None

    def _input_frame(self, features: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame([features]) if isinstance(features, dict) else features.copy()
        if frame.columns.duplicated().any():
            raise ValueError("Colonnes dupliquées dans la demande")
        expected = set(self.model.features)
        received = set(frame.columns)
        forbidden = {"TARGET", "TARGET_LABEL", "SK_ID_CURR", "APPLICATION_DATE"} & received
        if received != expected or forbidden:
            raise ValueError(f"Colonnes requises exactement={self.model.features}; interdites={sorted(forbidden)}; extras={sorted(received-expected)}; manquantes={sorted(expected-received)}")
        if len(frame) != 1:
            raise ValueError("Le service de scoring individuel attend une seule demande")
        categorical = {"CREDIT_TYPE", "INCOME_SOURCE"}
        for column in expected - categorical:
            original = frame[column]
            numeric = pd.to_numeric(original, errors="coerce")
            if (original.notna() & numeric.isna()).any() or np.isinf(numeric.dropna().to_numpy(dtype=float)).any():
                raise ValueError(f"Valeur numérique invalide pour {column}")
            frame[column] = numeric
        for column in ("AMOUNT_REQUESTED_MAD", "CREDIT_TERM_MONTHS"):
            value = frame[column].iloc[0]
            if pd.notna(value) and float(value) <= 0:
                raise ValueError(f"{column} doit être strictement positif")
        return self.model._validate(frame)

    def _get_explainer(self):
        if self._explainer is None:
            import shap
            from src.ml.xai_encoding import encode_frame, decode_frame
            background = pd.read_csv(self.background_path).loc[:, self.model.features]
            codebook = json.loads(self.codebook_path.read_text(encoding="utf-8"))
            encoded_background = encode_frame(background, codebook)
            def predict(values):
                return self.model.predict_proba(decode_frame(values, self.model.features, codebook))[:, 1]
            self._explainer = shap.PermutationExplainer(predict, encoded_background)
        return self._explainer

    def predict(self, features: dict[str, Any] | pd.DataFrame, explain: bool = False,
                application_id: int | None = None, context: str = "simulation") -> dict[str, Any]:
        frame = self._input_frame(features)
        output = self.model.predict_record(frame)
        output["use_notice"] = "Outil expérimental d'aide à la décision humaine; aucune acceptation ou décision automatique."
        if explain:
            from src.ml.xai_encoding import encode_frame
            codebook = json.loads(self.codebook_path.read_text(encoding="utf-8"))
            shap_values = self._get_explainer()(encode_frame(frame, codebook), max_evals=2 * len(self.model.features) + 1)
            vals = shap_values.values.reshape(-1)
            output["explanation"] = [{"feature": name, "value": str(frame.iloc[0][name]),
                "contribution": float(value), "direction": "augmente le score" if value > 0 else "diminue le score" if value < 0 else "neutre"}
                for name, value in sorted(zip(self.model.features, vals), key=lambda item: abs(item[1]), reverse=True)]
            output["explanation_limit"] = "Contributions SHAP approximatives sur le score, non causales; contexte synthétique."
        if application_id is not None:
            output["storage"] = self._store_if_configured(application_id, context, output)
        return output

    def _store_if_configured(self, application_id: int, context: str,
                             output: dict[str, Any]) -> dict[str, Any]:
        if context not in {"simulation", "production"}:
            raise ValueError("Le service en ligne ne stocke que simulation ou production; train/validation/test sont chargés par le script d'import")
        from dotenv import load_dotenv
        from sqlalchemy import create_engine, text
        load_dotenv(ROOT / ".env")
        url = os.getenv("DATABASE_URL")
        if not url:
            return {"stored": False, "reason": "DATABASE_URL absent"}
        engine = create_engine(url, pool_pre_ping=True)
        try:
            with engine.begin() as conn:
                model_id = conn.execute(text("SELECT model_id FROM ml_models WHERE name=:name AND version=:version"),
                    {"name": self.model.model_name, "version": self.model.version}).scalar_one_or_none()
                if model_id is None:
                    return {"stored": False, "reason": "modèle non enregistré dans ml_models"}
                inserted = conn.execute(text("""INSERT INTO credit_predictions
                    (sk_id_curr,model_id,probability_default,predicted_class,risk_level,context)
                    VALUES (:sid,:model,:prob,:pred,:risk,:context)
                    ON CONFLICT (sk_id_curr,model_id,context) DO NOTHING RETURNING prediction_id"""),
                    {"sid": int(application_id), "model": model_id,
                     "prob": output["probability_default"], "pred": output["predicted_default"],
                     "risk": output["risk_level"], "context": context}).scalar_one_or_none()
                prediction_id = inserted or conn.execute(text("""SELECT prediction_id FROM credit_predictions
                    WHERE sk_id_curr=:sid AND model_id=:model AND context=:context"""),
                    {"sid": int(application_id), "model": model_id, "context": context}).scalar_one()
                if "explanation" in output:
                    for item in output["explanation"]:
                        direction = item["direction"]
                        conn.execute(text("""INSERT INTO prediction_explanations
                            (prediction_id,feature_name,feature_value,shap_contribution,contribution_direction)
                            VALUES (:pid,:feature,:value,:contribution,:direction)
                            ON CONFLICT (prediction_id,feature_name) DO NOTHING"""),
                            {"pid": prediction_id, "feature": item["feature"], "value": item["value"],
                             "contribution": item["contribution"], "direction": direction})
            return {"stored": True, "prediction_id": int(prediction_id), "context": context}
        except Exception as exc:
            # Do not echo connection URLs, SQL values, or driver exception messages.
            raise RuntimeError(f"Stockage de prédiction impossible ({type(exc).__name__})") from None
        finally:
            engine.dispose()
