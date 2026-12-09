"""Stable import paths for serialized week-5 model classes."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibration:
    """Serializable probability mapper fitted only on the calibration window."""
    def __init__(self, method: str, estimator: Any | None = None):
        self.method, self.estimator = method, estimator

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    @classmethod
    def fit(cls, method: str, probabilities: np.ndarray, y: pd.Series) -> "ProbabilityCalibration":
        if method == "none": return cls(method)
        if method == "sigmoid":
            estimator = LogisticRegression(C=1e6, solver="lbfgs", random_state=42)
            estimator.fit(cls._logit(probabilities), y)
        elif method == "isotonic":
            estimator = IsotonicRegression(out_of_bounds="clip")
            estimator.fit(np.asarray(probabilities).ravel(), y)
        else:
            raise ValueError(f"Méthode de calibration inconnue: {method}")
        return cls(method, estimator)

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        p = np.asarray(probabilities, dtype=float).ravel()
        if self.method == "sigmoid": p = self.estimator.predict_proba(self._logit(p))[:, 1]
        elif self.method == "isotonic": p = self.estimator.predict(p)
        return np.clip(p, 1e-8, 1 - 1e-8)


class FinalCreditRiskModel:
    """End-to-end model, calibration, threshold and experimental risk bands."""
    def __init__(self, pipeline: Any, calibrator: ProbabilityCalibration, threshold: float,
                 features: list[str], risk_thresholds: tuple[float, float] = (.10, .30),
                 model_name: str = "unknown", version: str = "week5-1.0.0",
                 hyperparameters: dict[str, Any] | None = None, random_state: int = 42,
                 trained_at: str | None = None):
        self.pipeline, self.calibrator = pipeline, calibrator
        self.threshold, self.features = float(threshold), list(features)
        self.risk_thresholds = tuple(risk_thresholds)
        self.model_name, self.version = model_name, version
        self.hyperparameters = dict(hyperparameters or {})
        self.random_state, self.trained_at = int(random_state), trained_at

    def _validate(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame): raise TypeError("Les caractéristiques doivent être un DataFrame pandas")
        missing = set(self.features) - set(X.columns)
        forbidden = {"TARGET", "TARGET_LABEL", "SK_ID_CURR", "APPLICATION_DATE"} & set(X.columns)
        if missing or forbidden: raise ValueError(f"Entrée invalide; manquantes={sorted(missing)}, interdites={sorted(forbidden)}")
        return X.loc[:, self.features].copy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        data = self._validate(X)
        p = self.calibrator.transform(self.pipeline.predict_proba(data)[:, 1])
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype("int8")

    def risk_level(self, probability: float) -> str:
        low, high = self.risk_thresholds
        return "faible" if probability < low else ("intermédiaire" if probability < high else "élevé")

    def predict_record(self, X: pd.DataFrame) -> dict[str, Any]:
        if len(X) != 1: raise ValueError("predict_record attend exactement une demande")
        probability = float(self.predict_proba(X)[0, 1])
        return {"probability_default": probability, "predicted_default": int(probability >= self.threshold),
            "risk_level": self.risk_level(probability), "threshold": self.threshold,
            "decision_support_only": True}
