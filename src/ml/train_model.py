"""Train and evaluate a leakage-aware credit-risk baseline.

The input dataset is synthetic and the resulting model is for educational use
only. The most recent application dates are held out for a temporal evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
TARGET_COLUMN = "TARGET"
ID_COLUMN = "SK_ID_CURR"
DATE_COLUMN = "APPLICATION_DATE"
FORBIDDEN_FEATURES = {TARGET_COLUMN, "TARGET_LABEL", ID_COLUMN, DATE_COLUMN}


def load_modeling_data(data_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the application table and join only contemporaneous financial data."""
    applications_path = data_dir / "credit_applications.csv"
    profiles_path = data_dir / "financial_profiles.csv"
    missing_files = [path.name for path in (applications_path, profiles_path) if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Fichiers requis absents dans {data_dir}: {', '.join(missing_files)}")

    applications = pd.read_csv(applications_path, low_memory=False)
    profiles = pd.read_csv(profiles_path, low_memory=False)
    for name, frame in (("credit_applications", applications), ("financial_profiles", profiles)):
        if ID_COLUMN not in frame:
            raise ValueError(f"Colonne requise {ID_COLUMN} absente de {name}.csv")
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{name}.csv contient des SK_ID_CURR dupliqués")

    required = {DATE_COLUMN, TARGET_COLUMN}
    absent = required.difference(applications.columns)
    if absent:
        raise ValueError(f"Colonnes requises absentes de credit_applications.csv: {', '.join(sorted(absent))}")

    applications[DATE_COLUMN] = pd.to_datetime(applications[DATE_COLUMN], errors="coerce")
    if applications[DATE_COLUMN].isna().any():
        raise ValueError("APPLICATION_DATE contient des dates manquantes ou invalides")

    target = pd.to_numeric(applications[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("TARGET doit être binaire (0/1) et ne contenir aucune valeur manquante")

    merged = applications.merge(
        profiles,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("", "_PROFILE"),
    )
    unmatched = int(merged["_merge"].ne("both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} demandes n'ont pas de profil financier correspondant")
    merged = merged.drop(columns="_merge")

    feature_columns = [column for column in merged.columns if column not in FORBIDDEN_FEATURES]
    if not feature_columns:
        raise ValueError("Aucune variable prédictive disponible après exclusion des colonnes interdites")
    X = merged[feature_columns].copy()
    y = target.astype("int8").rename(TARGET_COLUMN)
    dates = merged[DATE_COLUMN].rename(DATE_COLUMN)
    return X, y, dates


def temporal_split(
    X: pd.DataFrame, y: pd.Series, dates: pd.Series, test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Timestamp]:
    """Hold out the latest unique dates without splitting applications on one date."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size doit être compris entre 0.05 et 0.5")
    unique_dates = np.sort(dates.dropna().unique())
    if len(unique_dates) < 2:
        raise ValueError("Au moins deux dates d'application distinctes sont nécessaires")
    split_index = int(np.floor(len(unique_dates) * (1 - test_size)))
    split_index = min(max(split_index, 1), len(unique_dates) - 1)
    cutoff = pd.Timestamp(unique_dates[split_index])
    train_mask = dates < cutoff
    test_mask = ~train_mask
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Impossible de construire une séparation temporelle non vide")
    if y.loc[test_mask].nunique() < 2:
        raise ValueError("Le jeu de test temporel doit contenir les deux classes de TARGET")
    if y.loc[train_mask].nunique() < 2:
        raise ValueError("Le jeu d'entraînement temporel doit contenir les deux classes de TARGET")
    return X.loc[train_mask], X.loc[test_mask], y.loc[train_mask], y.loc[test_mask], cutoff


def build_pipeline(X: pd.DataFrame, random_state: int) -> Pipeline:
    """Create preprocessing and classification steps fit only on training data."""
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in X.columns if column not in numeric_columns]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_columns)
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    preprocessing = ColumnTransformer(transformers=transformers, remainder="drop")
    classifier = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype("int8")
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    return {
        "threshold": 0.5,
        "precision_default": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_default": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_default": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix_labels_0_1": matrix.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y, dates = load_modeling_data(args.data_dir)
    X_train, X_test, y_train, y_test, cutoff = temporal_split(X, y, dates, args.test_size)
    model = build_pipeline(X_train, args.random_state)
    model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / "risk_pipeline.joblib"
    report_path = args.reports_dir / "model_evaluation.json"
    joblib.dump(model, model_path)

    report = {
        "dataset": "synthetic educational dataset",
        "target": TARGET_COLUMN,
        "feature_count": len(X.columns),
        "features": X.columns.tolist(),
        "split_strategy": "chronological holdout by APPLICATION_DATE",
        "test_size_requested": args.test_size,
        "cutoff_date_in_test": cutoff.date().isoformat(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_date_min": dates.loc[X_train.index].min().date().isoformat(),
        "train_date_max": dates.loc[X_train.index].max().date().isoformat(),
        "test_date_min": dates.loc[X_test.index].min().date().isoformat(),
        "test_date_max": dates.loc[X_test.index].max().date().isoformat(),
        "target_rate_train": float(y_train.mean()),
        "target_rate_test": float(y_test.mean()),
        "metrics": metrics,
        "model_path": str(model_path),
        "limitations": [
            "Données synthétiques : les résultats ne démontrent pas une performance bancaire réelle.",
            "Une séparation temporelle unique ne remplace pas une validation externe ni une analyse d'équité.",
            "Le score du classifieur n'est pas calibré et ne constitue pas une décision de crédit.",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Évaluation sauvegardée : {report_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
