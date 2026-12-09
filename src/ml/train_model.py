"""Train reproducible reference models for synthetic credit-risk analysis.

The default prediction point is application intake. The financial-profile table
is treated as an applicant-provided snapshot for that application, as intended
by this synthetic project; the source contains no as-of timestamp to verify it.
Only raw application and financial-profile fields are used. The latest dates
are reserved as an untouched final test set. Nothing here is for real lending.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
TARGET_COLUMN = "TARGET"
ID_COLUMN = "SK_ID_CURR"
DATE_COLUMN = "APPLICATION_DATE"
LABEL_COLUMN = "TARGET_LABEL"

# Explicit allowlist: rates, estimated instalments and ratios in the application
# table have no documented as-of rule; engineered financial ratios have formula
# inconsistencies. Outcomes, demographics, assets, insurance and histories are
# outside this baseline until their timing and purpose are reviewed.
BASELINE_FEATURES = [
    "CREDIT_TYPE",
    "AMOUNT_REQUESTED_MAD",
    "CREDIT_TERM_MONTHS",
    "MONTHLY_INCOME_MAD",
    "MONTHLY_EXPENSES_MAD",
    "EXISTING_DEBT_MAD",
    "OTHER_MONTHLY_PAYMENTS_MAD",
    "SAVINGS_MAD",
    "AVG_ACCOUNT_BALANCE_MAD",
    "INCOME_SOURCE",
    "MONTHLY_FAMILY_EXPENSES_MAD",
    "ADDITIONAL_MONTHLY_INCOME_MAD",
]
FORBIDDEN_FEATURES = {TARGET_COLUMN, LABEL_COLUMN, ID_COLUMN, DATE_COLUMN}
RANDOM_STATE = 42


def load_modeling_data(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Join one application to its financial snapshot and select approved inputs."""
    app_path = data_dir / "credit_applications.csv"
    profile_path = data_dir / "financial_profiles.csv"
    missing = [path.name for path in (app_path, profile_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Fichiers manquants dans {data_dir}: {', '.join(missing)}")

    applications = pd.read_csv(app_path, low_memory=False)
    profiles = pd.read_csv(profile_path, low_memory=False)
    for table_name, frame in (("credit_applications", applications), ("financial_profiles", profiles)):
        if ID_COLUMN not in frame:
            raise ValueError(f"{ID_COLUMN} absent de {table_name}.csv")
        if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{table_name}.csv a une clé client absente ou dupliquée")

    app_required = {DATE_COLUMN, TARGET_COLUMN, *BASELINE_FEATURES[:3]}
    absent = app_required.difference(applications.columns)
    if absent:
        raise ValueError(f"Colonnes d'application requises absentes: {', '.join(sorted(absent))}")
    absent = set(BASELINE_FEATURES[3:]).difference(profiles.columns)
    if absent:
        raise ValueError(f"Colonnes financières requises absentes: {', '.join(sorted(absent))}")

    applications[DATE_COLUMN] = pd.to_datetime(applications[DATE_COLUMN], errors="coerce")
    if applications[DATE_COLUMN].isna().any():
        raise ValueError("APPLICATION_DATE contient une valeur absente ou invalide")
    target = pd.to_numeric(applications[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("TARGET doit être binaire (0/1) et sans valeur manquante")

    merged = applications.merge(
        profiles,
        how="left",
        on=ID_COLUMN,
        validate="one_to_one",
        indicator=True,
        suffixes=("", "_PROFILE"),
    )
    missing_profiles = int(merged["_merge"].ne("both").sum())
    if missing_profiles:
        raise ValueError(f"{missing_profiles} demandes sans profil financier")
    X = merged[BASELINE_FEATURES].copy()
    y = pd.to_numeric(merged[TARGET_COLUMN], errors="raise").astype("int8").rename(TARGET_COLUMN)
    dates = merged[DATE_COLUMN].rename(DATE_COLUMN)
    if set(X.columns) & FORBIDDEN_FEATURES:
        raise AssertionError("Une variable interdite est présente dans les features")
    return X, y, dates


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    """Split by unique dates into train/validation/test, never separating a date."""
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Les fractions train/validation doivent être positives et leur somme < 1")
    unique_dates = np.sort(pd.to_datetime(dates).dropna().unique())
    if len(unique_dates) < 3:
        raise ValueError("Il faut au moins trois dates distinctes pour le split temporel")
    train_cut = max(1, min(int(len(unique_dates) * train_fraction), len(unique_dates) - 2))
    val_cut = max(train_cut + 1, min(
        int(len(unique_dates) * (train_fraction + validation_fraction)), len(unique_dates) - 1
    ))
    train_end = pd.Timestamp(unique_dates[train_cut])
    test_start = pd.Timestamp(unique_dates[val_cut])
    date_values = pd.to_datetime(dates)
    masks = {
        "train": date_values < train_end,
        "validation": (date_values >= train_end) & (date_values < test_start),
        "test": date_values >= test_start,
    }
    splits: dict[str, Any] = {}
    for name, mask in masks.items():
        if not mask.any() or y.loc[mask].nunique() != 2:
            raise ValueError(f"Le split {name} est vide ou ne contient pas les deux classes")
        splits[name] = {"X": X.loc[mask], "y": y.loc[mask], "dates": date_values.loc[mask]}
    if not (splits["train"]["dates"].max() < splits["validation"]["dates"].min()
            <= splits["validation"]["dates"].max() < splits["test"]["dates"].min()):
        raise AssertionError("Les plages de dates des ensembles se chevauchent")
    return splits


def _preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        # Sparse one-hot output requires a scaler that does not center features.
        numeric_steps.append(("scaler", StandardScaler(with_mean=False)))
    category_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("categorical", category_pipeline, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_models(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create three baseline pipelines; no hyperparameter search is performed."""
    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())
    if positive == 0 or negative == 0:
        raise ValueError("L'ensemble d'entraînement doit contenir les deux classes")
    return {
        "logistic_regression": Pipeline([
            ("preprocessing", _preprocessor(X_train, scale_numeric=True)),
            ("classifier", LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs",
                random_state=random_state,
            )),
        ]),
        "random_forest": Pipeline([
            ("preprocessing", _preprocessor(X_train, scale_numeric=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=300, max_depth=12, min_samples_leaf=5,
                class_weight="balanced_subsample", random_state=random_state, n_jobs=-1,
            )),
        ]),
        "xgboost": Pipeline([
            ("preprocessing", _preprocessor(X_train, scale_numeric=False)),
            ("classifier", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                n_estimators=250, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                scale_pos_weight=negative / positive, random_state=random_state,
                n_jobs=-1, verbosity=0,
            )),
        ]),
    }


def calculate_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Calculate class-1 metrics and confusion matrix at a fixed baseline threshold."""
    predictions = (probabilities >= threshold).astype("int8")
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_default": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_default": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_default": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
    }


def _plot_evaluations(
    test_y: pd.Series,
    probabilities: dict[str, np.ndarray],
    metrics: dict[str, dict[str, Any]],
    output_dir: Path,
) -> None:
    labels = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, scores in probabilities.items():
        fpr, tpr, _ = roc_curve(test_y, scores)
        ax.plot(fpr, tpr, label=f"{labels[name]} (AUC={metrics[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Référence aléatoire")
    ax.set(xlabel="Taux de faux positifs", ylabel="Rappel défaut", title="Courbes ROC — test temporel")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves_test.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, scores in probabilities.items():
        precision, recall, _ = precision_recall_curve(test_y, scores)
        ax.plot(recall, precision, label=f"{labels[name]} (AP={metrics[name]['pr_auc_average_precision']:.3f})")
    ax.axhline(test_y.mean(), linestyle="--", color="gray", label="Prévalence défaut")
    ax.set(xlabel="Rappel défaut", ylabel="Précision défaut", title="Courbes précision-rappel — test temporel")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curves_test.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, name in zip(axes, probabilities):
        ConfusionMatrixDisplay(
            confusion_matrix=np.asarray(metrics[name]["confusion_matrix_labels_0_1"]),
            display_labels=["Sans défaut", "Défaut"],
        ).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
        ax.set_title(labels[name])
    fig.suptitle("Matrices de confusion — test temporel, seuil 0,5")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices_test.png", dpi=160)
    plt.close(fig)

    metric_names = {
        "Rappel défaut": "recall_default",
        "Précision défaut": "precision_default",
        "F1 défaut": "f1_default",
        "ROC-AUC": "roc_auc",
        "PR-AUC (AP)": "pr_auc_average_precision",
    }
    matrix = pd.DataFrame(
        {labels[name]: [metrics[name][key] for key in metric_names.values()] for name in probabilities},
        index=list(metric_names),
    )
    ax = matrix.T.plot(kind="bar", figsize=(10, 5), ylim=(0, 1), rot=0)
    ax.set(title="Comparaison des modèles — test temporel", ylabel="Score", xlabel="")
    ax.legend(title="Métrique", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=160)
    plt.close()


def train_and_evaluate(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fit reference models on train, inspect validation, evaluate test once, save artifacts."""
    X, y, dates = load_modeling_data(data_dir)
    splits = chronological_split(X, y, dates)
    models = build_models(splits["train"]["X"], splits["train"]["y"], random_state)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, dict[str, Any]] = {}
    probabilities: dict[str, np.ndarray] = {}
    overfit: dict[str, dict[str, float]] = {}
    timing: dict[str, float] = {}
    class_counts: dict[str, dict[str, Any]] = {}
    for split_name, split in splits.items():
        counts = split["y"].value_counts().reindex([0, 1], fill_value=0)
        class_counts[split_name] = {
            "rows": int(len(split["y"])),
            "class_0": int(counts.loc[0]),
            "class_1": int(counts.loc[1]),
            "default_rate": float(split["y"].mean()),
            "date_start": split["dates"].min().date().isoformat(),
            "date_end": split["dates"].max().date().isoformat(),
        }

    for name, model in models.items():
        started = time.perf_counter()
        model.fit(splits["train"]["X"], splits["train"]["y"])
        timing[name] = time.perf_counter() - started
        model_path = models_dir / f"{name}.joblib"
        joblib.dump(model, model_path)

        train_scores = model.predict_proba(splits["train"]["X"])[:, 1]
        validation_scores = model.predict_proba(splits["validation"]["X"])[:, 1]
        test_scores = model.predict_proba(splits["test"]["X"])[:, 1]
        train_metrics = calculate_metrics(splits["train"]["y"], train_scores)
        validation_metrics = calculate_metrics(splits["validation"]["y"], validation_scores)
        test_metrics = calculate_metrics(splits["test"]["y"], test_scores)
        test_metrics["training_seconds"] = float(timing[name])
        test_metrics["validation_recall_default"] = validation_metrics["recall_default"]
        test_metrics["validation_roc_auc"] = validation_metrics["roc_auc"]
        metrics[name] = test_metrics
        probabilities[name] = test_scores
        overfit[name] = {
            "train_roc_auc": train_metrics["roc_auc"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "train_minus_validation_roc_auc": train_metrics["roc_auc"] - validation_metrics["roc_auc"],
            "train_f1_default": train_metrics["f1_default"],
            "validation_f1_default": validation_metrics["f1_default"],
            "train_minus_validation_f1_default": train_metrics["f1_default"] - validation_metrics["f1_default"],
        }

    metrics_frame = pd.DataFrame.from_dict(metrics, orient="index").rename_axis("model")
    metrics_frame.to_csv(reports_dir / "model_metrics.csv", index=True)
    config = {
        "task": "synthetic credit-default classification at application intake",
        "target": TARGET_COLUMN,
        "positive_class": 1,
        "features": BASELINE_FEATURES,
        "excluded_features": sorted(FORBIDDEN_FEATURES | {
            "INTEREST_RATE_ANNUAL_PCT", "ESTIMATED_MONTHLY_INSTALLMENT_MAD",
            "CREDIT_TO_ANNUAL_INCOME", "PAYMENT_TO_INCOME_RATIO", "DEBT_TO_INCOME_RATIO",
            "TARGET_LABEL", "DEMO_RISK_SCORE", "RECOMMENDED_DECISION",
            "repayments", "bureau_monthly", "credit_history", "assets", "insurance",
        }),
        "prediction_time_assumptions": [
            "CREDIT_TYPE, AMOUNT_REQUESTED_MAD and CREDIT_TERM_MONTHS are treated as application-time fields.",
            "financial_profiles is treated as an applicant-provided application-time snapshot; the CSV has no as-of timestamp, so this assumption cannot be verified from the source.",
            "Post-decision pricing/installment fields, undocumented derived ratios, demographic/asset/insurance fields, decision scenarios, repayment events and unaggregated histories are excluded.",
        ],
        "split": {"strategy": "chronological by unique APPLICATION_DATE", "fractions": {"train": 0.6, "validation": 0.2, "test": 0.2}, "random_state": random_state, "threshold": 0.5},
        "class_counts": class_counts,
        "model_parameters": {
            "logistic_regression": {"C": 1.0, "max_iter": 2000, "class_weight": "balanced", "solver": "lbfgs", "numeric_scaling": "StandardScaler(with_mean=False)"},
            "random_forest": {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "class_weight": "balanced_subsample", "n_jobs": -1},
            "xgboost": {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "n_estimators": 250, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "scale_pos_weight": "train negatives / train positives", "n_jobs": -1},
        },
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    (reports_dir / "training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    results = {
        "dataset": "synthetic educational dataset; metrics do not estimate real bank performance",
        "metrics_test": metrics,
        "overfitting_diagnostics_train_vs_validation": overfit,
        "class_counts": class_counts,
        "files": {
            "metrics_csv": str(reports_dir / "model_metrics.csv"),
            "config_json": str(reports_dir / "training_config.json"),
            "models": {name: str(models_dir / f"{name}.joblib") for name in models},
            "plots": ["roc_curves_test.png", "precision_recall_curves_test.png", "confusion_matrices_test.png", "model_comparison.png"],
        },
        "preliminary_readout": "The highest test-set recall is a preliminary indicator only; model selection and tuning are reserved for week 5.",
    }
    (reports_dir / "model_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_evaluations(splits["test"]["y"], probabilities, metrics, reports_dir)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    results = train_and_evaluate(args.data_dir, args.models_dir, args.reports_dir, args.random_state)
    print(json.dumps(results["metrics_test"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
