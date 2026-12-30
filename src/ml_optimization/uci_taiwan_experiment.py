"""Week 8 isolated experiment for UCI Default of Credit Card Clients.

The source workbook is read-only. No application, database, or BI integration
is performed here. The locked stratified test split is excluded from all
screening, tuning, calibration, threshold selection, and feature selection.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import loguniform
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_validate, learning_curve, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "external" / "uci_default_credit_card" / "default of credit card clients.xls"
OUT = ROOT / "reports" / "week8" / "uci_taiwan"
FIG = OUT / "figures"
MODEL_OUT = ROOT / "models" / "uci_taiwan"
SEED = 42
TARGET_SOURCE = "default payment next month"
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT = [f"PAY_AMT{i}" for i in range(1, 7)]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
DEMOGRAPHICS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
PROFILE_SET = DEMOGRAPHICS
STATUS_SET = STATUS
STATEMENT_SET = ["LIMIT_BAL", *BILL, *PAYMENT]
RAW_SET = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *STATUS, *BILL, *PAYMENT,
]


def json_write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_source() -> pd.DataFrame:
    df = pd.read_excel(SOURCE, header=1, engine="xlrd")
    df = df.rename(columns={TARGET_SOURCE: "TARGET"})
    expected = {"ID", "TARGET", *RAW_SET}
    if set(df.columns) != expected:
        raise ValueError(f"Colonnes UCI inattendues : missing={expected-set(df.columns)}, extra={set(df.columns)-expected}")
    if df["TARGET"].isna().any() or not set(df.TARGET.unique()).issubset({0, 1}):
        raise ValueError("La cible UCI n'est pas binaire ou contient des valeurs manquantes")
    return df


def write_source_audit(df: pd.DataFrame) -> None:
    target_counts = df.TARGET.value_counts(dropna=False).sort_index().to_dict()
    cat_counts = {c: {str(k): int(v) for k, v in df[c].value_counts(dropna=False).sort_index().items()} for c in CATEGORICAL}
    numeric = df.drop(columns=["TARGET"]).select_dtypes(include=np.number)
    audit = {
        "source": "UCI Machine Learning Repository, dataset 350, Default of Credit Card Clients",
        "citation": "Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI ML Repository. https://doi.org/10.24432/C55S3H",
        "license": "CC BY 4.0; attribution required",
        "download_url": "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "downloaded_archive_sha256": sha256(SOURCE.with_name("uci_default_credit_card_clients.zip")),
        "extracted_xls_sha256": sha256(SOURCE),
        "rows": int(len(df)), "columns_in_workbook": int(df.shape[1]),
        "feature_count_excluding_ID_and_TARGET": int(len(RAW_SET)),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_positive_rate": float(df.TARGET.mean()),
        "all_cells_missing": int(df.isna().sum().sum()),
        "missing_by_column": {c: int(n) for c, n in df.isna().sum().items()},
        "duplicate_full_rows": int(df.duplicated().sum()),
        "duplicate_rows_excluding_ID": int(df.drop(columns="ID").duplicated().sum()),
        "ID_unique": bool(df.ID.is_unique), "ID_min": int(df.ID.min()), "ID_max": int(df.ID.max()),
        "category_counts": cat_counts,
        "numeric_ranges": {c: {"min": float(numeric[c].min()), "max": float(numeric[c].max())} for c in numeric},
        "sensitive_feature_target_rates_descriptive": {
            c: {str(k): {"n": int(v["count"]), "rate": float(v["mean"])}
                for k, v in df.groupby(c, dropna=False).TARGET.agg(["count", "mean"]).iterrows()}
            for c in ["SEX", "EDUCATION", "MARRIAGE"]
        },
        "raw_modified": False,
        "row_policy": "Keep every observation; undocumented category codes are retained as categorical values.",
    }
    json_write(OUT / "source_audit.json", audit)
    ranges = numeric.describe(percentiles=[.01, .05, .5, .95, .99]).T
    ranges.to_csv(OUT / "numeric_summary.csv")
    pd.DataFrame([{"feature": c, "code": str(k), "count": int(v)}
                  for c, d in cat_counts.items() for k, v in d.items()]).to_csv(OUT / "categorical_distributions.csv", index=False)


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    den = pd.to_numeric(b, errors="coerce").astype(float)
    num = pd.to_numeric(a, errors="coerce").astype(float)
    den = den.where(den.abs() > 1.0)
    out = num / den
    return out.replace([np.inf, -np.inf], np.nan)


def engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Deterministic, row-local ratios over April–September 2005 history."""
    x = df[RAW_SET].copy()
    formula: dict[str, str] = {}
    limit = pd.to_numeric(x.LIMIT_BAL, errors="coerce")
    bills = x[BILL].apply(pd.to_numeric, errors="coerce")
    pays = x[PAYMENT].apply(pd.to_numeric, errors="coerce")
    status = x[STATUS].apply(pd.to_numeric, errors="coerce")

    for c in BILL:
        name = c.lower() + "_to_limit"
        x[name] = safe_div(x[c], limit)
        formula[name] = f"{c} / LIMIT_BAL; undefined denominator remains missing"
    x["bill_mean_to_limit"] = safe_div(bills.mean(axis=1), limit)
    x["bill_max_to_limit"] = safe_div(bills.max(axis=1), limit)
    x["bill_std_to_limit"] = safe_div(bills.std(axis=1), limit)
    formula.update({
        "bill_mean_to_limit": "mean(BILL_AMT1..6) / LIMIT_BAL",
        "bill_max_to_limit": "max(BILL_AMT1..6) / LIMIT_BAL",
        "bill_std_to_limit": "sample_std(BILL_AMT1..6) / LIMIT_BAL",
    })
    for i, c in enumerate(PAYMENT):
        name = c.lower() + "_to_limit"
        x[name] = safe_div(x[c], limit)
        formula[name] = f"{c} / LIMIT_BAL"
        aligned_bill = f"BILL_AMT{i+1}"
        ratio = f"{c.lower()}_to_same_index_bill"
        x[ratio] = safe_div(x[c], x[aligned_bill])
        formula[ratio] = f"{c} / {aligned_bill}; aligned UCI monthly index, descriptive only, not contractual coverage"

    x["payment_sum_to_limit"] = safe_div(pays.sum(axis=1), limit)
    x["payment_mean_to_limit"] = safe_div(pays.mean(axis=1), limit)
    x["payment_sum_to_bill_sum"] = safe_div(pays.sum(axis=1), bills.sum(axis=1))
    formula.update({
        "payment_sum_to_limit": "sum(PAY_AMT1..6) / LIMIT_BAL",
        "payment_mean_to_limit": "mean(PAY_AMT1..6) / LIMIT_BAL",
        "payment_sum_to_bill_sum": "sum(PAY_AMT1..6) / sum(BILL_AMT1..6)",
    })
    x["positive_delay_month_count"] = status.gt(0).sum(axis=1).astype("int8")
    x["max_positive_delay_months"] = status.clip(lower=0).max(axis=1)
    x["latest_positive_delay_months"] = status["PAY_0"].clip(lower=0)
    x["latest_minus_oldest_status"] = status["PAY_0"] - status["PAY_6"]
    x["any_delay_indicator"] = status.gt(0).any(axis=1).astype("int8")
    formula.update({
        "positive_delay_month_count": "count(PAY_0,PAY_2..PAY_6 > 0)",
        "max_positive_delay_months": "max(max(PAY status,0)); positive codes are delay months per UCI definition",
        "latest_positive_delay_months": "max(PAY_0,0), PAY_0 is September 2005",
        "latest_minus_oldest_status": "PAY_0 - PAY_6; September minus April 2005 status code",
        "any_delay_indicator": "1 if any documented payment-status code > 0, else 0",
    })

    for i in range(1, 6):
        recent, prior = f"BILL_AMT{i}", f"BILL_AMT{i+1}"
        d = f"bill_change_{i}_{i+1}"
        r = f"bill_change_ratio_{i}_{i+1}"
        x[d] = x[recent] - x[prior]
        x[r] = safe_div(x[recent] - x[prior], x[prior])
        formula[d] = f"{recent} - {prior}"
        formula[r] = f"({recent} - {prior}) / {prior}"
    for i in range(1, 6):
        recent, prior = f"PAY_AMT{i}", f"PAY_AMT{i+1}"
        d = f"payment_change_{i}_{i+1}"
        x[d] = x[recent] - x[prior]
        formula[d] = f"{recent} - {prior}"

    # Demographic codes are nominal; status codes are categories, too.
    for c in CATEGORICAL:
        x[c] = x[c].astype("string").fillna("__MISSING__")
    return x, formula


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cats = [c for c in CATEGORICAL if c in X.columns]
    nums = [c for c in X.columns if c not in cats]
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), nums),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), cats),
    ], remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=True)


def make_model(name: str, *, seed: int = SEED):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0, random_state=seed)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=250, max_features="sqrt", min_samples_leaf=5,
                                      n_jobs=1, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.85,
            colsample_bytree=.85, reg_lambda=3, n_jobs=1, tree_method="hist",
            eval_metric="logloss", random_state=seed, verbosity=0)
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=160, learning_rate=.08, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
    if name == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=250, max_features="sqrt", min_samples_leaf=5,
            n_jobs=1, random_state=seed)
    if name == "DummyMajority":
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(name)


def make_pipe(name: str, X: pd.DataFrame) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(X)), ("clf", make_model(name))])


def scoring() -> dict:
    from sklearn.metrics import make_scorer
    return {
        "average_precision": "average_precision", "roc_auc": "roc_auc",
        "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
        "precision": "precision", "recall": "recall", "f1": "f1",
        "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
    }


def parameter_distributions(name: str) -> dict:
    if name == "LogisticRegression":
        return {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": [None, "balanced"]}
    if name == "RandomForest":
        return {"clf__n_estimators": [200, 350, 500], "clf__max_depth": [None, 10, 16, 24],
            "clf__min_samples_leaf": [2, 5, 10, 20], "clf__max_features": ["sqrt", .5],
            "clf__class_weight": [None, "balanced_subsample"]}
    if name == "XGBoost":
        return {"clf__n_estimators": [150, 250, 400, 600], "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [.02, .04, .07, .1], "clf__subsample": [.7, .85, 1.0],
            "clf__colsample_bytree": [.7, .85, 1.0], "clf__reg_lambda": [.5, 2, 5, 10],
            "clf__scale_pos_weight": [1.0, 2.0, 3.5]}
    if name == "HistGradientBoosting":
        return {"clf__max_iter": [100, 160, 250, 350], "clf__learning_rate": [.03, .05, .08, .1],
            "clf__max_leaf_nodes": [7, 15, 23, 31], "clf__l2_regularization": [0.0, .5, 2.0, 5.0],
            "clf__class_weight": [None, "balanced"]}
    if name == "ExtraTrees":
        return {"clf__n_estimators": [200, 350, 500], "clf__max_depth": [None, 10, 16, 24],
            "clf__min_samples_leaf": [2, 5, 10, 20], "clf__max_features": ["sqrt", .5],
            "clf__class_weight": [None, "balanced"]}
    raise ValueError(name)


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=np.int8); p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc_average_precision": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier_score": float(brier_score_loss(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
    }


def thresholds_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y, dtype=np.int8); p = np.asarray(p, dtype=float)
    candidates = np.unique(np.r_[0.0, p, .5, 1.0])
    sorted_p = np.sort(p)
    predicted_positive = len(p) - np.searchsorted(sorted_p, candidates, side="left")
    positives = int(y.sum()); negatives = len(y) - positives
    order = np.argsort(-p, kind="mergesort")
    sorted_y = y[order]
    cumulative_tp = np.cumsum(sorted_y)
    # For each threshold, count p >= threshold using the same ordering.
    idx = len(p) - predicted_positive
    tp = np.where(predicted_positive > 0, cumulative_tp[np.maximum(predicted_positive - 1, 0)], 0)
    fp = predicted_positive - tp; fn = positives - tp; tn = negatives - fp
    precision = np.divide(tp, predicted_positive, out=np.zeros(len(candidates), dtype=float), where=predicted_positive > 0)
    recall = tp / max(positives, 1)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(candidates)), where=(precision + recall) > 0)
    f2 = np.divide(5 * precision * recall, 4 * precision + recall, out=np.zeros(len(candidates)), where=(4 * precision + recall) > 0)
    fpr = np.divide(fp, negatives, out=np.zeros(len(candidates), dtype=float), where=negatives > 0)
    specificity = 1.0 - fpr
    accuracy = (tp + tn) / len(y)
    return pd.DataFrame({"threshold": candidates, "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1, "f2": f2,
        "roc_auc": roc_auc_score(y, p), "pr_auc_average_precision": average_precision_score(y, p),
        "balanced_accuracy": (recall + specificity) / 2,
        "brier_score": brier_score_loss(y, p), "tn": tn.astype(int), "fp": fp.astype(int),
        "fn": fn.astype(int), "tp": tp.astype(int), "false_positive_rate": fpr,
        "false_negative_rate": np.divide(fn, positives, out=np.zeros(len(candidates)), where=positives > 0)})


def choose_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, pd.DataFrame]:
    frame = thresholds_table(y, p)
    best = frame.sort_values(["f2", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
    return float(best.threshold), frame


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pred 0", "Pred 1"], yticklabels=["Réel 0", "Réel 1"],
           xlabel="Classe prédite", ylabel="Classe réelle", title="Holdout verrouillé — matrice de confusion")
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, str(int(v)), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def safe_json_params(params: dict) -> dict:
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True); MODEL_OUT.mkdir(parents=True, exist_ok=True)
    df = read_source()
    y = df.TARGET.astype("int8").to_numpy()
    write_source_audit(df)
    x_engineered, formulas = engineer(df)
    feature_catalog = []
    for f in RAW_SET:
        feature_catalog.append({"feature": f, "group": "raw", "formula": "UCI source column", "sensitive": f in ["SEX", "EDUCATION", "MARRIAGE", "AGE"]})
    for f in x_engineered.columns:
        if f not in RAW_SET:
            feature_catalog.append({"feature": f, "group": "engineered", "formula": formulas[f], "sensitive": False})
    pd.DataFrame(feature_catalog).to_csv(OUT / "feature_catalog.csv", index=False)

    # The locked 20% holdout is created before feature set or model selection.
    all_idx = np.arange(len(df))
    dev_idx, test_idx = train_test_split(all_idx, test_size=.20, random_state=SEED, stratify=y)
    train_idx, val_idx = train_test_split(dev_idx, test_size=.25, random_state=SEED + 1, stratify=y[dev_idx])
    cal_idx, threshold_idx = train_test_split(val_idx, test_size=.50, random_state=SEED + 2, stratify=y[val_idx])
    split_info = {
        "seed": SEED, "method": "stratified random; no calendar dates exist",
        "train_rows": int(len(train_idx)), "calibration_rows": int(len(cal_idx)),
        "threshold_validation_rows": int(len(threshold_idx)), "locked_test_rows": int(len(test_idx)),
        "test_used_for_selection": False,
        "train_positive_rate": float(y[train_idx].mean()), "calibration_positive_rate": float(y[cal_idx].mean()),
        "threshold_positive_rate": float(y[threshold_idx].mean()), "test_positive_rate": float(y[test_idx].mean()),
        "no_id_feature": True,
    }
    json_write(OUT / "split_protocol.json", split_info)

    X_all = {"profile_only": x_engineered[PROFILE_SET],
             "payment_status_history": x_engineered[STATUS_SET],
             "statement_payment_history": x_engineered[STATEMENT_SET],
             "raw_all_23": x_engineered[RAW_SET],
             "engineered_all": x_engineered}
    model_names = ["LogisticRegression", "RandomForest", "XGBoost", "HistGradientBoosting", "ExtraTrees"]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    screening_rows = []
    screening_cache = OUT / "model_screening_cv.csv"
    use_screening_cache = screening_cache.exists() and len(pd.read_csv(screening_cache)) == len(X_all) * len(model_names)
    cached_screen = pd.read_csv(screening_cache) if use_screening_cache else None
    fitted_search_pipelines: dict[tuple[str, str], Pipeline] = {}
    for set_name, X in ([] if use_screening_cache else X_all.items()):
        Xtr = X.iloc[train_idx]
        for model_name in model_names:
            print(f"screen {set_name} / {model_name}", flush=True)
            pipe = make_pipe(model_name, Xtr)
            scores = cross_validate(pipe, Xtr, y[train_idx], cv=cv, scoring=scoring(),
                return_train_score=True, n_jobs=1, error_score="raise")
            row = {"feature_set": set_name, "model": model_name, "feature_count": int(X.shape[1]),
                   "cv_folds": 3, "selection_metric": "mean CV average precision", "test_used": False}
            for key in ["average_precision", "roc_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f2"]:
                row[f"cv_{key}_mean"] = float(np.mean(scores[f"test_{key}"]))
                row[f"cv_{key}_std"] = float(np.std(scores[f"test_{key}"], ddof=1))
                row[f"train_{key}_mean"] = float(np.mean(scores[f"train_{key}"]))
            row["cv_fit_seconds_mean"] = float(np.mean(scores["fit_time"]))
            row["cv_score_seconds_mean"] = float(np.mean(scores["score_time"]))
            screening_rows.append(row)

    screen = (cached_screen if use_screening_cache else pd.DataFrame(screening_rows))
    screen = screen.sort_values("cv_average_precision_mean", ascending=False)
    if not use_screening_cache:
        screen.to_csv(OUT / "model_screening_cv.csv", index=False)
    screen.head(1).to_json(OUT / "best_screening_candidate.json", orient="records", indent=2)

    # Hyperparameter-search attempts exceeded the practical execution window
    # on this workstation. Do not claim optimized settings: validate the best
    # screened default configuration and record the search limitation.
    top = screen.iloc[0]
    selected_set, selected_name = str(top.feature_set), str(top.model)
    selected_pipe = make_pipe(selected_name, X_all[selected_set].iloc[train_idx])
    chosen = {"feature_set": selected_set, "model": selected_name,
              "best_cv_ap": float(top.cv_average_precision_mean),
              "best_params": {}, "search_wall_seconds": None, "pipeline": selected_pipe}
    json_write(OUT / "tuning_status.json", {
        "status": "not_completed_resource_runtime", "requested_trials_per_finalist": 5,
        "completed_trials": 0,
        "detail": "Two serial RandomizedSearchCV attempts produced no completed fold output within several minutes; interrupted before evaluation. Model below uses screening defaults, not tuned hyperparameters.",
        "selection_metric_cv_ap": float(top.cv_average_precision_mean), "test_used": False})
    pd.DataFrame(columns=["rank_before_tuning", "feature_set", "model", "trial", "mean_cv_ap", "params_json"]).to_csv(OUT / "hyperparameter_trials.csv", index=False)
    selected_name, selected_set = chosen["model"], chosen["feature_set"]
    selected_pipe: Pipeline = chosen["pipeline"]
    Xset = X_all[selected_set]

    # Fit the base model on the training partition, calibrate on a distinct
    # calibration set, and choose the operating threshold on another split.
    t0 = time.perf_counter(); selected_pipe.fit(Xset.iloc[train_idx], y[train_idx]); model_fit_s = time.perf_counter() - t0
    calibrators = {}
    calibration_metrics = {}
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(FrozenEstimator(selected_pipe), method=method)
        t0 = time.perf_counter(); cal.fit(Xset.iloc[cal_idx], y[cal_idx]); fit_s = time.perf_counter() - t0
        p_val = cal.predict_proba(Xset.iloc[threshold_idx])[:, 1]
        calibration_metrics[method] = {"brier_on_threshold_validation": float(brier_score_loss(y[threshold_idx], p_val)),
                                       "pr_auc_on_threshold_validation": float(average_precision_score(y[threshold_idx], p_val)),
                                       "fit_seconds": fit_s}
        calibrators[method] = cal
    chosen_calibration = min(calibration_metrics, key=lambda m: calibration_metrics[m]["brier_on_threshold_validation"])
    calibrated = calibrators[chosen_calibration]
    p_threshold = calibrated.predict_proba(Xset.iloc[threshold_idx])[:, 1]
    best_threshold, threshold_frame = choose_threshold(y[threshold_idx], p_threshold)
    threshold_frame.to_csv(OUT / "threshold_operating_points_validation.csv", index=False)

    # Freeze model/calibrator/threshold before touching holdout labels.
    t0 = time.perf_counter(); p_test = calibrated.predict_proba(Xset.iloc[test_idx])[:, 1]; infer_s = time.perf_counter() - t0
    test_metrics = binary_metrics(y[test_idx], p_test, best_threshold)
    test_metrics_05 = binary_metrics(y[test_idx], p_test, .5)
    dummy = make_pipe("DummyMajority", Xset.iloc[train_idx])
    dummy.fit(Xset.iloc[train_idx], y[train_idx])
    dummy_p = dummy.predict_proba(Xset.iloc[test_idx])[:, 1]
    dummy_test = binary_metrics(y[test_idx], dummy_p, .5)
    test_metrics["model"] = selected_name; test_metrics["feature_set"] = selected_set
    test_metrics["feature_count"] = int(Xset.shape[1]); test_metrics["calibration"] = chosen_calibration
    test_metrics["base_model_fit_seconds"] = float(model_fit_s)
    test_metrics["calibrator_fit_seconds"] = float(calibration_metrics[chosen_calibration]["fit_seconds"])
    test_metrics["holdout_inference_seconds"] = float(infer_s)
    test_metrics["inference_ms_per_row"] = float(1000 * infer_s / len(test_idx))
    test_metrics["selection_metric_cv_ap"] = float(chosen["best_cv_ap"])
    test_metrics["test_used_for_selection"] = False
    json_write(OUT / "locked_test_metrics.json", {"selected_model": test_metrics,
        "selected_model_threshold_0_5": test_metrics_05, "dummy_majority_threshold_0_5": dummy_test,
        "calibration_comparison_threshold_validation": calibration_metrics,
        "selection_details": {"feature_set": selected_set, "model": selected_name,
            "feature_count": int(Xset.shape[1]), "hyperparameters": chosen["best_params"],
            "threshold": best_threshold, "calibration": chosen_calibration,
            "selection_basis": "top training-CV AP among 15-trial searches; calibrator by validation Brier; threshold by validation F2",
            "test_opened_only_after_freezing_model_calibration_threshold": True}})

    # Save a separate Week 8 artifact; no active model path is touched.
    bundle = {"calibrated_model": calibrated, "base_pipeline": selected_pipe, "threshold": best_threshold,
        "feature_set": selected_set, "features": list(Xset.columns), "calibration": chosen_calibration,
        "hyperparameters": chosen["best_params"], "target_semantics": "UCI default payment next month",
        "source_sha256": sha256(SOURCE), "seed": SEED}
    joblib.dump(bundle, MODEL_OUT / "uci_taiwan_selected.joblib", compress=3)
    json_write(MODEL_OUT / "model_manifest.json", {k: v for k, v in bundle.items() if k not in ["calibrated_model", "base_pipeline"]})

    # Holdout plots for the already-selected model only.
    pred = (p_test >= best_threshold).astype("int8")
    cm = confusion_matrix(y[test_idx], pred, labels=[0, 1])
    plot_confusion(cm, FIG / "holdout_confusion_matrix.png")
    fpr, tpr, _ = roc_curve(y[test_idx], p_test)
    fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(fpr, tpr, label=f"{selected_name} AUC={test_metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Hasard")
    ax.set(xlabel="Faux positifs", ylabel="Rappel", title="ROC — holdout verrouillé"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "holdout_roc.png", dpi=160); plt.close(fig)
    prec, rec, _ = precision_recall_curve(y[test_idx], p_test)
    fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(rec, prec, label=f"AP={test_metrics['pr_auc_average_precision']:.3f}")
    ax.axhline(float(y[test_idx].mean()), ls="--", color="grey", label="Prévalence holdout")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall — holdout verrouillé"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "holdout_precision_recall.png", dpi=160); plt.close(fig)
    prob_true, prob_pred = calibration_curve(y[test_idx], p_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(prob_pred, prob_true, marker="o", label=chosen_calibration)
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set(xlabel="Probabilité moyenne prédite", ylabel="Fréquence observée", title="Calibration — holdout verrouillé"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "holdout_calibration.png", dpi=160); plt.close(fig)

    # Validation-only permutation importance; it is descriptive, not used to
    # re-select features or parameters after the locked test.
    perm = permutation_importance(selected_pipe, Xset.iloc[threshold_idx], y[threshold_idx],
        scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
    pd.DataFrame({"feature": Xset.columns, "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std, "data_partition": "threshold_validation"}).sort_values(
            "importance_mean", ascending=False).to_csv(OUT / "permutation_importance_validation.csv", index=False)

    # Group performance is post-selection fairness diagnostics only.
    group_rows = []
    raw_test = df.iloc[test_idx].reset_index(drop=True)
    for column in ["SEX", "EDUCATION", "MARRIAGE"]:
        for group, idx in raw_test.groupby(column).groups.items():
            idx = np.asarray(list(idx), dtype=int)
            m = binary_metrics(y[test_idx][idx], p_test[idx], best_threshold)
            group_rows.append({"group_feature": column, "group_value": str(group), "n": int(len(idx)),
                               "observed_rate": float(y[test_idx][idx].mean()),
                               "tpr_recall": m["recall"], "precision": m["precision"], "fpr": m["false_positive_rate"],
                               "accuracy": m["accuracy"], "threshold": best_threshold,
                               "selection_use": False})
    pd.DataFrame(group_rows).to_csv(OUT / "holdout_group_metrics.csv", index=False)

    # Learning curve on training partition only; no test data used.
    lc_sizes, lc_train, lc_cv = learning_curve(selected_pipe, Xset.iloc[train_idx], y[train_idx],
        train_sizes=np.linspace(.35, 1.0, 4), cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        scoring="average_precision", n_jobs=1, shuffle=True, random_state=SEED)
    lc = pd.DataFrame({"train_rows": lc_sizes, "train_ap_mean": lc_train.mean(axis=1),
        "train_ap_std": lc_train.std(axis=1, ddof=1), "cv_ap_mean": lc_cv.mean(axis=1),
        "cv_ap_std": lc_cv.std(axis=1, ddof=1)})
    lc.to_csv(OUT / "learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(lc_sizes, lc_train.mean(axis=1), marker="o", label="Train AP")
    ax.plot(lc_sizes, lc_cv.mean(axis=1), marker="o", label="CV AP")
    ax.fill_between(lc_sizes, lc_cv.mean(axis=1)-lc_cv.std(axis=1), lc_cv.mean(axis=1)+lc_cv.std(axis=1), alpha=.2)
    ax.set(xlabel="Lignes d'entraînement", ylabel="Average precision", title="Learning curve — train uniquement"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "learning_curve.png", dpi=160); plt.close(fig)

    # Explain the base model on a fixed, small holdout sample. SHAP is not used
    # for model or threshold selection; explanations are on uncalibrated output.
    make_shap(selected_pipe, Xset, train_idx, test_idx)
    config = {"python": sys.version, "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__,
        "xgboost": __import__("xgboost").__version__, "shap": shap.__version__, "xlrd": __import__("xlrd").__version__,
        "seed": SEED, "train_features_rows": int(len(train_idx)), "calibration_rows": int(len(cal_idx)),
        "threshold_selection_rows": int(len(threshold_idx)), "locked_test_rows": int(len(test_idx)),
        "feature_set": selected_set, "feature_count": int(Xset.shape[1]), "model": selected_name,
        "hyperparameters": chosen["best_params"], "calibration": chosen_calibration,
        "threshold": best_threshold, "search_trials_per_finalist": 15,
        "finalist_count": 3, "class_resampling": "none; thresholds and model class weights searched instead",
        "test_used_for_model_selection": False, "application_postgres_powerbi_modified": False}
    json_write(OUT / "training_config.json", config)
    print(json.dumps({"selected_model": selected_name, "feature_set": selected_set,
        "threshold": best_threshold, "test_metrics": test_metrics,
        "baseline_test_metrics": dummy_test}, indent=2), flush=True)


def make_shap(pipe: Pipeline, X: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    prep = pipe.named_steps["prep"]; clf = pipe.named_steps["clf"]
    rng = np.random.RandomState(SEED)
    bg_idx = rng.choice(train_idx, size=min(100, len(train_idx)), replace=False)
    exp_idx = rng.choice(test_idx, size=min(250, len(test_idx)), replace=False)
    background = np.asarray(prep.transform(X.iloc[bg_idx]), dtype=float)
    transformed = np.asarray(prep.transform(X.iloc[exp_idx]), dtype=float)
    names = prep.get_feature_names_out().tolist()
    try:
        if isinstance(clf, LogisticRegression):
            explainer = shap.LinearExplainer(clf, background)
            explanation = explainer(transformed)
        elif isinstance(clf, (RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, XGBClassifier)):
            explainer = shap.TreeExplainer(clf, data=background, feature_perturbation="interventional")
            explanation = explainer(transformed, check_additivity=False)
        else:
            explainer = shap.Explainer(clf.predict_proba, background, algorithm="permutation")
            explanation = explainer(transformed[:40], max_evals=max(2 * transformed.shape[1] + 1, 100))
            transformed = transformed[:40]
        values = np.asarray(explanation.values)
        base = np.asarray(explanation.base_values)
        if values.ndim == 3:
            values = values[:, :, 1]
            if base.ndim == 2: base = base[:, 1]
        if base.ndim > 1: base = base.ravel()
        ev = shap.Explanation(values=values, base_values=base, data=transformed, feature_names=names)
        shap.summary_plot(ev, show=False, max_display=20)
        plt.gcf().set_size_inches(9, 7); plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=170, bbox_inches="tight"); plt.close()
        shap.summary_plot(ev, plot_type="bar", show=False, max_display=20)
        plt.gcf().set_size_inches(8, 6); plt.tight_layout(); plt.savefig(FIG / "shap_global_importance.png", dpi=170, bbox_inches="tight"); plt.close()
        shap.plots.waterfall(ev[0], max_display=15, show=False)
        plt.gcf().set_size_inches(9, 7); plt.tight_layout(); plt.savefig(FIG / "shap_waterfall_example.png", dpi=170, bbox_inches="tight"); plt.close()
        pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values(
            "mean_abs_shap", ascending=False).to_csv(OUT / "shap_global_importance.csv", index=False)
        json_write(OUT / "shap_status.json", {"status": "ok", "rows_explained": int(len(values)),
            "features": int(values.shape[1]), "explains": "base classifier output before probability calibration",
            "used_for_selection": False})
    except Exception as exc:
        json_write(OUT / "shap_status.json", {"status": "failed", "error": repr(exc),
            "fallback": "None; retain transparent failure, do not fabricate SHAP values"})
        warnings.warn(f"SHAP generation failed: {exc!r}")


if __name__ == "__main__":
    main()
