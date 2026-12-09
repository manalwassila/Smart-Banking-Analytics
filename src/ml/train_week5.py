"""Temporal tuning, calibration, threshold selection and final week-5 evaluation.

All searches use expanding-window folds inside the original training partition.
The original week-4 models and reports are read only. Validation is split into
an early calibration segment and a later model/threshold selection segment. The
final test is scored once, after all choices have been fixed. Because it was
already inspected in week 4, this is not an independent external evaluation.
"""
from __future__ import annotations

import json
import hashlib
import sys
import time
import warnings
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
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, log_loss, precision_score,
    recall_score, roc_auc_score, roc_curve, precision_recall_curve, make_scorer)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.ml.train_model import (BASELINE_FEATURES, DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR, RANDOM_STATE, build_models, chronological_split, load_modeling_data)
from src.ml.model_artifacts import FinalCreditRiskModel, ProbabilityCalibration

W5_MODELS = ROOT / "models" / "week5"
W5_REPORTS = ROOT / "reports" / "week5"
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.20


def temporal_cv_folds(dates: pd.Series, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding date-grouped folds; a date is never divided between folds."""
    values = pd.to_datetime(dates).reset_index(drop=True)
    unique = np.sort(values.unique())
    if len(unique) < n_splits + 2:
        raise ValueError("Nombre insuffisant de dates pour la validation croisée temporelle")
    chunks = np.array_split(unique, n_splits + 1)
    folds = []
    for i in range(1, len(chunks)):
        train_dates = np.concatenate(chunks[:i])
        valid_dates = chunks[i]
        tr = np.flatnonzero(values.isin(train_dates).to_numpy())
        va = np.flatnonzero(values.isin(valid_dates).to_numpy())
        if len(tr) and len(va) and values.iloc[tr].max() < values.iloc[va].min():
            folds.append((tr, va))
    if len(folds) != n_splits:
        raise ValueError("Impossible de créer les plis temporels demandés")
    return folds


def parameter_spaces(xgb_scale_pos_weight: float = 1.0) -> dict[str, list[dict[str, Any]]]:
    """Small, bounded candidate spaces suitable for a local workstation."""
    return {
        "logistic_regression": [
            {"classifier__C": [c], "classifier__penalty": [penalty],
             "classifier__solver": [solver], "classifier__class_weight": [weight]}
            for c, penalty, solver, weight in [
                (.1, "l2", "lbfgs", "balanced"), (1.0, "l2", "lbfgs", None),
                (10.0, "l2", "lbfgs", "balanced"), (.1, "l1", "saga", "balanced"),
                (1.0, "l1", "saga", None), (10.0, "l1", "saga", "balanced"),
            ]
        ],
        "random_forest": [
            {"classifier__n_estimators": [n], "classifier__max_depth": [depth],
             "classifier__min_samples_split": [split], "classifier__min_samples_leaf": [leaf],
             "classifier__max_features": [features], "classifier__class_weight": [weight]}
            for n, depth, split, leaf, features, weight in [
                (180, 8, 10, 5, "sqrt", "balanced_subsample"),
                (250, 10, 10, 8, 0.8, "balanced_subsample"),
                (300, 12, 20, 10, "sqrt", "balanced"),
                (180, 14, 20, 5, 0.8, None),
                (300, None, 10, 10, "sqrt", "balanced_subsample"),
                (220, 8, 2, 3, 0.8, "balanced"),
                (260, 12, 10, 8, "sqrt", None),
                (180, 10, 20, 3, 0.8, "balanced_subsample"),
            ]
        ],
        "xgboost": [
            {"classifier__n_estimators": [n], "classifier__learning_rate": [lr],
             "classifier__max_depth": [depth], "classifier__min_child_weight": [child],
             "classifier__subsample": [sub], "classifier__colsample_bytree": [col],
             "classifier__gamma": [gamma], "classifier__reg_alpha": [alpha],
             "classifier__reg_lambda": [lam],
             "classifier__scale_pos_weight": [max(.1, round(xgb_scale_pos_weight * weight, 5))]}
            for n, lr, depth, child, sub, col, gamma, alpha, lam, weight in [
                (180, .05, 3, 3, .8, .8, 0, 0, 3, .75),
                (250, .04, 4, 5, .8, .8, .1, .1, 5, 1.0),
                (300, .03, 3, 5, .9, .8, .2, .5, 5, 1.25),
                (180, .06, 5, 3, .8, .7, .1, 0, 3, .75),
                (250, .05, 4, 8, .7, .9, .2, .1, 8, 1.0),
                (300, .04, 5, 5, .8, .8, .3, .5, 8, 1.25),
                (220, .03, 4, 3, .9, .7, 0, 1, 5, 1.0),
                (180, .05, 3, 8, .7, .8, .2, 0, 10, 1.25),
            ]
        ],
    }


def metric_record(y: pd.Series, p: np.ndarray, threshold: float) -> dict[str, Any]:
    yv = np.asarray(y, dtype=int)
    pv = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    pred = (pv >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(yv, pred)),
        "precision_default": float(precision_score(yv, pred, zero_division=0)),
        "recall_default": float(recall_score(yv, pred, zero_division=0)),
        "f1_default": float(f1_score(yv, pred, zero_division=0)),
        "f2_default": float(fbeta_score(yv, pred, beta=2, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "roc_auc": float(roc_auc_score(yv, pv)),
        "pr_auc": float(average_precision_score(yv, pv)),
        "brier_score": float(brier_score_loss(yv, pv)),
        "log_loss": float(log_loss(yv, pv, labels=[0, 1])),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_table(y: pd.Series, p: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in np.round(np.arange(.05, .951, .005), 3):
        item = metric_record(y, p, float(threshold))
        rows.append({k: item[k] for k in ("threshold", "precision_default", "recall_default",
            "f1_default", "f2_default", "false_positive_rate", "false_negative_rate")})
    return pd.DataFrame(rows)


def _calibration_plot(y: pd.Series, probabilities: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibration idéale")
    for name, p in probabilities.items():
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.set(xlabel="Probabilité moyenne prédite", ylabel="Fréquence observée",
           title="Calibration sur la fenêtre de validation d’évaluation")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def run_week5(data_dir: Path = DEFAULT_DATA_DIR, models_dir: Path = W5_MODELS,
              reports_dir: Path = W5_REPORTS, n_iter: int = 6,
              run_test: bool = True) -> dict[str, Any]:
    if n_iter < 1:
        raise ValueError("n_iter doit être strictement positif")
    models_dir.mkdir(parents=True, exist_ok=True); reports_dir.mkdir(parents=True, exist_ok=True)
    X, y, dates = load_modeling_data(data_dir)
    splits = chronological_split(X, y, dates)
    train, val = splits["train"], splits["validation"]
    folds = temporal_cv_folds(train["dates"], n_splits=3)
    cal_dates = np.sort(val["dates"].unique())
    cal_boundary = pd.Timestamp(cal_dates[max(1, int(len(cal_dates) * .45))])
    cal_mask = val["dates"] < cal_boundary
    select_mask = ~cal_mask
    X_cal, y_cal = val["X"].loc[cal_mask], val["y"].loc[cal_mask]
    X_sel, y_sel = val["X"].loc[select_mask], val["y"].loc[select_mask]
    if y_cal.nunique() != 2 or y_sel.nunique() != 2:
        raise ValueError("Les segments calibration et sélection doivent contenir les deux classes")

    # Work on a positional copy for RandomizedSearchCV; CV folds were generated in matching order.
    Xtr = train["X"].reset_index(drop=True); ytr = train["y"].reset_index(drop=True)
    base = build_models(Xtr, ytr, RANDOM_STATE)
    train_scale_pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())
    spaces = parameter_spaces(train_scale_pos_weight)
    search_cv = [(tr, va) for tr, va in folds]
    scorer = make_scorer(fbeta_score, beta=2, zero_division=0)
    before = {}
    optimized = {}
    search_details = {}
    fit_times = {}
    for name, estimator in base.items():
        started = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=estimator, param_distributions=spaces[name],
            n_iter=min(n_iter, len(spaces[name])), scoring=scorer,
            cv=search_cv, refit=True, random_state=RANDOM_STATE, n_jobs=1,
            return_train_score=True, error_score="raise", verbose=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(Xtr, ytr)
        fit_times[name] = time.perf_counter() - started
        optimized[name] = search.best_estimator_
        search_details[name] = {
            "best_params": search.best_params_, "best_cv_f2": float(search.best_score_),
            "cv_results": [{"params": params, "mean_train_f2": float(tr),
                "mean_validation_f2": float(vl), "std_validation_f2": float(sd)}
                for params, tr, vl, sd in zip(search.cv_results_["params"],
                    search.cv_results_["mean_train_score"], search.cv_results_["mean_test_score"],
                    search.cv_results_["std_test_score"])],
            "best_index": int(search.best_index_),
            "search_fit_seconds": float(fit_times[name]),
            "selected_fold_train_minus_validation_f2": float(search.cv_results_["mean_train_score"][search.best_index_] - search.best_score_),
        }
        # Week-4 baseline artefacts are used only for a validation comparison and never overwritten.
        baseline_path = DEFAULT_MODELS_DIR / f"{name}.joblib"
        baseline = joblib.load(baseline_path)
        before[name] = baseline.predict_proba(val["X"])[:, 1]

    calibration_candidates: dict[str, dict[str, Any]] = {}
    selection_rows = []
    val_calibrated_probabilities = {}
    all_threshold_tables = []
    calibration_eval = {}
    calibration_rows = []
    all_calibration_probabilities = {}
    for name, model in optimized.items():
        p_cal = model.predict_proba(X_cal)[:, 1]
        raw_sel = model.predict_proba(X_sel)[:, 1]
        candidates = []
        for method in ("none", "sigmoid", "isotonic"):
            calibrator = ProbabilityCalibration.fit(method, p_cal, y_cal)
            calibrated_sel = calibrator.transform(raw_sel)
            scores = metric_record(y_sel, calibrated_sel, .5)
            candidates.append((scores["brier_score"], method, calibrator, calibrated_sel, scores))
            all_calibration_probabilities[f"{name} — {method}"] = calibrated_sel
            calibration_rows.append({"model": name, "method": method, **scores,
                "calibration_fit_rows": int(len(y_cal)), "assessment_rows": int(len(y_sel))})
        # Choose calibration by later chronological validation Brier score.
        _, method, calibrator, p_sel, cal_metrics = min(candidates, key=lambda x: (x[0], x[1]))
        curve = threshold_table(y_sel, p_sel)
        curve.insert(0, "model", name); curve.insert(1, "calibration", method)
        all_threshold_tables.append(curve)
        # A transparent validation-only alert budget avoids selecting an unusably noisy rule.
        eligible = curve.loc[curve.false_positive_rate <= MAX_VALIDATION_FALSE_POSITIVE_RATE]
        if eligible.empty:
            eligible = curve.loc[curve.false_positive_rate.eq(curve.false_positive_rate.min())]
        # F2 is maximized subject to the explicit experimental false-alert constraint.
        best = eligible.sort_values(["f2_default", "precision_default", "threshold"],
                                 ascending=[False, False, False]).iloc[0]
        threshold = float(best["threshold"])
        selected_metrics = metric_record(y_sel, p_sel, threshold)
        selection_rows.append({"model": name, "calibration": method, **selected_metrics,
            "selected_by_validation": True, "fit_seconds_search_plus_refit": fit_times[name],
            "cv_f2_std": search_details[name]["cv_results"][search_details[name]["best_index"]]["std_validation_f2"],
            "cv_train_minus_validation_f2": search_details[name]["selected_fold_train_minus_validation_f2"]})
        calibration_candidates[name] = {"model": model, "calibrator": calibrator,
            "method": method, "threshold": threshold, "validation_metrics": selected_metrics,
            "validation_probabilities": p_sel, "threshold_table": curve}
        val_calibrated_probabilities[name] = p_sel
        calibration_eval[name] = {method_name: metric_record(y_sel, calibrated, .5)
            for _, method_name, _, calibrated, _ in candidates}

    selection = pd.DataFrame(selection_rows).sort_values(
        ["f2_default", "recall_default", "pr_auc", "brier_score"],
        ascending=[False, False, False, True]).reset_index(drop=True)
    final_name = str(selection.iloc[0]["model"])
    final_candidate = calibration_candidates[final_name]
    dataset_digest = hashlib.sha256()
    for source_name in ("credit_applications.csv", "financial_profiles.csv"):
        dataset_digest.update((data_dir / source_name).read_bytes())
    version_payload = json.dumps({"base": "week5-1.0.0", "model": final_name,
        "params": search_details[final_name]["best_params"], "calibration": final_candidate["method"],
        "threshold": final_candidate["threshold"], "features": BASELINE_FEATURES,
        "data_sha256": dataset_digest.hexdigest(), "random_state": RANDOM_STATE},
        sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    model_version = "week5-1.0.0-" + hashlib.sha256(version_payload).hexdigest()[:10]
    final = FinalCreditRiskModel(final_candidate["model"], final_candidate["calibrator"],
        final_candidate["threshold"], BASELINE_FEATURES,
        model_name=final_name, version=model_version,
        hyperparameters=search_details[final_name]["best_params"], random_state=RANDOM_STATE,
        trained_at=pd.Timestamp.now(tz="UTC").isoformat())

    # Validation before/after is computed on the same later validation window.
    comparison_rows = []
    for name in optimized:
        for state, p, threshold in (("baseline_week4", before[name][select_mask.to_numpy()], .5),
                                    ("optimized_week5", val_calibrated_probabilities[name],
                                     calibration_candidates[name]["threshold"])):
            comparison_rows.append({"model": name, "version": state,
                **metric_record(y_sel, p, threshold)})
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(reports_dir / "before_after_validation.csv", index=False)
    selection.to_csv(reports_dir / "model_selection_validation.csv", index=False)
    pd.DataFrame([{"model": name, **detail} for name, detail in search_details.items()]).to_json(
        reports_dir / "hyperparameter_search.json", orient="records", indent=2)
    pd.concat(all_threshold_tables, ignore_index=True).to_csv(reports_dir / "threshold_analysis.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(reports_dir / "calibration_validation.csv", index=False)

    # Plots are validation-only until final settings are locked.
    for name, table in ((name, calibration_candidates[name]["threshold_table"]) for name in optimized):
        fig, ax = plt.subplots(figsize=(8, 5))
        for col, label in (("precision_default", "Précision"), ("recall_default", "Recall"),
                           ("f1_default", "F1"), ("f2_default", "F2")):
            ax.plot(table.threshold, table[col], label=label)
        ax.plot(table.threshold, table.false_positive_rate, "--", label="Taux faux positifs")
        ax.plot(table.threshold, table.false_negative_rate, "--", label="Taux faux négatifs")
        ax.set(xlabel="Seuil", ylabel="Score / taux", ylim=(0, 1), title=f"Seuils validation — {name} / {calibration_candidates[name]['method']}")
        ax.legend(ncol=2); fig.tight_layout(); fig.savefig(reports_dir / f"thresholds_{name}.png", dpi=150); plt.close(fig)
    _calibration_plot(y_sel, all_calibration_probabilities, reports_dir / "calibration_validation.png")
    comparison.pivot(index="model", columns="version", values="f2_default").plot(kind="bar", rot=0, title="F2 validation avant/après")
    plt.ylabel("F2 défaut"); plt.tight_layout(); plt.savefig(reports_dir / "before_after_validation.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, p in before.items():
        p_sel = p[select_mask.to_numpy()]
        fpr, tpr, _ = roc_curve(y_sel, p_sel)
        ax.plot(fpr, tpr, linestyle="--", alpha=.65, label=f"{name} baseline (AUC={roc_auc_score(y_sel, p_sel):.3f})")
        p_opt = val_calibrated_probabilities[name]
        fpr, tpr, _ = roc_curve(y_sel, p_opt)
        ax.plot(fpr, tpr, label=f"{name} optimisé (AUC={roc_auc_score(y_sel, p_opt):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="Taux faux positifs", ylabel="Recall", title="ROC validation — baseline et optimisé")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(reports_dir / "before_after_roc_validation.png", dpi=150); plt.close(fig)
    best_gap = pd.DataFrame([{"model": name,
        "cv_train_f2": detail["cv_results"][detail["best_index"]]["mean_train_f2"],
        "cv_validation_f2": detail["best_cv_f2"]} for name, detail in search_details.items()])
    best_gap.to_csv(reports_dir / "overfit_cv_summary.csv", index=False)
    ax = best_gap.set_index("model")[["cv_train_f2", "cv_validation_f2"]].plot(kind="bar", rot=0, title="F2 CV temporel — train vs validation")
    ax.set_ylabel("F2"); plt.tight_layout(); plt.savefig(reports_dir / "overfit_cv_summary.png", dpi=150); plt.close()

    # One final test evaluation after model, calibrator and threshold are locked.
    final_test = None
    if run_test:
        p_test = final.predict_proba(splits["test"]["X"])[:, 1]
        final_test = metric_record(splits["test"]["y"], p_test, final.threshold)
        final_test.update({"model": final_name, "calibration": final.calibrator.method,
            "version": model_version, "test_dates_start": splits["test"]["dates"].min().date().isoformat(),
            "test_dates_end": splits["test"]["dates"].max().date().isoformat(),
            "test_previously_consulted_week4": True})
        pd.DataFrame([final_test]).to_csv(reports_dir / "final_test_metrics.csv", index=False)
        fpr, tpr, _ = roc_curve(splits["test"]["y"], p_test)
        fig, ax = plt.subplots(figsize=(6, 5)); ax.plot(fpr, tpr, label=f"{final_name} ({final_test['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set(xlabel="Taux faux positifs", ylabel="Recall", title="ROC — test final verrouillé"); ax.legend(); fig.tight_layout(); fig.savefig(reports_dir / "final_roc_test.png", dpi=150); plt.close(fig)
        cm = confusion_matrix(splits["test"]["y"], (p_test >= final.threshold).astype(int), labels=[0, 1])
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay(cm, display_labels=["Sans défaut", "Défaut"]).plot(colorbar=False)
        plt.tight_layout(); plt.savefig(reports_dir / "final_confusion_test.png", dpi=150); plt.close()
        application_ids = pd.read_csv(data_dir / "credit_applications.csv")["SK_ID_CURR"]
        pd.DataFrame({"SK_ID_CURR": application_ids.iloc[splits["test"]["y"].index].to_numpy(),
            "y_true": splits["test"]["y"].to_numpy(), "probability_default": p_test,
            "predicted_default": (p_test >= final.threshold).astype(int),
            "APPLICATION_DATE": splits["test"]["dates"].astype(str).to_numpy()}).to_csv(reports_dir / "final_test_predictions.csv", index=False)

    # Validation selection predictions used for SHAP/errors, not the final test.
    p_selection = final.predict_proba(X_sel)[:, 1]
    val_predictions = X_sel.copy()
    application_ids = pd.read_csv(data_dir / "credit_applications.csv")["SK_ID_CURR"]
    val_predictions.insert(0, "SK_ID_CURR", application_ids.iloc[X_sel.index].to_numpy())
    val_predictions["y_true"] = y_sel.to_numpy(); val_predictions["probability_default"] = p_selection
    val_predictions["predicted_default"] = (p_selection >= final.threshold).astype(int)
    val_predictions["APPLICATION_DATE"] = val["dates"].loc[X_sel.index].astype(str).to_numpy()
    val_predictions.to_csv(reports_dir / "validation_predictions.csv", index=False)
    joblib.dump(final, models_dir / "final_model.joblib")
    # All tuned model+calibrator objects are preserved separately for comparison.
    for name, item in calibration_candidates.items():
        joblib.dump({"pipeline": item["model"], "calibrator": item["calibrator"],
            "threshold": item["threshold"], "features": BASELINE_FEATURES,
            "model_name": name, "version": model_version,
            "hyperparameters": search_details[name]["best_params"],
            "random_state": RANDOM_STATE}, models_dir / f"{name}_optimized.joblib")
    config = {
        "version": model_version, "release_base_version": "week5-1.0.0",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "selected_model": final_name, "selected_calibration": final.calibrator.method,
        "threshold": final.threshold, "threshold_objective": "maximum F2 on later validation segment subject to validation false-positive rate <= 0.20; ties prefer precision then higher threshold",
        "validation_false_positive_rate_cap": MAX_VALIDATION_FALSE_POSITIVE_RATE,
        "experimental_risk_bands": {"low_below": .10, "intermediate_below": .30, "high_from": .30},
        "features": BASELINE_FEATURES, "forbidden_features": ["TARGET", "TARGET_LABEL", "SK_ID_CURR", "APPLICATION_DATE"],
        "split": {k: {"rows": int(len(v["y"])), "positive": int(v["y"].sum()),
            "positive_rate": float(v["y"].mean()), "date_start": v["dates"].min().date().isoformat(),
            "date_end": v["dates"].max().date().isoformat()} for k, v in splits.items()},
        "validation_windows": {"calibration": {"rows": len(y_cal), "start": X_cal.index.min(), "end": X_cal.index.max()},
            "model_selection_threshold": {"rows": len(y_sel), "start_date": val["dates"].loc[X_sel.index].min().date().isoformat(),
            "end_date": val["dates"].loc[X_sel.index].max().date().isoformat()}},
        "search": {"method": "RandomizedSearchCV", "scoring": "F2", "n_iter_per_model": n_iter,
            "temporal_expanding_folds": 3, "outer_split": "same week4 chronological 60/20/20", "random_state": RANDOM_STATE},
        "models": search_details, "calibration_validation": calibration_eval,
        "selection_validation": selection_rows, "final_test": final_test,
        "test_limit": "The week-4 test was already inspected; this week-5 final result is not an independent validation.",
        "postgresql_status": "not tested here; check local connection independently",
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    (reports_dir / "week5_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    return {"selection": selection, "final_model": final, "final_test": final_test,
        "search_details": search_details, "splits": splits, "validation_selection_X": X_sel,
        "validation_selection_y": y_sel, "validation_selection_probabilities": p_selection,
        "before_after": comparison}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-iter", type=int, default=6, help="Nombre de candidats évalués par modèle (défaut: 6)")
    parser.add_argument("--no-test", action="store_true", help="Construire/choisir sans scorer le jeu test")
    args = parser.parse_args()
    result = run_week5(n_iter=args.n_iter, run_test=not args.no_test)
    print(result["selection"].to_string(index=False))
    print(f"Modèle retenu sur validation: {result['final_model'].pipeline.named_steps['classifier'].__class__.__name__}; seuil={result['final_model'].threshold:.3f}; calibration={result['final_model'].calibrator.method}")
    if result["final_test"]:
        print("Evaluation test unique (test déjà consulté semaine 4):")
        print(json.dumps(result["final_test"], indent=2))
