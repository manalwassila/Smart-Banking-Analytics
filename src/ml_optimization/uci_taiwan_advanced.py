"""Resumable, group-aware Week 8 optimization on the UCI Taiwan dataset.

This module deliberately never scores the old 6,000-row holdout. All data
selection and tuning use the original development indices only.
"""
from __future__ import annotations

import hashlib
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import time
import warnings
from pathlib import Path

import catboost
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, fbeta_score, accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split, GridSearchCV, RandomizedSearchCV, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from scipy.stats import randint, loguniform
from xgboost import XGBClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from threadpoolctl import threadpool_limits

from uci_taiwan_experiment import (
    CATEGORICAL, RAW_SET, SEED, engineer, read_source,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "week8" / "uci_taiwan" / "advanced"
FIG = OUT / "figures"
MODEL_OUT = ROOT / "models" / "uci_taiwan" / "advanced"
SPLIT_SEED = 2026
FOLD_COUNT = 3
THREADS = 1


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    categorical = [c for c in CATEGORICAL if c in x.columns]
    numeric = [c for c in x.columns if c not in categorical]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32))]), categorical),
    ], sparse_threshold=0.0)


def profile_groups(x: pd.DataFrame) -> np.ndarray:
    # IDs and TARGET are intentionally excluded from group identity.
    return pd.util.hash_pandas_object(x[RAW_SET].astype("string"), index=False).to_numpy(dtype="uint64")


def get_context():
    frame = read_source()
    target = frame.TARGET.astype("int8").to_numpy()
    all_indices = np.arange(len(frame))
    dev, locked = train_test_split(all_indices, test_size=.20, random_state=SEED, stratify=target)
    train, validation = train_test_split(dev, test_size=.25, random_state=SEED + 1, stratify=target[dev])
    calibration, threshold = train_test_split(validation, test_size=.50, random_state=SEED + 2, stratify=target[validation])
    dev_indices = np.sort(np.r_[train, calibration, threshold])
    x_engineered, _ = engineer(frame)
    x_raw = x_engineered[RAW_SET].copy()
    x_all = x_engineered.copy()
    groups = profile_groups(frame)

    # Audit profile overlap in the old split using predictors only. Never read
    # holdout labels here; these indices are used only to report feature overlap.
    part_idx = {"train": train, "calibration": calibration, "threshold_validation": threshold, "locked_holdout": locked}
    duplicated = pd.Series(groups).value_counts()
    dup_hashes = set(duplicated[duplicated > 1].index.tolist())
    crossing = []
    for gh in dup_hashes:
        loc = np.flatnonzero(groups == gh)
        present = [name for name, indices in part_idx.items() if np.intersect1d(loc, indices, assume_unique=True).size]
        if len(present) > 1:
            crossing.append({"profile_hash": str(int(gh)), "n_rows": int(len(loc)), "old_partitions": present})

    cv = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=SPLIT_SEED)
    folds = list(cv.split(x_raw.iloc[dev_indices], target[dev_indices], groups[dev_indices]))
    fold_rows = []
    for fold_no, (tr, va) in enumerate(folds, 1):
        tr_ids, va_ids = dev_indices[tr], dev_indices[va]
        common = set(groups[tr_ids]).intersection(groups[va_ids])
        if common:
            raise AssertionError(f"Identical profile crossed grouped fold {fold_no}")
        fold_rows.append({"fold": fold_no, "train_rows": len(tr_ids), "validation_rows": len(va_ids),
                          "train_prevalence": float(target[tr_ids].mean()),
                          "validation_prevalence": float(target[va_ids].mean()),
                          "profile_group_overlap": 0})
    audit = {
        "protocol": "development only; prior 6,000-row holdout excluded from all fit/scoring; grouped by exact 23 source predictors",
        "development_rows": int(len(dev_indices)), "locked_holdout_rows_excluded": int(len(locked)),
        "profile_group_count_in_full_source": int(pd.Series(groups).nunique()),
        "rows_in_duplicate_profiles_beyond_first": int((duplicated[duplicated > 1] - 1).sum()),
        "duplicate_profile_group_count": int((duplicated > 1).sum()),
        "duplicate_groups_crossing_old_partitions": len(crossing),
        "observations_in_crossing_groups": int(sum(item["n_rows"] for item in crossing)),
        "crossing_group_examples": crossing[:25],
        "new_folds": fold_rows,
        "features_used_for_group_identity": RAW_SET,
        "target_used_for_group_identity": False,
        "threads": THREADS,
        "versions": {"python": sys.version.split()[0], "sklearn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__, "catboost": catboost.__version__,
            "lightgbm": lgb.__version__, "optuna": optuna.__version__,
            "imbalanced_learn": __import__("imblearn").__version__},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "profile_group_split_audit.json", audit)
    pd.DataFrame(fold_rows).to_csv(OUT / "grouped_cv_folds.csv", index=False)
    return frame, target, dev_indices, groups, folds, {"raw23": x_raw, "engineered67": x_all}


def build_model(name: str, params: dict | None = None, weighted: bool = False):
    p = dict(params or {})
    if name == "LogisticRegression":
        p.setdefault("C", 1.0); p.setdefault("max_iter", 2000)
        p.setdefault("class_weight", "balanced" if weighted else None)
        return LogisticRegression(solver="lbfgs", random_state=SEED, **p)
    if name == "RandomForest":
        p.setdefault("n_estimators", 250); p.setdefault("max_features", "sqrt"); p.setdefault("min_samples_leaf", 5)
        p.setdefault("class_weight", "balanced_subsample" if weighted else None)
        return RandomForestClassifier(n_jobs=THREADS, random_state=SEED, **p)
    if name == "ExtraTrees":
        p.setdefault("n_estimators", 250); p.setdefault("max_features", "sqrt"); p.setdefault("min_samples_leaf", 5)
        p.setdefault("class_weight", "balanced" if weighted else None)
        return ExtraTreesClassifier(n_jobs=THREADS, random_state=SEED, **p)
    if name == "HistGradientBoosting":
        p.setdefault("max_iter", 250); p.setdefault("learning_rate", .06); p.setdefault("max_leaf_nodes", 15)
        p.setdefault("l2_regularization", 1.0); p.setdefault("early_stopping", True)
        p.setdefault("class_weight", "balanced" if weighted else None)
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if name == "XGBoost":
        p.setdefault("n_estimators", 600); p.setdefault("max_depth", 3); p.setdefault("learning_rate", .04)
        p.setdefault("subsample", .8); p.setdefault("colsample_bytree", .8); p.setdefault("reg_lambda", 5.0)
        p.setdefault("reg_alpha", .1); p.setdefault("scale_pos_weight", 2.53 if weighted else 1.0)
        p.update({"n_jobs": THREADS, "tree_method": "hist", "eval_metric": "aucpr", "verbosity": 0,
                  "random_state": SEED})
        return XGBClassifier(**p)
    if name == "CatBoost":
        p.setdefault("iterations", 700); p.setdefault("depth", 6); p.setdefault("learning_rate", .04)
        p.setdefault("l2_leaf_reg", 5.0); p.setdefault("auto_class_weights", "Balanced" if weighted else None)
        p.update({"loss_function": "Logloss", "eval_metric": "AUC", "thread_count": THREADS,
                  "random_seed": SEED, "verbose": False, "allow_writing_files": False})
        return CatBoostClassifier(**p)
    if name == "LightGBM":
        p.setdefault("n_estimators", 700); p.setdefault("num_leaves", 15); p.setdefault("max_depth", -1)
        p.setdefault("learning_rate", .04); p.setdefault("subsample", .8); p.setdefault("colsample_bytree", .8)
        p.setdefault("reg_lambda", 5.0); p.setdefault("reg_alpha", .1)
        p.setdefault("subsample_freq", 1)
        p.setdefault("class_weight", "balanced" if weighted else None)
        p.update({"n_jobs": THREADS, "verbosity": -1, "random_state": SEED})
        return LGBMClassifier(**p)
    raise ValueError(name)


def get_sampler(name: str, seed: int = SEED):
    if name == "none": return None
    if name == "random_over": return RandomOverSampler(random_state=seed)
    if name == "random_under": return RandomUnderSampler(random_state=seed)
    if name == "smotenc": return SMOTENC(categorical_features=[c for c in CATEGORICAL], random_state=seed, k_neighbors=5)
    raise ValueError(name)


def metrics(y: np.ndarray, probability: np.ndarray, threshold: float = .5) -> dict:
    y = np.asarray(y, dtype=np.int8); probability = np.asarray(probability, dtype=float)
    pred = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)), "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)), "pr_auc": float(average_precision_score(y, probability)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "false_positive_rate": float(fp / (fp + tn)) if tn + fp else 0.0}


def model_fit_predict(name: str, x_train: pd.DataFrame, y_train: np.ndarray, group_train: np.ndarray,
                      x_valid: pd.DataFrame, y_valid: np.ndarray, group_valid: np.ndarray,
                      params: dict | None = None, weighted: bool = False, sampler_name: str = "none"):
    sampler = get_sampler(sampler_name)
    x_fit = x_train.copy(); y_fit = np.asarray(y_train, dtype=np.int8)
    if sampler is not None:
        # Impute from this outer training fold only before neighbor based
        # sampling. SMOTENC cannot accept NaNs; categorical columns use the
        # fold's mode and numeric/derived columns use the fold median.
        x_fit = x_fit.replace([np.inf, -np.inf], np.nan)
        for col in x_fit.columns:
            if x_fit[col].isna().any():
                if col in CATEGORICAL:
                    modes = x_fit[col].mode(dropna=True)
                    fill_value = modes.iloc[0] if len(modes) else 0
                else:
                    fill_value = x_fit[col].median()
                    if pd.isna(fill_value): fill_value = 0
                x_fit[col] = x_fit[col].fillna(fill_value)
        x_fit, y_fit = sampler.fit_resample(x_fit, y_fit)

    # CatBoost consumes the mixed DataFrame directly, retaining categories.
    if name == "CatBoost":
        cat_cols = [c for c in CATEGORICAL if c in x_fit.columns]
        p = dict(params or {})
        model = build_model(name, p, weighted)
        use_es = sampler_name == "none"
        eval_x, eval_y = None, None
        if use_es and len(set(group_train)) >= 4:
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SPLIT_SEED)
            inner_tr, inner_va = next(inner.split(x_train, y_train, group_train))
            x_fit, y_fit = x_train.iloc[inner_tr], y_train[inner_tr]
            eval_x, eval_y = x_train.iloc[inner_va], y_train[inner_va]
            model.fit(x_fit, y_fit, cat_features=cat_cols, eval_set=(eval_x, eval_y),
                      early_stopping_rounds=35, verbose=False)
            iters = max(1, int(model.best_iteration_ or 0) + 1)
            p["iterations"] = iters
            model = build_model(name, p, weighted)
            model.fit(x_train, y_train, cat_features=cat_cols, verbose=False)
        else:
            model.fit(x_fit, y_fit, cat_features=cat_cols, verbose=False)
        pv = model.predict_proba(x_valid)[:, 1]
        pt = model.predict_proba(x_train)[:, 1]
        return pv, pt, model, {"best_iteration": int(getattr(model, "tree_count_", 0))}

    prep = make_preprocessor(x_fit)
    x_train_p = prep.fit_transform(x_fit)
    x_valid_p = prep.transform(x_valid)
    x_train_all_p = prep.transform(x_train)
    p = dict(params or {})
    best_it = None
    # Early-stop models use a group-disjoint inner fold from outer training;
    # outer validation is never passed to fit/early stopping.
    if sampler_name == "none" and name in {"XGBoost", "LightGBM"} and len(set(group_train)) >= 4:
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SPLIT_SEED)
        inner_tr, inner_va = next(inner.split(x_train, y_train, group_train))
        inner_prep = make_preprocessor(x_train.iloc[inner_tr])
        xx = inner_prep.fit_transform(x_train.iloc[inner_tr]); xv = inner_prep.transform(x_train.iloc[inner_va])
        early = build_model(name, p, weighted)
        if name == "XGBoost":
            early.set_params(early_stopping_rounds=35)
            early.fit(xx, y_train[inner_tr], eval_set=[(xv, y_train[inner_va])], verbose=False)
            best_it = int(getattr(early, "best_iteration", 0)) + 1
            p["n_estimators"] = max(1, best_it)
        else:
            early.fit(xx, y_train[inner_tr], eval_set=[(xv, y_train[inner_va])],
                      callbacks=[early_stopping(35, verbose=False), log_evaluation(0)])
            best_it = int(getattr(early, "best_iteration_", 0) or p.get("n_estimators", 700))
            p["n_estimators"] = max(1, best_it)
    model = build_model(name, p, weighted)
    model.fit(x_train_p, y_fit)
    pv = model.predict_proba(x_valid_p)[:, 1]
    pt = model.predict_proba(x_train_all_p)[:, 1]
    return pv, pt, model, {"best_iteration": best_it, "preprocessor": prep}


def stable_config_id(config: dict) -> str:
    raw = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def screen():
    frame, y, dev, groups, folds, feature_sets = get_context()
    names = ["LogisticRegression", "RandomForest", "XGBoost", "HistGradientBoosting", "ExtraTrees", "CatBoost", "LightGBM"]
    config_path = OUT / "screen_configs.jsonl"
    fold_path = OUT / "screen_fold_results.csv"
    summary_path = OUT / "screen_summary.csv"
    if not config_path.exists():
        with config_path.open("w", encoding="utf-8") as f:
            for feature_set in feature_sets:
                for model in names:
                    cfg = {"stage": "screen", "feature_set": feature_set, "model": model,
                           "weighted": False, "sampler": "none", "params": {}}
                    f.write(json.dumps({"config_id": stable_config_id(cfg), **cfg}, ensure_ascii=False) + "\n")
    configs = [json.loads(line) for line in config_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    finished = set()
    if summary_path.exists(): finished = set(pd.read_csv(summary_path).config_id.astype(str))
    for cfg in configs:
        cid = cfg["config_id"]
        if cid in finished:
            continue
        fold_rows = []
        existing = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
        done_folds = set(existing.loc[existing.config_id.astype(str) == cid, "fold"].astype(int)) if len(existing) else set()
        print(f"START screen {cfg['feature_set']} / {cfg['model']}; completed folds={sorted(done_folds)}", flush=True)
        for fold_no, (tr_local, va_local) in enumerate(folds, 1):
            if fold_no in done_folds: continue
            tr_ids, va_ids = dev[tr_local], dev[va_local]
            x = feature_sets[cfg["feature_set"]]
            t0 = time.perf_counter()
            with threadpool_limits(limits=THREADS):
                p_val, p_train, model, fitmeta = model_fit_predict(cfg["model"], x.iloc[tr_ids], y[tr_ids], groups[tr_ids],
                    x.iloc[va_ids], y[va_ids], groups[va_ids], params=cfg["params"], weighted=cfg["weighted"], sampler_name=cfg["sampler"])
            m = metrics(y[va_ids], p_val)
            m_train = metrics(y[tr_ids], p_train)
            row = {"config_id": cid, "fold": fold_no, "feature_set": cfg["feature_set"], "model": cfg["model"],
                   "validation_rows": len(va_ids), "fit_seconds": time.perf_counter()-t0,
                   "train_ap": m_train["pr_auc"], "train_roc_auc": m_train["roc_auc"],
                   "validation_ap": m["pr_auc"], "validation_roc_auc": m["roc_auc"],
                   "validation_accuracy_05": m["accuracy"], "validation_precision_05": m["precision"],
                   "validation_recall_05": m["recall"], "validation_f1_05": m["f1"], "validation_f2_05": m["f2"],
                   "best_iteration": fitmeta.get("best_iteration"), "weighted": cfg["weighted"], "sampler": cfg["sampler"]}
            append_csv(fold_path, row); fold_rows.append(row)
            print(f"DONE {cfg['model']} {cfg['feature_set']} fold={fold_no} AP={m['pr_auc']:.5f} seconds={row['fit_seconds']:.1f}", flush=True)
        existing = pd.read_csv(fold_path)
        block = existing[existing.config_id.astype(str) == cid]
        summary = {"config_id": cid, "stage": "screen", "feature_set": cfg["feature_set"], "model": cfg["model"],
                   "weighted": cfg["weighted"], "sampler": cfg["sampler"], "folds": int(block.fold.nunique()),
                   "validation_ap_mean": float(block.validation_ap.mean()), "validation_ap_std": float(block.validation_ap.std(ddof=1)),
                   "validation_roc_auc_mean": float(block.validation_roc_auc.mean()),
                   "validation_accuracy_05_mean": float(block.validation_accuracy_05.mean()),
                   "validation_precision_05_mean": float(block.validation_precision_05.mean()),
                   "validation_recall_05_mean": float(block.validation_recall_05.mean()),
                   "validation_f1_05_mean": float(block.validation_f1_05.mean()),
                   "validation_f2_05_mean": float(block.validation_f2_05.mean()),
                   "train_ap_mean": float(block.train_ap.mean()), "train_roc_auc_mean": float(block.train_roc_auc.mean()),
                   "generalization_gap_ap": float(block.train_ap.mean()-block.validation_ap.mean()),
                   "fit_seconds_sum": float(block.fit_seconds.sum()), "params_json": json.dumps(cfg["params"]),
                   "use_test": False}
        append_csv(summary_path, summary)
        finished.add(cid)
        print(f"CHECKPOINTED {cfg['model']} {cfg['feature_set']} AP_CV={summary['validation_ap_mean']:.5f}", flush=True)
    ranked = pd.read_csv(summary_path).sort_values("validation_ap_mean", ascending=False)
    ranked.to_csv(OUT / "screen_summary_ranked.csv", index=False)
    print(ranked.head(12).to_string(index=False), flush=True)


def run_searchcv_config(method: str, params: dict, x_dev: pd.DataFrame, y_dev: np.ndarray,
                        groups_dev: np.ndarray, cv, config_id: str, results_path: Path) -> dict:
    """Run exactly one candidate per SearchCV call, then checkpoint it."""
    if results_path.exists():
        completed = set(pd.read_csv(results_path).config_id.astype(str))
        if config_id in completed:
            return pd.read_csv(results_path).query("config_id == @config_id").iloc[-1].to_dict()
    pipeline = Pipeline([("prep", make_preprocessor(x_dev)), ("model", build_model("LightGBM"))])
    singleton = {f"model__{k}": [v] for k, v in params.items()}
    common = dict(estimator=pipeline, scoring="average_precision", cv=cv, refit=False,
                  n_jobs=THREADS, return_train_score=True, error_score="raise")
    t0 = time.perf_counter()
    with threadpool_limits(limits=THREADS):
        if method == "GridSearchCV":
            search = GridSearchCV(param_grid=singleton, **common)
        elif method == "RandomizedSearchCV":
            search = RandomizedSearchCV(param_distributions=singleton, n_iter=1,
                random_state=SPLIT_SEED, **common)
        else:
            raise ValueError(method)
        search.fit(x_dev, y_dev, groups=groups_dev)
    scores = search.cv_results_
    row = {"config_id": config_id, "method": method, "model": "LightGBM", "feature_set": "engineered67",
           "mean_cv_ap": float(scores["mean_test_score"][0]), "std_cv_ap": float(scores["std_test_score"][0]),
           "mean_train_ap": float(scores["mean_train_score"][0]), "fit_seconds": time.perf_counter()-t0,
           "params_json": json.dumps(params, sort_keys=True), "completed": True, "use_test": False}
    append_csv(results_path, row)
    print(f"CHECKPOINTED {method} config={config_id} CV_AP={row['mean_cv_ap']:.5f} seconds={row['fit_seconds']:.1f}", flush=True)
    return row


def tune():
    frame, y, dev, groups, folds, feature_sets = get_context()
    xdev = feature_sets["engineered67"].iloc[dev].reset_index(drop=True)
    ydev = y[dev]; gdev = groups[dev]
    cv = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=SPLIT_SEED)
    results_path = OUT / "search_method_results.csv"
    # Small, deliberately bounded comparable budgets. Each SearchCV call holds
    # one candidate, so it can be checkpointed immediately after its CV.
    grid_configs = [
        {"num_leaves": 7, "max_depth": 3, "learning_rate": .03, "n_estimators": 250, "min_child_samples": 40, "reg_alpha": .1, "reg_lambda": 10.0, "colsample_bytree": .8, "subsample": .8},
        {"num_leaves": 15, "max_depth": 4, "learning_rate": .03, "n_estimators": 350, "min_child_samples": 50, "reg_alpha": .3, "reg_lambda": 15.0, "colsample_bytree": .9, "subsample": .8},
        {"num_leaves": 7, "max_depth": 3, "learning_rate": .06, "n_estimators": 200, "min_child_samples": 60, "reg_alpha": .5, "reg_lambda": 5.0, "colsample_bytree": .9, "subsample": .9},
    ]
    distributions = {
        "num_leaves": randint(6, 22), "max_depth": [3, 4, 5, -1],
        "learning_rate": loguniform(.015, .10), "n_estimators": [150, 250, 400],
        "min_child_samples": [20, 40, 60, 100], "reg_alpha": loguniform(1e-4, 2.0),
        "reg_lambda": loguniform(.5, 20.0), "colsample_bytree": [.65, .8, .95],
        "subsample": [.65, .8, .95]}
    random_configs = list(ParameterSampler(distributions, n_iter=3, random_state=SPLIT_SEED))
    for method, configs in [("GridSearchCV", grid_configs), ("RandomizedSearchCV", random_configs)]:
        for i, params in enumerate(configs, 1):
            cid = stable_config_id({"method": method, "model": "LightGBM", "feature_set": "engineered67", "params": params})
            run_searchcv_config(method, params, xdev, ydev, gdev, cv, cid, results_path)

    # Bayesian/TPE optimization uses the same grouped folds and objective.
    storage = f"sqlite:///{(OUT / 'optuna_lightgbm_tpe.db').as_posix()}"
    study = optuna.create_study(study_name="uci_week8_lgbm_eng67", storage=storage,
        load_if_exists=True, direction="maximize", sampler=optuna.samplers.TPESampler(seed=SPLIT_SEED),
        pruner=optuna.pruners.NopPruner())
    target_trials = 10
    def objective(trial):
        params = {"num_leaves": trial.suggest_int("num_leaves", 6, 24),
            "max_depth": trial.suggest_categorical("max_depth", [3, 4, 5, -1]),
            "learning_rate": trial.suggest_float("learning_rate", .015, .10, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
            "min_child_samples": trial.suggest_categorical("min_child_samples", [20, 40, 60, 100]),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", .5, 20.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", .65, .95),
            "subsample": trial.suggest_float("subsample", .65, .95)}
        cv_rows = []
        for fold_no, (tr, va) in enumerate(folds, 1):
            tr_ids, va_ids = dev[tr], dev[va]
            pv, pt, model, meta = model_fit_predict("LightGBM", feature_sets["engineered67"].iloc[tr_ids], y[tr_ids], groups[tr_ids],
                feature_sets["engineered67"].iloc[va_ids], y[va_ids], groups[va_ids], params=params)
            cv_rows.append(average_precision_score(y[va_ids], pv))
            append_csv(OUT / "optuna_fold_checkpoints.csv", {"trial": trial.number, "fold": fold_no,
                "validation_ap": cv_rows[-1], "best_iteration": meta.get("best_iteration"), "params_json": json.dumps(params, sort_keys=True)})
        value = float(np.mean(cv_rows)); trial.set_user_attr("fold_ap", cv_rows)
        row = {"config_id": f"optuna-lgbm-{trial.number}", "method": "Optuna_TPE", "model": "LightGBM",
            "feature_set": "engineered67", "mean_cv_ap": value, "std_cv_ap": float(np.std(cv_rows,ddof=1)),
            "mean_train_ap": None, "fit_seconds": None, "params_json": json.dumps(params, sort_keys=True),
            "completed": True, "use_test": False}
        append_csv(results_path, row)
        print(f"CHECKPOINTED Optuna trial={trial.number} CV_AP={value:.5f}", flush=True)
        return value
    remaining = max(0, target_trials - sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, n_jobs=1, gc_after_trial=True, show_progress_bar=False)
    write_json(OUT / "optuna_lgbm_best.json", {"completed_trials": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "best_value": study.best_value if study.best_trial else None,
        "best_params": study.best_params if study.best_trial else None, "study_db": str(OUT / "optuna_lightgbm_tpe.db"),
        "use_test": False})


def tune_family(name: str, trial_count: int = 6):
    frame, y, dev, groups, folds, feature_sets = get_context()
    feature_set = "engineered67"
    storage = f"sqlite:///{(OUT / f'optuna_{name.lower()}_eng67.db').as_posix()}"
    study = optuna.create_study(study_name=f"uci_week8_{name.lower()}_eng67", storage=storage,
        load_if_exists=True, direction="maximize", sampler=optuna.samplers.TPESampler(seed=SPLIT_SEED),
        pruner=optuna.pruners.NopPruner())
    # Close abandoned RUNNING trials from a manual stop. Their completed fold
    # checkpoints remain in CSV; finished trials stay untouched.
    for stale in study.get_trials(deepcopy=False):
        if stale.state == optuna.trial.TrialState.RUNNING:
            study.tell(stale.number, state=optuna.trial.TrialState.FAIL)
    checkpoint = OUT / f"optuna_{name.lower()}_fold_checkpoints.csv"
    results = OUT / f"optuna_{name.lower()}_trials.csv"
    def objective(trial):
        if name == "RandomForest":
            params = {"n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [6, 10, 14, None]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 30, step=5),
                "min_samples_split": trial.suggest_categorical("min_samples_split", [2, 5, 10, 20]),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", .4, .6, .8]),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced_subsample"])}
        elif name == "XGBoost":
            params = {"n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
                "max_depth": trial.suggest_int("max_depth", 2, 5),
                "learning_rate": trial.suggest_float("learning_rate", .015, .10, log=True),
                "subsample": trial.suggest_float("subsample", .65, .95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", .65, .95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", .5, 20.0, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, 2.53, 3.5])}
        else:
            raise ValueError(name)
        fold_ap=[]; train_ap=[]
        for fold_no,(tr,va) in enumerate(folds,1):
            tr_ids,va_ids=dev[tr],dev[va]
            pv,pt,model,meta=model_fit_predict(name,feature_sets[feature_set].iloc[tr_ids],y[tr_ids],groups[tr_ids],
                feature_sets[feature_set].iloc[va_ids],y[va_ids],groups[va_ids],params=params)
            fold_ap.append(average_precision_score(y[va_ids],pv)); train_ap.append(average_precision_score(y[tr_ids],pt))
            append_csv(checkpoint,{"trial":trial.number,"fold":fold_no,"validation_ap":fold_ap[-1],"train_ap":train_ap[-1],
                "best_iteration":meta.get("best_iteration"),"params_json":json.dumps(params,sort_keys=True)})
        value=float(np.mean(fold_ap)); trial.set_user_attr("fold_ap",fold_ap); trial.set_user_attr("train_ap",train_ap)
        append_csv(results,{"trial":trial.number,"model":name,"feature_set":feature_set,"mean_cv_ap":value,
            "std_cv_ap":float(np.std(fold_ap,ddof=1)),"mean_train_ap":float(np.mean(train_ap)),
            "generalization_gap_ap":float(np.mean(train_ap)-value),"params_json":json.dumps(params,sort_keys=True),
            "use_test":False})
        print(f"CHECKPOINTED Optuna {name} trial={trial.number} CV_AP={value:.5f} train_AP={np.mean(train_ap):.5f}",flush=True)
        return value
    if name == "RandomForest":
        regularized_rf = {"n_estimators":250,"max_depth":6,"min_samples_leaf":20,
            "min_samples_split":10,"max_features":0.6,"class_weight":None}
        if not any(t.state == optuna.trial.TrialState.COMPLETE and t.params == regularized_rf for t in study.trials):
            study.enqueue_trial(regularized_rf,skip_if_exists=True)
    completed=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining=max(0,trial_count-completed)
    if remaining: study.optimize(objective,n_trials=remaining,n_jobs=1,gc_after_trial=True,show_progress_bar=False)
    write_json(OUT/f"optuna_{name.lower()}_best.json",{"completed_trials":sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials),
        "best_value":study.best_value if study.best_trial else None,"best_params":study.best_params if study.best_trial else None,
        "study_db":str(OUT/f"optuna_{name.lower()}_eng67.db"),"use_test":False})


def feature_diagnostics():
    frame,y,dev,groups,folds,feature_sets=get_context()
    x=feature_sets["engineered67"].reset_index(drop=True)
    # Numeric correlation table on development features only.
    numeric=x.iloc[dev].select_dtypes(include=[np.number])
    corr=numeric.corr(method="spearman").abs()
    pairs=[]
    for i,a in enumerate(corr.columns):
        for b in corr.columns[i+1:]:
            v=float(corr.loc[a,b])
            if v>=.95: pairs.append({"feature_a":a,"feature_b":b,"abs_spearman_rho":v,"partition":"development"})
    pd.DataFrame(pairs).sort_values("abs_spearman_rho",ascending=False).to_csv(OUT/"high_correlation_pairs.csv",index=False)

    # Forward selection is deliberately limited to the eight highest-MI
    # variables from the prior train-only screen. Every candidate is tested
    # with grouped folds and checkpointed so the sequence is resumable.
    mi_path=ROOT/"reports/week8/uci_taiwan/mutual_information_information_value.csv"
    ranking=pd.read_csv(mi_path).sort_values("mutual_information_nats",ascending=False)
    candidates=[f for f in ranking.feature.tolist() if f in x.columns][:8]
    selected=[]; remaining=list(candidates); step_rows=[]; path=OUT/"sfs_config_results.csv"
    existing=pd.read_csv(path) if path.exists() else pd.DataFrame()
    start_step=int(existing.step.max())+1 if len(existing) else 1
    if start_step>1:
        prior=existing[existing.step==start_step-1].sort_values("mean_cv_ap",ascending=False)
        selected=json.loads(prior.iloc[0].selected_after_step)
        remaining=[f for f in candidates if f not in selected]
    for step in range(start_step,5):
        evaluated=[]
        for feature in remaining:
            subset=selected+[feature]
            cid=stable_config_id({"step":step,"subset":subset,"estimator":"LogisticRegression","cv":"StratifiedGroupKFold"})
            if len(existing) and cid in set(existing.config_id.astype(str)):
                row=existing[existing.config_id.astype(str)==cid].iloc[-1].to_dict(); evaluated.append(row); continue
            aps=[]
            for fold_no,(tr,va) in enumerate(folds,1):
                tr_ids,va_ids=dev[tr],dev[va]; xx=x[subset]
                p,pt,model,meta=model_fit_predict("LogisticRegression",xx.iloc[tr_ids],y[tr_ids],groups[tr_ids],xx.iloc[va_ids],y[va_ids],groups[va_ids])
                aps.append(average_precision_score(y[va_ids],p))
            row={"config_id":cid,"step":step,"candidate_added":feature,"selected_after_step":json.dumps(subset),
                "feature_count":len(subset),"mean_cv_ap":float(np.mean(aps)),"std_cv_ap":float(np.std(aps,ddof=1)),
                "feature_candidates":";".join(candidates),"use_test":False}
            append_csv(path,row); evaluated.append(row); print(f"SFS step={step} add={feature} AP={row['mean_cv_ap']:.5f}",flush=True)
        best=max(evaluated,key=lambda r:float(r["mean_cv_ap"]))
        selected=json.loads(best["selected_after_step"]); remaining=[f for f in candidates if f not in selected]
        existing=pd.read_csv(path)
        append_csv(OUT/"sfs_selected_sequence.csv",{"step":step,"added_feature":best["candidate_added"],
            "selected_features":json.dumps(selected),"mean_cv_ap_at_step":float(best["mean_cv_ap"]),"use_test":False})
        if not remaining: break
    write_json(OUT/"feature_selection_summary.json",{"candidate_pool_mi_top8":candidates,
        "selected_features":selected,"selection_method":"forward sequential selection with LogisticRegression, grouped 3-fold AP",
        "note":"Scores are selection diagnostics on development folds, not independent performance estimates.","use_test":False})


def balance():
    frame, y, dev, groups, folds, feature_sets = get_context()
    path = OUT / "imbalance_comparison.csv"
    # Avoid repeating the two untreated baselines; compare resampling/weighting
    # only on the strongest tree families and their screened feature groups.
    configs = [
        {"model":"LightGBM","feature_set":"engineered67","weighted":True,"sampler":"none","params":{"n_estimators":250,"num_leaves":15,"max_depth":5,"learning_rate":.04,"reg_alpha":.2,"reg_lambda":10}},
        {"model":"LightGBM","feature_set":"engineered67","weighted":False,"sampler":"random_over","params":{"n_estimators":180,"num_leaves":15,"max_depth":5,"learning_rate":.04,"reg_lambda":10}},
        {"model":"LightGBM","feature_set":"engineered67","weighted":False,"sampler":"random_under","params":{"n_estimators":180,"num_leaves":15,"max_depth":5,"learning_rate":.04,"reg_lambda":10}},
        {"model":"LightGBM","feature_set":"engineered67","weighted":False,"sampler":"smotenc","params":{"n_estimators":180,"num_leaves":15,"max_depth":5,"learning_rate":.04,"reg_lambda":10}},
        {"model":"RandomForest","feature_set":"engineered67","weighted":True,"sampler":"none","params":{"n_estimators":120,"max_depth":12,"min_samples_leaf":15,"max_features":"sqrt"}},
        {"model":"RandomForest","feature_set":"engineered67","weighted":False,"sampler":"random_over","params":{"n_estimators":120,"max_depth":12,"min_samples_leaf":15,"max_features":"sqrt"}},
        {"model":"RandomForest","feature_set":"engineered67","weighted":False,"sampler":"random_under","params":{"n_estimators":120,"max_depth":12,"min_samples_leaf":15,"max_features":"sqrt"}},
        {"model":"RandomForest","feature_set":"engineered67","weighted":False,"sampler":"smotenc","params":{"n_estimators":120,"max_depth":12,"min_samples_leaf":15,"max_features":"sqrt"}},
        {"model":"XGBoost","feature_set":"engineered67","weighted":False,"sampler":"none","params":{"n_estimators":300,"max_depth":3,"learning_rate":.04,"subsample":.8,"colsample_bytree":.8,"reg_alpha":.1,"reg_lambda":8,"scale_pos_weight":2.53}},
    ]
    done=set(pd.read_csv(path).config_id.astype(str)) if path.exists() else set()
    folds_path=OUT/"imbalance_fold_checkpoints.csv"
    for cfg in configs:
        cid=stable_config_id(cfg)
        if cid in done: continue
        existing=pd.read_csv(folds_path) if folds_path.exists() else pd.DataFrame()
        completed=set(existing.loc[existing.config_id.astype(str)==cid,"fold"].astype(int)) if len(existing) else set()
        for fold_no,(tr,va) in enumerate(folds,1):
            if fold_no in completed: continue
            tr_ids,va_ids=dev[tr],dev[va]; x=feature_sets[cfg["feature_set"]]; t0=time.perf_counter()
            with threadpool_limits(limits=THREADS):
                pv,pt,model,meta=model_fit_predict(cfg["model"],x.iloc[tr_ids],y[tr_ids],groups[tr_ids],x.iloc[va_ids],y[va_ids],groups[va_ids],params=cfg["params"],weighted=cfg["weighted"],sampler_name=cfg["sampler"])
            m=metrics(y[va_ids],pv); mt=metrics(y[tr_ids],pt)
            append_csv(folds_path,{"config_id":cid,"fold":fold_no,"model":cfg["model"],"sampler":cfg["sampler"],"weighted":cfg["weighted"],
                "validation_ap":m["pr_auc"],"validation_auc":m["roc_auc"],"validation_recall":m["recall"],"validation_f2":m["f2"],
                "train_ap":mt["pr_auc"],"seconds":time.perf_counter()-t0,"best_iteration":meta.get("best_iteration")})
            print(f"CHECKPOINTED balance {cfg['model']}/{cfg['sampler']}/weighted={cfg['weighted']} fold={fold_no} AP={m['pr_auc']:.5f}",flush=True)
        block=pd.read_csv(folds_path).query("config_id == @cid")
        row={**cfg,"config_id":cid,"folds":int(block.fold.nunique()),"validation_ap_mean":float(block.validation_ap.mean()),
            "validation_ap_std":float(block.validation_ap.std(ddof=1)),"validation_auc_mean":float(block.validation_auc.mean()),
            "validation_recall_mean":float(block.validation_recall.mean()),"validation_f2_mean":float(block.validation_f2.mean()),
            "train_ap_mean":float(block.train_ap.mean()),"generalization_gap_ap":float(block.train_ap.mean()-block.validation_ap.mean()),
            "params_json":json.dumps(cfg['params'],sort_keys=True),"use_test":False}
        append_csv(path,row); print(f"CONFIG SAVED balance {cfg['model']}/{cfg['sampler']}",flush=True)


def tune_sklearn_families():
    """Small resumable grouped grids for the remaining requested families."""
    _,y,dev,groups,folds,feature_sets=get_context()
    configs=[
        {"model":"LogisticRegression","feature_set":"raw23","params":{"C":.1,"class_weight":None}},
        {"model":"LogisticRegression","feature_set":"raw23","params":{"C":10.0,"class_weight":"balanced"}},
        {"model":"HistGradientBoosting","feature_set":"engineered67","params":{"max_iter":250,"learning_rate":.06,"max_leaf_nodes":15,"min_samples_leaf":20,"l2_regularization":1.0}},
        {"model":"HistGradientBoosting","feature_set":"engineered67","params":{"max_iter":350,"learning_rate":.04,"max_leaf_nodes":7,"min_samples_leaf":40,"l2_regularization":10.0}},
        {"model":"ExtraTrees","feature_set":"engineered67","params":{"n_estimators":300,"max_depth":12,"min_samples_leaf":15,"max_features":.6}},
        {"model":"ExtraTrees","feature_set":"engineered67","params":{"n_estimators":300,"max_depth":8,"min_samples_leaf":30,"max_features":.7}},
    ]
    folds_path=OUT/"targeted_sklearn_grid_fold_metrics.csv"; summary_path=OUT/"targeted_sklearn_grid_results.csv"
    done=set(pd.read_csv(summary_path).config_id.astype(str)) if summary_path.exists() else set()
    for cfg in configs:
        cid=stable_config_id(cfg)
        if cid in done: continue
        old=pd.read_csv(folds_path) if folds_path.exists() else pd.DataFrame()
        completed=set(old.loc[old.config_id.astype(str)==cid,"fold"].astype(int)) if len(old) else set()
        x=feature_sets[cfg["feature_set"]]
        for fold_no,(tr,va) in enumerate(folds,1):
            if fold_no in completed: continue
            tr_ids,va_ids=dev[tr],dev[va]
            pv,pt,_,meta=model_fit_predict(cfg["model"],x.iloc[tr_ids],y[tr_ids],groups[tr_ids],
                x.iloc[va_ids],y[va_ids],groups[va_ids],params=cfg["params"])
            m=metrics(y[va_ids],pv); mt=metrics(y[tr_ids],pt)
            append_csv(folds_path,{"config_id":cid,"model":cfg["model"],"feature_set":cfg["feature_set"],
                "fold":fold_no,"validation_ap":m["pr_auc"],"validation_roc_auc":m["roc_auc"],
                "validation_accuracy":m["accuracy"],"validation_precision":m["precision"],"validation_recall":m["recall"],
                "validation_f1":m["f1"],"validation_f2":m["f2"],"tn":m["tn"],"fp":m["fp"],"fn":m["fn"],"tp":m["tp"],
                "train_ap":mt["pr_auc"],"generalization_gap_ap":mt["pr_auc"]-m["pr_auc"],
                "best_iteration":meta.get("best_iteration"),"params_json":json.dumps(cfg["params"],sort_keys=True),"use_test":False})
            print(f"CHECKPOINT targeted grid {cfg['model']} {cid} fold={fold_no} AP={m['pr_auc']:.5f}",flush=True)
        block=pd.read_csv(folds_path).query("config_id == @cid")
        append_csv(summary_path,{**cfg,"config_id":cid,"folds":int(block.fold.nunique()),
            "mean_cv_ap":float(block.validation_ap.mean()),"std_cv_ap":float(block.validation_ap.std(ddof=1)),
            "mean_roc_auc":float(block.validation_roc_auc.mean()),"mean_accuracy_05":float(block.validation_accuracy.mean()),
            "mean_precision_05":float(block.validation_precision.mean()),"mean_recall_05":float(block.validation_recall.mean()),
            "mean_f1_05":float(block.validation_f1.mean()),"mean_f2_05":float(block.validation_f2.mean()),
            "mean_train_ap":float(block.train_ap.mean()),"generalization_gap_ap":float(block.generalization_gap_ap.mean()),
            "use_test":False})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "tune", "tune-rf", "tune-xgb", "balance", "features", "tune-sklearn"])
    args = parser.parse_args()
    if args.stage == "screen": screen()
    elif args.stage == "tune": tune()
    elif args.stage == "tune-rf": tune_family("RandomForest", trial_count=2)
    elif args.stage == "tune-xgb": tune_family("XGBoost", trial_count=5)
    elif args.stage == "balance": balance()
    elif args.stage == "features": feature_diagnostics()
    elif args.stage == "tune-sklearn": tune_sklearn_families()
