"""Final, development-only temporal feature ablation for UCI Taiwan (Week 8).

No test/holdout rows are used. The pre-registered protocol lives beside the
results. Every outer fold is profile-grouped; threshold selection, early
stopping, preprocessing, and D feature selection remain inside outer train.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, precision_score, recall_score,
    roc_auc_score, roc_curve)
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ml_optimization"))
import uci_taiwan_advanced as adv
from uci_taiwan_experiment import RAW_SET, BILL, PAYMENT, STATUS, engineer

OUT = ROOT / "reports/week8/uci_taiwan/advanced"
FIG = OUT / "figures"
MODEL_OUT = ROOT / "models/uci_taiwan/advanced"
SEED = 2026
BOOTSTRAPS = 1000
K_TEMPORAL = 8

STATUS_OLD_TO_NEW = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
BILL_OLD_TO_NEW = [f"BILL_AMT{i}" for i in range(6, 0, -1)]
PAYMENT_OLD_TO_NEW = [f"PAY_AMT{i}" for i in range(6, 0, -1)]


def _slope(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return np.nan
    return float(np.polyfit(np.arange(len(values), dtype=float), values, 1)[0])


def _safe_relative_change(recent: float, prior: float) -> float:
    if not np.isfinite(recent) or not np.isfinite(prior) or prior == 0:
        return np.nan
    return float((recent - prior) / abs(prior))


def _row_nanmean(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    count = valid.sum(axis=1)
    total = np.nansum(values, axis=1)
    return np.divide(total, count, out=np.full(len(values), np.nan), where=count > 0)


def add_temporal_features(raw: pd.DataFrame, existing: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build row-local temporal features using documented Apr→Sep ordering."""
    n = len(raw)
    statuses = raw[STATUS_OLD_TO_NEW].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    # UCI explicitly defines positive status codes as months of delay. Codes
    # 0 and negative values are not assigned any extra meaning here.
    delay = np.maximum(statuses, 0.0)
    bills = raw[BILL_OLD_TO_NEW].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    payments = raw[PAYMENT_OLD_TO_NEW].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    limits = pd.to_numeric(raw["LIMIT_BAL"], errors="coerce").to_numpy(float)
    utilization = np.divide(bills, limits[:, None], out=np.full_like(bills, np.nan),
                            where=np.isfinite(limits[:, None]) & (limits[:, None] != 0))
    pay_bill = np.divide(payments, bills, out=np.full_like(payments, np.nan),
                         where=np.isfinite(bills) & (bills != 0))

    result = pd.DataFrame(index=raw.index)
    result["delay_trend_slope"] = [_slope(v) for v in delay]
    result["max_consecutive_delinquent_months"] = [
        max((len(run) for run in "".join("1" if x > 0 else "0" for x in row).split("0")), default=0)
        for row in delay]
    result["payment_status_change_count"] = np.sum(statuses[:, 1:] != statuses[:, :-1], axis=1)
    result["delay_severity_increase_count"] = np.sum(delay[:, 1:] > delay[:, :-1], axis=1)
    result["delay_severity_decrease_count"] = np.sum(delay[:, 1:] < delay[:, :-1], axis=1)
    result["transition_into_delinquency_count"] = np.sum((delay[:, 1:] > 0) & (delay[:, :-1] <= 0), axis=1)
    result["months_since_last_delinquency"] = [
        int(5 - np.flatnonzero(row > 0)[-1]) if np.any(row > 0) else 6 for row in delay]
    weights = np.arange(1, 7, dtype=float)
    result["recency_weighted_delay_mean"] = delay @ weights / weights.sum()

    result["bill_amount_trend_slope"] = [_slope(v) for v in bills]
    result["payment_amount_trend_slope"] = [_slope(v) for v in payments]
    result["bill_amount_volatility"] = np.std(bills, axis=1, ddof=1)
    result["payment_amount_volatility"] = np.std(payments, axis=1, ddof=1)
    result["credit_utilization_trend_slope"] = [_slope(v) for v in utilization]
    result["credit_utilization_volatility"] = np.nanstd(utilization, axis=1, ddof=1)
    result["credit_utilization_recent_vs_prior3"] = _row_nanmean(utilization[:, 3:]) - _row_nanmean(utilization[:, :3])
    result["repayment_bill_ratio_trend_slope"] = [_slope(v) for v in pay_bill]
    result["repayment_bill_ratio_recent_vs_prior3"] = _row_nanmean(pay_bill[:, 3:]) - _row_nanmean(pay_bill[:, :3])
    result["zero_payment_month_count"] = np.sum(np.nan_to_num(payments, nan=0.0) <= 0, axis=1)
    result["recent_bill_mean_vs_prior3_relative"] = [
        _safe_relative_change(np.nanmean(v[3:]), np.nanmean(v[:3])) for v in bills]
    result["recent_payment_mean_vs_prior3_relative"] = [
        _safe_relative_change(np.nanmean(v[3:]), np.nanmean(v[:3])) for v in payments]
    bill_trend = result["bill_amount_trend_slope"].to_numpy()
    pay_trend = result["payment_amount_trend_slope"].to_numpy()
    util_trend = result["credit_utilization_trend_slope"].to_numpy()
    delay_trend = result["delay_trend_slope"].to_numpy()
    result["progressive_degradation_signal_count"] = (
        (bill_trend > 0).astype(int) + (pay_trend < 0).astype(int)
        + (util_trend > 0).astype(int) + (delay_trend > 0).astype(int))

    # Retain only newly defined names: C/D must not duplicate existing B.
    new_names = [c for c in result.columns if c not in existing.columns]
    return result[new_names], new_names


def validate_temporal_order() -> dict:
    """Sanity assertions on known Apr→Sep sequences; these are not model scores."""
    row = {c: 0.0 for c in RAW_SET}
    row.update({"LIMIT_BAL": 100.0,
                "PAY_6": -1, "PAY_5": -1, "PAY_4": 1, "PAY_3": 2, "PAY_2": 0, "PAY_0": -1,
                "BILL_AMT6": 10, "BILL_AMT5": 20, "BILL_AMT4": 30, "BILL_AMT3": 40, "BILL_AMT2": 50, "BILL_AMT1": 60,
                "PAY_AMT6": 1, "PAY_AMT5": 2, "PAY_AMT4": 3, "PAY_AMT3": 4, "PAY_AMT2": 5, "PAY_AMT1": 6})
    raw = pd.DataFrame([row]); base, _ = engineer(raw); temporal, _ = add_temporal_features(raw, base)
    assert temporal.loc[0, "delay_trend_slope"] > 0, "Chronological delay slope should worsen then improve as specified"
    assert temporal.loc[0, "max_consecutive_delinquent_months"] == 2
    assert temporal.loc[0, "months_since_last_delinquency"] == 2
    assert temporal.loc[0, "payment_status_change_count"] == 4
    assert temporal.loc[0, "bill_amount_trend_slope"] > 0
    return {"status_column_order_old_to_new": STATUS_OLD_TO_NEW,
            "bill_column_order_old_to_new": BILL_OLD_TO_NEW,
            "payment_column_order_old_to_new": PAYMENT_OLD_TO_NEW,
            "unit_sanity_checks": "passed", "synthetic_sanity_rows_are_not_performance_data": True}


def metric_block(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(np.mean((y - p) ** 2)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fpr": float(fp / (fp + tn)) if tn + fp else 0.0}


def select_temporal_features(x: pd.DataFrame, y: np.ndarray, temporal_names: list[str], k: int = K_TEMPORAL) -> list[str]:
    z = x[temporal_names].replace([np.inf, -np.inf], np.nan).copy()
    med = z.median().fillna(0)
    z = z.fillna(med)
    mi = mutual_info_classif(z.to_numpy(float), y, random_state=SEED)
    order = np.argsort(-mi, kind="stable")[:min(k, len(temporal_names))]
    return [temporal_names[i] for i in order]


def threshold_under_fpr(y: np.ndarray, p: np.ndarray, cap: float = 0.20) -> float:
    fpr, tpr, thresholds = roc_curve(y, p)
    allowed = np.flatnonzero(fpr <= cap)
    if not len(allowed):
        return 1.0
    best = allowed[np.argmax(tpr[allowed])]
    return float(thresholds[best])


def _fit(name, params, xtr, ytr, gtr, xva, yva, gva):
    pv, pt, fitted, meta = adv.model_fit_predict(name, xtr, ytr, gtr, xva, yva, gva,
                                                 params=params, weighted=False, sampler_name="none")
    return pv, pt, fitted, meta


def run() -> None:
    sanity = validate_temporal_order()
    frame, y, dev, groups, folds, feature_sets = adv.get_context()
    x_a = feature_sets["raw23"].copy()
    x_b = feature_sets["engineered67"].copy()
    new_temporal, temporal_names = add_temporal_features(frame, x_b)
    if not temporal_names:
        raise RuntimeError("No new temporal features were created")
    x_c = pd.concat([x_b, new_temporal], axis=1)
    panels = {"A_raw23": x_a, "B_existing67": x_b, "C_existing_plus_temporal": x_c}
    models = ["RandomForest", "LightGBM", "XGBoost", "HistGradientBoosting"]
    params = {
        "RandomForest": json.loads((OUT / "optuna_randomforest_best.json").read_text(encoding="utf-8"))["best_params"],
        "LightGBM": json.loads((OUT / "optuna_lgbm_best.json").read_text(encoding="utf-8"))["best_params"],
        "XGBoost": json.loads((OUT / "optuna_xgboost_best.json").read_text(encoding="utf-8"))["best_params"],
        "HistGradientBoosting": {"max_iter": 350, "learning_rate": .04, "max_leaf_nodes": 7,
                                "min_samples_leaf": 40, "l2_regularization": 10.0},
    }
    configs = [(m, p) for m in models for p in panels]
    fold_path = OUT / "temporal_ablation_fold_metrics.csv"
    pred_path = OUT / "temporal_ablation_oof_predictions.csv"
    previous = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
    fold_previous = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
    all_fold_rows = fold_previous.to_dict("records") if len(fold_previous) else []
    for model_name, panel_name in configs:
        label = f"{model_name}|{panel_name}"
        completed = set(pd.to_numeric(fold_previous.loc[fold_previous.config == label, "fold"], errors="coerce").dropna().astype(int)) if len(fold_previous) else set()
        for fold_no, (tr, va) in enumerate(folds, 1):
            if fold_no in completed:
                continue
            tr_ids, va_ids = dev[tr], dev[va]
            x_panel = panels[panel_name]
            selected_temporal: list[str] = []
            if panel_name == "D_selected_temporal":
                raise AssertionError("D is constructed fold-wise below")
            if panel_name == "C_existing_plus_temporal":
                feature_cols = list(x_c.columns)
            elif panel_name == "B_existing67":
                feature_cols = list(x_b.columns)
            else:
                feature_cols = list(x_a.columns)

            # Inner calibration split is group-disjoint from its fit partition.
            inner = adv.StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + fold_no)
            inner_fit, inner_cal = next(inner.split(np.zeros(len(tr_ids)), y[tr_ids], groups[tr_ids]))
            fit_ids, cal_ids = tr_ids[inner_fit], tr_ids[inner_cal]
            if panel_name == "D_selected_temporal":
                selected_temporal = select_temporal_features(x_c.iloc[fit_ids], y[fit_ids], temporal_names)
                feature_cols = list(x_b.columns) + selected_temporal
                panel_inner = x_c[feature_cols]
            else:
                panel_inner = x_panel
            p_cal, _, _, _ = _fit(model_name, params[model_name], panel_inner.iloc[fit_ids], y[fit_ids], groups[fit_ids],
                                   panel_inner.iloc[cal_ids], y[cal_ids], groups[cal_ids])
            threshold = threshold_under_fpr(y[cal_ids], p_cal, .20)

            # D's variable selection is refit on the entire outer training partition;
            # the held-out outer fold is never consulted.
            if panel_name == "D_selected_temporal":
                selected_temporal = select_temporal_features(x_c.iloc[tr_ids], y[tr_ids], temporal_names)
                feature_cols = list(x_b.columns) + selected_temporal
                x_panel = x_c[feature_cols]
            else:
                x_panel = x_panel[feature_cols]
            p_val, p_train, _, meta = _fit(model_name, params[model_name], x_panel.iloc[tr_ids], y[tr_ids], groups[tr_ids],
                                            x_panel.iloc[va_ids], y[va_ids], groups[va_ids])
            m05 = metric_block(y[va_ids], p_val, .5)
            mfpr = metric_block(y[va_ids], p_val, threshold)
            row = {"config": label, "model": model_name, "panel": panel_name, "fold": fold_no,
                   "train_ap": float(average_precision_score(y[tr_ids], p_train)),
                   "generalization_gap_ap": float(average_precision_score(y[tr_ids], p_train) - m05["average_precision"]),
                   "selected_temporal_features": json.dumps(selected_temporal),
                   "internal_fpr_threshold": threshold, "internal_calibration_fpr": float(((p_cal >= threshold) & (y[cal_ids] == 0)).sum() / max(1, (y[cal_ids] == 0).sum())),
                   **{f"fixed_{k}": v for k, v in m05.items() if k != "threshold"},
                   **{f"fpr20_{k}": v for k, v in mfpr.items() if k != "threshold"},
                   "best_iteration": meta.get("best_iteration"), "use_test": False}
            all_fold_rows.append(row)
            pd.DataFrame(all_fold_rows).to_csv(fold_path, index=False)
            preds = pd.DataFrame({"config": label, "model": model_name, "panel": panel_name,
                "row_index": va_ids, "y": y[va_ids], "probability": p_val, "fold": fold_no,
                "fpr20_threshold": threshold, "selected_temporal_features": json.dumps(selected_temporal), "use_test": False})
            preds.to_csv(pred_path, mode="a" if pred_path.exists() else "w", header=not pred_path.exists(), index=False)
            print(f"CHECKPOINT {label} fold={fold_no} AP={m05['average_precision']:.5f} AP20={mfpr['average_precision']:.5f}", flush=True)

        # Include D only after the shared A/B/C fits; D feature choice is fold-local.
        if panel_name == "C_existing_plus_temporal":
            pass

    # D uses the same fold-local MI rule, implemented as a second explicit loop.
    label = "RandomForest|D_selected_temporal"
    # All four models receive D; loop over those configurations.
    for model_name in models:
        label = f"{model_name}|D_selected_temporal"
        completed = set(pd.to_numeric(pd.DataFrame(all_fold_rows).loc[pd.DataFrame(all_fold_rows).config == label, "fold"], errors="coerce").dropna().astype(int)) if all_fold_rows else set()
        for fold_no, (tr, va) in enumerate(folds, 1):
            if fold_no in completed:
                continue
            tr_ids, va_ids = dev[tr], dev[va]
            inner = adv.StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + fold_no)
            inner_fit, inner_cal = next(inner.split(np.zeros(len(tr_ids)), y[tr_ids], groups[tr_ids]))
            fit_ids, cal_ids = tr_ids[inner_fit], tr_ids[inner_cal]
            selected_cal = select_temporal_features(x_c.iloc[fit_ids], y[fit_ids], temporal_names)
            cols_cal = list(x_b.columns) + selected_cal
            p_cal, _, _, _ = _fit(model_name, params[model_name], x_c[cols_cal].iloc[fit_ids], y[fit_ids], groups[fit_ids],
                                   x_c[cols_cal].iloc[cal_ids], y[cal_ids], groups[cal_ids])
            threshold = threshold_under_fpr(y[cal_ids], p_cal, .20)
            selected_outer = select_temporal_features(x_c.iloc[tr_ids], y[tr_ids], temporal_names)
            cols = list(x_b.columns) + selected_outer
            p_val, p_train, _, meta = _fit(model_name, params[model_name], x_c[cols].iloc[tr_ids], y[tr_ids], groups[tr_ids],
                                            x_c[cols].iloc[va_ids], y[va_ids], groups[va_ids])
            m05 = metric_block(y[va_ids], p_val, .5); mfpr = metric_block(y[va_ids], p_val, threshold)
            row = {"config": label, "model": model_name, "panel": "D_selected_temporal", "fold": fold_no,
                   "train_ap": float(average_precision_score(y[tr_ids], p_train)),
                   "generalization_gap_ap": float(average_precision_score(y[tr_ids], p_train) - m05["average_precision"]),
                   "selected_temporal_features": json.dumps(selected_outer),
                   "internal_fpr_threshold": threshold,
                   "internal_calibration_fpr": float(((p_cal >= threshold) & (y[cal_ids] == 0)).sum() / max(1, (y[cal_ids] == 0).sum())),
                   **{f"fixed_{k}": v for k, v in m05.items() if k != "threshold"},
                   **{f"fpr20_{k}": v for k, v in mfpr.items() if k != "threshold"},
                   "best_iteration": meta.get("best_iteration"), "use_test": False}
            all_fold_rows.append(row); pd.DataFrame(all_fold_rows).to_csv(fold_path, index=False)
            pd.DataFrame({"config": label, "model": model_name, "panel": "D_selected_temporal", "row_index": va_ids,
                "y": y[va_ids], "probability": p_val, "fold": fold_no, "fpr20_threshold": threshold,
                "selected_temporal_features": json.dumps(selected_outer), "use_test": False}).to_csv(
                    pred_path, mode="a" if pred_path.exists() else "w", header=not pred_path.exists(), index=False)
            print(f"CHECKPOINT {label} fold={fold_no} AP={m05['average_precision']:.5f} AP20={mfpr['average_precision']:.5f}", flush=True)

    summarize(frame, y, dev, groups, temporal_names, params)


def summarize(frame, y, dev, groups, temporal_names, params):
    pred_path = OUT / "temporal_ablation_oof_predictions.csv"
    preds = pd.read_csv(pred_path)
    preds = preds[(preds.row_index.isin(dev)) & (~preds.use_test.astype(bool))]
    rows=[]; wide={}
    for config, d in preds.groupby("config", sort=False):
        d=d.sort_values("row_index"); yy=d.y.to_numpy(int); pp=d.probability.to_numpy(float)
        th=d.fpr20_threshold.to_numpy(float)
        fixed=metric_block(yy,pp,.5)
        # Fold-selected thresholds are kept row-aligned and came only from internal train.
        yhat=(pp>=th).astype(int); tn,fp,fn,tp=confusion_matrix(yy,yhat,labels=[0,1]).ravel()
        fprm={"accuracy":float(accuracy_score(yy,yhat)),"precision":float(precision_score(yy,yhat,zero_division=0)),
            "recall":float(recall_score(yy,yhat,zero_division=0)),"f1":float(f1_score(yy,yhat,zero_division=0)),
            "f2":float(fbeta_score(yy,yhat,beta=2,zero_division=0)),"fpr":float(fp/(fp+tn)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
        fold_rows=pd.read_csv(OUT/"temporal_ablation_fold_metrics.csv"); f=fold_rows[fold_rows.config==config]
        sel=sorted(set(v for entry in f.selected_temporal_features.fillna("[]") for v in json.loads(entry)))
        row={"config":config,"model":d.model.iloc[0],"panel":d.panel.iloc[0],"folds":len(f),
            **{f"fixed_{k}":v for k,v in fixed.items() if k!="threshold"},
            **{f"fpr20_{k}":v for k,v in fprm.items()},
            "mean_train_ap":float(f.train_ap.mean()),"mean_generalization_gap_ap":float(f.generalization_gap_ap.mean()),
            "fold_ap_values":json.dumps(f.fixed_average_precision.tolist()),
            "fold_fpr20_recall_values":json.dumps(f.fpr20_recall.tolist()),
            "selected_temporal_features":json.dumps(sel),"use_test":False}
        rows.append(row); wide[config]=(yy,pp,th,d.row_index.to_numpy(int))
    summary=pd.DataFrame(rows).sort_values("fixed_average_precision",ascending=False)
    summary.to_csv(OUT/"temporal_ablation_summary.csv",index=False)
    # Matched, exact-profile cluster bootstrap versus frozen RF-B reference.
    ref="RandomForest|B_existing67"
    ref_y,ref_p,ref_t,ref_ids=wide[ref]
    index_order=ref_ids
    profile_hash=adv.profile_groups(frame).astype("uint64")
    group_for_id=profile_hash[index_order]
    unique=np.unique(group_for_id); members=[np.flatnonzero(group_for_id==g) for g in unique]
    pos={int(r):i for i,r in enumerate(index_order)}
    configs=list(wide)
    bootstrap_path=OUT/"temporal_ablation_paired_bootstrap_draws.csv"
    cached_boot=pd.read_csv(bootstrap_path) if bootstrap_path.exists() else None
    expected_boot_rows=(len(configs)-1)*BOOTSTRAPS
    if cached_boot is not None and (len(cached_boot)!=expected_boot_rows or cached_boot.config.nunique()!=len(configs)-1):
        cached_boot=None
    rng=np.random.default_rng(91021); boot_rows=[]
    for b in range(BOOTSTRAPS if cached_boot is None else 0):
        draw=rng.integers(0,len(members),len(members)); counts=np.bincount(draw,minlength=len(members))
        weights=np.zeros(len(index_order),dtype=float)
        for gi,w in enumerate(counts):
            if w: weights[members[gi]]=w
        for config in configs:
            yy,pp,tt,ids=wide[config]
            # All configurations must have exactly the same OOF rows and order.
            if not np.array_equal(ids,index_order) or not np.array_equal(yy,ref_y):
                raise ValueError(f"OOF alignment differs for {config}")
            if config==ref:
                continue
            ap=average_precision_score(yy,pp,sample_weight=weights)
            ref_ap=average_precision_score(ref_y,ref_p,sample_weight=weights)
            auc=roc_auc_score(yy,pp,sample_weight=weights)
            ref_auc=roc_auc_score(ref_y,ref_p,sample_weight=weights)
            br=float(np.average((yy-pp)**2,weights=weights)); ref_br=float(np.average((ref_y-ref_p)**2,weights=weights))
            pred=(pp>=tt).astype(int); rpred=(ref_p>=ref_t).astype(int)
            fixed_pred=(pp>=.5).astype(int); ref_fixed_pred=(ref_p>=.5).astype(int)
            def weighted_decision(yy0, pred0, w0):
                tn0=float(np.sum(w0*(yy0==0)*(pred0==0))); fp0=float(np.sum(w0*(yy0==0)*(pred0==1)))
                fn0=float(np.sum(w0*(yy0==1)*(pred0==0))); tp0=float(np.sum(w0*(yy0==1)*(pred0==1)))
                acc=(tn0+tp0)/(tn0+fp0+fn0+tp0)
                prec=tp0/(tp0+fp0) if tp0+fp0 else 0.0; rec=tp0/(tp0+fn0) if tp0+fn0 else 0.0
                f1=2*prec*rec/(prec+rec) if prec+rec else 0.0
                f2=5*prec*rec/(4*prec+rec) if 4*prec+rec else 0.0
                fpr=fp0/(fp0+tn0) if fp0+tn0 else 0.0
                return {"accuracy":acc,"precision":prec,"recall":rec,"f1":f1,"f2":f2,"fpr":fpr,
                        "tn":tn0,"fp":fp0,"fn":fn0,"tp":tp0}
            dm=weighted_decision(yy,pred,weights); rdm=weighted_decision(ref_y,rpred,weights)
            fm=weighted_decision(yy,fixed_pred,weights); rfm=weighted_decision(ref_y,ref_fixed_pred,weights)
            record={"bootstrap":b,"config":config,"delta_ap":ap-ref_ap,"delta_roc_auc":auc-ref_auc,"delta_brier":br-ref_br}
            record.update({f"delta_fpr20_{k}":dm[k]-rdm[k] for k in dm})
            record.update({f"delta_fixed_{k}":fm[k]-rfm[k] for k in fm})
            boot_rows.append(record)
    if cached_boot is None:
        boot=pd.DataFrame(boot_rows); boot.to_csv(bootstrap_path,index=False)
    else:
        boot=cached_boot
    cis=[]
    for config,d in boot.groupby("config"):
        metric_names=["delta_ap","delta_roc_auc","delta_brier"]+[c for c in boot.columns if c.startswith("delta_fpr20_") or c.startswith("delta_fixed_")]
        for metric in metric_names:
            vals=d[metric].to_numpy(); cis.append({"config":config,"metric":metric,"replicates":len(vals),
                "lower_2_5":float(np.quantile(vals,.025)),"median":float(np.quantile(vals,.5)),"upper_97_5":float(np.quantile(vals,.975)),
                "interpretation":"paired exact-profile cluster bootstrap over saved grouped OOF predictions; conditional on fitted folds and prior selection"})
    ci=pd.DataFrame(cis); ci.to_csv(OUT/"temporal_ablation_paired_intervals.csv",index=False)
    summary["delta_ap_vs_rf_b"]=summary.fixed_average_precision-summary.loc[summary.config==ref,"fixed_average_precision"].iloc[0]
    summary.to_csv(OUT/"temporal_ablation_summary.csv",index=False)
    # Training/validation fold metrics contain the per-fold FPR20 confusion matrices.
    # Error subgroup diagnostic is run only for the fixed-threshold selected temporal winner and RF-B.
    error_analysis(frame, preds, ref, summary.iloc[0].config)
    shap_compare(frame, y, dev, temporal_names, summary)
    decision(summary, ci, ref)


def error_analysis(frame, preds, ref, winner):
    selected=[ref,winner] if winner!=ref else [ref]
    rows=[]
    raw=frame.copy()
    raw["delay_month_count"]=(raw[STATUS]>0).sum(axis=1)
    raw["recent_status"] = raw["PAY_0"].astype(str)
    raw["limit_band"] = pd.qcut(raw.LIMIT_BAL,4,duplicates="drop")
    raw["age_band"] = pd.cut(raw.AGE,[-np.inf,24,34,44,54,np.inf],labels=["<=24","25-34","35-44","45-54","55+"])
    raw["utilization_6m"] = raw[[f"BILL_AMT{i}" for i in range(1,7)]].mean(axis=1)/raw.LIMIT_BAL.replace(0,np.nan)
    raw["utilization_band"] = pd.cut(raw.utilization_6m,[-np.inf,0,.25,.5,.75,1,np.inf],labels=["<=0","0-.25",".25-.5",".5-.75",".75-1",">1"])
    for config in selected:
        d=preds[preds.config==config].copy().set_index("row_index").sort_index()
        x=raw.loc[d.index].copy(); x["y"]=d.y.astype(int); x["p"]=d.probability; x["pred05"]=(x.p>=.5).astype(int)
        x["pred_fpr20"]=(x.p>=d.fpr20_threshold.to_numpy()).astype(int)
        for thr_name,pred_col in [("fixed_0_5","pred05"),("internal_fpr20","pred_fpr20")]:
            for feat in ["delay_month_count","recent_status","age_band","limit_band","utilization_band"]:
                for level,g in x.groupby(feat,observed=False,dropna=False):
                    tn,fp,fn,tp=confusion_matrix(g.y,g[pred_col],labels=[0,1]).ravel()
                    rows.append({"config":config,"threshold_policy":thr_name,"feature":feat,"level":str(level),"n":len(g),
                        "positives":int(g.y.sum()),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
                        "recall":float(tp/(tp+fn)) if tp+fn else np.nan,"fpr":float(fp/(fp+tn)) if fp+tn else np.nan})
    pd.DataFrame(rows).to_csv(OUT/"temporal_ablation_error_subgroups.csv",index=False)


def shap_compare(frame, y, dev, temporal_names, summary):
    """Explain RF-B and RF-C refits on development only; no selection by SHAP."""
    cached=[OUT/"temporal_shap_B_existing67.csv",OUT/"temporal_shap_C_existing_plus_temporal.csv",
            OUT/"temporal_shap_before_after.csv",FIG/"temporal_ablation_shap_summary.png"]
    if all(p.exists() and p.stat().st_size>0 for p in cached):
        return
    x_existing, _ = engineer(frame)
    x_new, names = add_temporal_features(frame, x_existing)
    xsets={"B_existing67":x_existing,"C_existing_plus_temporal":pd.concat([x_existing,x_new],axis=1)}
    params=json.loads((OUT/"optuna_randomforest_best.json").read_text(encoding="utf-8"))["best_params"]
    result=[]
    rng=np.random.default_rng(913); sample_ids=rng.choice(dev,size=min(250,len(dev)),replace=False)
    for panel,x in xsets.items():
        prep=adv.make_preprocessor(x)
        z=prep.fit_transform(x.iloc[dev])
        clf=adv.build_model("RandomForest",params,weighted=False); clf.fit(z,y[dev])
        zs=prep.transform(x.iloc[sample_ids])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer=shap.TreeExplainer(clf)
            sv=explainer.shap_values(zs,check_additivity=False)
        if isinstance(sv,list): vals=np.asarray(sv[1])
        else:
            vals=np.asarray(sv)
            if vals.ndim==3: vals=vals[:,:,1]
        names_out=prep.get_feature_names_out()
        mean_abs=np.mean(np.abs(vals),axis=0)
        rank=pd.DataFrame({"panel":panel,"transformed_feature":names_out,"mean_abs_shap":mean_abs})
        rank.to_csv(OUT/f"temporal_shap_{panel}.csv",index=False)
        # aggregate one-hot-expanded fields back to their source column prefix
        rank["source_feature"]=[str(n).split("__",1)[-1].split("_",1)[0] if str(n).startswith("cat__") else str(n).split("__",1)[-1] for n in rank.transformed_feature]
        result.append(rank)
        if panel=="C_existing_plus_temporal":
            plt.figure(figsize=(9,8)); shap.summary_plot(vals,zs,feature_names=names_out,show=False,max_display=20)
            plt.tight_layout(); plt.savefig(FIG/"temporal_ablation_shap_summary.png",dpi=160,bbox_inches="tight"); plt.close()
    pd.concat(result,ignore_index=True).to_csv(OUT/"temporal_shap_before_after.csv",index=False)


def decision(summary, ci, ref):
    ref_row=summary[summary.config==ref].iloc[0]
    ci_ap=ci[ci.metric=="delta_ap"].set_index("config")
    ci_roc=ci[ci.metric=="delta_roc_auc"].set_index("config")
    ci_brier=ci[ci.metric=="delta_brier"].set_index("config")
    ci_recall=ci[ci.metric=="delta_fpr20_recall"].set_index("config")
    candidates=[]
    for _,r in summary.iterrows():
        c=r.config
        if c==ref: continue
        ap_ci=ci_ap.loc[c]; roc_ci=ci_roc.loc[c]; br_ci=ci_brier.loc[c]; rec_ci=ci_recall.loc[c]
        delta_ap=float(r.delta_ap_vs_rf_b)
        qualifies=(delta_ap>=.01 and ap_ci.lower_2_5>0
            and (r.fixed_roc_auc-ref_row.fixed_roc_auc)>=-.005
            and (r.fixed_brier-ref_row.fixed_brier)<=.005
            and (r.fpr20_recall-ref_row.fpr20_recall)>=-.02)
        candidates.append({"config":c,"delta_ap":delta_ap,"delta_ap_ci95":[float(ap_ci.lower_2_5),float(ap_ci.upper_97_5)],
            "delta_roc_auc":float(r.fixed_roc_auc-ref_row.fixed_roc_auc),"delta_roc_auc_ci95":[float(roc_ci.lower_2_5),float(roc_ci.upper_97_5)],
            "delta_brier":float(r.fixed_brier-ref_row.fixed_brier),"delta_brier_ci95":[float(br_ci.lower_2_5),float(br_ci.upper_97_5)],
            "delta_fpr20_recall":float(r.fpr20_recall-ref_row.fpr20_recall),"delta_fpr20_recall_ci95":[float(rec_ci.lower_2_5),float(rec_ci.upper_97_5)],
            "meets_preregistered_rule":bool(qualifies)})
    best=summary.iloc[0].config
    selected=next((c for c in candidates if c["config"]==best),None)
    payload={"baseline":ref,"best_oof_config":best,"best_oof_ap":float(summary.iloc[0].fixed_average_precision),
        "ap_gain_vs_baseline":float(summary.iloc[0].delta_ap_vs_rf_b),"preregistered_ap_minimum":.01,
        "qualifying_candidates":[c["config"] for c in candidates if c["meets_preregistered_rule"]],
        "decision":"retain_reference_rf_b_and_close_uci_optimization" if not any(c["meets_preregistered_rule"] for c in candidates) else "new_candidate_meets_preregistered_rule",
        "candidates":candidates,"holdout_used":False,"app_db_powerbi_modified":False}
    (OUT/"temporal_ablation_decision.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(payload,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    run()
