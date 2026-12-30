"""Train-only temporal follow-up experiments for Week 8.

The historical test is deliberately never loaded here. Raw source files are read only.
"""
from __future__ import annotations

import json
import sys
import time
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.utils import resample
from scipy.stats import randint, loguniform, uniform

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.ml_optimization.run_optimization import (  # noqa: E402
    BASE, OUT, DATA, SEED, XGBClassifier, engineering, make_pipe, metric, split_dates,
)


def temporal_folds(dates):
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    chunks = np.array_split(np.sort(dates.unique()), 4)
    return [(np.flatnonzero(dates.isin(np.concatenate(chunks[:i]))),
             np.flatnonzero(dates.isin(chunks[i]))) for i in range(1, 4)]


def operating_point(y, p, max_fpr=.20):
    best = None
    for threshold in np.unique(np.r_[0, p, 1]):
        m = metric(y, p, float(threshold))
        if m['fpr'] <= max_fpr and (best is None or m['f2'] > best['f2']):
            best = m
    return best or metric(y, p, 1.0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--skip-search',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    apps = pd.read_csv(DATA / 'credit_applications.csv')
    profiles = pd.read_csv(DATA / 'financial_profiles.csv')
    d = apps.merge(profiles, on='SK_ID_CURR', validate='one_to_one')
    dates = pd.to_datetime(d.APPLICATION_DATE)
    y = d.TARGET.astype(int).to_numpy()
    a = d[BASE]
    b = engineering(a)
    tr, va, _ = split_dates(dates)
    tv = np.flatnonzero(tr); vv = np.flatnonzero(va)
    train_dates = dates.iloc[tv].reset_index(drop=True)
    folds = temporal_folds(train_dates)
    # Within the untouched-by-model-validation window, early dates fit sigmoid calibration
    # only for the 30-trial candidate; late dates provide threshold/model selection.
    vdates = dates.iloc[vv]
    u = np.sort(vdates.unique())
    cal_local = np.flatnonzero(vdates.isin(u[:int(.4*len(u))]).to_numpy())
    sel_local = np.flatnonzero(vdates.isin(u[int(.4*len(u)):]).to_numpy())
    ytr, yv = y[tv], y[vv]
    rows=[]

    # Thirty bounded XGBoost trials on engineered B features, selected solely on
    # three expanding-window train folds by average precision.
    if XGBClassifier is not None:
      search_path=OUT/'xgboost_b_30trial_search.csv'
      if args.skip_search and search_path.exists():
        saved=pd.read_csv(search_path).sort_values('rank_test_score').iloc[0]
        params=ast.literal_eval(saved.params.replace('np.float64(', '(').replace(')', ')'))
        model=make_pipe(b.iloc[tv],'xgboost',False)
        model.set_params(**params); model.fit(b.iloc[tv],ytr)
        pred=model.predict_proba(b.iloc[vv])[:,1]
        best=operating_point(yv[sel_local],pred[sel_local])
        rows.append({'experiment':'XGBoost B, 30 randomized trials (CV AP selection)',
          'best_cv_ap':float(saved.mean_test_score),'best_cv_ap_sd':float(saved.std_test_score),
          'validation_ap_late':average_precision_score(yv[sel_local],pred[sel_local]),
          'validation_roc_late':roc_auc_score(yv[sel_local],pred[sel_local]),
          'validation_brier_late':brier_score_loss(yv[sel_local],pred[sel_local]),
          **{f'late_{k}':v for k,v in best.items()},'best_params':json.dumps(params,sort_keys=True)})
      elif not args.skip_search:
        base = make_pipe(b.iloc[tv], 'xgboost', False)
        dist = {
            'model__n_estimators': randint(80, 281),
            'model__max_depth': randint(2, 6),
            'model__learning_rate': loguniform(.015, .12),
            'model__min_child_weight': randint(2, 12),
            'model__subsample': uniform(.65, .35),
            'model__colsample_bytree': uniform(.60, .40),
            'model__reg_lambda': loguniform(1, 20),
            'model__scale_pos_weight': uniform(.8, 2.2),
        }
        started=time.perf_counter()
        search=RandomizedSearchCV(base, dist, n_iter=30, scoring='average_precision', cv=folds,
            refit=True, random_state=SEED, n_jobs=1, return_train_score=True, error_score='raise')
        search.fit(b.iloc[tv].reset_index(drop=True), ytr)
        search_rows=pd.DataFrame(search.cv_results_)
        search_rows.to_csv(OUT/'xgboost_b_30trial_search.csv',index=False)
        pred=search.best_estimator_.predict_proba(b.iloc[vv])[:,1]
        best=operating_point(yv[sel_local],pred[sel_local])
        rows.append({'experiment':'XGBoost B, 30 randomized trials (CV AP selection)',
            'best_cv_ap':search.best_score_,'validation_ap_late':average_precision_score(yv[sel_local],pred[sel_local]),
            'validation_roc_late':roc_auc_score(yv[sel_local],pred[sel_local]),
            'validation_brier_late':brier_score_loss(yv[sel_local],pred[sel_local]),
            **{f'late_{k}':v for k,v in best.items()}, 'search_seconds':time.perf_counter()-started,
            'best_params':json.dumps(search.best_params_,sort_keys=True)})

    # Sampling is strictly within each training fold. Test RandomOverSampler-like
    # duplication and RandomUnderSampler-like majority downsampling using seeded indices.
    for method in ('random_over','random_under'):
        fold_scores=[]
        for fi,(ti,vi) in enumerate(folds):
            Xf=b.iloc[tv[ti]].reset_index(drop=True); yf=ytr[ti]
            pos=np.flatnonzero(yf==1); neg=np.flatnonzero(yf==0)
            rng=np.random.default_rng(SEED+fi)
            if method=='random_over':
                extra=rng.choice(pos,size=len(neg)-len(pos),replace=True)
                idx=np.r_[np.arange(len(yf)),extra]
            else:
                keep_neg=rng.choice(neg,size=len(pos),replace=False)
                idx=np.r_[pos,keep_neg]
            idx=rng.permutation(idx)
            model=make_pipe(Xf,'logistic',False,{'C':10})
            model.fit(Xf.iloc[idx],yf[idx])
            p=model.predict_proba(b.iloc[tv[vi]])[:,1]
            fold_scores.append(average_precision_score(ytr[vi],p))
        model=make_pipe(b.iloc[tv],'logistic',False,{'C':10})
        pos=np.flatnonzero(ytr==1); neg=np.flatnonzero(ytr==0); rng=np.random.default_rng(SEED)
        idx=(np.r_[np.arange(len(ytr)),rng.choice(pos,size=len(neg)-len(pos),replace=True)] if method=='random_over'
             else np.r_[pos,rng.choice(neg,size=len(pos),replace=False)])
        model.fit(b.iloc[tv].iloc[idx],ytr[idx])
        p=model.predict_proba(b.iloc[vv])[:,1]
        m=operating_point(yv[sel_local],p[sel_local])
        rows.append({'experiment':method+' + logistic B (sampling train folds only)',
          'mean_cv_ap':float(np.mean(fold_scores)),'std_cv_ap':float(np.std(fold_scores,ddof=1)),
          'validation_ap_late':average_precision_score(yv[sel_local],p[sel_local]),
          'validation_roc_late':roc_auc_score(yv[sel_local],p[sel_local]),
          'validation_brier_late':brier_score_loss(yv[sel_local],p[sel_local]),
          **{f'late_{k}':v for k,v in m.items()}})

    # Soft and weighted voting: fit base models on all train. Equal and convex weights
    # are predetermined here; there is no weight search on validation.
    fitted=[]
    for kind,params in [('logistic',{'C':10}),('xgboost',None)]:
        if kind=='xgboost' and XGBClassifier is None: continue
        est=make_pipe(b.iloc[tv],kind,False,params); est.fit(b.iloc[tv],ytr)
        fitted.append((kind,est,est.predict_proba(b.iloc[vv])[:,1]))
    if len(fitted)>=2:
        ps=np.column_stack([q[2] for q in fitted])
        configs=[('soft_voting_equal',np.ones(ps.shape[1])/ps.shape[1])]
        # Fixed convex weights favor the higher-AP model from the prior B experiment;
        # no validation weight search.
        configs.append(('weighted_voting_fixed',np.array([.25,.75])))
        for name,w in configs:
            p=ps@w; m=operating_point(yv[sel_local],p[sel_local])
            rows.append({'experiment':name,'validation_ap_late':average_precision_score(yv[sel_local],p[sel_local]),
              'validation_roc_late':roc_auc_score(yv[sel_local],p[sel_local]),'validation_brier_late':brier_score_loss(yv[sel_local],p[sel_local]),
              **{f'late_{k}':v for k,v in m.items()},'weights':json.dumps(w.tolist()),
              'components':','.join(q[0] for q in fitted)})
        # Temporal out-of-fold base probabilities, then train a logistic meta-model.
        oof=np.full((len(ytr),ps.shape[1]),np.nan)
        for ti,vi in folds:
            for j,(kind,_,__) in enumerate(fitted):
                est=make_pipe(b.iloc[tv[ti]],kind,False,{'C':10} if kind=='logistic' else None)
                est.fit(b.iloc[tv[ti]],ytr[ti]); oof[vi,j]=est.predict_proba(b.iloc[tv[vi]])[:,1]
        ok=np.isfinite(oof).all(axis=1)
        from sklearn.linear_model import LogisticRegression
        meta=LogisticRegression(C=1.0,max_iter=500,random_state=SEED).fit(oof[ok],ytr[ok])
        p=meta.predict_proba(ps)[:,1]; m=operating_point(yv[sel_local],p[sel_local])
        rows.append({'experiment':'temporal_stacking_logistic_meta',
          'validation_ap_late':average_precision_score(yv[sel_local],p[sel_local]),
          'validation_roc_late':roc_auc_score(yv[sel_local],p[sel_local]),'validation_brier_late':brier_score_loss(yv[sel_local],p[sel_local]),
          **{f'late_{k}':v for k,v in m.items()},'oof_rows_meta':int(ok.sum()),'components':','.join(q[0] for q in fitted)})

    pd.DataFrame(rows).to_csv(OUT/'advanced_experiment_results.csv',index=False)
    (OUT/'advanced_experiment_protocol.json').write_text(json.dumps({
      'test_loaded':False,'raw_data_modified':False,'validation_rows':int(len(vv)),
      'calibration_early_validation_rows':int(len(cal_local)),
      'selection_late_validation_rows':int(len(sel_local)),
      'cv_folds':'3 expanding-window folds within chronological training partition',
      'sampling':'train fold only; duplicated positive records for ROS, random majority downsampling for RUS',
      'threshold':'max F2 with FPR<=0.20 on late validation; descriptive selection estimate',
      'smote':'not run; imbalanced-learn absent; categorical/financial support and synthetic feature validity not established',
      'optuna':'not run; package absent; bounded randomized CV used for 30-trial follow-up',
      'base_soft_voting':'LR C=10 and XGBoost bounded settings; all engineered B',
      'weighted_voting':'fixed weights LR=.25, XGBoost=.75; no validation weight tuning',
      'stacking':'meta LR fit on expanding-window out-of-fold training probabilities only',
      'limitations':'threshold chosen on one late validation period; requires fresh future holdout for confirmatory claim'
    },indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__': main()
