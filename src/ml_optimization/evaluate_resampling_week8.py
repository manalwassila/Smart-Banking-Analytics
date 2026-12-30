"""Focused validation evaluation for the best train-only 30-trial candidate and ROS/RUS."""
import ast, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import BASE, OUT, DATA, SEED, engineering, make_pipe, metric, split_dates

def point(y,p):
    out=[metric(y,p,t) for t in np.unique(np.r_[0,p,1])]
    out=[m for m in out if m['fpr']<=.20]
    return max(out,key=lambda m:m['f2']) if out else metric(y,p,1.)

apps=pd.read_csv(DATA/'credit_applications.csv'); prof=pd.read_csv(DATA/'financial_profiles.csv')
d=apps.merge(prof,on='SK_ID_CURR',validate='one_to_one'); dates=pd.to_datetime(d.APPLICATION_DATE)
y=d.TARGET.astype(int).to_numpy(); X=engineering(d[BASE]); tr,va,_=split_dates(dates)
ti=np.flatnonzero(tr); vi=np.flatnonzero(va); yd=y[vi]; u=np.sort(dates.iloc[vi].unique());
late=np.flatnonzero(dates.iloc[vi].isin(u[int(.4*len(u)):]).to_numpy()); ylate=yd[late]
rows=[]
params=pd.read_csv(OUT/'xgboost_b_30trial_search.csv').sort_values('rank_test_score').iloc[0].params
params=ast.literal_eval(params.replace('np.float64(', '('))
xgb=make_pipe(X.iloc[ti],'xgboost',False); xgb.set_params(**params); xgb.fit(X.iloc[ti],y[ti]); px=xgb.predict_proba(X.iloc[vi])[:,1]
m=point(ylate,px[late]); rows.append({'experiment':'XGBoost B 30-trial CV winner','cv_ap':float(pd.read_csv(OUT/'xgboost_b_30trial_search.csv').sort_values('rank_test_score').iloc[0].mean_test_score),'validation_ap':average_precision_score(ylate,px[late]),'validation_roc_auc':roc_auc_score(ylate,px[late]),'validation_brier':brier_score_loss(ylate,px[late]),**m})
preds={'xgb':px}
for sampler in ['random_over','random_under']:
    pos=np.flatnonzero(y[ti]==1); neg=np.flatnonzero(y[ti]==0); rng=np.random.default_rng(SEED)
    sel=np.r_[np.arange(len(ti)),rng.choice(pos,size=len(neg)-len(pos),replace=True)] if sampler=='random_over' else np.r_[pos,rng.choice(neg,size=len(pos),replace=False)]
    rng.shuffle(sel); est=make_pipe(X.iloc[ti],'logistic',False,{'C':10}); est.fit(X.iloc[ti].iloc[sel],y[ti][sel]); p=est.predict_proba(X.iloc[vi])[:,1]; preds[sampler]=p
    m=point(ylate,p[late]); rows.append({'experiment':sampler+' + logistic B','validation_ap':average_precision_score(ylate,p[late]),'validation_roc_auc':roc_auc_score(ylate,p[late]),'validation_brier':brier_score_loss(ylate,p[late]),**m})
pl=make_pipe(X.iloc[ti],'logistic',False,{'C':10}); pl.fit(X.iloc[ti],y[ti]); preds['lr']=pl.predict_proba(X.iloc[vi])[:,1]
for name,w in [('soft_voting_equal',np.array([.5,.5])),('weighted_voting_fixed',np.array([.25,.75]))]:
    p=w[0]*preds['lr']+w[1]*preds['xgb']; m=point(ylate,p[late]); rows.append({'experiment':name,'validation_ap':average_precision_score(ylate,p[late]),'validation_roc_auc':roc_auc_score(ylate,p[late]),'validation_brier':brier_score_loss(ylate,p[late]),'weights_lr_xgb':json.dumps(w.tolist()),**m})
pd.DataFrame(rows).to_csv(OUT/'advanced_experiment_results.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
