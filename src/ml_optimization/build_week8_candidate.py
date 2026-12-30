"""Package the validated Week 8 PIT candidate without activating it."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import DATA, OUT, BASE, engineering, make_pipe, split_dates, metric
from src.ml_optimization.point_in_time_history import build_credit_history, build_bureau, build_repayments, choose_point
from src.ml.model_artifacts import FinalCreditRiskModel, ProbabilityCalibration
from src.ml.xai_encoding import make_codebook, save_codebook

ART=ROOT/'models'/'week8_optimized'; ART.mkdir(parents=True,exist_ok=True)
apps=pd.read_csv(DATA/'credit_applications.csv'); profiles=pd.read_csv(DATA/'financial_profiles.csv')
joined=apps.merge(profiles,on='SK_ID_CURR',validate='one_to_one'); dates=pd.to_datetime(joined.APPLICATION_DATE)
app_dates=apps[['SK_ID_CURR','APPLICATION_DATE']].copy(); app_dates['APPLICATION_DATE']=pd.to_datetime(app_dates.APPLICATION_DATE)
hframes=[]
for builder,file in [(build_credit_history,'credit_history'),(build_bureau,'bureau_monthly'),(build_repayments,'repayments')]:
    frame,_=builder(app_dates); hframes.append(frame.set_index('SK_ID_CURR').reindex(joined.SK_ID_CURR).reset_index(drop=True))
X=pd.concat([engineering(joined[BASE]),*hframes],axis=1)
if X.columns.duplicated().any(): raise ValueError('Duplicate feature names in candidate')
y=joined.TARGET.astype(int); train,val,_=split_dates(dates); unique=np.sort(dates[val].unique()); boundary=unique[max(1,int(.45*len(unique)))]
calmask=val & (dates < boundary); selmask=val & (dates >= boundary)
params={'model__C':10.0}; start=time.perf_counter()
pipeline=make_pipe(X.loc[train].reset_index(drop=True),'logistic',False,{'C':10})
pipeline.fit(X.loc[train],y[train])
raw_cal=pipeline.predict_proba(X.loc[calmask])[:,1]
calibrator=ProbabilityCalibration.fit('sigmoid',raw_cal,y[calmask])
threshold=float(pd.read_csv(OUT/'point_in_time_group_comparison.csv').iloc[-1].late_threshold)
candidate=FinalCreditRiskModel(pipeline,calibrator,threshold,list(X.columns),risk_thresholds=(.10,.30),
    model_name='week8_logistic_pit_history',version='week8-pit-1.0.0-candidate',
    hyperparameters={'model':'LogisticRegression','C':10,'feature_groups':['week5_baseline','financial_ratios','credit_history_pit','bureau_monthly_pit','repayments_pit'],
      'cutoffs':'strictly before APPLICATION_DATE','resampling':'none'},random_state=42,trained_at='2026-12-13')
pp=candidate.predict_proba(X.loc[selmask])[:,1]
rep=pd.read_csv(OUT/'point_in_time_group_comparison.csv').iloc[-1]
actual=choose_point(y[selmask].to_numpy(),pp)
candidate.threshold=float(actual['threshold'])
pp=candidate.predict_proba(X.loc[selmask])[:,1]
actual=metric(y[selmask].to_numpy(),pp,candidate.threshold)
base_f2=float(pd.read_csv(OUT/'point_in_time_week5_baseline_validation.csv').iloc[0].late_f2)
if actual['f2'] < base_f2+.01: raise ValueError('Packaged artifact no longer meets the pre-registered F2 improvement gate')
path=ART/'week8_pit_candidate.joblib'; joblib.dump(candidate,path,compress=3)
bg=X.loc[train].sample(min(100,int(train.sum())),random_state=42)
bg.to_csv(ART/'shap_background.csv',index=False)
save_codebook(make_codebook(bg),ART/'shap_category_codes.json')
metadata={'status':'candidate_not_active','artifact':path.name,'sha256':__import__('hashlib').sha256(path.read_bytes()).hexdigest(),
 'model_name':candidate.model_name,'version':candidate.version,'feature_count':len(candidate.features),'features':candidate.features,
 'threshold':candidate.threshold,'calibration':'sigmoid fit on earliest 45% of validation','validation_selection':'latest 55% of validation; threshold max F2 with FPR<=20%',
 'validation_metrics':{k:(float(actual[k]) if isinstance(actual[k],(float,np.floating)) else int(actual[k])) for k in ['accuracy','precision','recall','f1','f2','roc_auc','pr_auc','brier','log_loss','fpr','fnr','tn','fp','fn','tp']},'historical_test_loaded':False,
 'training_seconds':time.perf_counter()-start,'raw_data_modified':False}
(ART/'week8_pit_candidate.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(metadata,indent=2,ensure_ascii=False))
