"""Targeted Week 8 candidate comparison; never scores the reserved historical test."""
from __future__ import annotations
import json, sys, time, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier=None
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import DATA,OUT,BASE,DERIVED,SEED,engineering,split_dates,metric
from src.ml_optimization.point_in_time_history import build_credit_history,build_bureau,build_repayments,choose_point
from src.ml.model_artifacts import ProbabilityCalibration

OUT.mkdir(parents=True,exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
apps=pd.read_csv(DATA/'credit_applications.csv'); profiles=pd.read_csv(DATA/'financial_profiles.csv')
alljoined=apps.merge(profiles,on='SK_ID_CURR',validate='one_to_one')
dates_all=pd.to_datetime(alljoined.APPLICATION_DATE); tr_all,va_all,te_all=split_dates(dates_all)
# Exclude the reserved partition entirely from feature construction and model loops.
used=np.flatnonzero(tr_all|va_all); joined=alljoined.iloc[used].reset_index(drop=True); dates=dates_all.iloc[used].reset_index(drop=True)
y=joined.TARGET.astype(int).to_numpy(); tr=tr_all[used]; va=va_all[used]
unique_val=np.sort(dates[va].unique()); boundary=unique_val[max(1,int(.45*len(unique_val)))]
cal=va & (dates<boundary); sel=va & (dates>=boundary)
# The three application intake fields are the only predictor fields whose timing is explicitly documented as intake in the data dictionary.
strict=['CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS']
XA=joined[BASE].copy()
# Baseline financial ratios (10) exactly as used by the completed Week 8 comparisons.
XB=engineering(joined[BASE]).loc[:,BASE+DERIVED]
# C: B plus a verified distinct savings/household-income ratio and bounded nonlinear transforms/interactions.
XC=XB.copy(); XC['SAVINGS_TO_MONTHLY_INCOME']=pd.to_numeric(joined.SAVINGS_TO_MONTHLY_INCOME,errors='coerce')
XC['SAVINGS_TO_EXISTING_DEBT']=pd.to_numeric(joined.SAVINGS_MAD,errors='coerce')/pd.to_numeric(joined.EXISTING_DEBT_MAD,errors='coerce').replace(0,np.nan)
for source,name in [('AMOUNT_REQUESTED_MAD','log_amount_requested'),('MONTHLY_INCOME_MAD','log_monthly_income'),('EXISTING_DEBT_MAD','log_existing_debt'),('SAVINGS_MAD','log_savings'),('MONTHLY_EXPENSES_MAD','log_monthly_expenses')]:
    XC[name]=np.log1p(pd.to_numeric(joined[source],errors='coerce').clip(lower=0))
XC['interaction_loan_dti']=XC.LOAN_TO_ANNUAL_HOUSEHOLD_INCOME*XC.DEBT_TO_HOUSEHOLD_INCOME
XC['interaction_cashflow_term']=XC.DISPOSABLE_INCOME_MAD*pd.to_numeric(joined.CREDIT_TERM_MONTHS,errors='coerce')
XC['interaction_savings_commitment']=XC.SAVINGS_TO_MONTHLY_INCOME*XC.COMMITMENTS_TO_HOUSEHOLD_INCOME
# PIT event cutoffs are applied to train+validation rows only. Histories are experimental because availability_at is unverified.
apps_used=joined[['SK_ID_CURR','APPLICATION_DATE']].copy(); apps_used['APPLICATION_DATE']=pd.to_datetime(apps_used.APPLICATION_DATE)
hgroups={}
for name,builder in [('credit',build_credit_history),('bureau',build_bureau),('repayments',build_repayments)]:
    gf,info=builder(apps_used); hgroups[name]=gf.set_index('SK_ID_CURR').reindex(joined.SK_ID_CURR).reset_index(drop=True)
XH=pd.concat([hgroups['credit'].drop(columns=['SK_ID_CURR'],errors='ignore'),hgroups['bureau'].drop(columns=['SK_ID_CURR'],errors='ignore'),hgroups['repayments'].drop(columns=['SK_ID_CURR'],errors='ignore')],axis=1)
XD=pd.concat([XC,XH],axis=1)
XE=pd.concat([XB,XH],axis=1)
matrices={'A':XA,'B':XB,'C':XC,'D':XD,'E':XE,'INTAKE_3':joined[strict].copy()}
# A/B/C/D/E semantics are recorded separately: C/D values remain experimental; no added profiles/histories meet verified timing criterion.
# Three expanding-window temporal folds, strictly within the earliest 60% train partition.
train_rows=np.flatnonzero(tr); dtrain=dates.iloc[train_rows].reset_index(drop=True); chunks=np.array_split(np.sort(dtrain.unique()),4)
folds=[]
for k in range(1,4):
    fi=np.flatnonzero(pd.Series(dtrain.to_numpy()).isin(np.concatenate(chunks[:k])).to_numpy())
    vi=np.flatnonzero(pd.Series(dtrain.to_numpy()).isin(chunks[k]).to_numpy())
    folds.append((fi,vi))
# Targeted new fits: HGB/ExtraTrees on A/B; all five models on C/D/E; all five on the strictly documented 3-field intake set.
required={('A','HistGradientBoosting'),('A','ExtraTrees'),('B','HistGradientBoosting'),('B','ExtraTrees')}
for s in ['C','D','E','INTAKE_3']:
    for m in ['LogisticRegression','RandomForest','XGBoost','HistGradientBoosting','ExtraTrees']: required.add((s,m))
required.discard(('E','LogisticRegression'))  # E/LR already completed in point_in_time_group_comparison.csv
if XGBClassifier is None: required={x for x in required if x[1]!='XGBoost'}
completed=[]; outpath=OUT/'week8_targeted_model_runs.csv'
if outpath.exists(): completed=pd.read_csv(outpath).to_dict(orient='records')
completed_keys={(r['feature_set'],r['model']) for r in completed}

def configs(model,setname):
    if model=='LogisticRegression': return [{'C':10.0,'solver':'liblinear','max_iter':600,'class_weight':None,'random_state':42}]
    if model=='RandomForest': return [{'n_estimators':48,'max_depth':8,'min_samples_leaf':12,'max_features':.8,'class_weight':None,'n_jobs':1,'random_state':42}]
    if model=='XGBoost': return [{'n_estimators':140,'max_depth':3,'learning_rate':.04,'min_child_weight':5,'subsample':.85,'colsample_bytree':.85,'reg_lambda':5,'objective':'binary:logistic','eval_metric':'logloss','n_jobs':1,'random_state':42,'tree_method':'hist'}]
    if model=='HistGradientBoosting':
        base={'learning_rate':.08,'max_iter':100,'max_leaf_nodes':15,'l2_regularization':1.,'early_stopping':False,'random_state':42}
        if setname=='D': return [base,{'learning_rate':.05,'max_iter':150,'max_leaf_nodes':31,'l2_regularization':2.,'early_stopping':False,'random_state':42}]
        return [base]
    if model=='ExtraTrees':
        base={'n_estimators':80,'max_depth':12,'min_samples_leaf':10,'max_features':.8,'class_weight':None,'n_jobs':1,'random_state':42}
        if setname=='D': return [base]
        return [base]

def make_model(kind,X,params):
    numeric=X.select_dtypes(include=np.number).columns.tolist(); cats=[c for c in X if c not in numeric]
    pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),numeric),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore',min_frequency=10))]),cats)],remainder='drop',sparse_threshold=0 if kind=='HistGradientBoosting' else .3)
    if kind=='LogisticRegression': est=LogisticRegression(**params)
    elif kind=='RandomForest': est=RandomForestClassifier(**params)
    elif kind=='ExtraTrees': est=ExtraTreesClassifier(**params)
    elif kind=='HistGradientBoosting': est=HistGradientBoostingClassifier(**params)
    elif kind=='XGBoost': est=XGBClassifier(**params)
    return Pipeline([('prep',pre),('model',est)])

def cv_eval(X,kind,param):
    scores=[]
    for fitidx,validx in folds:
        pipe=make_model(kind,X.iloc[train_rows].reset_index(drop=True),param)
        pipe.fit(X.iloc[train_rows].iloc[fitidx],y[train_rows][fitidx])
        pp=pipe.predict_proba(X.iloc[train_rows].iloc[validx])[:,1]
        scores.append(float(average_precision_score(y[train_rows][validx],pp)))
        del pipe,pp; gc.collect()
    return scores
for setname,model in sorted(required):
    if (setname,model) in completed_keys: continue
    X=matrices[setname].reset_index(drop=True); trials=[]; t0=time.perf_counter()
    for ip,param in enumerate(configs(model,setname),1):
        scores=cv_eval(X,model,param); trials.append({'trial':ip,'params':param,'fold_ap':scores,'mean_ap':float(np.mean(scores)),'sd_ap':float(np.std(scores,ddof=1))})
    best=max(trials,key=lambda z:z['mean_ap']); fit=make_model(model,X,best['params']); fit.fit(X.iloc[train_rows],y[train_rows])
    cal_raw=fit.predict_proba(X.loc[cal])[:,1]; calibrator=ProbabilityCalibration.fit('sigmoid',cal_raw,y[cal])
    sel_prob=calibrator.transform(fit.predict_proba(X.loc[sel])[:,1]); point=choose_point(y[sel],sel_prob,.20)
    m=metric(y[sel],sel_prob,point['threshold']); trainprob=fit.predict_proba(X.iloc[train_rows])[:,1]
    train_ap=float(average_precision_score(y[train_rows],trainprob))
    row={'feature_set':setname,'feature_count':int(X.shape[1]),'model':model,'params':json.dumps(best['params'],sort_keys=True),'trials_cv':json.dumps(trials,sort_keys=True),'cv_ap_mean':best['mean_ap'],'cv_ap_sd':best['sd_ap'],'cv_ap_folds':json.dumps(best['fold_ap']),'train_ap_in_sample':train_ap,'calibration':'sigmoid fit on earliest 45% of validation','threshold_policy':'max F2 subject to FPR<=20% on later 55% of validation','threshold':m['threshold'],'validation_rows':int(sel.sum()),'training_seconds':time.perf_counter()-t0,**{k:m[k] for k in ['accuracy','precision','recall','f1','f2','roc_auc','pr_auc','brier','log_loss','fpr','fnr','tn','fp','fn','tp']},'test_used':False,'raw_csv_modified':False}
    completed.append(row); pd.DataFrame(completed).to_csv(outpath,index=False); print('SAVED',setname,model,'CV AP',round(best['mean_ap'],4),'F2',round(m['f2'],4),flush=True)
    pred=pd.DataFrame({'SK_ID_CURR':joined.SK_ID_CURR.loc[sel].to_numpy(),'APPLICATION_DATE':dates.loc[sel].dt.strftime('%Y-%m-%d').to_numpy(),'y_true':y[sel],'probability':sel_prob,'threshold':m['threshold'],'prediction':(sel_prob>=m['threshold']).astype(int)})
    pred.to_csv(OUT/f"predictions_{setname}_{model}.csv",index=False)
    del X,fit,cal_raw,calibrator,sel_prob,trainprob,pred; gc.collect()
print('DONE',len(completed),'rows; historical test not used',flush=True)
