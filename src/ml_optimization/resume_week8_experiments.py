"""Checkpointed, one-stage-at-a-time Week 8 follow-up experiments.

No test partition is loaded. Every stage appends a complete row before exiting.
"""
from __future__ import annotations
import argparse, ast, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import BASE, OUT, DATA, SEED, XGBClassifier, engineering, make_pipe, metric, split_dates

RESULT=OUT/'advanced_experiment_results.csv'
CHECKPOINT=OUT/'advanced_experiment_results.jsonl'

def load_data():
    apps=pd.read_csv(DATA/'credit_applications.csv'); prof=pd.read_csv(DATA/'financial_profiles.csv')
    d=apps.merge(prof,on='SK_ID_CURR',validate='one_to_one'); dates=pd.to_datetime(d.APPLICATION_DATE)
    y=d.TARGET.astype(int).to_numpy(); X=engineering(d[BASE]); tr,va,_=split_dates(dates)
    ti=np.flatnonzero(tr); vi=np.flatnonzero(va); vdates=dates.iloc[vi]; unique=np.sort(vdates.unique())
    # Match the existing Week 8 protocol exactly: earliest 45% for calibration,
    # later 55% for threshold/model selection.
    cal=np.flatnonzero(vdates.isin(unique[:int(.45*len(unique))]).to_numpy())
    late=np.flatnonzero(vdates.isin(unique[int(.45*len(unique)):]).to_numpy())
    return d,dates,y,X,ti,vi,cal,late

def choose_threshold(y,p,cap=.20):
    y=np.asarray(y,dtype=np.int8); p=np.asarray(p,dtype=float)
    order=np.argsort(p,kind='mergesort'); ps=p[order]; ys=y[order]
    thresholds=np.unique(np.r_[0.,p,1.])
    starts=np.searchsorted(ps,thresholds,side='left')
    tp_total=int(y.sum()); tn_total=len(y)-tp_total
    cpos=np.r_[0,np.cumsum(ys,dtype=np.int64)]
    tp=tp_total-cpos[starts]; predicted=len(y)-starts; fp=predicted-tp
    fn=tp_total-tp; tn=tn_total-fp
    recall=tp/np.maximum(tp+fn,1); precision=tp/np.maximum(tp+fp,1)
    f2=5*precision*recall/np.maximum(4*precision+recall,1e-12)
    fpr=fp/np.maximum(fp+tn,1)
    eligible=np.flatnonzero(fpr<=cap)
    idx=int(eligible[np.argmax(f2[eligible])]) if len(eligible) else len(thresholds)-1
    return metric(y,p,float(thresholds[idx]))

def append_result(row):
    row['historical_test_loaded']=False
    row['validation_policy']='sigmoid calibration on early validation; threshold max F2 with FPR<=20% on late validation'
    with CHECKPOINT.open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n')
    pd.read_json(CHECKPOINT,lines=True).to_csv(RESULT,index=False)
    print('SAVED',row['experiment'],flush=True)

def calibrated_probability(est,Xtrain,ytrain,Xcal,ycal,Xval):
    est.fit(Xtrain,ytrain)
    cal=CalibratedClassifierCV(FrozenEstimator(est),method='sigmoid')
    cal.fit(Xcal,ycal)
    return cal.predict_proba(Xval)[:,1]

def calibrate_probability_arrays(pcal,ycal,pval):
    pcal=np.clip(np.asarray(pcal),1e-7,1-1e-7); pval=np.clip(np.asarray(pval),1e-7,1-1e-7)
    platt=LogisticRegression(C=1e6,solver='lbfgs',max_iter=300).fit(logit(pcal).reshape(-1,1),ycal)
    return platt.predict_proba(logit(pval).reshape(-1,1))[:,1]

def add_metrics(row,y,p,late):
    ylate=y[late]; plate=p[late]; threshold=choose_threshold(ylate,plate)
    row.update({f'late_{k}':v for k,v in threshold.items()})
    row.update(late_accuracy=threshold['accuracy'],late_precision=threshold['precision'],
        late_recall=threshold['recall'],late_f1=threshold['f1'],late_f2=threshold['f2'],
        late_roc_auc=threshold['roc_auc'],late_pr_auc=threshold['pr_auc'],
        late_balanced_accuracy=threshold['balanced_accuracy'],late_brier=threshold['brier'],
        late_fpr=threshold['fpr'],late_fnr=threshold['fnr'],late_threshold=threshold['threshold'],
        late_tn=threshold['tn'],late_fp=threshold['fp'],late_fn=threshold['fn'],late_tp=threshold['tp'],
        train_variables=len(BASE)+10,features='B: 12 baseline + 10 deterministic financial ratios')
    return row

def get_best_trial():
    cv=pd.read_csv(OUT/'xgboost_b_30trial_search.csv').sort_values('rank_test_score').iloc[0]
    params=ast.literal_eval(cv.params.replace('np.float64(', '('))
    return cv,params

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['xgb30','ros','rus','voting','stacking']); args=ap.parse_args()
    print('loading data',flush=True)
    d,dates,y,X,ti,vi,cal,late=load_data(); Xtr=X.iloc[ti]; ytr=y[ti]; Xv=X.iloc[vi]; yv=y[vi]
    print('data ready',len(ti),len(vi),flush=True)
    Xcal=Xv.iloc[cal]; ycal=yv[cal]
    start=time.perf_counter()
    if args.stage=='xgb30':
        cv,params=get_best_trial(); est=make_pipe(Xtr,'xgboost',False); est.set_params(**params)
        print('fitting xgboost candidate',flush=True)
        fit_start=time.perf_counter()
        est.fit(Xtr,ytr)
        print('xgboost fit done',round(time.perf_counter()-fit_start,2),'s',flush=True)
        est_for_cal=est
        print('calibrating on early validation',flush=True)
        calmod=CalibratedClassifierCV(FrozenEstimator(est_for_cal),method='sigmoid')
        calmod.fit(Xcal,ycal); p=calmod.predict_proba(Xv)[:,1]
        row=add_metrics({'experiment':'XGBoost B, vainqueur CV parmi 30 configurations',
            'configurations':30,'cv_ap':float(cv.mean_test_score),'cv_ap_sd':float(cv.std_test_score),
            'resampling':'none','training_seconds':time.perf_counter()-start},yv,p,late)
        append_result(row)
        return
    if args.stage in ('ros','rus'):
        td=dates.iloc[ti].reset_index(drop=True); chunks=np.array_split(np.sort(td.unique()),4); fold_ap=[]
        for fold_no,k in enumerate(range(1,4),1):
            fti=np.flatnonzero(td.isin(np.concatenate(chunks[:k]))); fvi=np.flatnonzero(td.isin(chunks[k]))
            fpos=np.flatnonzero(ytr[fti]==1); fneg=np.flatnonzero(ytr[fti]==0); rng=np.random.default_rng(SEED+fold_no)
            fidx=(np.r_[np.arange(len(fti)),rng.choice(fpos,size=len(fneg)-len(fpos),replace=True)] if args.stage=='ros'
                  else np.r_[fpos,rng.choice(fneg,size=len(fpos),replace=False)])
            rng.shuffle(fidx); cvmodel=make_pipe(Xtr.iloc[fti],'logistic',False,{'C':10})
            cvmodel.fit(Xtr.iloc[fti].iloc[fidx],ytr[fti][fidx]); fprob=cvmodel.predict_proba(Xtr.iloc[fvi])[:,1]
            fold_ap.append(float(average_precision_score(ytr[fvi],fprob)))
            print('CV fold complete',fold_no,flush=True)
        pos=np.flatnonzero(ytr==1); neg=np.flatnonzero(ytr==0); rng=np.random.default_rng(SEED)
        idx=(np.r_[np.arange(len(ytr)),rng.choice(pos,size=len(neg)-len(pos),replace=True)] if args.stage=='ros'
             else np.r_[pos,rng.choice(neg,size=len(pos),replace=False)])
        rng.shuffle(idx); est=make_pipe(Xtr,'logistic',False,{'C':10})
        p=calibrated_probability(est,Xtr.iloc[idx],ytr[idx],Xcal,ycal,Xv)
        row=add_metrics({'experiment':'Logistic B + '+('Random Oversampling' if args.stage=='ros' else 'Random Undersampling'),
            'configurations':1,'resampling':args.stage,'cv_ap_mean':float(np.mean(fold_ap)),
            'cv_ap_sd':float(np.std(fold_ap,ddof=1)),'cv_ap_by_fold':json.dumps(fold_ap),
            'training_seconds':time.perf_counter()-start},yv,p,late)
        append_result(row)
        return
    # Voting and temporal stacking use two base learners. XGBoost settings are fixed
    # to the CV winner saved from the already completed 30-trial search.
    cv,params=get_best_trial(); folds=[]; td=dates.iloc[ti].reset_index(drop=True); chunks=np.array_split(np.sort(td.unique()),4)
    for k in range(1,4): folds.append((np.flatnonzero(td.isin(np.concatenate(chunks[:k]))),np.flatnonzero(td.isin(chunks[k]))))
    if args.stage=='voting':
        lr=make_pipe(Xtr,'logistic',False,{'C':10}); xp=make_pipe(Xtr,'xgboost',False); xp.set_params(**params)
        lr.fit(Xtr,ytr); xp.fit(Xtr,ytr)
        class Ensemble:
            classes_=np.array([0,1])
            def __init__(self,weights): self.weights=weights
            def predict_proba(self,z):
                prob=self.weights[0]*lr.predict_proba(z)[:,1]+self.weights[1]*xp.predict_proba(z)[:,1]
                return np.column_stack([1-prob,prob])
        for label,w in [('Soft Voting',(.5,.5)),('Weighted Voting',(.25,.75))]:
            ens=Ensemble(w); p=calibrate_probability_arrays(ens.predict_proba(Xcal)[:,1],ycal,ens.predict_proba(Xv)[:,1])
            row=add_metrics({'experiment':label+' (LR/XGBoost B)','configurations':1,'resampling':'none',
                'weights':json.dumps(w),'components':'Logistic C=10; XGBoost 30-trial CV winner',
                'training_seconds':time.perf_counter()-start},yv,p,late)
            append_result(row)
        return
    # OOF probabilities for stacking: each fold's meta-training rows are predicted
    # only by models trained on earlier date blocks. Calibration uses early validation.
    oof=np.full((len(ytr),2),np.nan)
    for fold_no,(fit_i,val_i) in enumerate(folds,1):
        for j,kind in enumerate(('logistic','xgboost')):
            est=make_pipe(Xtr.iloc[fit_i],kind,False,{'C':10} if kind=='logistic' else None)
            if kind=='xgboost': est.set_params(**params)
            est.fit(Xtr.iloc[fit_i],ytr[fit_i]); oof[val_i,j]=est.predict_proba(Xtr.iloc[val_i])[:,1]
        print('OOF fold complete',fold_no,flush=True)
    ok=np.isfinite(oof).all(axis=1)
    meta=LogisticRegression(C=1.,max_iter=500,random_state=SEED).fit(oof[ok],ytr[ok])
    lr=make_pipe(Xtr,'logistic',False,{'C':10}); xp=make_pipe(Xtr,'xgboost',False); xp.set_params(**params)
    lr.fit(Xtr,ytr); xp.fit(Xtr,ytr)
    class Stack:
        classes_=np.array([0,1])
        def predict_proba(self,z):
            q=np.column_stack([lr.predict_proba(z)[:,1],xp.predict_proba(z)[:,1]])
            return meta.predict_proba(q)
    stack=Stack(); p=calibrate_probability_arrays(stack.predict_proba(Xcal)[:,1],ycal,stack.predict_proba(Xv)[:,1])
    row=add_metrics({'experiment':'Stacking temporel (méta Logistic, OOF expanding-window)',
        'configurations':1,'resampling':'none','oof_train_rows':int(ok.sum()),
        'components':'Logistic C=10; XGBoost 30-trial CV winner','training_seconds':time.perf_counter()-start},yv,p,late)
    append_result(row)

if __name__=='__main__': main()
