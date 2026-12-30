"""Nested grouped week-9 tuning. Writes only beneath reports/week9/uci_taiwan."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, time, hashlib, warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'/'ml_optimization'))
import numpy as np, pandas as pd, optuna
from sklearn.model_selection import train_test_split,StratifiedGroupKFold
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score,fbeta_score,roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from uci_taiwan_experiment import read_source,engineer,RAW_SET,CATEGORICAL,SEED
from uci_taiwan_advanced import make_preprocessor,profile_groups,build_model

SEED_CV=2026; K=3; MAX_TRIALS=5; FPR_CAP=.20
OUT.mkdir(parents=True,exist_ok=True)

def best_threshold(y,p,cap=FPR_CAP):
    """Maximize empirical recall with FPR<=cap; tie-break by lower FPR then higher threshold."""
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    order=np.argsort(-p,kind='mergesort'); ps=p[order]; ys=y[order]
    ends=np.r_[np.flatnonzero(np.diff(ps)!=0),len(ps)-1]
    tp=np.cumsum(ys)[ends]; fp=(ends+1)-tp
    positives=max(1,int(y.sum())); negatives=max(1,int(len(y)-y.sum()))
    recall=tp/positives; fpr=fp/negatives
    ok=np.flatnonzero(fpr<=cap)
    if len(ok)==0: return float(np.nextafter(ps[0],np.inf))
    best=ok[np.lexsort((-ps[ok],fpr[ok],-recall[ok]))[0]]
    return float(ps[ends[best]])

def measure(y,p,t):
    pred=(np.asarray(p)>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=float(t),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
      recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),f2=fbeta_score(y,pred,beta=2,zero_division=0),
      roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),specificity=tn/(tn+fp),fpr=fp/(tn+fp),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def sample(trial,name):
    if name=='RandomForest':
        return dict(n_estimators=trial.suggest_int('n_estimators',150,400,step=50),max_depth=trial.suggest_categorical('max_depth',[6,10,14,None]),min_samples_leaf=trial.suggest_int('min_samples_leaf',5,30,step=5),min_samples_split=trial.suggest_categorical('min_samples_split',[2,5,10,20]),max_features=trial.suggest_categorical('max_features',['sqrt',.4,.6,.8]),class_weight=trial.suggest_categorical('class_weight',[None,'balanced','balanced_subsample']))
    if name=='LightGBM':
        return dict(n_estimators=trial.suggest_int('n_estimators',150,500,step=50),num_leaves=trial.suggest_int('num_leaves',7,31),max_depth=trial.suggest_categorical('max_depth',[3,5,7,-1]),learning_rate=trial.suggest_float('learning_rate',.015,.1,log=True),min_child_samples=trial.suggest_int('min_child_samples',20,100,step=10),reg_alpha=trial.suggest_float('reg_alpha',1e-4,10,log=True),reg_lambda=trial.suggest_float('reg_lambda',.1,30,log=True),colsample_bytree=trial.suggest_float('colsample_bytree',.6,1),subsample=trial.suggest_float('subsample',.6,1),class_weight=trial.suggest_categorical('class_weight',[None,'balanced']))
    if name=='XGBoost':
        return dict(n_estimators=trial.suggest_int('n_estimators',150,500,step=50),max_depth=trial.suggest_int('max_depth',2,6),learning_rate=trial.suggest_float('learning_rate',.015,.1,log=True),subsample=trial.suggest_float('subsample',.6,1),colsample_bytree=trial.suggest_float('colsample_bytree',.6,1),min_child_weight=trial.suggest_int('min_child_weight',1,12),reg_alpha=trial.suggest_float('reg_alpha',1e-4,10,log=True),reg_lambda=trial.suggest_float('reg_lambda',.1,30,log=True),scale_pos_weight=trial.suggest_float('scale_pos_weight',1,3.5))
    if name=='CatBoost':
        return dict(iterations=trial.suggest_int('iterations',150,500,step=50),depth=trial.suggest_int('depth',4,8),learning_rate=trial.suggest_float('learning_rate',.015,.1,log=True),l2_leaf_reg=trial.suggest_float('l2_leaf_reg',1,30,log=True),auto_class_weights=trial.suggest_categorical('auto_class_weights',[None,'Balanced']))

def fit_predict(name,params,xtr,ytr,xva):
    from sklearn.pipeline import Pipeline
    with threadpool_limits(limits=1):
        if name=='CatBoost':
            model=build_model(name,params); model.fit(xtr,ytr,cat_features=[c for c in CATEGORICAL if c in xtr]); return model.predict_proba(xva)[:,1],model
        prep=make_preprocessor(xtr); a=prep.fit_transform(xtr); b=prep.transform(xva)
        model=build_model(name,params); model.fit(a,ytr); return model.predict_proba(b)[:,1],Pipeline([('prep',prep),('clf',model)])

def main():
    frame=read_source(); y=frame.TARGET.astype('int8').to_numpy(); x,_=engineer(frame); x=x.drop(columns=['ID','TARGET'],errors='ignore')
    # Reconstruct the fixed historical development split, then exclude all 6k holdout rows.
    allidx=np.arange(len(frame)); dev,hold=train_test_split(allidx,test_size=.20,random_state=SEED,stratify=y)
    dev=np.sort(dev); groups=profile_groups(frame)
    outer=list(StratifiedGroupKFold(n_splits=K,shuffle=True,random_state=SEED_CV).split(x.iloc[dev],y[dev],groups[dev]))
    for i,(tr,va) in enumerate(outer):
        assert not set(groups[dev[tr]]).intersection(groups[dev[va]])
    # Smoke test on a small, group-disjoint subset before optimization.
    tr,va=outer[0]; ix=dev[tr[:1200]]; iv=dev[va[:400]]
    probs,_=fit_predict('RandomForest',dict(n_estimators=20,max_depth=4,min_samples_leaf=10,min_samples_split=10,max_features='sqrt',class_weight=None),x.iloc[ix],y[ix],x.iloc[iv])
    assert np.isfinite(probs).all() and len(probs)==len(iv)
    (OUT/'pipeline_smoke_test.json').write_text(json.dumps({'passed':True,'n_train':len(ix),'n_validation':len(iv),'validation_group_overlap':0,'holdout_rows_excluded':len(hold)},indent=2))
    allres=[]; fprows=[]
    # RF-B fixed candidate, evaluated with the exact outer folds and inner threshold procedure.
    configs={'RF-B':('RandomForest',dict(n_estimators=250,max_depth=6,min_samples_leaf=20,min_samples_split=10,max_features=.6,class_weight=None))}
    for model in ['RandomForest','LightGBM','XGBoost','CatBoost']:
        configs[model]=(model,None)
    for outer_no,(otr,ova) in enumerate(outer,1):
        oi=dev[otr]; vi=dev[ova]; xo=x.iloc[oi].reset_index(drop=True); yo=y[oi]; go=groups[oi]
        inner=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED_CV+outer_no).split(xo,yo,go))
        for label,(name,fixed) in configs.items():
            if fixed is not None:
                innerp=np.zeros(len(yo));
                for it,iv in inner: innerp[iv],_=fit_predict(name,fixed,xo.iloc[it],yo[it],xo.iloc[iv])
                threshold=best_threshold(yo,innerp)
                p,model=fit_predict(name,fixed,x.iloc[oi],y[oi],x.iloc[vi]); m=measure(y[vi],p,threshold)
                row={'candidate':label,'outer_fold':outer_no,'trials_completed':0,'fit_seconds':None,'params_json':json.dumps(fixed),**m}
                allres.append(row); continue
            db=OUT/f'{name.lower()}_outer{outer_no}.sqlite3'; storage=f'sqlite:///{db.as_posix()}'
            study=optuna.create_study(study_name=f'w9_{name.lower()}_outer{outer_no}',storage=storage,direction='maximize',load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=SEED_CV+outer_no))
            for stale in study.get_trials(deepcopy=False):
                if stale.state==optuna.trial.TrialState.RUNNING: study.tell(stale.number,state=optuna.trial.TrialState.FAIL)
            def objective(trial):
                params=sample(trial,name); innerp=np.zeros(len(yo)); elapsed=0.
                for fold,(it,iv) in enumerate(inner,1):
                    start=time.perf_counter(); innerp[iv],_=fit_predict(name,params,xo.iloc[it],yo[it],xo.iloc[iv]); elapsed+=time.perf_counter()-start
                    pd.DataFrame([{'trial':trial.number,'inner_fold':fold,'seconds':elapsed}]).to_csv(OUT/f'{name.lower()}_outer{outer_no}_fold_checkpoints.csv',mode='a',header=not (OUT/f'{name.lower()}_outer{outer_no}_fold_checkpoints.csv').exists(),index=False)
                th=best_threshold(yo,innerp); score=measure(yo,innerp,th)
                trial.set_user_attr('threshold',th); trial.set_user_attr('inner_fpr',score['fpr']); trial.set_user_attr('inner_recall',score['recall']); trial.set_user_attr('fit_seconds',elapsed)
                with (OUT/f'{name.lower()}_outer{outer_no}_trials.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'trial':trial.number,'params':params,'inner':score,'fit_seconds':elapsed})+'\n')
                return score['recall'] if score['fpr']<=FPR_CAP else 0.
            # Progressive resumable checkpoints at 5, then optionally 20/50/100.
            target=int(os.getenv('WEEK9_TRIALS','5'))
            completed=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
            study.optimize(objective,n_trials=max(0,target-completed),n_jobs=1,show_progress_bar=False)
            if study.best_trial is None: continue
            params=study.best_params; innerp=np.zeros(len(yo))
            for it,iv in inner: innerp[iv],_=fit_predict(name,params,xo.iloc[it],yo[it],xo.iloc[iv])
            threshold=best_threshold(yo,innerp); start=time.perf_counter(); p,model=fit_predict(name,params,x.iloc[oi],y[oi],x.iloc[vi]); elapsed=time.perf_counter()-start;m=measure(y[vi],p,threshold)
            allres.append({'candidate':label,'outer_fold':outer_no,'trials_completed':len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]),'fit_seconds':elapsed,'params_json':json.dumps(params),**m})
            print(f'{name} outer={outer_no} trials={len(study.trials)} recall={m["recall"]:.4f} FPR={m["fpr"]:.4f}',flush=True)
            pd.DataFrame(allres).to_csv(OUT/'outer_fold_metrics.csv',index=False)
    pd.DataFrame(allres).to_csv(OUT/'outer_fold_metrics.csv',index=False)
    pd.DataFrame(allres).groupby('candidate').agg({k:['mean','std'] for k in ['recall','fpr','precision','f1','f2','roc_auc','average_precision','accuracy','specificity']}).to_csv(OUT/'candidate_summary.csv')

if __name__=='__main__': main()
