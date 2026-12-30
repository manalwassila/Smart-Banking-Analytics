"""Targeted week-10 UCI Taiwan experiments, development data only.

This script preserves all week-8/week-9 outputs and never evaluates or fits on
the historical 6,000-row holdout. Results are written beside this script.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import json, time, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "ml_optimization"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    f1_score, fbeta_score, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from threadpoolctl import threadpool_limits
from uci_taiwan_experiment import CATEGORICAL, RAW_SET, SEED, engineer, read_source
from uci_taiwan_advanced import build_model, make_preprocessor, profile_groups

warnings.filterwarnings("ignore", category=UserWarning)
SEED_CV = 2026
FPR_CAP = .20
FOLDS = 3
MODELS = ("RandomForest", "LightGBM", "XGBoost", "CatBoost")
RF_B = {"n_estimators":250,"max_depth":6,"min_samples_leaf":20,"min_samples_split":10,
        "max_features":.6,"class_weight":None}

def add_targeted_features(frame: pd.DataFrame, encoding: str) -> tuple[pd.DataFrame, list[str]]:
    """Row-local features only. No target-derived or cross-row statistics."""
    x, _ = engineer(frame)
    x = x.drop(columns=["ID", "TARGET"], errors="ignore")
    bill = frame[[f"BILL_AMT{i}" for i in range(1,7)]].astype(float)
    pay = frame[[f"PAY_AMT{i}" for i in range(1,7)]].astype(float)
    limit = frame["LIMIT_BAL"].astype(float).clip(lower=1)
    status_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    status = frame[status_cols].astype(float)
    delays = status.clip(lower=0)
    dcount = status.gt(0).sum(axis=1)

    # Signed log preserves the sign of statement credits/adjustments.
    for c in ["LIMIT_BAL", *bill.columns, *pay.columns]:
        v = frame[c].astype(float)
        x[f"signed_log_{c.lower()}"] = np.sign(v) * np.log1p(np.abs(v))
    # Robust row summaries and denominators protected from zero/near-zero.
    bmed, pmed = bill.median(axis=1), pay.median(axis=1)
    bq25, bq75 = bill.quantile(.25, axis=1), bill.quantile(.75, axis=1)
    pq25, pq75 = pay.quantile(.25, axis=1), pay.quantile(.75, axis=1)
    x["bill_median_to_limit"] = bmed / limit
    x["bill_q25_to_limit"] = bq25 / limit
    x["bill_q75_to_limit"] = bq75 / limit
    x["bill_iqr_to_limit"] = (bq75-bq25) / limit
    x["payment_median_to_limit"] = pmed / limit
    x["payment_q25_to_limit"] = pq25 / limit
    x["payment_q75_to_limit"] = pq75 / limit
    x["payment_iqr_to_limit"] = (pq75-pq25) / limit
    x["payment_median_to_abs_bill_median"] = pmed / bmed.abs().clip(lower=100)
    x["payment_sum_to_abs_bill_sum"] = pay.sum(axis=1) / bill.abs().sum(axis=1).clip(lower=100)
    # Interactions combine exposure, payment capacity and delinquency history.
    utilization = bill.abs().median(axis=1) / limit
    payment_capacity = pay.sum(axis=1) / limit
    x["utilization_x_delay_count"] = utilization * dcount
    x["payment_capacity_x_delay_count"] = payment_capacity * dcount
    x["recent_utilization_x_latest_delay"] = (bill["BILL_AMT1"].abs()/limit) * delays["PAY_0"]
    x["recent_payment_x_latest_delay"] = (pay["PAY_AMT1"]/limit) * delays["PAY_0"]
    x["limit_x_any_delay"] = np.log1p(limit) * status.gt(0).any(axis=1).astype(float)
    x["bill_payment_gap_to_limit"] = (bill.abs().median(axis=1)-pmed) / limit
    x["bill_monthly_change_median_to_limit"] = x[[f"bill_change_{i}_{i+1}" for i in range(1,6)]].median(axis=1) / limit
    x["payment_monthly_change_median_to_limit"] = x[[f"payment_change_{i}_{i+1}" for i in range(1,6)]].median(axis=1) / limit
    # Alternative repayment-status encodings are selected inside each inner fold.
    cat = [c for c in CATEGORICAL if c in x.columns]
    if encoding == "ordinal":
        for c in status_cols:
            x[c] = status[c].astype(float)
            cat.remove(c)
    elif encoding == "severity":
        for c in status_cols:
            x[c] = (status[c] > 0).astype(float) * (1 + delays[c])
            cat.remove(c)
    elif encoding == "onehot":
        pass
    else:
        raise ValueError(encoding)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x, cat

def threshold_f1(y, p):
    y=np.asarray(y,dtype=np.int8); p=np.asarray(p,dtype=float)
    order=np.argsort(-p,kind="mergesort"); ps=p[order]; ys=y[order]
    ends=np.r_[np.flatnonzero(np.diff(ps)!=0),len(ps)-1]
    tp=np.cumsum(ys)[ends]; fp=ends+1-tp
    pos=max(1,int(y.sum())); neg=max(1,len(y)-int(y.sum()))
    prec=tp/np.maximum(1,tp+fp); rec=tp/pos; f1=2*prec*rec/np.maximum(1e-15,prec+rec); fpr=fp/neg
    valid=np.flatnonzero(fpr<=FPR_CAP)
    if not len(valid): return float(np.nextafter(ps[0],np.inf))
    best=valid[np.lexsort((-ps[ends[valid]],fpr[valid],-f1[valid]))[0]]
    return float(ps[ends[best]])

def measure(y,p,t,hard_group):
    y=np.asarray(y,dtype=np.int8); p=np.asarray(p,dtype=float); pred=(p>=t).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    out={"threshold":float(t),"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
         "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
         "f2":float(fbeta_score(y,pred,beta=2,zero_division=0)),"roc_auc":float(roc_auc_score(y,p)),
         "average_precision":float(average_precision_score(y,p)),"specificity":float(tn/max(1,tn+fp)),
         "fpr":float(fp/max(1,tn+fp)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
    for label, mask in (("no_delay",~hard_group),("has_delay",hard_group)):
        if mask.sum():
            sub=measure_basic(y[mask],pred[mask])
            out.update({f"{label}_{k}":v for k,v in sub.items()})
    return out

def measure_basic(y,pred):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"n":int(len(y)),"positives":int(y.sum()),"precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
            "fpr":float(fp/max(1,tn+fp)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def params_sample(trial,name):
    encoding=trial.suggest_categorical("status_encoding",["onehot","ordinal","severity"])
    if name=="RandomForest":
        p={"n_estimators":trial.suggest_int("n_estimators",80,160,step=40),"max_depth":trial.suggest_categorical("max_depth",[5,7,9]),
           "min_samples_leaf":trial.suggest_int("min_samples_leaf",10,30,step=10),"min_samples_split":trial.suggest_categorical("min_samples_split",[5,10,20]),
           "max_features":trial.suggest_categorical("max_features",["sqrt",.4,.6]),"class_weight":trial.suggest_categorical("class_weight",[None,"balanced"])}
    elif name=="LightGBM":
        p={"n_estimators":trial.suggest_int("n_estimators",100,250,step=50),"num_leaves":trial.suggest_int("num_leaves",7,23),"max_depth":trial.suggest_categorical("max_depth",[3,5,7]),
           "learning_rate":trial.suggest_float("learning_rate",.02,.10,log=True),"min_child_samples":trial.suggest_int("min_child_samples",30,80,step=10),
           "reg_alpha":trial.suggest_float("reg_alpha",1e-3,5,log=True),"reg_lambda":trial.suggest_float("reg_lambda",.5,20,log=True),
           "colsample_bytree":trial.suggest_float("colsample_bytree",.65,.95),"subsample":trial.suggest_float("subsample",.65,.95),"class_weight":trial.suggest_categorical("class_weight",[None,"balanced"])}
    elif name=="XGBoost":
        p={"n_estimators":trial.suggest_int("n_estimators",100,250,step=50),"max_depth":trial.suggest_int("max_depth",2,5),"learning_rate":trial.suggest_float("learning_rate",.02,.10,log=True),
           "subsample":trial.suggest_float("subsample",.65,.95),"colsample_bytree":trial.suggest_float("colsample_bytree",.65,.95),"min_child_weight":trial.suggest_int("min_child_weight",2,10),
           "reg_alpha":trial.suggest_float("reg_alpha",1e-3,5,log=True),"reg_lambda":trial.suggest_float("reg_lambda",.5,20,log=True),"scale_pos_weight":trial.suggest_float("scale_pos_weight",1,3)}
    else:
        p={"iterations":trial.suggest_int("iterations",100,220,step=40),"depth":trial.suggest_int("depth",4,6),"learning_rate":trial.suggest_float("learning_rate",.02,.10,log=True),
           "l2_leaf_reg":trial.suggest_float("l2_leaf_reg",1,20,log=True),"auto_class_weights":trial.suggest_categorical("auto_class_weights",[None,"Balanced"])}
    return encoding,p

def fit_one(name,params,xtr,ytr,xva,cat):
    with threadpool_limits(limits=1):
        prep=make_preprocessor_with_categories(xtr,cat)
        a=prep.fit_transform(xtr); b=prep.transform(xva)
        model=build_model(name,dict(params)); model.fit(a,ytr)
        return model.predict_proba(b)[:,1]

def make_preprocessor_with_categories(x,cat):
    # Use the project preprocessor implementation with the selected status coding.
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    nums=[c for c in x.columns if c not in cat]
    return ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),nums),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32))]),cat)],sparse_threshold=0.0)

def fit_global(name,params,encoding,Xdict,catdict,itr,iva,y):
    return fit_one(name,params,Xdict[encoding].iloc[itr],y[itr],Xdict[encoding].iloc[iva],catdict[encoding])

def fit_experts(name,params,encoding,Xdict,catdict,itr,iva,y,group):
    pred=np.full(len(iva),np.nan); va_group=group[iva]
    for expert_mask in (False,True):
        trsel=group[itr]==expert_mask; vasel=va_group==expert_mask
        if vasel.sum()==0: continue
        if trsel.sum()<50: raise RuntimeError("Insufficient training rows for a specialist expert")
        pred[vasel]=fit_one(name,params,Xdict[encoding].iloc[itr[trsel]],y[itr[trsel]],Xdict[encoding].iloc[iva[vasel]],catdict[encoding])
    if not np.isfinite(pred).all(): raise RuntimeError("Specialist predictions incomplete")
    return pred

def internal_oof(name,params,encoding,Xdict,catdict,folds,y,group,specialist):
    out=np.full(len(y),np.nan)
    for tr,va in folds:
        if specialist: out[va]=fit_experts(name,params,encoding,Xdict,catdict,tr,va,y,group)
        else: out[va]=fit_global(name,params,encoding,Xdict,catdict,tr,va,y)
    if not np.isfinite(out).all(): raise RuntimeError("Incomplete internal OOF predictions")
    return out

def get_data():
    frame=read_source(); y=frame.TARGET.astype("int8").to_numpy(); allidx=np.arange(len(frame))
    dev,hold=train_test_split(allidx,test_size=.20,random_state=SEED,stratify=y); dev=np.sort(dev)
    groups=profile_groups(frame); xdict={}; catdict={}
    for enc in ("onehot","ordinal","severity"):
        xdict[enc],catdict[enc]=add_targeted_features(frame,enc)
    delay_group=frame[["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]].gt(0).any(axis=1).to_numpy()
    folds=list(StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED_CV).split(xdict["onehot"].iloc[dev],y[dev],groups[dev]))
    for i,(tr,va) in enumerate(folds,1):
        if set(groups[dev[tr]]) & set(groups[dev[va]]): raise AssertionError(f"Profile overlap in outer fold {i}")
    return frame,y,dev,groups,delay_group,xdict,catdict,folds,len(hold)

def run(max_trials=2):
    OUT.mkdir(parents=True,exist_ok=True)
    frame,y,dev,groups,delay,xdict,catdict,outer,hold_n=get_data()
    (OUT/"protocol.json").write_text(json.dumps({"development_rows":len(dev),"historical_holdout_rows_excluded":hold_n,
        "outer_folds":3,"inner_folds":3,"grouping":"exact raw 23-predictor profile, ID and TARGET excluded",
        "threshold":"internal OOF F1 maximum subject to FPR <= 0.20",
        "specialist_gate":"at least one strictly positive code in PAY_0, PAY_2..PAY_6",
        "features":"67 existing plus signed logs, robust quantiles/medians/ratios, interactions and changes",
        "status_encodings":["onehot","ordinal","severity"],"optuna_trials_per_model_outer_fold":max_trials,
        "holdout_metrics_opened":False,"tuning_uses_external_folds":False},indent=2),encoding="utf-8")
    rows=[]; pred_frames=[]; trial_file=OUT/"trials.jsonl"
    for fold_no,(tr,va) in enumerate(outer,1):
        itr_global=dev[tr]; iva_global=dev[va]; xo=xdict["onehot"].iloc[itr_global].reset_index(drop=True); yo=y[itr_global]; go=groups[itr_global]
        xouter={enc:xdict[enc].iloc[itr_global].reset_index(drop=True) for enc in xdict}
        inner=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED_CV+fold_no).split(xo,yo,go))
        # RF-B reference with the same outer and inner folds and the exact 67-feature matrix.
        base,_=engineer(frame)
        base=base.drop(columns=["ID","TARGET"],errors="ignore")
        basecat=[c for c in CATEGORICAL if c in base.columns]
        basep=np.full(len(yo),np.nan)
        for it,iv in inner: basep[iv]=fit_one("RandomForest",RF_B,base.iloc[itr_global[it]],yo[it],base.iloc[itr_global[iv]],basecat)
        bth=threshold_f1(yo,basep)
        bp=fit_one("RandomForest",RF_B,base.iloc[itr_global],yo,base.iloc[iva_global],basecat)
        for candidate,p,th,params,elapsed in [("RF-B",bp,bth,RF_B,0.)]:
            m=measure(y[iva_global],p,th,delay[iva_global]); rows.append({"candidate":candidate,"model":"RandomForest","outer_fold":fold_no,"status_encoding":"week9_baseline","params_json":json.dumps(params),"fit_seconds":elapsed,**m})
            pred_frames.extend({"candidate":candidate,"outer_fold":fold_no,"row_index":int(i),"group":int(groups[i]),"y":int(y[i]),"probability":float(pr),"threshold":float(th),"no_delay":bool(not delay[i])} for i,pr in zip(iva_global,p))
        for name in MODELS:
            db=OUT/f"{name.lower()}_outer{fold_no}.sqlite3"
            study=optuna.create_study(study_name=f"week10_targeted_{name.lower()}_outer{fold_no}",storage=f"sqlite:///{db.as_posix()}",direction="maximize",load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=SEED_CV+fold_no))
            for stale in study.get_trials(deepcopy=False):
                if stale.state==optuna.trial.TrialState.RUNNING: study.tell(stale.number,state=optuna.trial.TrialState.FAIL)
            done=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
            def objective(trial):
                encoding,params=params_sample(trial,name); t0=time.perf_counter()
                glob=internal_oof(name,params,encoding,xouter,catdict,inner,yo,delay[itr_global],False)
                spec=internal_oof(name,params,encoding,xouter,catdict,inner,yo,delay[itr_global],True)
                tg=threshold_f1(yo,glob); ts=threshold_f1(yo,spec)
                mg=measure(yo,glob,tg,delay[itr_global]); ms=measure(yo,spec,ts,delay[itr_global])
                # Equal weight to overall F1 for both architectures. The fixed FPR
                # constraint is enforced at each candidate's internal threshold.
                score=(mg["f1"]+ms["f1"])/2
                trial.set_user_attr("global_threshold",tg); trial.set_user_attr("specialist_threshold",ts)
                trial.set_user_attr("global_fpr",mg["fpr"]); trial.set_user_attr("specialist_fpr",ms["fpr"])
                trial.set_user_attr("global_no_delay_recall",mg["no_delay_recall"]); trial.set_user_attr("specialist_no_delay_recall",ms["no_delay_recall"])
                trial.set_user_attr("elapsed_seconds",time.perf_counter()-t0)
                with trial_file.open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"model":name,"outer_fold":fold_no,"trial":trial.number,"encoding":encoding,"params":params,"global":mg,"specialist":ms,"seconds":trial.user_attrs["elapsed_seconds"]})+"\n")
                return score
            if done<max_trials:
                study.optimize(objective,n_trials=max_trials-done,n_jobs=1,show_progress_bar=False,catch=(Exception,))
            complete=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
            if not complete: continue
            best=max(complete,key=lambda t:t.value); enc=best.params.pop("status_encoding",best.params.get("status_encoding","onehot")) if False else best.params["status_encoding"]
            params={k:v for k,v in best.params.items() if k!="status_encoding"}
            # Recreate internal OOF thresholds from only this outer-training partition.
            for specialist,label in ((False,"Global"),(True,"TwoExperts")):
                pin=internal_oof(name,params,enc,xouter,catdict,inner,yo,delay[itr_global],specialist); th=threshold_f1(yo,pin)
                if specialist: pout=fit_experts(name,params,enc,xdict,catdict,itr_global,iva_global,y,delay)
                else: pout=fit_global(name,params,enc,xdict,catdict,itr_global,iva_global,y)
                m=measure(y[iva_global],pout,th,delay[iva_global]); cand=f"{name}_{label}"
                rows.append({"candidate":cand,"model":name,"outer_fold":fold_no,"status_encoding":enc,"params_json":json.dumps(params),"fit_seconds":best.user_attrs.get("elapsed_seconds"),"trials_completed":len(complete),**m})
                pred_frames.extend({"candidate":cand,"outer_fold":fold_no,"row_index":int(i),"group":int(groups[i]),"y":int(y[i]),"probability":float(pr),"threshold":float(th),"no_delay":bool(not delay[i])} for i,pr in zip(iva_global,pout))
            pd.DataFrame(rows).to_csv(OUT/"outer_fold_metrics_checkpoint.csv",index=False)
            pd.DataFrame(pred_frames).to_csv(OUT/"outer_predictions_checkpoint.csv",index=False)
            print(f"outer={fold_no} model={name} trials={len(complete)} best_joint_F1={best.value:.4f} encoding={enc}",flush=True)
    fold_df=pd.DataFrame(rows); fold_df.to_csv(OUT/"outer_fold_metrics.csv",index=False)
    pred_df=pd.DataFrame(pred_frames); pred_df.to_csv(OUT/"outer_predictions.csv",index=False)
    summary=finalize_summary(fold_df,OUT)
    paired_bootstrap(pred_df,OUT)
    plot_results(pred_df,fold_df,OUT)
    return summary

def paired_bootstrap(pred, out, n=1000):
    rng=np.random.default_rng(20261219); ref=pred[pred.candidate=="RF-B"].sort_values("row_index").set_index("row_index")
    rows=[]
    for candidate,g in pred[pred.candidate!="RF-B"].groupby("candidate"):
        g=g.sort_values("row_index").set_index("row_index"); common=ref.index.intersection(g.index)
        if len(common)==0: continue
        r=ref.loc[common]; c=g.loc[common]; _,inv=np.unique(r.group.to_numpy(),return_inverse=True); ng=int(inv.max()+1)
        yr=r.y.to_numpy(dtype=np.int8); nr=r.no_delay.to_numpy(dtype=bool)
        pr=(r.probability.to_numpy()>=r.threshold.to_numpy()).astype(np.int8)
        pc=(c.probability.to_numpy()>=c.threshold.to_numpy()).astype(np.int8)
        def grouped_conf(yv,pv,mask):
            yy=yv[mask]; predv=pv[mask]; gi=inv[mask]
            out=np.zeros((ng,4),dtype=np.int32)
            np.add.at(out[:,0],gi[(yy==0)&(predv==0)],1)
            np.add.at(out[:,1],gi[(yy==0)&(predv==1)],1)
            np.add.at(out[:,2],gi[(yy==1)&(predv==0)],1)
            np.add.at(out[:,3],gi[(yy==1)&(predv==1)],1)
            return out
        ref_all=grouped_conf(yr,pr,np.ones(len(yr),dtype=bool)); cand_all=grouped_conf(yr,pc,np.ones(len(yr),dtype=bool))
        ref_nd=grouped_conf(yr,pr,nr); cand_nd=grouped_conf(yr,pc,nr)
        # Multinomial group multiplicities reproduce cluster bootstrap draws while
        # avoiding materializing millions of repeated row indices.
        weights=rng.multinomial(ng,np.full(ng,1/ng),size=n).astype(np.int32)
        def scores(conf):
            tn,fp,fn,tp=(weights@conf[:,j].astype(np.int64) for j in range(4))
            return {"precision":tp/np.maximum(1,tp+fp),"recall":tp/np.maximum(1,tp+fn),
                    "f1":2*tp/np.maximum(1,2*tp+fp+fn),"accuracy":(tn+tp)/np.maximum(1,tn+fp+fn+tp)}
        sr,sc=scores(ref_all),scores(cand_all); srd,scd=scores(ref_nd),scores(cand_nd)
        diffs={k:sc[k]-sr[k] for k in sr}; diffs["no_delay_recall"]=scd["recall"]-srd["recall"]
        for metric,vals in diffs.items():
            rows.append({"candidate":candidate,"metric":metric,"delta_vs_RF_B":float(np.mean(vals)),"ci95_low":float(np.quantile(vals,.025)),"ci95_high":float(np.quantile(vals,.975)),"bootstrap_replicates":n,"unit":"exact source-profile group","conditional_on":"stored outer-fold predictions and internally selected thresholds"})
    pd.DataFrame(rows).to_csv(out/"paired_group_bootstrap_ci.csv",index=False)

def finalize_summary(fold,out):
    metric_cols=["accuracy","precision","recall","f1","f2","roc_auc","average_precision","specificity","fpr",
                 "no_delay_recall","no_delay_precision","no_delay_fpr","has_delay_recall"]
    summary=fold.groupby(["candidate","model"],dropna=False)[metric_cols].mean().reset_index()
    counts=fold.groupby(["candidate","model"],dropna=False).agg(outer_folds=("outer_fold","nunique"),
        fpr_over_20_pct_folds=("fpr",lambda s:int((s>.20).sum())),tn=("tn","sum"),fp=("fp","sum"),fn=("fn","sum"),tp=("tp","sum"),
        no_delay_n=("no_delay_n","sum"),no_delay_positives=("no_delay_positives","sum"),no_delay_tn=("no_delay_tn","sum"),
        no_delay_fp=("no_delay_fp","sum"),no_delay_fn=("no_delay_fn","sum"),no_delay_tp=("no_delay_tp","sum"),
        has_delay_n=("has_delay_n","sum"),has_delay_positives=("has_delay_positives","sum"),has_delay_tn=("has_delay_tn","sum"),
        has_delay_fp=("has_delay_fp","sum"),has_delay_fn=("has_delay_fn","sum"),has_delay_tp=("has_delay_tp","sum"),
        trials_completed=("trials_completed","sum")).reset_index()
    enc=fold.groupby(["candidate","model"],dropna=False).apply(lambda d:
        ", ".join(f"fold{int(r.outer_fold)}={r.status_encoding}" for r in d.sort_values("outer_fold").itertuples()),include_groups=False).reset_index(name="status_encodings_by_fold")
    summary=summary.merge(counts,on=["candidate","model"]).merge(enc,on=["candidate","model"])
    summary.to_csv(out/"comparative_metrics.csv",index=False)
    return summary

def plot_results(pred,fold,out):
    chosen=["RF-B","RandomForest_TwoExperts","LightGBM_TwoExperts","XGBoost_TwoExperts","CatBoost_TwoExperts"]
    names=[n for n in chosen if n in set(pred.candidate)]
    if not names: return
    fig,axs=plt.subplots(2,2,figsize=(15,11),dpi=180)
    ax=axs[0,0]
    for name in names:
        g=pred[pred.candidate==name]; fpr,tpr,_=roc_curve(g.y,g.probability); ax.plot(fpr,tpr,label=f"{name} AUC={roc_auc_score(g.y,g.probability):.3f}")
    ax.plot([0,1],[0,1],"--",color="grey"); ax.set(xlabel="False Positive Rate",ylabel="Recall",title="ROC on pooled outer OOF"); ax.legend(fontsize=7)
    ax=axs[0,1]
    for name in names:
        g=pred[pred.candidate==name]; p,r,_=precision_recall_curve(g.y,g.probability); ax.plot(r,p,label=f"{name} AP={average_precision_score(g.y,g.probability):.3f}")
    ax.set(xlabel="Recall",ylabel="Precision",title="Precision–Recall on pooled outer OOF"); ax.legend(fontsize=7)
    ax=axs[1,0]
    for name in names:
        g=pred[(pred.candidate==name)&pred.no_delay]; yy=g.y.to_numpy(); pp=g.probability.to_numpy(); th=g.threshold.to_numpy(); pr=(pp>=th).astype(int)
        if yy.sum(): ax.bar(name,recall_score(yy,pr,zero_division=0))
    ax.set(ylabel="Recall",title="Défauts détectés chez les clients sans retard positif") ; ax.tick_params(axis="x",rotation=20)
    ax=axs[1,1]
    fm=fold.groupby("candidate").agg(recall=("recall","mean"),fpr=("fpr","mean"))
    for name in names:
        if name in fm.index: ax.scatter(fm.loc[name,"fpr"],fm.loc[name,"recall"],s=55,label=name)
    ax.axvline(.20,color="red",linestyle="--",label="FPR 20 %"); ax.set(xlabel="FPR moyenne externe",ylabel="Recall moyen externe",title="Compromis par candidat"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out/"targeted_outer_oof_curves.png",bbox_inches="tight"); plt.close(fig)
    # Confusion matrices from pooled outer predictions at thresholds fixed internally.
    fig,axs=plt.subplots(1,len(names),figsize=(4*len(names),3.8),dpi=180)
    if len(names)==1: axs=[axs]
    for ax,name in zip(axs,names):
        g=pred[pred.candidate==name]; pr=(g.probability.to_numpy()>=g.threshold.to_numpy()).astype(int); cm=confusion_matrix(g.y,pr,labels=[0,1])
        im=ax.imshow(cm,cmap="Greens"); ax.set(title=name,xlabel="Prédit",ylabel="Réel",xticks=[0,1],yticks=[0,1])
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
    fig.tight_layout(); fig.savefig(out/"confusion_outer_oof.png",bbox_inches="tight"); plt.close(fig)

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--finalize":
        pred=pd.read_csv(OUT/"outer_predictions.csv"); fold=pd.read_csv(OUT/"outer_fold_metrics.csv")
        finalize_summary(fold,OUT); paired_bootstrap(pred,OUT); plot_results(pred,fold,OUT)
        print("Finalisation des métriques et figures terminée.",flush=True)
    else:
        trials=int(os.getenv("WEEK10_TRIALS_PER_MODEL_FOLD","2"))
        print(json.dumps(run(trials).to_dict(orient="records"),indent=2),flush=True)
