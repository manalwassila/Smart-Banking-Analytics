"""Development-only OOF evaluation and plots for Week 8 UCI experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ml_optimization"))
import uci_taiwan_advanced as adv

OUT = ROOT / "reports/week8/uci_taiwan/advanced"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def threshold_metrics(y, p, threshold):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "accuracy": float((tn+tp)/len(y)),
            "precision": float(tp/(tp+fp)) if tp+fp else 0.0,
            "recall": float(tp/(tp+fn)) if tp+fn else 0.0,
            "f1": float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0,
            "f2": float(5*tp/(5*tp+4*fn+fp)) if 5*tp+4*fn+fp else 0.0,
            "fpr": float(fp/(fp+tn)) if fp+tn else 0.0,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def constrained_threshold(y, p, max_fpr=.20):
    fpr, tpr, thresholds = roc_curve(y, p)
    ok = np.flatnonzero(fpr <= max_fpr)
    return float(thresholds[ok[np.argmax(tpr[ok])]]) if len(ok) else 1.0


def max_f2_threshold(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    if not len(thresholds): return .5
    f2=(5*precision[:-1]*recall[:-1])/(4*precision[:-1]+recall[:-1]+1e-15)
    return float(thresholds[int(np.argmax(f2))])


def evaluate_oof():
    _, y, dev, groups, folds, sets = adv.get_context()
    lgb_params = json.loads((OUT / "optuna_lgbm_best.json").read_text())['best_params']
    rf_params = json.loads((OUT / "optuna_randomforest_best.json").read_text())['best_params']
    xgb_params = json.loads((OUT / "optuna_xgboost_best.json").read_text())['best_params']
    configs = [
        ("LightGBM screen", "LightGBM", "engineered67", {}, False, "none"),
        ("LightGBM Optuna", "LightGBM", "engineered67", lgb_params, False, "none"),
        ("LightGBM random oversampling", "LightGBM", "engineered67",
         {"n_estimators":180,"num_leaves":15,"max_depth":5,"learning_rate":.04,"reg_lambda":10}, False,"random_over"),
        ("Random Forest regularized Optuna", "RandomForest", "engineered67", rf_params, False,"none"),
        ("XGBoost Optuna", "XGBoost", "engineered67", xgb_params, False,"none"),
    ]
    oof = {}; summary=[]
    pred_path=OUT/"advanced_oof_predictions.csv"
    fold_path=OUT/"advanced_oof_fold_metrics.csv"
    previous=pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
    fold_rows=pd.read_csv(fold_path).to_dict("records") if fold_path.exists() else []
    for label, model_name, feature_set, params, weighted, sampler in configs:
        pred = np.full(len(y), np.nan); train_fold_ap=[]
        if len(previous):
            old=previous[previous.model==label]
            pred[old.row_index.astype(int).to_numpy()]=old.probability.to_numpy()
        old_rows=[r for r in fold_rows if r["model"]==label]
        train_fold_ap.extend(float(r["train_ap"]) for r in old_rows)
        for fold_no,(tr,va) in enumerate(folds,1):
            if any(int(r["fold"])==fold_no for r in old_rows):
                continue
            tr_ids,va_ids=dev[tr],dev[va]; x=sets[feature_set]
            pv,pt,_,meta=adv.model_fit_predict(model_name,x.iloc[tr_ids],y[tr_ids],groups[tr_ids],
                x.iloc[va_ids],y[va_ids],groups[va_ids],params=params,weighted=weighted,sampler_name=sampler)
            pred[va_ids]=pv
            train_ap=average_precision_score(y[tr_ids],pt); train_fold_ap.append(train_ap)
            m=adv.metrics(y[va_ids],pv,.5)
            fold_rows.append({"model":label,"fold":fold_no,"train_ap":train_ap,"validation_ap":m['pr_auc'],
                "validation_roc_auc":m['roc_auc'],"validation_accuracy":m['accuracy'],"validation_precision":m['precision'],
                "validation_recall":m['recall'],"validation_f1":m['f1'],"validation_f2":m['f2'],
                "tn":m['tn'],"fp":m['fp'],"fn":m['fn'],"tp":m['tp'],"best_iteration":meta.get('best_iteration'),"use_test":False})
            append=True
            pd.DataFrame(fold_rows).to_csv(fold_path,index=False)
            new=pd.DataFrame({"model":label,"row_index":va_ids,"y":y[va_ids],"probability":pv,"fold":fold_no,"use_test":False})
            new.to_csv(pred_path,mode='a' if pred_path.exists() else 'w',header=not pred_path.exists(),index=False)
            print(f"OOF checkpoint {label} fold={fold_no} AP={m['pr_auc']:.5f}",flush=True)
        valid=dev[np.isfinite(pred[dev])]; yy=y[valid]; pp=pred[valid]
        at05=threshold_metrics(yy,pp,.5)
        row={"model":label,"feature_set":feature_set,"params_json":json.dumps(params,sort_keys=True),
             "folds":len(folds),"pr_auc":float(average_precision_score(yy,pp)),"roc_auc":float(roc_auc_score(yy,pp)),
             **{k:v for k,v in at05.items() if k not in ('threshold',)},
             "mean_train_ap":float(np.mean(train_fold_ap)),"generalization_gap_ap":float(np.mean(train_fold_ap)-average_precision_score(yy,pp)),
             "use_test":False}
        summary.append(row); oof[label]=(yy,pp,valid)
    pd.DataFrame(fold_rows).to_csv(fold_path,index=False)
    pd.DataFrame(summary).sort_values("pr_auc",ascending=False).to_csv(OUT/"advanced_oof_model_ranking.csv",index=False)
    plot_curves(oof)
    return oof,summary


def plot_curves(oof):
    fig,ax=plt.subplots(figsize=(7,6))
    for name,(y,p,_) in oof.items():
        fpr,tpr,_=roc_curve(y,p); ax.plot(fpr,tpr,label=f"{name} (AUC {roc_auc_score(y,p):.3f})")
    ax.plot([0,1],[0,1],"k--",lw=1); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC — grouped development OOF")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG/"advanced_oof_roc.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6))
    for name,(y,p,_) in oof.items():
        pr,rec,_=precision_recall_curve(y,p); ax.plot(rec,pr,label=f"{name} (AP {average_precision_score(y,p):.3f})")
    prevalence=float(np.mean(next(iter(oof.values()))[0])); ax.axhline(prevalence,color="k",ls="--",lw=1,label=f"Prevalence {prevalence:.3f}")
    ax.set(xlabel="Recall",ylabel="Precision",title="Precision–Recall — grouped development OOF"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"advanced_oof_precision_recall.png",dpi=160); plt.close(fig)


def calibration_and_thresholds():
    """Nested group-disjoint calibration and FPR cap, evaluated on outer folds."""
    _,y,dev,groups,folds,sets=adv.get_context()
    params=json.loads((OUT/"optuna_lgbm_best.json").read_text())['best_params']
    rows=[]; predictions={}; thresholds={}
    for fold_no,(outer_tr,outer_va) in enumerate(folds,1):
        tr_ids,va_ids=dev[outer_tr],dev[outer_va]
        fit_ids,cal_ids=train_test_split(tr_ids,test_size=.22,random_state=adv.SEED+fold_no,
            stratify=y[tr_ids])
        # Profiles are deduplicated across outer folds; additionally ensure no
        # profile group can straddle the inner fit/calibration split.
        cal_groups=set(groups[cal_ids]); fit_ids=np.asarray([i for i in fit_ids if groups[i] not in cal_groups])
        x=sets['engineered67']
        p_cal,_,model,meta=adv.model_fit_predict("LightGBM",x.iloc[fit_ids],y[fit_ids],groups[fit_ids],
            x.iloc[cal_ids],y[cal_ids],groups[cal_ids],params=params)
        prep=meta['preprocessor']; x_outer=prep.transform(x.iloc[va_ids]); p_outer=model.predict_proba(x_outer)[:,1]
        # Probability calibrators are fitted only on inner calibration groups.
        eps=1e-6; z_cal=np.log(np.clip(p_cal,eps,1-eps)/(1-np.clip(p_cal,eps,1-eps))).reshape(-1,1)
        z_outer=np.log(np.clip(p_outer,eps,1-eps)/(1-np.clip(p_outer,eps,1-eps))).reshape(-1,1)
        sigmoid=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000).fit(z_cal,y[cal_ids])
        calibrated={"raw":p_outer,"sigmoid":sigmoid.predict_proba(z_outer)[:,1]}
        iso=IsotonicRegression(out_of_bounds='clip').fit(p_cal,y[cal_ids])
        calibrated['isotonic']=iso.predict(p_outer)
        calibrated_cal={"raw":p_cal,"sigmoid":sigmoid.predict_proba(z_cal)[:,1],"isotonic":iso.predict(p_cal)}
        for method,pv in calibrated.items():
            key=(method,"fpr20")
            predictions.setdefault(key,np.full(len(y),np.nan)); predictions[key][va_ids]=pv
            cal_p=calibrated_cal[method]
            for policy,threshold in (("fpr20",constrained_threshold(y[cal_ids],cal_p)),
                                     ("max_f2",max_f2_threshold(y[cal_ids],cal_p))):
                key=(method,policy); predictions.setdefault(key,np.full(len(y),np.nan)); predictions[key][va_ids]=pv
                thresholds.setdefault(key,[]).append(threshold)
                outer_m=threshold_metrics(y[va_ids],pv,threshold)
                rows.append({"fold":fold_no,"calibration":method,"threshold_policy":policy,
                    "threshold_selected_on_inner_calibration":threshold,
                    "inner_calibration_fpr_at_threshold":threshold_metrics(y[cal_ids],cal_p,threshold)['fpr'],
                    "inner_calibration_f2_at_threshold":threshold_metrics(y[cal_ids],cal_p,threshold)['f2'],
                    **outer_m,"outer_pr_auc":average_precision_score(y[va_ids],pv),
                    "outer_roc_auc":roc_auc_score(y[va_ids],pv),"use_test":False})
    pd.DataFrame(rows).to_csv(OUT/"calibration_threshold_fold_metrics.csv",index=False)
    summary=[]
    for (method,policy),pred in predictions.items():
        ids=dev[np.isfinite(pred[dev])]; yy=y[ids]; pp=pred[ids]; thr=float(np.median(thresholds[(method,policy)]))
        # Fold-specific thresholds are primary; pooled results are descriptive.
        summary.append({"calibration":method,"threshold_policy":policy,"oof_pr_auc":average_precision_score(yy,pp),"oof_roc_auc":roc_auc_score(yy,pp),
            "median_fold_threshold":thr,"median_fold_threshold_metrics":json.dumps(threshold_metrics(yy,pp,thr)),
            "fold_thresholds_json":json.dumps(thresholds[(method,policy)]),"use_test":False})
    pd.DataFrame(summary).to_csv(OUT/"calibration_threshold_summary.csv",index=False)


def learning_curve():
    _,y,dev,groups,folds,sets=adv.get_context()
    params=json.loads((OUT/"optuna_lgbm_best.json").read_text())['best_params']
    rows=[]
    fractions=[.35,.55,.75,1.0]
    for frac in fractions:
        for fold_no,(tr,va) in enumerate(folds,1):
            tr_ids,va_ids=dev[tr],dev[va]
            rng=np.random.default_rng(adv.SEED+fold_no)
            # Subsample by profile groups, preserving all rows in selected groups.
            ug=np.unique(groups[tr_ids]); chosen=set(rng.choice(ug,max(2,int(len(ug)*frac)),replace=False))
            sub=np.asarray([i for i in tr_ids if groups[i] in chosen])
            pv,pt,_,_=adv.model_fit_predict("LightGBM",sets['engineered67'].iloc[sub],y[sub],groups[sub],
                sets['engineered67'].iloc[va_ids],y[va_ids],groups[va_ids],params=params)
            rows.append({"fraction":frac,"fold":fold_no,"train_rows":len(sub),"train_ap":average_precision_score(y[sub],pt),
                "validation_ap":average_precision_score(y[va_ids],pv),"use_test":False})
    df=pd.DataFrame(rows); df.to_csv(OUT/"advanced_learning_curve.csv",index=False)
    agg=df.groupby('fraction').agg(train_rows=('train_rows','mean'),train_ap=('train_ap','mean'),validation_ap=('validation_ap','mean'),validation_ap_std=('validation_ap','std')).reset_index()
    fig,ax=plt.subplots(figsize=(7,5)); ax.plot(agg.train_rows,agg.train_ap,'o-',label='Train AP'); ax.errorbar(agg.train_rows,agg.validation_ap,yerr=agg.validation_ap_std,fmt='o-',label='Grouped CV AP')
    ax.set(xlabel='Training rows per fold',ylabel='Average precision',title='LightGBM learning curve — development only'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"advanced_learning_curve.png",dpi=160); plt.close(fig)


def shap_explanation():
    try:
        import shap
    except Exception as exc:
        (OUT/"advanced_shap_status.json").write_text(json.dumps({"available":False,"reason":str(exc)},indent=2)); return
    _,y,dev,groups,_,sets=adv.get_context()
    params=json.loads((OUT/"optuna_lgbm_best.json").read_text())['best_params']
    x=sets['engineered67'].iloc[dev]; prep=adv.make_preprocessor(x); xp=prep.fit_transform(x)
    model=adv.build_model('LightGBM',params); model.fit(xp,y[dev])
    names=prep.get_feature_names_out(); rng=np.random.default_rng(adv.SEED); idx=rng.choice(len(dev),min(400,len(dev)),replace=False)
    sample=xp[idx]
    explainer=shap.TreeExplainer(model); values=explainer.shap_values(sample)
    if isinstance(values,list): values=values[-1]
    shap.summary_plot(values,sample,feature_names=names,show=False,max_display=20)
    plt.tight_layout(); plt.savefig(FIG/"advanced_shap_summary.png",dpi=160,bbox_inches='tight'); plt.close()
    imp=np.mean(np.abs(values),axis=0); order=np.argsort(imp)[::-1][:20]
    pd.DataFrame({"feature":np.asarray(names)[order],"mean_abs_shap":imp[order]}).to_csv(OUT/"advanced_shap_importance.csv",index=False)
    (OUT/"advanced_shap_status.json").write_text(json.dumps({"available":True,"model":"Optuna LightGBM fit on development only",
        "rows_explained":len(idx),"features_after_preprocessing":len(names),"use_test":False},indent=2))


def ensemble_diagnostics():
    data=pd.read_csv(OUT/"advanced_oof_predictions.csv")
    wide=data.pivot(index="row_index",columns="model",values="probability")
    labels=data.drop_duplicates("row_index").set_index("row_index").y.loc[wide.index].to_numpy()
    names=["LightGBM screen","Random Forest regularized Optuna","XGBoost Optuna"]
    available=[n for n in names if n in wide and wide[n].notna().all()]
    corr=wide[available].corr(method="pearson")
    corr.to_csv(OUT/"ensemble_oof_prediction_correlations.csv")
    rows=[]
    if len(available)>=2:
        combos={"soft_vote_equal":np.mean(wide[available].to_numpy(),axis=1)}
        if len(available)>=3:
            combos["soft_vote_weighted_0.5_0.3_0.2"]=(.5*wide[available[0]]+.3*wide[available[1]]+.2*wide[available[2]]).to_numpy()
        for name,p in combos.items():
            rows.append({"ensemble":name,"base_models":";".join(available),"pr_auc":average_precision_score(labels,p),
                "roc_auc":roc_auc_score(labels,p),**{k:v for k,v in threshold_metrics(labels,p,.5).items() if k!="threshold"},"threshold":.5,"use_test":False})
    pd.DataFrame(rows).to_csv(OUT/"ensemble_oof_comparison.csv",index=False)
    vals=corr.to_numpy()[np.triu_indices(len(corr),1)] if len(corr)>1 else np.array([1.])
    (OUT/"ensemble_diagnostic.json").write_text(json.dumps({"models":available,"mean_pairwise_probability_correlation":float(np.mean(vals)),
        "stacking_tested":False,"stacking_decision":"No meta-model fit; correlations/ensemble OOF scores are reported first, and any same-OOF comparison remains exploratory.",
        "use_test":False},indent=2))


def duplicate_sensitivity():
    _,y,dev,groups,group_folds,sets=adv.get_context()
    schemes={"stratified_row":list(StratifiedKFold(n_splits=3,shuffle=True,random_state=adv.SPLIT_SEED).split(dev,y[dev])),
             "stratified_group":group_folds}
    rows=[]; params={}
    for scheme,folds in schemes.items():
        pred=np.full(len(y),np.nan); overlaps=[]
        for fold_no,(tr,va) in enumerate(folds,1):
            tr_ids,va_ids=dev[tr],dev[va]
            shared=set(groups[tr_ids]) & set(groups[va_ids]); overlaps.append((fold_no,len(shared)))
            pv,_,_,_=adv.model_fit_predict("LightGBM",sets['engineered67'].iloc[tr_ids],y[tr_ids],groups[tr_ids],
                sets['engineered67'].iloc[va_ids],y[va_ids],groups[va_ids],params=params)
            pred[va_ids]=pv
            append=True
            rows.append({"scheme":scheme,"fold":fold_no,"profile_group_overlap_count":len(shared),
                "validation_ap":average_precision_score(y[va_ids],pv),"validation_roc_auc":roc_auc_score(y[va_ids],pv),"use_test":False})
            pd.DataFrame(rows).to_csv(OUT/"duplicate_profile_sensitivity_folds.csv",index=False)
            print(f"CHECKPOINT duplicate sensitivity {scheme} fold={fold_no} overlap_groups={len(shared)} AP={average_precision_score(y[va_ids],pv):.5f}",flush=True)
        ids=dev[np.isfinite(pred[dev])]
        rows.append({"scheme":scheme,"fold":"pooled","profile_group_overlap_count":sum(v for _,v in overlaps),
            "validation_ap":average_precision_score(y[ids],pred[ids]),"validation_roc_auc":roc_auc_score(y[ids],pred[ids]),"use_test":False})
        pd.DataFrame(rows).to_csv(OUT/"duplicate_profile_sensitivity_folds.csv",index=False)


def grouped_permutation_importance():
    _,y,dev,groups,folds,sets=adv.get_context()
    params=json.loads((OUT/"optuna_lgbm_best.json").read_text())['best_params']
    path=OUT/"advanced_permutation_importance.csv"
    previous=pd.read_csv(path) if path.exists() else pd.DataFrame()
    done=set((str(r.fold),str(r.feature)) for r in previous.itertuples()) if len(previous) else set()
    rows=previous.to_dict('records') if len(previous) else []
    x=sets['engineered67']
    for fold_no,(tr,va) in enumerate(folds,1):
        tr_ids,va_ids=dev[tr],dev[va]
        baseline,_,model,meta=adv.model_fit_predict('LightGBM',x.iloc[tr_ids],y[tr_ids],groups[tr_ids],
            x.iloc[va_ids],y[va_ids],groups[va_ids],params=params)
        base_ap=average_precision_score(y[va_ids],baseline); prep=meta['preprocessor']
        rng=np.random.default_rng(adv.SEED+fold_no)
        for feature in x.columns:
            if (str(fold_no),str(feature)) in done: continue
            perm=x.iloc[va_ids].copy(); perm[feature]=rng.permutation(perm[feature].to_numpy())
            pp=model.predict_proba(prep.transform(perm))[:,1]
            row={"fold":fold_no,"feature":feature,"baseline_ap":base_ap,
                 "permuted_ap":average_precision_score(y[va_ids],pp),
                 "ap_drop":base_ap-average_precision_score(y[va_ids],pp),"use_test":False}
            rows.append(row); done.add((str(fold_no),str(feature)))
            pd.DataFrame(rows).to_csv(path,index=False)
        print(f"CHECKPOINT grouped permutation fold={fold_no} features={len(x.columns)} AP={base_ap:.5f}",flush=True)
    df=pd.DataFrame(rows); summary=df.groupby('feature').agg(mean_ap_drop=('ap_drop','mean'),std_ap_drop=('ap_drop','std'),folds=('fold','nunique')).sort_values('mean_ap_drop',ascending=False).reset_index()
    summary.to_csv(OUT/'advanced_permutation_importance_ranked.csv',index=False)


if __name__ == '__main__':
    oof,_=evaluate_oof()
    calibration_and_thresholds()
    learning_curve()
    shap_explanation()
