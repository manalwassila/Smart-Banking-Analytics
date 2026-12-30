"""Nested, resumable experiments for UCI Taiwan development observations only.

Writes all outputs to this directory. The historical 6,000-row holdout is
excluded from fitting, feature selection, threshold choice, and evaluation.
"""
from __future__ import annotations

import json, os, sys, time, warnings, multiprocessing as mp, queue
from pathlib import Path
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "ml_optimization"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    f1_score, fbeta_score, precision_score, recall_score, roc_auc_score, roc_curve,
    precision_recall_curve)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from uci_taiwan_experiment import engineer, read_source
from uci_taiwan_advanced import CATEGORICAL, RAW_SET, SEED, build_model, make_preprocessor, profile_groups

warnings.filterwarnings("ignore", category=UserWarning)
OUT.mkdir(parents=True, exist_ok=True)
CAP = 0.20
SEED_CV = 2026
FOLDS = 3
MODELS = ("RandomForest", "LightGBM", "XGBoost", "CatBoost")
RF_B = {"n_estimators": 250, "max_depth": 6, "min_samples_leaf": 20,
        "min_samples_split": 10, "max_features": 0.6, "class_weight": None}


def threshold_f1(y, p):
    """Choose the highest F1 threshold with validation FPR at most 20%."""
    y = np.asarray(y, dtype=np.int8); p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="mergesort"); ps = p[order]; ys = y[order]
    ends = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps)-1]
    tp = np.cumsum(ys)[ends]; fp = ends + 1 - tp
    positives = max(1, int(y.sum())); negatives = max(1, len(y)-int(y.sum()))
    fn = positives-tp; tn = negatives-fp
    precision = tp / np.maximum(1, tp+fp); recall = tp / positives
    f1 = 2*precision*recall / np.maximum(1e-15, precision+recall)
    fpr = fp / negatives
    valid = np.flatnonzero(fpr <= CAP)
    if not len(valid): return float(np.nextafter(ps[0], np.inf))
    best = valid[np.lexsort((-ps[ends[valid]], fpr[valid], -f1[valid]))[0]]
    return float(ps[ends[best]])


def metrics(y, p, threshold):
    pred = (np.asarray(p) >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"threshold": float(threshold), "accuracy": float(accuracy_score(y,pred)),
        "precision": float(precision_score(y,pred,zero_division=0)),
        "recall": float(recall_score(y,pred,zero_division=0)),
        "f1": float(f1_score(y,pred,zero_division=0)),
        "f2": float(fbeta_score(y,pred,beta=2,zero_division=0)),
        "roc_auc": float(roc_auc_score(y,p)), "average_precision": float(average_precision_score(y,p)),
        "specificity": float(tn/max(1,tn+fp)), "fpr": float(fp/max(1,tn+fp)),
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}


def sample(trial, name):
    # Bounded trees keep trial duration and memory predictable.
    if name == "RandomForest":
        return {"n_estimators":trial.suggest_int("n_estimators",40,100,step=20),
            "max_depth":trial.suggest_categorical("max_depth",[4,6,8]),
            "min_samples_leaf":trial.suggest_int("min_samples_leaf",10,40,step=10),
            "min_samples_split":trial.suggest_categorical("min_samples_split",[5,10,20]),
            "max_features":trial.suggest_categorical("max_features",["sqrt",0.4,0.6,0.8]),
            "class_weight":trial.suggest_categorical("class_weight",[None,"balanced","balanced_subsample"])}
    if name == "LightGBM":
        return {"n_estimators":trial.suggest_int("n_estimators",100,350,step=50),
            "num_leaves":trial.suggest_int("num_leaves",7,31),"max_depth":trial.suggest_categorical("max_depth",[3,5,7,-1]),
            "learning_rate":trial.suggest_float("learning_rate",.015,.12,log=True),
            "min_child_samples":trial.suggest_int("min_child_samples",20,100,step=10),
            "reg_alpha":trial.suggest_float("reg_alpha",1e-4,10,log=True),"reg_lambda":trial.suggest_float("reg_lambda",.1,30,log=True),
            "colsample_bytree":trial.suggest_float("colsample_bytree",.6,1),"subsample":trial.suggest_float("subsample",.6,1),
            "class_weight":trial.suggest_categorical("class_weight",[None,"balanced"])}
    if name == "XGBoost":
        return {"n_estimators":trial.suggest_int("n_estimators",100,350,step=50),"max_depth":trial.suggest_int("max_depth",2,6),
            "learning_rate":trial.suggest_float("learning_rate",.015,.12,log=True),"subsample":trial.suggest_float("subsample",.6,1),
            "colsample_bytree":trial.suggest_float("colsample_bytree",.6,1),"min_child_weight":trial.suggest_int("min_child_weight",1,12),
            "reg_alpha":trial.suggest_float("reg_alpha",1e-4,10,log=True),"reg_lambda":trial.suggest_float("reg_lambda",.1,30,log=True),
            "scale_pos_weight":trial.suggest_float("scale_pos_weight",1,3.5)}
    return {"iterations":trial.suggest_int("iterations",80,180,step=20),"depth":trial.suggest_int("depth",4,6),
        "learning_rate":trial.suggest_float("learning_rate",.015,.12,log=True),"l2_leaf_reg":trial.suggest_float("l2_leaf_reg",1,30,log=True),
        "auto_class_weights":trial.suggest_categorical("auto_class_weights",[None,"Balanced"])}


def fit_prob(name, params, xtr, ytr, xva, selector=None, seed=2026):
    with threadpool_limits(limits=1):
        prep = make_preprocessor(xtr)
        a = prep.fit_transform(xtr); b = prep.transform(xva)
        select = None
        if selector == "mutual_information":
            select = SelectKBest(lambda X,y: mutual_info_classif(X,y,random_state=seed), k=min(30,a.shape[1]))
            a = select.fit_transform(a,ytr); b = select.transform(b)
        elif selector == "rfe":
            rfe_est = build_model("RandomForest", {"n_estimators":40,"max_depth":5,"min_samples_leaf":10,"max_features":"sqrt"})
            select = RFE(rfe_est, n_features_to_select=min(30,a.shape[1]), step=.25)
            a = select.fit_transform(a,ytr); b = select.transform(b)
        elif selector == "shap":
            from lightgbm import LGBMClassifier
            from shap import TreeExplainer
            screen = LGBMClassifier(n_estimators=100,num_leaves=15,max_depth=5,n_jobs=1,verbosity=-1,random_state=seed)
            screen.fit(a,ytr)
            sample_x = a[:min(600,len(a))]
            values = TreeExplainer(screen).shap_values(sample_x)
            if isinstance(values,list): values=values[-1]
            importance=np.abs(np.asarray(values)).mean(axis=0)
            chosen=np.argsort(importance)[-min(30,a.shape[1]):]
            a=a[:,chosen]; b=b[:,chosen]
        model = build_model(name, dict(params))
        if name == "CatBoost":
            # build_model accepts raw categorical columns. It is evaluated through the common
            # one-hot transformed pipeline for stable, leak-free feature-selection behavior.
            model.fit(a,ytr)
        else: model.fit(a,ytr)
        return model.predict_proba(b)[:,1]


def inner_oof(name, params, X, y, groups, folds, selector=None):
    out=np.full(len(y),np.nan)
    for fold,(tr,va) in enumerate(folds):
        out[va]=fit_prob(name,params,X.iloc[tr],y[tr],X.iloc[va],selector=selector,seed=SEED_CV+fold)
    if not np.isfinite(out).all(): raise RuntimeError("Internal OOF probabilities are incomplete")
    return out


def _trial_worker(result_queue, name, params, X, y, folds):
    """Isolated worker so a single pathological model fit can be terminated."""
    try:
        pred=inner_oof(name,params,X,y,np.zeros(len(y),dtype=np.uint8),folds)
        th=threshold_f1(y,pred); result_queue.put((True,pred.tolist(),th,metrics(y,pred,th),None))
    except BaseException as exc:
        result_queue.put((False,None,None,None,f"{type(exc).__name__}: {exc}"))


def bounded_inner_trial(name, params, X, y, folds, timeout_seconds):
    ctx=mp.get_context("spawn"); result_queue=ctx.Queue()
    process=ctx.Process(target=_trial_worker,args=(result_queue,name,params,X,y,folds))
    start=time.perf_counter();process.start(); deadline=start+timeout_seconds; result=None
    try:
        # Drain the result while the worker is alive. Waiting in join() before
        # reading a multiprocessing.Queue can deadlock when the payload exceeds
        # the Windows pipe buffer.
        while time.perf_counter()<deadline:
            try:
                result=result_queue.get(timeout=min(.25,max(.01,deadline-time.perf_counter())))
                break
            except queue.Empty:
                if not process.is_alive(): break
        if result is None:
            if process.is_alive():
                process.terminate();process.join(10)
                if process.is_alive() and hasattr(process,"kill"): process.kill();process.join()
                raise TimeoutError(f"trial exceeded hard limit of {timeout_seconds}s and its worker was terminated")
            raise RuntimeError(f"trial worker exited with code {process.exitcode} without returning a result")
        process.join(10)
        if process.is_alive():
            process.terminate();process.join()
    except BaseException:
        if process.is_alive(): process.terminate();process.join(10)
        if process.is_alive() and hasattr(process,"kill"): process.kill();process.join()
        raise
    finally:
        result_queue.close()
    elapsed=time.perf_counter()-start
    ok,pred,th,m,error=result
    if not ok: raise RuntimeError(error)
    return np.asarray(pred),th,m,elapsed


def get_dev():
    frame=read_source(); y=frame.TARGET.astype("int8").to_numpy()
    # Reconstruct the historical 24k development indices. No holdout row enters
    # group folds, trial fitting, feature selection, threshold selection or scoring.
    idx=np.arange(len(frame)); dev,hold=train_test_split(idx,test_size=.20,random_state=SEED,stratify=y)
    dev=np.sort(dev); groups=profile_groups(frame); x,_=engineer(frame)
    X=x.drop(columns=["ID","TARGET"],errors="ignore")
    outer=list(StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED_CV).split(X.iloc[dev],y[dev],groups[dev]))
    for n,(tr,va) in enumerate(outer,1):
        if set(groups[dev[tr]]) & set(groups[dev[va]]): raise AssertionError(f"outer fold {n} leaks duplicate profiles")
    return frame,y,dev,groups,X,outer,len(hold)


def run_tuning(frame,y,dev,groups,X,outer,target):
    rows=[]; best_by_fold={}
    for outer_no,(tr,va) in enumerate(outer,1):
        global_train=dev[tr]; global_valid=dev[va]
        xo=X.iloc[global_train].reset_index(drop=True); yo=y[global_train]; go=groups[global_train]
        inner=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED_CV+outer_no).split(xo,yo,go))
        for name in MODELS:
            db=OUT/f"{name.lower()}_bounded_v2_outer{outer_no}.sqlite3"
            study=optuna.create_study(study_name=f"extended_f1_bounded_v2_{name.lower()}_outer{outer_no}",storage=f"sqlite:///{db.as_posix()}",direction="maximize",load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=SEED_CV+outer_no))
            for stale in study.get_trials(deepcopy=False):
                if stale.state==optuna.trial.TrialState.RUNNING:
                    study.tell(stale.number,state=optuna.trial.TrialState.FAIL)
            def objective(trial):
                params=sample(trial,name)
                pred,th,m,elapsed=bounded_inner_trial(name,params,xo,yo,inner,float(os.getenv("EXTENDED_TRIAL_LIMIT_SECONDS","180")))
                trial.set_user_attr("threshold",th); trial.set_user_attr("internal_precision",m["precision"])
                trial.set_user_attr("internal_recall",m["recall"]); trial.set_user_attr("internal_fpr",m["fpr"])
                trial.set_user_attr("elapsed_seconds",elapsed)
                with (OUT/"trials.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"model":name,"outer_fold":outer_no,"trial":trial.number,"params":params,"metrics":m,"seconds":elapsed})+"\n")
                return m["f1"] if m["fpr"]<=CAP else 0.0
            done=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
            if done<target:
                def stop_at_target(study, frozen_trial):
                    completed=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.get_trials(deepcopy=False))
                    if completed>=target: study.stop()
                study.optimize(objective,n_trials=(target-done)*2,n_jobs=1,show_progress_bar=False,
                    catch=(TimeoutError,),callbacks=[stop_at_target])
            complete=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
            if not complete: continue
            best=max(complete,key=lambda t:t.value)
            params=best.params; innerp=inner_oof(name,params,xo,yo,go,inner); threshold=threshold_f1(yo,innerp)
            p=fit_prob(name,params,X.iloc[global_train],y[global_train],X.iloc[global_valid])
            m=metrics(y[global_valid],p,threshold)
            rows.append({"candidate":name,"outer_fold":outer_no,"trials_completed":len(complete),"params_json":json.dumps(params),"fit_seconds_best_trial":best.user_attrs.get("elapsed_seconds"),**m})
            best_by_fold[(outer_no,name)]={"params":params,"threshold":threshold,"internal_oof":innerp,"internal_y":yo,"internal_x":xo,"inner_folds":inner,"internal_groups":go,"outer_prob":p}
            pd.DataFrame(rows).to_csv(OUT/"outer_model_metrics_checkpoint.csv",index=False)
            print(f"stage={target} model={name} outer={outer_no} trials={len(complete)} internal_F1={best.value:.4f} outer_P={m['precision']:.4f} outer_R={m['recall']:.4f} outer_FPR={m['fpr']:.4f}",flush=True)
    return rows,best_by_fold


def evaluate_rf_b(y,dev,groups,X,outer):
    rows=[]; probs={}
    for outer_no,(tr,va) in enumerate(outer,1):
        oi=dev[tr]; vi=dev[va]; xo=X.iloc[oi].reset_index(drop=True); yo=y[oi]; go=groups[oi]
        inner=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED_CV+outer_no).split(xo,yo,go))
        pp,th,_,_=bounded_inner_trial("RandomForest",RF_B,xo,yo,inner,float(os.getenv("EXTENDED_BASELINE_LIMIT_SECONDS","300")))
        p=fit_prob("RandomForest",RF_B,X.iloc[oi],y[oi],X.iloc[vi]); m=metrics(y[vi],p,th)
        rows.append({"candidate":"RF-B","outer_fold":outer_no,"trials_completed":0,"params_json":json.dumps(RF_B),**m}); probs[(outer_no,"RF-B")]=p
    return rows,probs


def feature_and_ensemble(y,dev,groups,X,outer,best_by_fold):
    rows=[]
    for outer_no,(tr,va) in enumerate(outer,1):
        valid_y=y[dev[va]]; outer_prob={name:best_by_fold[(outer_no,name)]["outer_prob"] for name in MODELS if (outer_no,name) in best_by_fold}
        if len(outer_prob)<2: continue
        internal_y=best_by_fold[(outer_no,next(iter(outer_prob)))]["internal_y"]
        # Each selected family was tuned on internal folds only. Candidate identity,
        # weights and thresholds below are likewise determined only from internal OOF.
        internal={name:best_by_fold[(outer_no,name)]["internal_oof"] for name in outer_prob}
        internal_scores={name:metrics(internal_y,p,threshold_f1(internal_y,p))["f1"] for name,p in internal.items()}
        finalist=max(internal_scores,key=internal_scores.get)
        finalist_info=best_by_fold[(outer_no,finalist)]
        for selector in ("mutual_information","rfe","shap"):
            p=inner_oof(finalist,finalist_info["params"],finalist_info["internal_x"],finalist_info["internal_y"],finalist_info["internal_groups"],finalist_info["inner_folds"],selector)
            th=threshold_f1(finalist_info["internal_y"],p)
            # For outer evaluation, selector is refitted within the entire outer training partition.
            pred=fit_prob(finalist,finalist_info["params"],X.iloc[dev[tr]],y[dev[tr]],X.iloc[dev[va]],selector)
            rows.append({"candidate":f"{finalist}+{selector}","outer_fold":outer_no,"params_json":json.dumps(finalist_info["params"]),**metrics(valid_y,pred,th)})
        stack_oof=np.column_stack([internal[n] for n in outer_prob]); stack_valid=np.column_stack([outer_prob[n] for n in outer_prob])
        # Meta learners are trained only on internal OOF base predictions.
        meta_oof=np.full(len(internal_y),np.nan)
        for trm,vam in finalist_info["inner_folds"]:
            meta=LogisticRegression(C=1.0,max_iter=1000,class_weight=None,random_state=SEED_CV)
            meta.fit(stack_oof[trm],internal_y[trm]); meta_oof[vam]=meta.predict_proba(stack_oof[vam])[:,1]
        if not np.isfinite(meta_oof).all(): raise AssertionError("Stack meta OOF predictions incomplete")
        threshold=threshold_f1(internal_y,meta_oof)
        final_meta=LogisticRegression(C=1.0,max_iter=1000,class_weight=None,random_state=SEED_CV).fit(stack_oof,internal_y)
        rows.append({"candidate":"StackingClassifier","outer_fold":outer_no,"params_json":"LogisticRegression(C=1) on internal OOF base probabilities",**metrics(valid_y,final_meta.predict_proba(stack_valid)[:,1],threshold)})
        # Select voting weights on an internal grid by constrained F1.
        names=list(outer_prob); best=None
        for a in np.arange(0,1.01,.1):
            for b in np.arange(0,1.01-a,.1):
                w=np.array([a,b,1-a-b]) if len(names)==3 else None
                if w is None:
                    # For four bases, scan a deterministic coarse simplex.
                    continue
                mix=sum(wi*internal[n] for wi,n in zip(w,names)); th=threshold_f1(internal_y,mix); m=metrics(internal_y,mix,th)
                if m["fpr"]<=CAP and (best is None or m["f1"]>best[0]): best=(m["f1"],w,th)
        # Four-model weighted-voting grid and equal soft voting.
        weight_vectors=[]
        if len(names)==4:
            for a in np.arange(0,1.01,.2):
                for b in np.arange(0,1.01-a,.2):
                    for c in np.arange(0,1.01-a-b,.2):
                        d=1-a-b-c
                        if d>=-1e-9: weight_vectors.append(np.array([a,b,c,max(0,d)]))
        if weight_vectors:
            best=None
            for w in weight_vectors:
                mix=sum(wi*internal[n] for wi,n in zip(w,names)); th=threshold_f1(internal_y,mix); m=metrics(internal_y,mix,th)
                if m["fpr"]<=CAP and (best is None or m["f1"]>best[0]): best=(m["f1"],w,th)
            for label,w in (("SoftVoting_equal",np.ones(4)/4),("WeightedVoting",best[1])):
                mix=sum(wi*outer_prob[n] for wi,n in zip(w,names)); rows.append({"candidate":label,"outer_fold":outer_no,"params_json":json.dumps(dict(zip(names,w.tolist()))),**metrics(valid_y,mix,best[2])})
    pd.DataFrame(rows).to_csv(OUT/"feature_ensemble_outer_metrics.csv",index=False)
    return rows


def aggregate(rows):
    if not rows:return
    df=pd.DataFrame(rows)
    keys=[k for k in ("accuracy","precision","recall","f1","f2","roc_auc","average_precision","specificity","fpr","tn","fp","fn","tp") if k in df]
    pooled=[]
    for name,g in df.groupby("candidate"):
        row={"candidate":name}
        for k in keys:
            row[k]=float(g[k].mean()) if k not in {"tn","fp","fn","tp"} else int(g[k].sum())
        row["outer_folds_fpr_over_20pct"]=int((g.fpr>CAP).sum())
        pooled.append(row)
    pd.DataFrame(pooled).to_csv(OUT/"comparative_metrics.csv",index=False)
    df.to_csv(OUT/"outer_fold_metrics.csv",index=False)
    grouped=df.groupby("candidate"); means=grouped[["precision","recall","f1","fpr"]].mean()
    ax=means.plot.scatter(x="precision",y="recall",s=90,figsize=(8,6))
    for name,row in means.iterrows(): ax.annotate(name,(row.precision,row.recall),xytext=(4,4),textcoords="offset points",fontsize=7)
    ax.axvline(.60,color="grey",ls="--",lw=1);ax.axhline(.70,color="grey",ls="--",lw=1);ax.set_title("Precision–Recall sur plis externes groupés")
    ax.figure.tight_layout();ax.figure.savefig(OUT/"precision_recall_outer.png",dpi=180);plt.close(ax.figure)
    names=df.candidate.unique(); fig,axs=plt.subplots(1,len(names),figsize=(4*len(names),4))
    for ax,name in zip(np.atleast_1d(axs),names):
        g=df[df.candidate==name]
        if len(g): ax.imshow([[g.tn.sum(),g.fp.sum()],[g.fn.sum(),g.tp.sum()]],cmap="Greens");ax.set_title(name);ax.set_xticks([0,1],labels=["Prédit 0","Prédit 1"]);ax.set_yticks([0,1],labels=["Réel 0","Réel 1"])
    fig.tight_layout();fig.savefig(OUT/"confusion_outer.png",dpi=160);plt.close(fig)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    frame,y,dev,groups,X,outer,excluded=get_dev()
    (OUT/"protocol.json").write_text(json.dumps({"development_rows":len(dev),"historical_holdout_rows_excluded":excluded,"groups":"exact profiles from source predictors, no ID/target","outer_folds":3,"inner_folds":3,"threshold_objective":"maximize F1 with internal FPR <= 0.20","maximum_trial_seconds":int(os.getenv("EXTENDED_TRIAL_LIMIT_SECONDS","600")),"holdout_metrics_opened":False},indent=2),encoding="utf-8")
    all_rows,all_features=[] ,[]
    for target in (5,20,50,100):
        if target>int(os.getenv("EXTENDED_MAX_TRIALS","20")): break
        rows,best=run_tuning(frame,y,dev,groups,X,outer,target); all_rows=rows
        rb,rb_probs=evaluate_rf_b(y,dev,groups,X,outer); all_rows.extend(rb)
        pd.DataFrame(all_rows).to_csv(OUT/f"stage_{target}_outer_metrics.csv",index=False)
        pooled=pd.DataFrame(all_rows).groupby("candidate")["f1"].mean()
        rf=float(pooled.get("RF-B",0)); bestcandidate=max((float(v) for k,v in pooled.items() if k!="RF-B"),default=0)
        print(f"CHECKPOINT {target} trials/model/fold; best_mean_outer_F1={bestcandidate:.4f}; RF-B={rf:.4f}",flush=True)
        # Stop expansion when the largest completed tier gives no F1 improvement.
        if target>=20 and bestcandidate<=rf+1e-4: break
        if target>=int(os.getenv("EXTENDED_MAX_TRIALS","20")): break
    # Reuse the in-memory internal OOF and outer predictions from the completed
    # tier. This avoids redundant model fits after the Optuna studies finish.
    best_by_fold=best
    feats=feature_and_ensemble(y,dev,groups,X,outer,best_by_fold)
    last=int(os.getenv("EXTENDED_MAX_TRIALS","20")); final=pd.read_csv(OUT/f"stage_{last}_outer_metrics.csv") if (OUT/f"stage_{last}_outer_metrics.csv").exists() else pd.DataFrame(all_rows)
    if feats: final=pd.concat([final,pd.DataFrame(feats)],ignore_index=True)
    aggregate(final.to_dict("records"))
    write_report(final,excluded)


def write_report(df,excluded):
    rows=[]
    for name,g in df.groupby("candidate"):
        rows.append(f"| {name} | {g.accuracy.mean():.4f} | {g.precision.mean():.4f} | {g.recall.mean():.4f} | {g.f1.mean():.4f} | {g.f2.mean():.4f} | {g.roc_auc.mean():.4f} | {g.average_precision.mean():.4f} | {g.fpr.mean():.4f} | {int(g.tn.sum())}/{int(g.fp.sum())}/{int(g.fn.sum())}/{int(g.tp.sum())} | {int((g.fpr>CAP).sum())} |")
    body="\n".join(rows)
    text=f"""# Campagne avancée UCI Taiwan — semaine 9\n\nStatut expérimental. Seules les 24 000 observations du développement contribuent aux plis, aux ajustements, à la sélection de variables et aux choix de seuil. Les 6 000 observations du holdout historique sont exclues ({excluded} lignes). Aucun entraînement ne remplace RF-B dans l'application.\n\n## Protocole\n\nValidation imbriquée StratifiedGroupKFold à trois plis externes et trois internes, groupes de profils identiques définis sans ID ni cible. Les seuils internes maximisent F1 sous FPR ≤ 20 %. Hyperparamètres optimisés avec Optuna et étude SQLite persistante par famille et pli externe. Les essais dépassant la limite configurée sont arrêtés après le fit en cours et marqués comme échec. Les résultats sont exploratoires et les plis ne constituent pas une validation indépendante.\n\n## Comparaison des plis externes\n\n| Candidat | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | Average Precision | FPR | TN/FP/FN/TP | Plis avec FPR > 20 % |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n{body}\n\n## Cibles expérimentales\n\nCibles visées : Accuracy ≥ 0,85, Precision ≥ 0,60, Recall ≥ 0,70, F1 ≥ 0,65, ROC-AUC ≥ 0,82 et FPR ≤ 0,20. Les valeurs ne sont pas garanties.\n\n## Artefacts\n\n`comparative_metrics.csv`, `outer_fold_metrics.csv`, `feature_ensemble_outer_metrics.csv`, `trials.jsonl`, bases Optuna SQLite, graphiques de compromis et matrices de confusion. Hyperparamètres détaillés dans les fichiers d’essais JSONL et les métriques par pli.\n\n## Limites\n\nLes seuils, pondérations, hyperparamètres, sélection de variables et combinaisons d’ensemble sont choisis sur les données internes. Toute performance affichée provient des plis externes du même jeu de développement. Le bootstrap apparié par groupe est à produire avant une conclusion de robustesse. Aucun holdout historique n'est réutilisé.\n"""
    (OUT/"WEEK9_EXTENDED_OPTIMIZATION_REPORT.md").write_text(text,encoding="utf-8")

if __name__=="__main__": main()
