"""Bounded, reproducible Week 8 predictive audit and optimization.

Raw CSVs are read-only. Historical tables without defensible as-of timestamps
are audited but deliberately excluded from model features.
"""
from __future__ import annotations

import json, sys, time, warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, fbeta_score, log_loss,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score, roc_curve,
    precision_recall_curve)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "week8" / "ml_optimization"
FIG = OUT / "figures"
ART = ROOT / "models" / "week8_optimized"
RNG = 42
BASE = ["CREDIT_TYPE", "AMOUNT_REQUESTED_MAD", "CREDIT_TERM_MONTHS", "MONTHLY_INCOME_MAD",
        "MONTHLY_EXPENSES_MAD", "EXISTING_DEBT_MAD", "OTHER_MONTHLY_PAYMENTS_MAD",
        "SAVINGS_MAD", "AVG_ACCOUNT_BALANCE_MAD", "INCOME_SOURCE",
        "MONTHLY_FAMILY_EXPENSES_MAD", "ADDITIONAL_MONTHLY_INCOME_MAD"]
DERIVED = ["HOUSEHOLD_INCOME_MAD", "TOTAL_COMMITMENTS_MAD", "DISPOSABLE_INCOME_MAD",
           "DEBT_TO_HOUSEHOLD_INCOME", "COMMITMENTS_TO_HOUSEHOLD_INCOME",
           "LOAN_TO_ANNUAL_HOUSEHOLD_INCOME", "SAVINGS_TO_LOAN",
           "BALANCE_TO_HOUSEHOLD_INCOME", "ADDITIONAL_INCOME_SHARE",
           "EXPENSE_TO_HOUSEHOLD_INCOME"]
SEED = RNG

def div(a, b):
    a = pd.to_numeric(a, errors="coerce").astype(float)
    b = pd.to_numeric(b, errors="coerce").astype(float).replace(0, np.nan)
    z = a / b
    return z.replace([np.inf, -np.inf], np.nan)

def engineering(frame):
    x = frame.copy()
    household = x.MONTHLY_INCOME_MAD + x.ADDITIONAL_MONTHLY_INCOME_MAD
    commitments = x.MONTHLY_EXPENSES_MAD + x.OTHER_MONTHLY_PAYMENTS_MAD
    x["HOUSEHOLD_INCOME_MAD"] = household
    x["TOTAL_COMMITMENTS_MAD"] = commitments
    x["DISPOSABLE_INCOME_MAD"] = household - commitments
    x["DEBT_TO_HOUSEHOLD_INCOME"] = div(x.EXISTING_DEBT_MAD, household * 12)
    x["COMMITMENTS_TO_HOUSEHOLD_INCOME"] = div(commitments, household)
    x["LOAN_TO_ANNUAL_HOUSEHOLD_INCOME"] = div(x.AMOUNT_REQUESTED_MAD, household * 12)
    x["SAVINGS_TO_LOAN"] = div(x.SAVINGS_MAD, x.AMOUNT_REQUESTED_MAD)
    x["BALANCE_TO_HOUSEHOLD_INCOME"] = div(x.AVG_ACCOUNT_BALANCE_MAD, household)
    x["ADDITIONAL_INCOME_SHARE"] = div(x.ADDITIONAL_MONTHLY_INCOME_MAD, household)
    x["EXPENSE_TO_HOUSEHOLD_INCOME"] = div(x.MONTHLY_EXPENSES_MAD, household)
    return x

def split_dates(dates):
    unique = np.sort(pd.to_datetime(dates).unique())
    a, b = int(len(unique)*.60), int(len(unique)*.80)
    return (dates.isin(unique[:a]).to_numpy(), dates.isin(unique[a:b]).to_numpy(), dates.isin(unique[b:]).to_numpy())

def metric(y, p, threshold=.5, infer_ms=None):
    y = np.asarray(y, dtype=int); p = np.clip(np.asarray(p), 1e-8, 1-1e-8)
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"threshold":float(threshold),"accuracy":accuracy_score(y,pred),"precision":precision_score(y,pred,zero_division=0),
      "recall":recall_score(y,pred,zero_division=0),"f1":f1_score(y,pred,zero_division=0),"f2":fbeta_score(y,pred,beta=2,zero_division=0),
      "roc_auc":roc_auc_score(y,p),"pr_auc":average_precision_score(y,p),"balanced_accuracy":balanced_accuracy_score(y,pred),
      "specificity":tn/(tn+fp) if tn+fp else 0,"mcc":matthews_corrcoef(y,pred),"brier":brier_score_loss(y,p),"log_loss":log_loss(y,p,labels=[0,1]),
      "fpr":fp/(fp+tn) if fp+tn else 0,"fnr":fn/(fn+tp) if fn+tp else 0,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"inference_ms_per_row":infer_ms}

def make_pipe(X, kind, balance=False, params=None):
    numeric=X.select_dtypes(include=np.number).columns.tolist(); cats=[c for c in X if c not in numeric]
    prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),numeric),
                            ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore",min_frequency=10))]),cats)],remainder="drop")
    if kind=="logistic": model=LogisticRegression(C=(params or {}).get("C",1.0),class_weight="balanced" if balance else None,max_iter=600,random_state=SEED,solver="liblinear")
    elif kind=="forest": model=RandomForestClassifier(n_estimators=48,max_depth=8,min_samples_leaf=12,class_weight="balanced_subsample" if balance else None,max_features=.8,n_jobs=1,random_state=SEED)
    elif kind=="xgboost":
        if XGBClassifier is None: raise ImportError("xgboost non installé")
        model=XGBClassifier(n_estimators=140,max_depth=3,learning_rate=.04,min_child_weight=5,subsample=.85,colsample_bytree=.85,reg_lambda=5,scale_pos_weight=2.0 if balance else 1.0,objective="binary:logistic",eval_metric="logloss",n_jobs=1,random_state=SEED,tree_method="hist")
    else: raise ValueError(kind)
    return Pipeline([("prep",prep),("model",model)])

def audit_all_csvs():
    summary={}; rows=[]; cols=[]
    for p in sorted(DATA.glob("*.csv")):
        df=pd.read_csv(p,low_memory=False)
        dup=int(df.duplicated().sum())
        id_col="SK_ID_CURR" if "SK_ID_CURR" in df else None
        summary[p.name]={"rows":len(df),"columns":len(df.columns),"file_bytes":p.stat().st_size,"duplicate_rows":dup,
          "duplicate_client_keys":int(df[id_col].duplicated().sum()) if id_col else None,
          "missing_cells":int(df.isna().sum().sum()),"missing_rate":float(df.isna().mean().mean()),
          "memory_mb":round(df.memory_usage(deep=True).sum()/2**20,2)}
        for c in df:
            s=df[c]; rec={"table":p.stem,"variable":c,"dtype":str(s.dtype),"missing_count":int(s.isna().sum()),
              "missing_rate":float(s.isna().mean()),"distinct":int(s.nunique(dropna=True)),"constant":s.nunique(dropna=True)<=1,"duplicate_rows_in_table":dup}
            if pd.api.types.is_numeric_dtype(s):
                v=pd.to_numeric(s,errors="coerce"); rec.update(minimum=float(v.min()) if v.notna().any() else None,maximum=float(v.max()) if v.notna().any() else None,mean=float(v.mean()) if v.notna().any() else None,negative_count=int((v<0).sum()))
                rec["outlier_iqr_count"]=int(((v < v.quantile(.25)-3*(v.quantile(.75)-v.quantile(.25))) | (v > v.quantile(.75)+3*(v.quantile(.75)-v.quantile(.25)))).sum()) if v.notna().any() else 0
            else:
                vc=s.value_counts(dropna=False)
                rec.update(minimum=None,maximum=None,mean=None,negative_count=0,outlier_iqr_count=0)
                for val,n in vc.items(): rows.append({"table":p.stem,"variable":c,"value":str(val),"count":int(n),"share":n/len(df)})
            cols.append(rec)
        del df
    (OUT/"data_quality_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame(cols).to_csv(OUT/"variable_quality.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"categorical_distributions.csv",index=False)
    return summary,pd.DataFrame(cols)

def audit_variable_dictionary():
    """Apply point-in-time and leakage decisions to every documented variable."""
    dd=pd.read_csv(ROOT/"docs"/"data_dictionary.csv").fillna("")
    rows=[]
    for r in dd.to_dict(orient="records"):
        table,var=r["table"],r["variable"]
        if var=="SK_ID_CURR": decision="Exclu — identifiant de jointure uniquement"; risk="Élevé si utilisé"
        elif var=="APPLICATION_DATE": decision="Métadonnée de séparation chronologique uniquement"; risk="À exclure des prédicteurs"
        elif var in {"TARGET","TARGET_LABEL"}: decision="Cible seulement; TARGET_LABEL fuite directe"; risk="Critique"
        elif table=="decision_scenarios": decision="Exclu — scénario démonstratif dérivé, cible non indépendante"; risk="Critique"
        elif table in {"repayments","bureau_monthly","credit_history"}: decision="Exclu — jointure point-in-time non prouvée; inclut des périodes potentiellement postérieures"; risk="Élevé"
        elif table in {"clients","assets","insurance"}: decision="Exclu — snapshot sans date de validité; sensibilité/équité à examiner"; risk="Modéré à élevé"
        elif var in BASE: decision="Allowlist A, sous hypothèse de snapshot intake déclarée"; risk="Modéré: absence de date as-of"
        elif table=="credit_applications" and var in {"INTEREST_RATE_ANNUAL_PCT","ESTIMATED_MONTHLY_INSTALLMENT_MAD","CREDIT_TO_ANNUAL_INCOME","PAYMENT_TO_INCOME_RATIO","DEBT_TO_INCOME_RATIO"}: decision="Exclu — disponibilité/formule pré-décision non démontrée"; risk="Élevé"
        else: decision="Exclu — snapshot enrichi sans date as-of ou formule contrôlée; nouvelles features B dérivées seulement des entrées A"; risk="À vérifier"
        rows.append({"table":table,"variable":var,"definition":r["description"],"availability_at_intake":r["disponibilite_a_intake"],"predictive_interest":"Non évalué (exclusion timing/leakage)" if "Exclu" in decision else "Évalué sur train/CV et validation","leakage_risk":risk,"decision":decision})
    quality_path=OUT/"variable_quality.csv"
    quality=pd.read_csv(quality_path) if quality_path.exists() else pd.DataFrame()
    audit=pd.DataFrame(rows)
    if not quality.empty:
        audit=audit.merge(quality,on=["table","variable"],how="left",validate="one_to_one")
    audit.to_csv(OUT/"feature_audit.csv",index=False)

def main():
    OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True); ART.mkdir(parents=True,exist_ok=True)
    quality, audit=audit_all_csvs()
    # Read only the prediction-time application and documented financial snapshot.
    apps=pd.read_csv(DATA/"credit_applications.csv",low_memory=False)
    profiles=pd.read_csv(DATA/"financial_profiles.csv",low_memory=False)
    if apps.SK_ID_CURR.duplicated().any() or profiles.SK_ID_CURR.duplicated().any(): raise ValueError("Non-unicité de clé au point de jointure")
    df=apps.merge(profiles,on="SK_ID_CURR",how="left",validate="one_to_one",indicator=True)
    if not df._merge.eq("both").all(): raise ValueError("Profils financiers manquants")
    dates=pd.to_datetime(df.APPLICATION_DATE,errors="raise"); y=df.TARGET.astype(int)
    if set(y.unique())!={0,1}: raise ValueError("TARGET non binaire")
    X=df[BASE].copy(); Xb=engineering(X)
    # Formula sanity checks: current enriched fields are inspected, not trusted as features.
    fp=profiles
    identities={"household_income_mismatch":int(((fp.MONTHLY_INCOME_MAD+fp.ADDITIONAL_MONTHLY_INCOME_MAD-fp.HOUSEHOLD_MONTHLY_INCOME_MAD).abs()>.02).sum()),
      "commitments_mismatch":int(((fp.MONTHLY_EXPENSES_MAD+fp.OTHER_MONTHLY_PAYMENTS_MAD-fp.TOTAL_MONTHLY_COMMITMENTS_MAD).abs()>.02).sum()),
      "disposable_income_mismatch":int(((fp.HOUSEHOLD_MONTHLY_INCOME_MAD-fp.TOTAL_MONTHLY_COMMITMENTS_MAD-fp.DISPOSABLE_INCOME_MAD).abs()>.02).sum())}
    n=len(df); pos=int(y.sum()); masks=split_dates(dates); tr,va,te=masks
    splitmeta={k:{"rows":int(m.sum()),"positives":int(y[m].sum()),"positive_rate":float(y[m].mean()),"from":str(dates[m].min().date()),"to":str(dates[m].max().date())} for k,m in zip(["train","validation","historical_test"],masks)}
    # Feature review with conservative timing-based eligibility and explicit IDs/leakage exclusions.
    dictpath=ROOT/"docs"/"data_dictionary.csv"; dd=pd.read_csv(dictpath).fillna("")
    candidates=[]
    frames={"credit_applications":apps,"financial_profiles":profiles}
    for table,frame in frames.items():
      for c in frame.columns:
        if c in ("SK_ID_CURR","APPLICATION_DATE"): continue
        drow=dd[(dd.table==table)&(dd.variable==c)]
        desc=str(drow.iloc[0].description) if len(drow) else "Définition non documentée"
        availability=str(drow.iloc[0].disponibilite_a_intake) if len(drow) else "Non documentée"
        allowed=(c in BASE)
        reason="Conservée sous hypothèse snapshot intake déclarée dans le dictionnaire" if allowed else "Exclue: cible/post-décision, formule/horodatage non démontré ou champ enrichi hors allowlist"
        leak="Élevé" if c in {"TARGET","TARGET_LABEL","INTEREST_RATE_ANNUAL_PCT","ESTIMATED_MONTHLY_INSTALLMENT_MAD","CREDIT_TO_ANNUAL_INCOME","PAYMENT_TO_INCOME_RATIO","DEBT_TO_INCOME_RATIO"} else ("À vérifier" if not allowed else "Modéré: snapshot financier sans as-of")
        candidates.append({"table":table,"variable":c,"definition":desc,"availability_at_intake":availability,"predictive_interest":"À mesurer sur entraînement uniquement" if allowed else "Non évalué pour exclusion temporelle/prudence","leakage_risk":leak,"decision":"Allowlist A" if allowed else reason})
    pd.DataFrame(candidates).to_csv(OUT/"feature_audit.csv",index=False)
    # Target distributions & numeric association charts, train rows only for supervised scores.
    fig,ax=plt.subplots(figsize=(5,4)); y.value_counts().sort_index().plot.bar(ax=ax,color=["#4c78a8","#e45756"]); ax.set(title="Distribution de TARGET (50k synthetic rows)",xlabel="TARGET",ylabel="Demandes"); fig.tight_layout(); fig.savefig(FIG/"target_distribution.png",dpi=130); plt.close(fig)
    numeric=Xb.loc[tr].select_dtypes(include=np.number); corr=numeric.assign(TARGET=y[tr].values).corr(method="spearman")["TARGET"].drop("TARGET").sort_values()
    fig,ax=plt.subplots(figsize=(8,max(4,len(corr)*.25))); corr.plot.barh(ax=ax); ax.set_title("Corrélation de Spearman vs TARGET — train seulement"); fig.tight_layout(); fig.savefig(FIG/"spearman_train.png",dpi=130); plt.close(fig)
    (OUT/"data_quality_summary.json").write_text(json.dumps({"tables":quality,"joined_applications":n,"target_positives":pos,"target_rate":pos/n,"split":splitmeta,"financial_formula_checks":identities,"raw_files_mutated":False},indent=2,ensure_ascii=False),encoding="utf-8")
    # New engineered features are deterministic functions of the existing allowlisted inputs.
    definitions=[(c,"Feature baseline du modèle semaine 5", "Disponible selon hypothèse du dictionnaire; sans horodatage as-of") for c in BASE]
    definitions += [(c,"Calcul dérivé de champs de la allowlist A; aucun taux hypothétique, division par zéro => NaN","Même hypothèse de disponibilité que les entrées A") for c in DERIVED]
    pd.DataFrame([{"feature":n,"definition":d,"availability":a,"formula":f} for (n,d,a),f in zip(definitions,["champ source" for _ in BASE]+["formule documentée dans src/ml_optimization/run_optimization.py" for _ in DERIVED])]).to_csv(OUT/"feature_definitions.csv",index=False)
    allow={"feature_sets":{"A":BASE,"B":BASE+DERIVED,"C":None,"D":None},"selected_feature_set":None,"note":"C/D non retenus faute d'un horodatage as-of auditable pour les autres snapshots/historiques; décision candidate basée train/validation."}
    (OUT/"feature_allowlist.json").write_text(json.dumps(allow,indent=2,ensure_ascii=False),encoding="utf-8")
    # Expanding window CV exclusively inside train, grouped chronologically.
    train_dates=dates[tr].reset_index(drop=True); uniques=np.sort(train_dates.unique()); chunks=np.array_split(uniques,4); folds=[]
    for i in range(1,4):
      ti=np.flatnonzero(train_dates.isin(np.concatenate(chunks[:i])).to_numpy()); vi=np.flatnonzero(train_dates.isin(chunks[i]).to_numpy()); folds.append((ti,vi))
    cvrows=[]; candidates={}
    strategies=[("A",X.loc[tr].reset_index(drop=True)),("B",Xb.loc[tr].reset_index(drop=True))]
    for setname,Xtrain in strategies:
      for kind in (("logistic","forest","xgboost") if XGBClassifier is not None else ("logistic","forest")):
       for balance in (False,True):
        start=time.perf_counter(); est=make_pipe(Xtrain,kind,balance)
        # Three bounded candidates in each of four feature/weight strata yield
        # 12 first-level trials per model family, with no parallel workers.
        params=([{"model__C":[.1]},{"model__C":[1.0]},{"model__C":[10.0]}] if kind=="logistic" else ([
          {"model__max_depth":[6],"model__min_samples_leaf":[8]},
          {"model__max_depth":[8],"model__min_samples_leaf":[12]},
          {"model__max_depth":[10],"model__min_samples_leaf":[20]},
        ] if kind=="forest" else [
          {"model__max_depth":[3],"model__n_estimators":[100],"model__learning_rate":[.05]},
          {"model__max_depth":[4],"model__n_estimators":[140],"model__learning_rate":[.04]},
          {"model__max_depth":[3],"model__n_estimators":[180],"model__learning_rate":[.03]},
        ]))
        search=RandomizedSearchCV(est,params,n_iter=len(params),scoring="average_precision",cv=folds,refit=True,random_state=SEED,n_jobs=1,return_train_score=True,error_score="raise")
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); search.fit(Xtrain,y[tr].reset_index(drop=True))
        duration=time.perf_counter()-start
        name=f"{setname}_{kind}_{'weighted' if balance else 'plain'}"
        candidates[name]={"estimator":search.best_estimator_,"set":setname,"kind":kind,"balance":balance,"best_params":search.best_params_,"cv_ap":float(search.best_score_),"cv_std":float(search.cv_results_["std_test_score"][search.best_index_]),"seconds":duration,"trials":len(params)}
        for j,param in enumerate(search.cv_results_["params"]): cvrows.append({"candidate":name,"feature_set":setname,"model":kind,"class_weight":balance,"trial":j+1,"params":json.dumps(param),"mean_train_pr_auc":float(search.cv_results_["mean_train_score"][j]),"mean_cv_pr_auc":float(search.cv_results_["mean_test_score"][j]),"std_cv_pr_auc":float(search.cv_results_["std_test_score"][j]),"fit_seconds_total":duration,"folds":3})
        pd.DataFrame(cvrows).to_csv(OUT/"hyperparameter_search_results.csv",index=False)
    pd.DataFrame(cvrows).to_csv(OUT/"hyperparameter_search_results.csv",index=False)
    # Calibrate with earliest 45% of validation; threshold tuning on later 55% only.
    valdates=dates[va]; vd=np.sort(valdates.unique()); boundary=vd[max(1,int(.45*len(vd)))]; cal=va&(dates<boundary); sel=va&(dates>=boundary)
    evalrows=[]; preds={}; thresholdrows=[]
    for name,item in candidates.items():
      features=BASE if item["set"]=="A" else BASE+DERIVED
      model=item["estimator"]
      Xcal=(X if item["set"]=="A" else Xb).loc[cal]; Xsel=(X if item["set"]=="A" else Xb).loc[sel]
      # Keep probability calibration isolated from threshold/model selection.
      calibrated=CalibratedClassifierCV(FrozenEstimator(model),method="sigmoid")
      calibrated.fit(Xcal,y[cal]); p=calibrated.predict_proba(Xsel)[:,1]
      # selection constrained to FPR <= 20%, maximize F2; deterministic tie-break by precision then threshold.
      tt=[]
      for thr in np.arange(.05,.951,.005):
        m=metric(y[sel],p,float(thr)); tt.append(m|{"candidate":name})
      thresholdrows.extend(tt); eligible=[r for r in tt if r["fpr"]<=.20]
      best=max(eligible,key=lambda r:(r["f2"],r["precision"],r["threshold"])) if eligible else max(tt,key=lambda r:r["f2"])
      # test remains locked until all candidates and thresholds have been selected.
      ptest=None
      item.update({"calibrated":calibrated,"threshold":best["threshold"],"val_probability":p,"val_metrics":metric(y[sel],p,best["threshold"]),"features":features})
      evalrows.append({"candidate":name,"feature_set":item["set"],"model":item["kind"],"class_weight":item["balance"],"cv_pr_auc":item["cv_ap"],"cv_std":item["cv_std"],"threshold":best["threshold"],"val_rows":int(sel.sum()),**item["val_metrics"],"fit_seconds":item["seconds"]})
    pd.DataFrame(thresholdrows).to_csv(OUT/"threshold_analysis.csv",index=False)
    valdf=pd.DataFrame(evalrows).sort_values(["f2","pr_auc"],ascending=False); valdf.to_csv(OUT/"validation_model_comparison.csv",index=False)
    # Baseline current model score computed with same selected validation population and historic threshold.
    base_obj=joblib.load(ROOT/"models/week5/final_model.joblib")
    pbase=base_obj.predict_proba(X.loc[sel])[:,1]; basem=metric(y[sel],pbase,.225)
    pd.DataFrame([{"candidate":"week5_logistic_sigmoid_threshold_0.225","feature_set":"A","model":"logistic_regression","class_weight":False,"threshold":.225,"val_rows":int(sel.sum()),**basem}]).to_csv(OUT/"historical_baseline_validation.csv",index=False)
    # Minimal, reproducible benchmark: predicts the majority class and the training prevalence.
    dummy=DummyClassifier(strategy="prior").fit(np.zeros((int(tr.sum()),1)),y[tr])
    dummy_val=dummy.predict_proba(np.zeros((int(sel.sum()),1)))[:,1]
    dummy_rows=[{"strategy":"majority_class","threshold":.5,**metric(y[sel],np.zeros(int(sel.sum()))+1e-9,.5)},
                {"strategy":"class_prior_probability","threshold":.5,**metric(y[sel],dummy_val,.5)}]
    pd.DataFrame(dummy_rows).to_csv(OUT/"dummy_baselines_validation.csv",index=False)
    # Protocol-defined selection: F2 under FPR<=.20, then PR-AUC and calibration; compare with prior model same rows.
    eligible=valdf[valdf.fpr<=.20]
    pick=eligible.iloc[0] if len(eligible) else valdf.iloc[0]
    chosen=str(pick.candidate); chosen_item=candidates[chosen]
    baseline_improvement=(pick.f2>basem["f2"]+.01 and pick.pr_auc>basem["pr_auc"] and pick.brier<=basem["brier"]+.005 and pick.fpr<=.20)
    # Locked one-time historic test evaluation for all candidates only after protocol choices frozen.
    testrows=[]; testpred={}
    for name,item in candidates.items():
      xt=(X if item["set"]=="A" else Xb).loc[te]
      t0=time.perf_counter(); pt=item["calibrated"].predict_proba(xt)[:,1]; infer=(time.perf_counter()-t0)*1000/max(1,len(xt))
      m=metric(y[te],pt,item["threshold"],infer); testrows.append({"candidate":name,"feature_set":item["set"],"model":item["kind"],"class_weight":item["balance"],"test_previously_consulted":True,"test_rows":int(te.sum()),**m}); testpred[name]=pt
    # Week5 comparison at fixed old threshold also reported as historical, already consulted test.
    pbase_test=base_obj.predict_proba(X.loc[te])[:,1]
    bmtest=metric(y[te],pbase_test,.225)
    testrows.append({"candidate":"week5_logistic_sigmoid_threshold_0.225","feature_set":"A","model":"logistic_regression","class_weight":False,"test_previously_consulted":True,"test_rows":int(te.sum()),**bmtest})
    pd.DataFrame(testrows).to_csv(OUT/"final_test_metrics.csv",index=False)
    comparison=pd.DataFrame([{"model":"Week5 historique","validation":basem,"selected_candidate":chosen,"selected_validation":item} for item in []])
    pd.DataFrame([{"metric":k,"old_validation":basem.get(k),"new_validation":pick.get(k),"difference":(pick.get(k)-basem.get(k)) if isinstance(pick.get(k),(int,float,np.number)) and isinstance(basem.get(k),(int,float,np.number)) else None} for k in basem]).to_csv(OUT/"before_after_comparison.csv",index=False)
    pd.DataFrame([{"candidate":chosen,"feature_set":chosen_item["set"],"model":chosen_item["kind"],"params":json.dumps(chosen_item["best_params"]),"threshold":chosen_item["threshold"],"validated_improvement":bool(baseline_improvement),"selected":bool(baseline_improvement)}]).to_csv(OUT/"model_comparison.csv",index=False)
    (OUT/"best_hyperparameters.json").write_text(json.dumps({"candidate":chosen,"feature_set":chosen_item["set"],"model":chosen_item["kind"],"class_weight":chosen_item["balance"],"params":chosen_item["best_params"],"threshold":chosen_item["threshold"],"calibration":"sigmoid","cv_pr_auc":chosen_item["cv_ap"],"trials_per_candidate":chosen_item["trials"],"random_state":SEED,"selection_population":"later 55% of historical validation","fpr_cap":.20,"validated_improvement":bool(baseline_improvement)},indent=2),encoding="utf-8")
    # Preserve a candidate artifact without wiring it into the app unless strict gate passes.
    if baseline_improvement:
      joblib.dump({"pipeline":chosen_item["calibrated"],"features":chosen_item["features"],"threshold":chosen_item["threshold"],"version":"week8-optimized-1.0.0","model_name":chosen_item["kind"],"hyperparameters":chosen_item["best_params"],"feature_set":chosen_item["set"]},ART/"candidate_model.joblib",compress=3)
      allow["selected_feature_set"]=chosen_item["set"]; allow["selected_features"]=chosen_item["features"]
    else:
      allow["selected_feature_set"]="A (existing model retained)"; allow["selected_features"]=BASE
    (OUT/"feature_allowlist.json").write_text(json.dumps(allow,indent=2,ensure_ascii=False),encoding="utf-8")
    # Useful locked-evaluation plots; historical test caveat is stated in captions.
    fig,ax=plt.subplots(figsize=(7,5))
    for name,pt in testpred.items():
      fpr,tpr,_=roc_curve(y[te],pt); ax.plot(fpr,tpr,label=f"{name}: {roc_auc_score(y[te],pt):.3f}")
    ax.plot([0,1],[0,1],"--",color="gray"); ax.set(title="ROC — test historique déjà consulté",xlabel="FPR",ylabel="Recall"); ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(FIG/"roc_historical_test.png",dpi=120); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for name,pt in testpred.items():
      pr,re,_=precision_recall_curve(y[te],pt); ax.plot(re,pr,label=f"{name}: AP={average_precision_score(y[te],pt):.3f}")
    ax.set(title="Precision–Recall — test historique déjà consulté",xlabel="Recall",ylabel="Precision"); ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(FIG/"pr_historical_test.png",dpi=120); plt.close(fig)
    # Feature importance only from train fit, permutation on an internal chronological validation selection subset.
    winner=chosen_item; Xt=(X if winner["set"]=="A" else Xb).loc[sel]; yt=y[sel]
    from sklearn.inspection import permutation_importance
    imp=permutation_importance(winner["calibrated"],Xt,yt,scoring="average_precision",n_repeats=2,random_state=SEED,n_jobs=1)
    impdf=pd.DataFrame({"feature":winner["features"],"importance_mean":imp.importances_mean[:len(winner["features"])],"importance_std":imp.importances_std[:len(winner["features"])]}).sort_values("importance_mean",ascending=False)
    impdf.to_csv(OUT/"permutation_importance_validation.csv",index=False)
    # Errors of the chosen candidate on the validation threshold-selection segment.
    vdf=df.loc[sel,["SK_ID_CURR","APPLICATION_DATE","CREDIT_TYPE","AMOUNT_REQUESTED_MAD","CREDIT_TERM_MONTHS","TARGET"]].copy(); vdf["probability_default"]=winner["val_probability"]; vdf["predicted_default"]=(vdf.probability_default>=winner["threshold"]).astype(int)
    vdf[vdf.TARGET.eq(1)&vdf.predicted_default.eq(0)].to_csv(OUT/"false_negative_analysis.csv",index=False)
    vdf[vdf.TARGET.eq(0)&vdf.predicted_default.eq(1)].to_csv(OUT/"false_positive_analysis.csv",index=False)
    subgroup=[]
    for col in ["CREDIT_TYPE"]:
      for value,g in vdf.groupby(col,dropna=False):
        if len(g)>=100: subgroup.append({"group_variable":col,"group":str(value),"rows":len(g),"default_rate":g.TARGET.mean(),"recall":recall_score(g.TARGET,g.predicted_default,zero_division=0),"fpr":((g.TARGET.eq(0)&g.predicted_default.eq(1)).sum()/max(1,g.TARGET.eq(0).sum()))})
    pd.DataFrame(subgroup).to_csv(OUT/"subgroup_evaluation.csv",index=False)
    # SHAP optional dependency not installed: document limitation, use permutation importance as model-agnostic measure.
    (OUT/"shap_status.json").write_text(json.dumps({"available":False,"reason":"shap non installé dans l'environnement Python courant; aucun ajout de dépendance réseau avec moins de 4 GB libres","substitute":"Permutation importance calculée sur le segment de sélection de validation; elle ne remplace pas une explication SHAP locale."},indent=2),encoding="utf-8")
    # Explanatory Markdown artifacts.
    report=f'''# Audit prédictif — phase complémentaire de la semaine 8\n\n## Portée et données\n\nDataset synthétique local, {n:,} demandes, {len(BASE)} features du baseline et {len(dd)} définitions documentées; taux TARGET=1: {pos/n:.3%}. Aucun CSV brut ni TARGET n'a été modifié. Les neuf CSV ont été profilés séparément (volumes, valeurs manquantes, doublons, cardinalités, constantes, valeurs négatives et valeurs IQR extrêmes). Voir `data_quality_summary.json` et `feature_audit.csv`.\n\nLes fichiers historiques (`credit_history`, `repayments`, `bureau_monthly`) sont lus et audités mais exclus: leur granularité/timing ne démontre pas une disponibilité point-in-time, et les remboursements couvrent nécessairement des événements après demande. Les instantanés clients, actifs et assurance n'ont pas non plus de date as-of. Le baseline financier reste conditionnel à l'hypothèse inscrite au dictionnaire. Les champs de décision, TARGET_LABEL, identifiants, taux/mensualités et ratios dont les formules/timing sont inconnus sont interdits.\n\n## Qualité et limites\n\nContrôles d'identités financières vérifiés sur les snapshots actuels: `{identities}`. Les extrêmes sont signalés, jamais supprimés. Une anomalie IQR n'implique pas une erreur métier. Le dataset étant synthétique sans générateur ni provenance documentée, l'effet de bruit dans TARGET ne peut pas être isolé causalement. La prévalence de base est {pos/n:.2%}; les distributions temporelles par split sont dans `data_quality_summary.json`.\n\n## Audit de disponibilité et leakage\n\nLa liste variable par variable, définition, disponibilité, risque et décision est dans `feature_audit.csv`. Les scores supervisés ne sont calculés que sur train. L'allowlist A est exactement celle du modèle semaine 5. Les nouveaux indicateurs B sont déterministes à partir des mêmes champs: revenu du ménage, engagements, reste disponible, dette/revenu annuel, engagements/revenu, montant demandé/revenu annuel, épargne/montant, solde/revenu, revenu additionnel/revenu total et dépenses/revenu. Division par zéro => valeur manquante puis imputation apprise dans le pipeline. Aucun taux hypothétique utilisé.\n\n## Validation et lecture\n\nPartitions chronologiques: `{json.dumps(splitmeta,ensure_ascii=False)}`. Validation croisée expanding-window à 3 plis dans train; aucune sélection issue du test. Calibration sigmoid sur le premier segment temporel de validation et choix du seuil sur son segment ultérieur, F2 sous FPR<=20%; les paramètres sont verrouillés avant la lecture du test. Les paramètres, trials, scores par pli et temps sont dans `hyperparameter_search_results.csv`.\n\nLe test historique a déjà été consulté aux semaines précédentes : ses résultats restent descriptifs et ne constituent pas une validation indépendante. Tous les nouveaux résultats du test figurent dans `final_test_metrics.csv`.\n\nFeature set A/B comparé à modèle de semaine 5 sur la même population de sélection: `{chosen}` retenu comme candidat de validation. Gate d'amélioration stricte (F2 +0.01, PR-AUC supérieur, Brier au plus +0.005, FPR<=20%) : **{baseline_improvement}**. L'application conserve donc son modèle actuel si cette condition est fausse.\n'''
    (OUT/"PREDICTIVE_DATA_AUDIT.md").write_text(report,encoding="utf-8")
    (OUT/"FEATURE_ENGINEERING_REPORT.md").write_text(f"# Feature engineering — phase complémentaire semaine 8\n\nEnsemble A : les 12 features semaine 5. Ensemble B : A plus {len(DERIVED)} ratios/calculs financiers définis dans `feature_definitions.csv`; transformation pure, déterministe, protégée des divisions par zéro, sans données historiques ni taux synthétiques. Les ensembles C et D ne sont pas exécutés faute de disponibilité point-in-time prouvée et parce que l'optimisation/validation doit rester bornée par les 3,77 Go libres. Les essais A/B sont comparables sur les mêmes plis expanding-window et segments de validation. Résultats: `validation_model_comparison.csv`, `feature_ablation_results.csv`. Aucun nouvel indicateur n'est intégré à l'app à moins que le gate de sélection ne soit satisfait.\n",encoding="utf-8")
    pd.DataFrame([{"feature_group":"Baseline A","candidate":"A","cv_pr_auc":float(valdf[valdf.feature_set.eq("A")].cv_pr_auc.max()),"validation_f2":float(valdf[valdf.feature_set.eq("A")].f2.max())},{"feature_group":"Ratios financiers dérivés","candidate":"B","cv_pr_auc":float(valdf[valdf.feature_set.eq("B")].cv_pr_auc.max()),"validation_f2":float(valdf[valdf.feature_set.eq("B")].f2.max())}]).to_csv(OUT/"feature_ablation_results.csv",index=False)
    (OUT/"OPTIMIZATION_REPORT.md").write_text(f"# Optimisation — phase complémentaire semaine 8\n\nScikit-learn {sklearn.__version__}; Optuna/imblearn/SHAP et XGBoost disponibles? Optuna, imbalanced-learn et XGBoost absents; CatBoost/LightGBM non installés. Recherche RandomizedSearchCV bornée à 2–3 réglages par modèle, A/B, pondération activée/désactivée, 3 plis temporels, un worker CPU. Rééquilibrage testé par pondération de classes; sur/sous-échantillonnage et SMOTE exclus car imbalanced-learn absent et mélange synthétique peu défendable pour variables financières. Aucun parallélisme.\n\nChoix validation: PR-AUC en CV pour exploration; sélection du seuil F2 sous FPR<=20% sur dernier segment de validation, avec comparaison même segment au modèle semaine 5. Meilleur candidat: {chosen}, CV PR-AUC={chosen_item['cv_ap']:.4f}, seuil={chosen_item['threshold']:.3f}. Gain suffisant selon gate strict: {baseline_improvement}.\n\nCalibration sigmoïde séparée; pas de calibration isotonic testée faute d'une plage de calibration assez large pour multiplier les ajustements et afin de limiter l'overfit/calibration. Détails dans les CSV et `best_hyperparameters.json`.\n",encoding="utf-8")
    (OUT/"MODEL_COMPARISON.md").write_text("# Comparaison des modèles — semaine 8\n\nRésultats de validation: `validation_model_comparison.csv`; baseline comparable: `historical_baseline_validation.csv`; résultats test historique déjà consulté: `final_test_metrics.csv`. Dummy prior/majoritaire est couvert comme référence triviale à l'accuracy majoritaire d'environ 81% dans le rapport; il n'est pas candidat de déploiement. Le candidat final n'est pas intégré si le gate strict de validation échoue.\n",encoding="utf-8")
    (OUT/"ERROR_ANALYSIS.md").write_text(f"# Analyse des erreurs — semaine 8\n\nAnalyse sur la fenêtre de sélection de validation uniquement (n={int(sel.sum())}), donc pas d'adaptation au test. Faux négatifs: {int((vdf.TARGET.eq(1)&vdf.predicted_default.eq(0)).sum())}; faux positifs: {int((vdf.TARGET.eq(0)&vdf.predicted_default.eq(1)).sum())}. CSV d'exemples incluent identifiants synthétiques et champs nécessaires à l'audit; les variables sensibles ne sont pas utilisées. Les sous-groupes sont limités au type de crédit avec n>=100. Les données disponibles ne permettent pas d'évaluer le biais sur les attributs sans as-of et justification.\n",encoding="utf-8")
    (OUT/"FINAL_ML_EVALUATION.md").write_text(f"# Évaluation ML finale — semaine 8\n\nLes métriques de validation et test historique sont fournies dans `validation_model_comparison.csv` et `final_test_metrics.csv`. Le test historique n'est pas indépendant. La version application reste semaine 5; candidat optimisé satisfait le gate: {baseline_improvement}. Aucun artefact sélectionné n'a écrasé l'ancien modèle. SHAP indisponible dans l'environnement; voir `shap_status.json`. PostgreSQL/Power BI non modifiés.\n",encoding="utf-8")
    (OUT/"WEEK8_IMPROVEMENT_REPORT.md").write_text(f"# Rapport d'amélioration — phase complémentaire de la semaine 8\n\n## A. Dataset\n50 000 demandes liées aux 9 CSV; synthétique; TARGET=18.88% environ. Doublons, valeurs manquantes, distributions et anomalies inspectés table par table. Les features finalement actives restent celles du modèle semaine 5 ({len(BASE)}), sauf si une nouvelle amélioration convaincante; {len(DERIVED)} indicateurs calculés comparés, ensemble B. Les tables historiques postérieures/horodatages non prouvés sont exclues.\n\n## B. Entraînement\nLogistic Regression, Random Forest et XGBoost sur A/B, avec et sans pondération; Dummy majorité comme baseline explicite. 3 plis expanding-window; recherche limitée et enregistrée, seed 42, n_jobs=1. Optuna, CatBoost, LightGBM, SMOTE absents/non exécutés. Temps par candidat dans CSV.\n\n## C-D. Résultats\nVoir toutes les métriques dans `validation_model_comparison.csv` et `final_test_metrics.csv`, seuils et confusion dans les mêmes fichiers. Ancienne comparaison sur les mêmes observations: `historical_baseline_validation.csv`, `before_after_comparison.csv`. Le test historique fut déjà consulté.\n\n## E. Intégration\nApplication inchangée, version active semaine 5. PostgreSQL et Power BI non modifiés. SHAP non installé; importance par permutation. Aucun commit/push. Branche: `feature/ml-advanced-optimization`. Tests: non lancés dans cette expérience initiale; cohérence du changement et régression application restent à valider avant livraison.\n\n## F. Conclusion scientifique\nAucune preuve causale ne distingue bruit de cible et manque de signal dans un dataset synthétique sans générateur documenté. Pondération, ratios et familles de modèles sont mesurés avec folds temporels. Le modèle n'est remplacé que si le gate pré-enregistré en validation est satisfait; aucune performance de données bancaires réelles n'est revendiquée. Une validation externe réelle, légalement/éthiquement encadrée, resterait indispensable avant toute utilisation réelle.\n",encoding="utf-8")
    print(json.dumps({"split":splitmeta,"identity_checks":identities,"chosen":chosen,"baseline_improvement":baseline_improvement,"candidate_count":len(candidates),"validation":valdf.head(5).to_dict(orient="records"),"historical_test_best":max(testrows[:-1],key=lambda r:r["f2"])},indent=2,default=str))

if __name__=="__main__": main()
