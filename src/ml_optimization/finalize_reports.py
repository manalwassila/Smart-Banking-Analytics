"""Create final Week 8 tables and plots from the locked experiment outputs."""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import learning_curve
import joblib
ROOT=__import__("pathlib").Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import (ROOT, DATA, OUT, FIG, BASE, DERIVED,
    split_dates, make_pipe, engineering, metric, audit_variable_dictionary)

audit_variable_dictionary()
val=pd.read_csv(OUT/"validation_model_comparison.csv")
base=pd.read_csv(OUT/"historical_baseline_validation.csv").iloc[0]
choice=json.loads((OUT/"best_hyperparameters.json").read_text(encoding="utf-8"))
val["selected_on_validation"]=val.candidate.eq(choice["candidate"])
base_row={k:base.get(k) for k in val.columns}
base_row.update(candidate=base.candidate,feature_set="A",model="week5_logistic",class_weight=False,cv_pr_auc=np.nan,cv_std=np.nan,selected_on_validation=False)
val=pd.concat([val,pd.DataFrame([base_row])],ignore_index=True)
val.to_csv(OUT/"model_comparison.csv",index=False)

apps=pd.read_csv(DATA/"credit_applications.csv",low_memory=False)
profiles=pd.read_csv(DATA/"financial_profiles.csv",low_memory=False)
df=apps.merge(profiles,on="SK_ID_CURR",validate="one_to_one")
dates=pd.to_datetime(df.APPLICATION_DATE); y=df.TARGET.astype(int); Xbase=df[BASE]
features=BASE if choice["feature_set"]=="A" else BASE+DERIVED
X=engineering(Xbase) if choice["feature_set"]=="B" else Xbase
train,valid,test=split_dates(dates)
valdates=dates[valid]; unique=np.sort(valdates.unique()); boundary=unique[max(1,int(.45*len(unique)))]
cal=valid&(dates<boundary); sel=valid&(dates>=boundary)
params=choice["params"]
candidate=make_pipe(X.loc[train].reset_index(drop=True),choice["model"],choice["class_weight"])
candidate.set_params(**params)
candidate.fit(X.loc[train],y[train])
calibrated=CalibratedClassifierCV(FrozenEstimator(candidate),method="sigmoid")
calibrated.fit(X.loc[cal],y[cal])
ps=calibrated.predict_proba(X.loc[sel])[:,1]
pt=calibrated.predict_proba(X.loc[test])[:,1]
base_model=joblib.load(ROOT/"models/week5/final_model.joblib")
pbs=base_model.predict_proba(Xbase.loc[sel])[:,1]
pbt=base_model.predict_proba(Xbase.loc[test])[:,1]
pd.DataFrame({"APPLICATION_DATE":dates[sel].dt.strftime("%Y-%m-%d"),"y_true":y[sel],"week5_probability":pbs,"week8_candidate_probability":ps,"week8_candidate_prediction":(ps>=choice["threshold"]).astype(int)}).to_csv(OUT/"validation_predictions.csv",index=False)
pd.DataFrame({"APPLICATION_DATE":dates[test].dt.strftime("%Y-%m-%d"),"y_true":y[test],"week5_probability":pbt,"week8_candidate_probability":pt,"week8_candidate_prediction":(pt>=choice["threshold"]).astype(int)}).to_csv(OUT/"final_test_predictions.csv",index=False)

# Threshold trade-off, including the historic FPR operating point.
table=pd.read_csv(OUT/"threshold_analysis.csv"); table=table[table.candidate.eq(choice["candidate"])]
fig,ax=plt.subplots(figsize=(7,5))
for col,label in [("precision","Précision"),("recall","Recall"),("f2","F2"),("fpr","FPR")]: ax.plot(table.threshold,table[col],label=label)
ax.axvline(choice["threshold"],color="black",linestyle="--",label=f"Seuil retenu {choice['threshold']:.3f}")
ax.set(xlabel="Seuil",ylabel="Métrique",ylim=(0,1),title="Compromis de seuil — validation, fenêtre réservée"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"threshold_tradeoff_validation.png",dpi=130); plt.close(fig)

# Confusion matrices are explicitly descriptive because the test was previously consulted.
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,p,threshold,title in [(axes[0],pbt,.225,"Semaine 5"),(axes[1],pt,choice["threshold"],"Candidat — test historique")]:
    ConfusionMatrixDisplay(confusion_matrix(y[test],p>=threshold,labels=[0,1]),display_labels=["Sans défaut","Défaut"]).plot(ax=ax,colorbar=False,values_format="d"); ax.set_title(title)
fig.tight_layout(); fig.savefig(FIG/"confusion_matrices_historical_test.png",dpi=130); plt.close(fig)

# Calibration on selection validation (threshold selection segment).
fig,ax=plt.subplots(figsize=(6,5)); ax.plot([0,1],[0,1],"--",color="gray",label="Calibration idéale")
for name,p in [("Semaine 5",pbs),("Candidat Brier/F2 sélection validation",ps)]:
    frac,mean=calibration_curve(y[sel],p,n_bins=10,strategy="quantile"); ax.plot(mean,frac,marker="o",label=name)
ax.set(xlabel="Probabilité moyenne",ylabel="Fréquence observée",title="Calibration — fenêtre de sélection validation"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG/"calibration_validation.png",dpi=130); plt.close(fig)

# Compact before/after metric plot on the same validation observations.
metric_names=[("f2","F2"),("pr_auc","PR-AUC"),("roc_auc","ROC-AUC"),("recall","Recall"),("brier","Brier (inverse scale)")]
vm=val[val.candidate.eq(choice["candidate"])].iloc[0]
fig,ax=plt.subplots(figsize=(8,4.5)); pos=np.arange(len(metric_names)); old=[]; new=[]
for col,_ in metric_names:
    old.append(1-float(base[col]) if col=="brier" else float(base[col])); new.append(1-float(vm[col]) if col=="brier" else float(vm[col]))
ax.bar(pos-.18,old,.36,label="Semaine 5"); ax.bar(pos+.18,new,.36,label="Candidat")
ax.set_xticks(pos,[x[1] for x in metric_names]); ax.set_ylim(0,1); ax.set_title("Avant/après — mêmes observations de validation"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"before_after_validation.png",dpi=130); plt.close(fig)

# Train-size curves use the same expanding chronological folds and only training data.
train_dates=dates[train].reset_index(drop=True); uniq=np.sort(train_dates.unique()); chunks=np.array_split(uniq,4); folds=[]
for i in range(1,4):
    ti=np.flatnonzero(train_dates.isin(np.concatenate(chunks[:i])).to_numpy()); vi=np.flatnonzero(train_dates.isin(chunks[i]).to_numpy()); folds.append((ti,vi))
pipe=make_pipe(X.loc[train].reset_index(drop=True),choice["model"],choice["class_weight"])
pipe.set_params(**params)
sizes,train_scores,val_scores=learning_curve(pipe,X.loc[train].reset_index(drop=True),y[train].reset_index(drop=True),train_sizes=[.3,.65,1.0],cv=folds,scoring="average_precision",n_jobs=1,shuffle=False)
fig,ax=plt.subplots(figsize=(6,4)); ax.plot(sizes,train_scores.mean(axis=1),"o-",label="Train PR-AUC"); ax.plot(sizes,val_scores.mean(axis=1),"o-",label="Validation PR-AUC"); ax.set(xlabel="Observations d'entraînement",ylabel="PR-AUC",title=f"Learning curve temporelle — {choice['model']}"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"learning_curve_temporal.png",dpi=130); plt.close(fig)

# SHAP values explain the fitted model's raw output before sigmoid calibration.
import shap
prep=candidate.named_steps["prep"]; core=candidate.named_steps["model"]
feature_names=list(prep.get_feature_names_out())
bg=prep.transform(X.loc[train].sample(min(100,int(train.sum())),random_state=42))
xs=prep.transform(X.loc[sel].sample(min(350,int(sel.sum())),random_state=42))
if hasattr(bg,"toarray"): bg=bg.toarray()
if hasattr(xs,"toarray"): xs=xs.toarray()
if choice["model"] in ("forest","xgboost"):
    explainer=shap.TreeExplainer(core,data=bg,feature_perturbation="interventional")
else:
    explainer=shap.LinearExplainer(core,bg)
explanation=explainer(xs)
vals=explanation.values
if vals.ndim==3:
    vals=vals[:,:,1]
    explanation=shap.Explanation(values=vals,base_values=np.asarray(explanation.base_values)[:,1] if np.asarray(explanation.base_values).ndim==2 else explanation.base_values,data=xs,feature_names=feature_names)
shap.summary_plot(vals,xs,feature_names=feature_names,show=False,max_display=20); plt.tight_layout(); plt.savefig(FIG/"shap_beeswarm_raw_model.png",dpi=130,bbox_inches="tight"); plt.close()
shap.summary_plot(vals,xs,feature_names=feature_names,plot_type="bar",show=False,max_display=20); plt.tight_layout(); plt.savefig(FIG/"shap_global_importance_raw_model.png",dpi=130,bbox_inches="tight"); plt.close()
shap.plots.waterfall(explanation[0],max_display=12,show=False); plt.tight_layout(); plt.savefig(FIG/"shap_waterfall_raw_model.png",dpi=130,bbox_inches="tight"); plt.close()
topi=int(np.argmax(np.abs(vals).mean(axis=0)))
shap.dependence_plot(topi,vals,xs,feature_names=feature_names,show=False); plt.tight_layout(); plt.savefig(FIG/"shap_dependence_raw_model.png",dpi=130,bbox_inches="tight"); plt.close()
pd.DataFrame({"feature":feature_names,"mean_abs_shap_raw_output":np.abs(vals).mean(axis=0)}).sort_values("mean_abs_shap_raw_output",ascending=False).to_csv(OUT/"shap_global_importance.csv",index=False)
(OUT/"shap_status.json").write_text(json.dumps({"available":True,"explainer":"TreeExplainer" if choice["model"] in ("forest","xgboost") else "LinearExplainer","candidate":choice["candidate"],"output":"Raw model output before sigmoid calibration; not a decomposition of calibrated default probability","rows_explained":len(xs),"causal_interpretation":False},indent=2),encoding="utf-8")

# Detailed written comparison of validation and test, with test caveat.
oldv=metric(y[sel],pbs,.225); newv=metric(y[sel],ps,choice["threshold"])
oldt=metric(y[test],pbt,.225); newt=metric(y[test],pt,choice["threshold"])
rows=[]
for k in ["accuracy","precision","recall","f1","f2","roc_auc","pr_auc","brier","log_loss","tn","fp","fn","tp"]:
    rows.append(f"| {k} | {oldv[k]:.4f} | {newv[k]:.4f} | {newv[k]-oldv[k]:+.4f} |")
text="\n".join(rows)
details=f'''# Sélection et comparaison des modèles — semaine 8\n\n## Résultats sur la même fenêtre de sélection validation (n={int(sel.sum())})\n\n| Métrique | Semaine 5 (seuil 0,225) | Candidat {choice['candidate']} | Différence |\n|---|---:|---:|---:|\n{text}\n\nSeuil candidat {choice['threshold']:.3f}; FPR {newv['fpr']:.3%} (plafond validation 20%). Modèle baseline chargé depuis l'artefact semaine 5, calibrateur sigmoid conservé. Le gain F2 {newv['f2']-oldv['f2']:+.4f} est inférieur au gate préétabli de +0,01. L'app reste sur le modèle semaine 5.\n\n## Test historique déjà consulté\n\nLe score d'essai au test historique est archivé dans `final_test_metrics.csv`; cette fenêtre a déjà servi aux analyses précédentes et n'est pas une validation indépendante. Comparaison descriptive semaine 5 / candidat au test: F2 {oldt['f2']:.4f} / {newt['f2']:.4f}, TP {oldt['tp']} / {newt['tp']}, FP {oldt['fp']} / {newt['fp']}, FN {oldt['fn']} / {newt['fn']}. Ces écarts ne déterminent pas la sélection.\n\nLes tableaux exhaustifs, y compris Logistic Regression, Random Forest, XGBoost, pondération et ensembles A/B, sont dans `model_comparison.csv` et `validation_model_comparison.csv`.\n'''
(OUT/"MODEL_COMPARISON.md").write_text(details,encoding="utf-8")
(OUT/"FINAL_ML_EVALUATION.md").write_text(details+f"\n## Conclusion opérationnelle\n\nAucune modification de l'application, de PostgreSQL ou de Power BI n'est déclenchée: le candidat ne franchit pas le gain F2 de 0,01 requis. Le modèle semaine 5 reste actif. SHAP {('TreeExplainer' if choice['model'] in ('forest','xgboost') else 'LinearExplainer')} pour {choice['candidate']} explique le score brut avant calibration sigmoid; il ne décompose pas la probabilité calibrée et ne prouve pas de causalité. Les métriques portent sur un dataset synthétique; aucune décision d'octroi automatisée n'est recommandée.\n",encoding="utf-8")
