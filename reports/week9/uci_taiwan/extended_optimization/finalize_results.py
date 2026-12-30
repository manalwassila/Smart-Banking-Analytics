"""Assemble metrics and paired fold-level confidence intervals without refitting."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
base=pd.read_csv(OUT/"stage_5_outer_metrics.csv")
extra=pd.read_csv(OUT/"feature_ensemble_outer_metrics.csv")
extra["selected_base"] = extra["candidate"].str.extract(r"^(RandomForest|LightGBM|XGBoost|CatBoost)")
extra["candidate"] = extra["candidate"].str.replace(r"^(RandomForest|LightGBM|XGBoost|CatBoost)\+", "BestBase+", regex=True)
allrows=pd.concat([base,extra],ignore_index=True,sort=False)
allrows.to_csv(OUT/"outer_fold_metrics.csv",index=False)

metrics=["accuracy","precision","recall","f1","f2","roc_auc","average_precision","specificity","fpr"]
confusion=["tn","fp","fn","tp"]
summary=[]; ci=[]
for name,g in allrows.groupby("candidate",sort=True):
    row={"candidate":name,"outer_folds":int(g.outer_fold.nunique()),"fpr_over_20pct_folds":int((g.fpr>.20).sum())}
    for m in metrics: row[m]=float(g[m].mean())
    for m in confusion: row[m]=int(g[m].sum())
    summary.append(row)
    for m in metrics:
        vals=g[m].astype(float).to_numpy(); n=len(vals); mean=float(vals.mean())
        half=float(t.ppf(.975,n-1)*vals.std(ddof=1)/np.sqrt(n)) if n>1 else float("nan")
        ci.append({"candidate":name,"comparison":"outer-fold mean","metric":m,"estimate":mean,"ci95_low":mean-half,"ci95_high":mean+half,"n_outer_folds":n,"method":"outer-fold t interval, df=n-1"})
summary=pd.DataFrame(summary)
summary["target_accuracy"] = summary.accuracy >= .85
summary["target_precision"] = summary.precision >= .60
summary["target_recall"] = summary.recall >= .70
summary["target_f1"] = summary.f1 >= .65
summary["target_roc_auc"] = summary.roc_auc >= .82
summary["target_fpr"] = summary.fpr <= .20
summary.to_csv(OUT/"comparative_metrics.csv",index=False)

# Matched external folds make the per-fold difference paired. With only three
# folds, intervals are intentionally labelled exploratory and low precision.
reference=allrows[allrows.candidate=="RF-B"].set_index("outer_fold")
for name,g in allrows.groupby("candidate",sort=True):
    if name=="RF-B": continue
    for m in metrics:
        paired=g[["outer_fold",m]].merge(reference[[m]],left_on="outer_fold",right_index=True,suffixes=("","_rfb"),how="inner")
        d=(paired[m]-paired[f"{m}_rfb"]).astype(float).to_numpy(); n=len(d); mean=float(d.mean())
        half=float(t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)) if n>1 else float("nan")
        ci.append({"candidate":name,"comparison":"paired difference vs RF-B","metric":m,"estimate":mean,"ci95_low":mean-half,"ci95_high":mean+half,"n_outer_folds":n,"method":"paired outer-fold t interval, df=n-1"})
pd.DataFrame(ci).to_csv(OUT/"paired_outer_fold_confidence_intervals.csv",index=False)

trial_records=[json.loads(line) for line in (OUT/"trials.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
if trial_records:
    trial_df=pd.DataFrame(trial_records)
    trial_df.groupby("model").seconds.agg(trials_completed="count",mean_trial_seconds="mean",median_trial_seconds="median",min_trial_seconds="min",max_trial_seconds="max").reset_index().to_csv(OUT/"trial_runtime_summary.csv",index=False)
errors=summary[["candidate","tn","fp","fn","tp"]].copy()
errors["false_positive_rate"] = errors.fp / (errors.fp + errors.tn).clip(lower=1)
errors["false_negative_rate"] = errors.fn / (errors.fn + errors.tp).clip(lower=1)
errors.to_csv(OUT/"false_positive_false_negative_summary.csv",index=False)

fig,ax=plt.subplots(figsize=(9,6))
for _,r in summary.iterrows():
    ax.scatter(r.precision,r.recall,s=65)
    ax.annotate(r.candidate,(r.precision,r.recall),xytext=(4,3),textcoords="offset points",fontsize=7)
ax.axvline(.60,color="#7b1e1e",linestyle="--",label="Cible précision 0,60")
ax.axhline(.70,color="#1e5b7b",linestyle="--",label="Cible rappel 0,70")
ax.set(xlabel="Precision",ylabel="Recall",title="Plis externes groupés, moyenne des trois plis")
ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/"precision_recall_outer.png",dpi=200);plt.close(fig)
fig,axes=plt.subplots(1,len(summary),figsize=(3.4*len(summary),3.5))
for ax,(_,r) in zip(np.atleast_1d(axes),summary.iterrows()):
    ax.imshow([[r.tn,r.fp],[r.fn,r.tp]],cmap="Greens")
    ax.set_title(r.candidate,fontsize=8);ax.set_xticks([0,1],labels=["0","1"]);ax.set_yticks([0,1],labels=["0","1"])
    for i,v in enumerate((r.tn,r.fp,r.fn,r.tp)): ax.text(i%2,i//2,f"{int(v):,}",ha="center",va="center",fontsize=7)
    ax.set_xlabel("Prédit");ax.set_ylabel("Observé")
fig.tight_layout();fig.savefig(OUT/"confusion_outer.png",dpi=160);plt.close(fig)

report=OUT/"WEEK9_EXTENDED_OPTIMIZATION_REPORT.md"
text=report.read_text(encoding="utf-8")
text=text.replace("Les essais dépassant la limite configurée sont arrêtés après le fit en cours et marqués comme échec.","Chaque essai Optuna est isolé dans un processus et arrêté de force à 180 secondes. Les dépassements sont conservés comme échecs dans SQLite.")
text=text.replace("Les seuils, pondérations, hyperparamètres, sélection de variables et combinaisons d’ensemble sont choisis sur les données internes. Toute performance affichée provient des plis externes du même jeu de développement. Le bootstrap apparié par groupe est à produire avant une conclusion de robustesse. Aucun holdout historique n'est réutilisé.",
"Les seuils, pondérations, hyperparamètres, sélections de variables et combinaisons d’ensemble sont choisis sur les données internes. Les intervalles et écarts appariés sont calculés sur les trois plis externes, avec la loi t et 2 degrés de liberté. Ce petit nombre de plis donne des intervalles peu précis et ne remplace pas un bootstrap par groupe. Les résultats restent exploratoires, sans validation indépendante. Aucun holdout historique n'est réutilisé.\n\nLa sélection MI, RFE ou SHAP a été appliquée au modèle dont le F1 interne était le meilleur dans chaque pli externe. Le nom `BestBase+...` regroupe donc trois familles éventuellement différentes, indiquées dans `selected_base` de `outer_fold_metrics.csv`. Les paires de variables fortement corrélées déjà identifiées sur les mêmes données sont recensées dans `reports/week8/uci_taiwan/advanced/high_correlation_pairs.csv`.\n\nLes essais Optuna terminés sont enregistrés dans les bases SQLite `*_bounded_v2_outer*.sqlite3`. Le premier pli Random Forest contient six essais terminés et un essai échoué pendant l'arrêt/reprise. Les autres études ont cinq essais terminés chacune. Les essais abandonnés des premiers tests de durée sont conservés dans leurs bases séparées.")
text=text.replace("`comparative_metrics.csv`, `outer_fold_metrics.csv`, `feature_ensemble_outer_metrics.csv`, `trials.jsonl`, bases Optuna SQLite, graphiques de compromis et matrices de confusion.","`comparative_metrics.csv`, `outer_fold_metrics.csv`, `feature_ensemble_outer_metrics.csv`, `paired_outer_fold_confidence_intervals.csv`, `trials.jsonl`, bases Optuna SQLite, graphiques de compromis et matrices de confusion.")
table="| Candidat | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | Average Precision | FPR | TN/FP/FN/TP | Plis FPR >20 % |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
for _,r in summary.iterrows():
    table+=f"| {r.candidate} | {r.accuracy:.4f} | {r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.f2:.4f} | {r.roc_auc:.4f} | {r.average_precision:.4f} | {r.fpr:.4f} | {int(r.tn)}/{int(r.fp)}/{int(r.fn)}/{int(r.tp)} | {int(r.fpr_over_20pct_folds)} |\n"
start=text.find("| Candidat | Accuracy")
end=text.find("## Cibles expérimentales")
if start>=0 and end>start: text=text[:start]+table+"\n"+text[end:]
text=text.replace("`feature_ensemble_outer_metrics.csv`, `paired_outer_fold_confidence_intervals.csv`, `trials.jsonl`", "`feature_ensemble_outer_metrics.csv`, `paired_outer_fold_confidence_intervals.csv`, `trial_runtime_summary.csv`, `false_positive_false_negative_summary.csv`, `trials.jsonl`")
report.write_text(text,encoding="utf-8")
print(f"Finalized {len(allrows)} candidate-fold rows and {len(summary)} candidates")
print(summary.to_string(index=False))
