"""Render French-labelled UCI OOF figures from archived week-8 predictions only."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve, precision_recall_curve
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/week8/uci_taiwan/rf_b_calibration/oof_predictions.csv"
SUMMARY = ROOT / "reports/week8/uci_taiwan/rf_b_calibration/summary.json"
OUTPUT = ROOT / "web/uci/figures"
COLORS = {"raw":"#873EBD", "sigmoid":"#C94F94", "isotonic":"#35143D"}
LABELS = {"raw":"Brut", "sigmoid":"Sigmoïde", "isotonic":"Isotonique"}
def main():
 data=pd.read_csv(SOURCE); summary={r["method"]:r for r in json.loads(SUMMARY.read_text(encoding="utf-8-sig"))}; OUTPUT.mkdir(parents=True,exist_ok=True); methods=[m for m in ("raw","sigmoid","isotonic") if m in set(data.method)]
 if len(methods)!=3: raise ValueError("Les trois séries OOF attendues sont requises.")
 plt.rcParams.update({"font.family":"DejaVu Sans","axes.titleweight":"bold","axes.titlesize":19,"axes.labelsize":14,"legend.fontsize":12,"figure.facecolor":"#FFF8FC","axes.facecolor":"#FFFFFF","text.color":"#35143D","axes.labelcolor":"#35143D","xtick.color":"#35143D","ytick.color":"#35143D"})
 fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True)
 for m in methods:
  part=data.loc[data.method==m];y=part["y"].astype(int).to_numpy();prob=part["probability"].astype(float).to_numpy();fpr,tpr,_=roc_curve(y,prob);auc=roc_auc_score(y,prob)
  if abs(auc-float(summary[m]["roc_auc"]))>1e-6:raise ValueError(f"ROC-AUC source mismatch for {m}")
  ax.plot(fpr,tpr,lw=2.7,color=COLORS[m],label=f"{LABELS[m]} · AUC {auc:.3f}")
 ax.plot([0,1],[0,1],ls="--",lw=1.3,color="#35143D",label="Référence aléatoire");ax.set(title="Courbes ROC · validation OOF",xlabel="Taux de faux positifs",ylabel="Taux de vrais positifs",xlim=(0,1),ylim=(0,1));ax.grid(color="#F4D4E7",lw=.8);ax.legend(frameon=True,facecolor="white",edgecolor="#F4D4E7",loc="lower right");fig.savefig(OUTPUT/"roc.png",dpi=170,bbox_inches="tight");plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True)
 for m in methods:
  part=data.loc[data.method==m];y=part["y"].astype(int).to_numpy();prob=part["probability"].astype(float).to_numpy();precision,recall,_=precision_recall_curve(y,prob);ap=average_precision_score(y,prob)
  if abs(ap-float(summary[m]["average_precision"]))>1e-6:raise ValueError(f"Average Precision source mismatch for {m}")
  ax.plot(recall,precision,lw=2.7,color=COLORS[m],label=f"{LABELS[m]} · AP {ap:.3f}")
 prevalence=data.loc[data.method==methods[0],"y"].astype(int).mean();ax.axhline(prevalence,ls="--",lw=1.3,color="#35143D",label=f"Prévalence · {prevalence:.1%}");ax.set(title="Courbes précision-rappel · validation OOF",xlabel="Rappel",ylabel="Précision",xlim=(0,1),ylim=(0,1));ax.grid(color="#F4D4E7",lw=.8);ax.legend(frameon=True,facecolor="white",edgecolor="#F4D4E7",loc="upper right");fig.savefig(OUTPUT/"precision_recall.png",dpi=170,bbox_inches="tight");plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True)
 for m in methods:
  part=data.loc[data.method==m];y=part["y"].astype(int).to_numpy();prob=part["probability"].astype(float).to_numpy();obs,pred=calibration_curve(y,prob,n_bins=10,strategy="quantile");brier=brier_score_loss(y,prob)
  if abs(brier-float(summary[m]["brier"]))>1e-6:raise ValueError(f"Brier source mismatch for {m}")
  ax.plot(pred,obs,marker="o",ms=5,lw=2.5,color=COLORS[m],label=f"{LABELS[m]} · Brier {brier:.3f}")
 ax.plot([0,1],[0,1],ls="--",lw=1.3,color="#35143D",label="Calibration idéale");ax.set(title="Calibration des probabilités · validation OOF",xlabel="Probabilité moyenne prédite",ylabel="Fréquence observée",xlim=(0,1),ylim=(0,1));ax.grid(color="#F4D4E7",lw=.8);ax.legend(frameon=True,facecolor="white",edgecolor="#F4D4E7",loc="upper left");fig.savefig(OUTPUT/"calibration.png",dpi=170,bbox_inches="tight");plt.close(fig)
 print(f"3 figures françaises générées depuis {len(data):,} prédictions OOF archivées, métriques contrôlées contre summary.json.")
if __name__=="__main__":main()
