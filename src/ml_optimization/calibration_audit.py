"""Compare raw, sigmoid and isotonic probability calibration on reserved validation."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV,calibration_curve
from sklearn.frozen import FrozenEstimator

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import (DATA,OUT,FIG,BASE,DERIVED,engineering,split_dates,make_pipe,metric)

choice=json.loads((OUT/"best_hyperparameters.json").read_text(encoding="utf-8"))
apps=pd.read_csv(DATA/"credit_applications.csv",low_memory=False)
profiles=pd.read_csv(DATA/"financial_profiles.csv",low_memory=False)
df=apps.merge(profiles,on="SK_ID_CURR",validate="one_to_one")
dates=pd.to_datetime(df.APPLICATION_DATE); y=df.TARGET.astype(int); X0=df[BASE]
features=BASE if choice["feature_set"]=="A" else BASE+DERIVED
X=engineering(X0) if choice["feature_set"]=="B" else X0
train,val,test=split_dates(dates)
vd=np.sort(dates[val].unique()); boundary=vd[max(1,int(.45*len(vd)))]; cal=val&(dates<boundary); sel=val&(dates>=boundary)
model=make_pipe(X.loc[train].reset_index(drop=True),choice["model"],choice["class_weight"])
model.set_params(**choice["params"]); model.fit(X.loc[train],y[train])
raw_cal=model.predict_proba(X.loc[cal])[:,1]; raw_sel=model.predict_proba(X.loc[sel])[:,1]
preds={"none":raw_sel}
for method in ("sigmoid","isotonic"):
    cal_model=CalibratedClassifierCV(FrozenEstimator(model),method=method)
    cal_model.fit(X.loc[cal],y[cal]); preds[method]=cal_model.predict_proba(X.loc[sel])[:,1]
rows=[]
for method,p in preds.items(): rows.append({"calibration":method,"calibration_rows":int(cal.sum()),"evaluation_rows":int(sel.sum()),**metric(y[sel],p,choice["threshold"])})
pd.DataFrame(rows).to_csv(OUT/"calibration_comparison.csv",index=False)
fig,ax=plt.subplots(figsize=(6,5)); ax.plot([0,1],[0,1],"--",color="gray",label="Idéal")
for method,p in preds.items():
    obs,mean=calibration_curve(y[sel],p,n_bins=10,strategy="quantile"); ax.plot(mean,obs,marker="o",label=method)
ax.set(xlabel="Probabilité moyenne prédite",ylabel="Fréquence observée",title="Calibration sur validation tardive réservée"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"calibration_methods_validation.png",dpi=130); plt.close(fig)
print(pd.DataFrame(rows)[["calibration","brier","log_loss","roc_auc","pr_auc","f2","threshold","fpr"]].to_string(index=False))
