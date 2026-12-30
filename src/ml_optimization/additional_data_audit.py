"""Train-only signal checks and descriptive temporal drift summaries."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import (DATA,OUT,BASE,DERIVED,engineering,split_dates)

apps=pd.read_csv(DATA/"credit_applications.csv",low_memory=False)
profiles=pd.read_csv(DATA/"financial_profiles.csv",low_memory=False)
df=apps.merge(profiles,on="SK_ID_CURR",validate="one_to_one")
dates=pd.to_datetime(df.APPLICATION_DATE); y=df.TARGET.astype(int)
tr,va,te=split_dates(dates)
X=engineering(df[BASE]); features=BASE+DERIVED; X=X[features]
Xt=X.loc[tr].reset_index(drop=True); yt=y[tr].reset_index(drop=True)
cats=[c for c in Xt if not pd.api.types.is_numeric_dtype(Xt[c])]
nums=[c for c in Xt if c not in cats]
for c in nums: Xt[c]=pd.to_numeric(Xt[c],errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(Xt[c].median())
enc=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)
if cats: Xt[cats]=enc.fit_transform(Xt[cats].fillna("__MISSING__").astype(str))
mi=mutual_info_classif(Xt,yt,discrete_features=[c in cats for c in features],random_state=42)

def iv_score(s,target,categorical):
    z=pd.DataFrame({"x":s,"y":target}).copy()
    if not categorical:
        try: z["bin"]=pd.qcut(z.x,10,duplicates="drop")
        except ValueError: z["bin"]=z.x
    else: z["bin"]=z.x.fillna("__MISSING__").astype(str)
    tab=pd.crosstab(z["bin"],z.y).reindex(columns=[0,1],fill_value=0).astype(float)
    n0,n1=tab[0].sum(),tab[1].sum()
    d0=(tab[0]+.5)/(n0+.5*len(tab)); d1=(tab[1]+.5)/(n1+.5*len(tab))
    return float(((d0-d1)*np.log(d0/d1)).sum())

rows=[]
for j,c in enumerate(features):
    iscat=c in cats; s=Xt[c]
    corr=float(pd.Series(s).corr(yt,method="spearman")) if not iscat and s.nunique()>1 else np.nan
    rows.append({"feature":c,"feature_type":"categorical" if iscat else "numeric","mutual_information_train":float(mi[j]),"information_value_train":iv_score(X.loc[tr,c],y[tr],iscat),"spearman_train":corr,"train_only_supervised":True})
sig=pd.DataFrame(rows).sort_values("mutual_information_train",ascending=False)
sig.to_csv(OUT/"feature_target_train.csv",index=False)

# Numeric and categorical shares/statistics are profiled across the established
# chronological partitions; historical test drift is descriptive, not used to select features.
parts={"train":tr,"validation":va,"historical_test_previously_consulted":te}
drift=[]; category_rows=[]
for c in features:
    s=X[c]
    if pd.api.types.is_numeric_dtype(s):
        trainv=pd.to_numeric(s[tr],errors="coerce")
        finite=trainv.dropna()
        edges=np.unique(finite.quantile(np.linspace(0,1,11)).to_numpy())
        if len(edges)<2: edges=np.array([finite.min()-1,finite.max()+1])
        edges[0],edges[-1]=-np.inf,np.inf
        train_bins=pd.cut(trainv,edges,include_lowest=True)
        base=train_bins.value_counts(normalize=True,sort=False).to_numpy()
        for pname,mask in parts.items():
            vals=pd.to_numeric(s[mask],errors="coerce"); bins=pd.cut(vals,edges,include_lowest=True)
            cur=bins.value_counts(normalize=True,sort=False).to_numpy(); eps=1e-6
            psi=float(np.sum((cur-base)*np.log((cur+eps)/(base+eps))))
            drift.append({"feature":c,"partition":pname,"rows":int(mask.sum()),"missing_rate":float(vals.isna().mean()),"mean":float(vals.mean()),"median":float(vals.median()),"p01":float(vals.quantile(.01)),"p99":float(vals.quantile(.99)),"psi_vs_train":0.0 if pname=="train" else psi,"comparison_use":"selection/descriptive" if pname!="historical_test_previously_consulted" else "descriptive only; previously consulted"})
    else:
        trainv=s[tr].fillna("__MISSING__").astype(str); levels=sorted(trainv.unique().tolist()); base=trainv.value_counts(normalize=True)
        for pname,mask in parts.items():
            vals=s[mask].fillna("__MISSING__").astype(str); cur=vals.value_counts(normalize=True).reindex(levels,fill_value=0); cur.loc["__UNKNOWN__"]=float((~vals.isin(levels)).mean()); base2=base.reindex(levels,fill_value=0); base2.loc["__UNKNOWN__"]=1e-6
            eps=1e-6; psi=float(((cur-base2)*np.log((cur+eps)/(base2+eps))).sum())
            drift.append({"feature":c,"partition":pname,"rows":int(mask.sum()),"missing_rate":float(s[mask].isna().mean()),"mean":np.nan,"median":np.nan,"p01":np.nan,"p99":np.nan,"psi_vs_train":0.0 if pname=="train" else psi,"comparison_use":"selection/descriptive" if pname!="historical_test_previously_consulted" else "descriptive only; previously consulted"})
            for level,share in vals.value_counts(normalize=True).items(): category_rows.append({"feature":c,"partition":pname,"category":level,"share":float(share),"count":int((vals==level).sum())})
pd.DataFrame(drift).to_csv(OUT/"temporal_drift_summary.csv",index=False)
pd.DataFrame(category_rows).to_csv(OUT/"model_feature_category_distribution_by_period.csv",index=False)
print(json.dumps({"features":len(features),"mi_top":sig.head(5).to_dict(orient="records"),"max_validation_psi":float(pd.DataFrame(drift).query("partition=='validation'").psi_vs_train.max()),"max_historical_test_psi_descriptive":float(pd.DataFrame(drift).query("partition=='historical_test_previously_consulted'").psi_vs_train.max())},indent=2,default=str))
