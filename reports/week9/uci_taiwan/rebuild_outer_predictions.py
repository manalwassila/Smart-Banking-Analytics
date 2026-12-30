from pathlib import Path
import sys,json,importlib.util
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,StratifiedGroupKFold
ROOT=Path.cwd(); OUT=ROOT/'reports/week9/uci_taiwan'; sys.path.insert(0,str(ROOT/'src/ml_optimization'))
spec=importlib.util.spec_from_file_location('w9runner',OUT/'campaign_runner.py'); w=importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
from uci_taiwan_experiment import read_source,engineer,SEED
from uci_taiwan_advanced import profile_groups
frame=read_source(); y=frame.TARGET.astype('int8').to_numpy(); X,_=engineer(frame); X=X.drop(columns=['ID','TARGET'],errors='ignore'); ids=np.arange(len(frame)); dev,hold=train_test_split(ids,test_size=.2,random_state=SEED,stratify=y); dev=np.sort(dev); groups=profile_groups(frame); outer=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=2026).split(X.iloc[dev],y[dev],groups[dev]))
old=pd.read_csv(OUT/'outer_fold_metrics.csv'); preds=[]
for fold,(tr,va) in enumerate(outer,1):
 oi,vi=dev[tr],dev[va]
 for cand in ['RF-B','RandomForest','LightGBM','XGBoost','CatBoost']:
  row=old[(old.candidate==cand)&(old.outer_fold==fold)].iloc[0]; threshold=float(row.threshold)
  if cand=='RF-B': name='RandomForest'; params=dict(n_estimators=250,max_depth=6,min_samples_leaf=20,min_samples_split=10,max_features=.6,class_weight=None)
  else:
   trials=[json.loads(s) for s in (OUT/f'{cand.lower()}_outer{fold}_trials.jsonl').read_text().splitlines() if s.strip()]
   best=max(trials,key=lambda z:z['inner']['recall']); name=cand; params=best['params']
  prob,_=w.fit_predict(name,params,X.iloc[oi],y[oi],X.iloc[vi]); pred=(prob>=threshold).astype(int)
  frameout=pd.DataFrame({'candidate':cand,'outer_fold':fold,'ID':frame.ID.iloc[vi].to_numpy(),'group':groups[vi].astype(str),'y':y[vi],'probability':prob,'threshold':threshold,'pred':pred})
  preds.append(frameout)
  print('predictions',cand,'fold',fold,flush=True)
pd.concat(preds,ignore_index=True).to_csv(OUT/'nested_outer_predictions.csv',index=False)
