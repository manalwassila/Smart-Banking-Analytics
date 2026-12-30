"""Nested group-CV evaluation of fixed UCI RF-B, without the historical holdout."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import joblib, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,log_loss,
 accuracy_score,precision_score,recall_score,f1_score,fbeta_score,confusion_matrix,roc_curve,precision_recall_curve)
from sklearn.model_selection import StratifiedGroupKFold,GroupShuffleSplit
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src/ml_optimization'))
from uci_taiwan_experiment import read_source,engineer,RAW_SET,SEED
from src.data_pipeline.uci_taiwan_etl import artifact_feature_order

OUT=ROOT/'reports/week8/uci_taiwan/rf_b_calibration'; FIG=OUT/'figures'; MODEL=ROOT/'models/uci_taiwan/final_candidate'
ART=ROOT/'models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib'
PARAMS={'n_estimators':250,'max_depth':6,'min_samples_leaf':20,'min_samples_split':10,'max_features':0.6,'class_weight':None,'random_state':42,'n_jobs':1}

def groups_for(raw): return pd.util.hash_pandas_object(raw[RAW_SET].astype('string'),index=False).to_numpy(dtype='uint64')
def fit_cal(method,probs,y):
 from sklearn.linear_model import LogisticRegression
 from sklearn.isotonic import IsotonicRegression
 if method=='raw': return None
 if method=='sigmoid':
  p=np.clip(probs,1e-6,1-1e-6); z=np.log(p/(1-p)).reshape(-1,1)
  return LogisticRegression(C=1e6,solver='lbfgs',random_state=42).fit(z,y)
 if method=='isotonic': return IsotonicRegression(out_of_bounds='clip').fit(probs,y)
 raise ValueError(method)
def apply_cal(cal,method,p):
 if method=='raw': return p
 if method=='sigmoid':
  p=np.clip(p,1e-6,1-1e-6);return cal.predict_proba(np.log(p/(1-p)).reshape(-1,1))[:,1]
 return np.clip(cal.predict(p),1e-8,1-1e-8)
def choose_threshold(y,p,max_fpr=.20):
 best=None
 for t in np.unique(np.r_[0.,p,1.]):
  pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); fpr=fp/max(tn+fp,1)
  if fpr<=max_fpr:
   row=(fbeta_score(y,pred,beta=2,zero_division=0),precision_score(y,pred,zero_division=0),float(t),fpr)
   if best is None or row>best: best=row
 return best[2] if best else 1.0
def metrics(y,p,t):
 q=p>=t;tn,fp,fn,tp=confusion_matrix(y,q,labels=[0,1]).ravel()
 return {'accuracy':accuracy_score(y,q),'precision':precision_score(y,q,zero_division=0),'recall':recall_score(y,q,zero_division=0),
 'f1':f1_score(y,q,zero_division=0),'f2':fbeta_score(y,q,beta=2,zero_division=0),'specificity':tn/max(tn+fp,1),
 'fpr':fp/max(tn+fp,1),'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],
 'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),'brier':brier_score_loss(y,p),'log_loss':log_loss(y,p,labels=[0,1])}
def inner_split(x,y,g,seed):
 s=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed)
 tr,tmp=next(s.split(x,y,g)); s2=GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed+1)
 ca_i,th_i=next(s2.split(x.iloc[tmp],y[tmp],g[tmp])); return tr,tmp[ca_i],tmp[th_i]
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True);MODEL.mkdir(parents=True,exist_ok=True)
 df=read_source(); y_all=df.TARGET.to_numpy(); all_idx=np.arange(len(df))
 dev_idx,locked_idx=train_test_split(all_idx,test_size=.20,random_state=42,stratify=y_all)
 # The 6,000 historical holdout rows are excluded from every subsequent operation.
 df=df.iloc[np.sort(dev_idx)].reset_index(drop=True); y=df.TARGET.to_numpy()
 groups=groups_for(df); X,_=engineer(df); X=X.loc[:,artifact_feature_order()]
 cv=StratifiedGroupKFold(3,shuffle=True,random_state=2026); folds=list(cv.split(X,y,groups)); fold_id=np.zeros(len(df),dtype=int); outputs={m:np.full(len(df),np.nan) for m in ('raw','sigmoid','isotonic')}; thresholds={m:[] for m in outputs}; rows=[]
 for fold,(tr,va) in enumerate(folds,1):
  fold_id[va]=fold
  if set(groups[tr]) & set(groups[va]): raise RuntimeError('profile leakage across outer folds')
  ti,ci,hi=inner_split(X.iloc[tr],y[tr],groups[tr],20260+fold)
  # Pipeline settings are copied exactly from RF-B; only fitted inside outer training.
  base=joblib.load(ART); clf=base.named_steps['clf'].__class__(**PARAMS); pipe=base.__class__([('prep',base.named_steps['prep']),('clf',clf)])
  pipe.fit(X.iloc[tr[ti]],y[tr[ti]])
  pcal=pipe.predict_proba(X.iloc[tr[ci]])[:,1]; pth=pipe.predict_proba(X.iloc[tr[hi]])[:,1]; pe=pipe.predict_proba(X.iloc[va])[:,1]
  for method in outputs:
   cal=fit_cal(method,pcal,y[tr[ci]]); qcal=apply_cal(cal,method,pcal); qth=apply_cal(cal,method,pth); qe=apply_cal(cal,method,pe)
   threshold=choose_threshold(y[tr[hi]],qth); thresholds[method].append(threshold); outputs[method][va]=qe
   rows.append({'fold':fold,'method':method,'threshold_from_inner_group':threshold,**metrics(y[va],qe,threshold),
    'threshold_0_5_metrics':json.dumps(metrics(y[va],qe,.5)),'train_rows':len(ti),'calibration_rows':len(ci),'threshold_rows':len(hi),'evaluation_rows':len(va)})
  print(f'completed outer fold {fold}/3',flush=True)
 fold_df=pd.DataFrame(rows); fold_df.to_csv(OUT/'fold_metrics.csv',index=False)
 summary=[]; oof=[]
 for m,p in outputs.items():
  if np.isnan(p).any(): raise RuntimeError('incomplete OOF predictions')
  t=float(np.median(thresholds[m])); row={'method':m,'median_inner_threshold':t,**metrics(y,p,t),**{'threshold_0_5_'+k:v for k,v in metrics(y,p,.5).items() if k!='confusion_matrix'},'thresholds_by_fold':thresholds[m]};summary.append(row)
  for i in range(len(y)):oof.append({'ID':int(df.ID.iloc[i]),'fold':int(fold_id[i]),'y':int(y[i]),'method':m,'probability':float(p[i]),'threshold':thresholds[m][int(fold_id[i])-1]})
 pd.DataFrame(summary).to_json(OUT/'summary.json',orient='records',indent=2); pd.DataFrame(oof).to_csv(OUT/'oof_predictions.csv',index=False)
 # Nested OOF curves: each row predicted by a model/calibrator that never saw its group.
 fig,ax=plt.subplots();
 for m,p in outputs.items():
  from sklearn.metrics import precision_recall_curve
  pr,rc,_=precision_recall_curve(y,p);ax.plot(rc,pr,label=m)
 ax.set(xlabel='Recall',ylabel='Precision',title='Nested grouped OOF Precision–Recall');ax.legend();fig.savefig(FIG/'precision_recall.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots()
 for m,p in outputs.items():
  fpr,tpr,_=roc_curve(y,p);ax.plot(fpr,tpr,label=m)
 ax.plot([0,1],[0,1],'k--');ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='Nested grouped OOF ROC');ax.legend();fig.savefig(FIG/'roc.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots()
 for m,p in outputs.items():
  frac,mean=calibration_curve(y,p,n_bins=10,strategy='quantile');ax.plot(mean,frac,marker='o',label=m)
 ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Mean predicted probability',ylabel='Observed event rate',title='Nested grouped OOF calibration');ax.legend();fig.savefig(FIG/'calibration.png',dpi=150);plt.close(fig)
 # Final candidate trained on development only, with disjoint group train/calibration/threshold subsets.
 dev=np.arange(len(df)); ti,ci,hi=inner_split(X,y,groups,2088); base=joblib.load(ART); clf=base.named_steps['clf'].__class__(**PARAMS); pipe=base.__class__([('prep',base.named_steps['prep']),('clf',clf)]);pipe.fit(X.iloc[ti],y[ti])
 chosen=min(summary,key=lambda r:(-r['average_precision'],r['brier']))['method']; pcal=pipe.predict_proba(X.iloc[ci])[:,1];cal=fit_cal(chosen,pcal,y[ci]);pth=apply_cal(cal,chosen,pipe.predict_proba(X.iloc[hi])[:,1]); threshold=choose_threshold(y[hi],pth)
 candidate={'pipeline':pipe,'calibration_method':chosen,'calibrator':cal,'threshold':threshold,'features':list(X.columns),'hyperparameters':PARAMS,'model_key':'uci-rf-b-calibrated-candidate'}
 joblib.dump(candidate,MODEL/'uci_rf_b_calibrated_candidate.joblib')
 (MODEL/'feature_list.json').write_text(json.dumps(list(X.columns),indent=2),encoding='utf-8')
 manifest={'status':'experimental_candidate_not_active','validation':'3-fold StratifiedGroupKFold on the original 24,000-row development partition only; 6,000-row historical holdout excluded (previously consulted in an earlier phase), not independent external validation','development_rows':len(df),'holdout_rows_excluded':6000,'nested_protocol':'outer grouped evaluation; within each outer train, group-disjoint RF-fit/calibrator-fit/threshold-selection splits','calibration_methods':['none','sigmoid','isotonic'],'selected_method':chosen,'threshold_fpr_max':.20,'threshold':threshold,'hyperparameters':PARAMS,'feature_count':len(X.columns),'features':list(X.columns),'metrics_oof_nested':summary,'artifact_sha256':hashlib.sha256((MODEL/'uci_rf_b_calibrated_candidate.joblib').read_bytes()).hexdigest(),'shap_scope':'raw RF pipeline score, not calibrated probability'}
 (MODEL/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 # SHAP global/local on development candidate's raw forest score only.
 try:
  prep=pipe.named_steps['prep'];forest=pipe.named_steps['clf'];rng=np.random.default_rng(42); bg=prep.transform(X.iloc[ti[rng.choice(len(ti),min(40,len(ti)),replace=False)]]); sample_ix=rng.choice(len(hi),min(80,len(hi)),replace=False); mat=prep.transform(X.iloc[hi[sample_ix]])
  exp=shap.TreeExplainer(forest,data=bg,feature_perturbation='interventional',model_output='probability'); sv=exp.shap_values(mat); sv=sv[1] if isinstance(sv,list) else (sv[:,:,1] if getattr(sv,'ndim',0)==3 else sv)
  names=prep.get_feature_names_out(); imp=np.abs(sv).mean(axis=0); pd.DataFrame({'transformed_feature':names,'mean_abs_shap_raw_probability':imp}).sort_values('mean_abs_shap_raw_probability',ascending=False).to_csv(OUT/'shap_global_raw.csv',index=False)
  pfinal=apply_cal(cal,chosen,pipe.predict_proba(X.iloc[hi])[:,1]); pred=pfinal>=threshold
  typ=np.where((pred)&(y[hi]==1),'TP',np.where((pred)&(y[hi]==0),'FP',np.where((~pred)&(y[hi]==1),'FN','TN')))
  ix=[]
  for cls in ('TP','TN','FP','FN'):
   found=np.flatnonzero(typ==cls)
   if len(found): ix.append(int(found[0]))
  meta=pd.DataFrame({'ID':df.ID.iloc[hi[ix]].to_numpy(),'actual':y[hi[ix]],'predicted':pred[ix].astype(int),'case_type':typ[ix],'probability':pfinal[ix],'threshold':threshold})
  (prep.transform(X.iloc[hi[sample_ix]]))
  pd.DataFrame(sv,columns=names).to_csv(OUT/'shap_local_raw.csv',index=False)
  meta.to_csv(OUT/'shap_case_metadata.csv',index=False)
  case_sv=exp.shap_values(prep.transform(X.iloc[hi[ix]]));case_sv=case_sv[1] if isinstance(case_sv,list) else (case_sv[:,:,1] if getattr(case_sv,'ndim',0)==3 else case_sv)
  case_df=pd.DataFrame(case_sv,columns=names);case_df.insert(0,'case_type',typ[ix]);case_df.insert(0,'ID',df.ID.iloc[hi[ix]].to_numpy());case_df.to_csv(OUT/'shap_individual_tp_tn_fp_fn_raw.csv',index=False)
  ix=0; shap.plots.beeswarm(shap.Explanation(values=sv,base_values=np.repeat(float(np.mean(forest.predict_proba(bg)[:,1])),len(sv)),data=mat,feature_names=names),show=False);plt.savefig(FIG/'shap_beeswarm_raw.png',dpi=150,bbox_inches='tight');plt.close()
  manifest['shap_available']=True
 except Exception as e: manifest['shap_available']=False;manifest['shap_error_type']=type(e).__name__
 (MODEL/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
