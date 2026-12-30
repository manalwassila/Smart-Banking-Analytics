"""Conservatively build and compare historical features using strict event cutoffs."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, confusion_matrix, roc_auc_score
from sklearn.model_selection import learning_curve
import joblib

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.ml_optimization.run_optimization import DATA, OUT, BASE, SEED, engineering, make_pipe, metric, split_dates

CV_OUT=OUT/'point_in_time_group_comparison.csv'; COVER_OUT=OUT/'point_in_time_coverage.csv'

def get_apps():
    app_features=[c for c in BASE if c in pd.read_csv(DATA/'credit_applications.csv',nrows=0).columns]
    a=pd.read_csv(DATA/'credit_applications.csv',usecols=['SK_ID_CURR','APPLICATION_DATE','TARGET',*app_features])
    a['APPLICATION_DATE']=pd.to_datetime(a.APPLICATION_DATE,errors='raise')
    if a.SK_ID_CURR.duplicated().any(): raise ValueError('Applications must be unique by SK_ID_CURR for this PIT join')
    return a

def build_credit_history(apps):
    cols=['SK_ID_BUREAU','SK_ID_CURR','CREDIT_AMOUNT_MAD','CREDIT_TERM_MONTHS','CREDIT_START_DATE']
    h=pd.read_csv(DATA/'credit_history.csv',usecols=cols,parse_dates=['CREDIT_START_DATE'])
    h=h.merge(apps[['SK_ID_CURR','APPLICATION_DATE']],on='SK_ID_CURR',validate='many_to_one')
    h=h[h.CREDIT_START_DATE.notna() & (h.CREDIT_START_DATE < h.APPLICATION_DATE)].copy()
    h['credit_age_days']=(h.APPLICATION_DATE-h.CREDIT_START_DATE).dt.days
    g=h.groupby('SK_ID_CURR').agg(
      prior_credit_count=('SK_ID_BUREAU','size'),
      prior_credit_orig_amount_sum=('CREDIT_AMOUNT_MAD','sum'),
      prior_credit_orig_amount_mean=('CREDIT_AMOUNT_MAD','mean'),
      prior_credit_term_mean=('CREDIT_TERM_MONTHS','mean'),
      prior_credit_age_days_mean=('credit_age_days','mean'),
      prior_credit_age_days_min=('credit_age_days','min')).reset_index()
    return g,{'rows_total':len(pd.read_csv(DATA/'credit_history.csv',usecols=['SK_ID_BUREAU'])),
      'rows_before_application':len(h),'clients_covered':int(g.SK_ID_CURR.nunique()),
      'features':list(g.columns[1:]),'forbidden_fields_not_used':['CREDIT_STATUS','OVERDUE_DAYS_MAX','OUTSTANDING_BALANCE_MAD']}

def build_bureau(apps):
    cols=['SK_ID_CURR','MONTH_DATE','UTILIZATION_RATE','ACCOUNT_BALANCE_MAD','OVERDUE_AMOUNT_MAD','ACTIVE_CREDIT_COUNT','MISSED_PAYMENT_COUNT_12M']
    h=pd.read_csv(DATA/'bureau_monthly.csv',usecols=cols,parse_dates=['MONTH_DATE'])
    h=h.merge(apps[['SK_ID_CURR','APPLICATION_DATE']],on='SK_ID_CURR',validate='many_to_one')
    h=h[h.MONTH_DATE.notna() & (h.MONTH_DATE < h.APPLICATION_DATE)].sort_values(['SK_ID_CURR','MONTH_DATE'])
    counts=h.groupby('SK_ID_CURR').size().rename('bureau_prior_snapshot_count')
    last=h.groupby('SK_ID_CURR',sort=False).tail(1).set_index('SK_ID_CURR')
    prev=h.groupby('SK_ID_CURR',sort=False).nth(-2)
    result=pd.DataFrame(index=last.index)
    result['bureau_prior_snapshot_count']=counts
    result['bureau_latest_snapshot_age_days']=(last.APPLICATION_DATE-last.MONTH_DATE).dt.days
    for source,target in [('UTILIZATION_RATE','bureau_latest_utilization'),('ACCOUNT_BALANCE_MAD','bureau_latest_balance_mad'),
       ('OVERDUE_AMOUNT_MAD','bureau_latest_overdue_mad'),('ACTIVE_CREDIT_COUNT','bureau_latest_active_credit_count'),
       ('MISSED_PAYMENT_COUNT_12M','bureau_latest_missed_payment_count_12m')]: result[target]=last[source]
    for source,target in [('UTILIZATION_RATE','bureau_utilization_change_prev_snapshot'),('ACCOUNT_BALANCE_MAD','bureau_balance_change_prev_snapshot'),
       ('OVERDUE_AMOUNT_MAD','bureau_overdue_change_prev_snapshot')]:
        result[target]=last[source]-prev[source].reindex(result.index)
    result=result.reset_index()
    return result,{'rows_total':len(pd.read_csv(DATA/'bureau_monthly.csv',usecols=['SK_ID_CURR'])),'rows_before_application':len(h),
      'clients_covered':int(result.SK_ID_CURR.nunique()),'features':list(result.columns[1:]),
      'cutoff':'MONTH_DATE < APPLICATION_DATE; latest snapshot and changes from previous available snapshot'}

def build_repayments(apps):
    cols=['SK_ID_INSTALMENT','SK_ID_CURR','DUE_DATE','PAYMENT_DATE','AMOUNT_DUE_MAD','AMOUNT_PAID_MAD','PAYMENT_DELAY_DAYS','IS_LATE_PAYMENT','IS_PARTIAL_PAYMENT']
    h=pd.read_csv(DATA/'repayments.csv',usecols=cols,parse_dates=['DUE_DATE','PAYMENT_DATE'])
    h=h.merge(apps[['SK_ID_CURR','APPLICATION_DATE']],on='SK_ID_CURR',validate='many_to_one')
    # Both the obligation and its actual payment must predate the new application.
    h=h[h.DUE_DATE.notna() & h.PAYMENT_DATE.notna() & (h.DUE_DATE < h.APPLICATION_DATE) & (h.PAYMENT_DATE < h.APPLICATION_DATE)].copy()
    h['delay_recomputed_days']=(h.PAYMENT_DATE-h.DUE_DATE).dt.days
    h['late_recomputed']=(h.delay_recomputed_days>0).astype('int8')
    h['partial_recomputed']=(h.AMOUNT_PAID_MAD+0.01<h.AMOUNT_DUE_MAD).astype('int8')
    h['late_30_recomputed']=(h.delay_recomputed_days>30).astype('int8')
    mismatch_delay=int((pd.to_numeric(h.PAYMENT_DELAY_DAYS,errors='coerce')!=h.delay_recomputed_days).sum())
    mismatch_late=int((pd.to_numeric(h.IS_LATE_PAYMENT,errors='coerce')!=h.late_recomputed).sum())
    g=h.groupby('SK_ID_CURR').agg(
      prior_repayment_count=('SK_ID_INSTALMENT','size'),
      prior_amount_due_sum_mad=('AMOUNT_DUE_MAD','sum'),
      prior_amount_paid_sum_mad=('AMOUNT_PAID_MAD','sum'),
      prior_delay_mean_days=('delay_recomputed_days','mean'),
      prior_delay_max_days=('delay_recomputed_days','max'),
      prior_late_count=('late_recomputed','sum'),prior_late_30_count=('late_30_recomputed','sum'),
      prior_late_rate=('late_recomputed','mean'),prior_partial_count=('partial_recomputed','sum')).reset_index()
    g['prior_amount_paid_to_due_ratio']=g.prior_amount_paid_sum_mad/g.prior_amount_due_sum_mad.replace(0,np.nan)
    return g,{'rows_total':len(pd.read_csv(DATA/'repayments.csv',usecols=['SK_ID_INSTALMENT'])),'rows_before_application':len(h),
      'clients_covered':int(g.SK_ID_CURR.nunique()),'features':list(g.columns[1:]),
      'cutoff':'DUE_DATE < APPLICATION_DATE AND PAYMENT_DATE < APPLICATION_DATE; late flag recomputed from dates',
      'prior_event_delay_mismatch_count':mismatch_delay,'prior_event_late_flag_mismatch_count':mismatch_late}

def choose_point(y,p,cap=.20):
    y=np.asarray(y,dtype=np.int8); p=np.asarray(p,dtype=float); order=np.argsort(p,kind='mergesort'); ps=p[order]; ys=y[order]
    th=np.unique(np.r_[0.,p,1.]); start=np.searchsorted(ps,th,'left'); ptotal=int(y.sum()); ntotal=len(y)-ptotal
    cum=np.r_[0,np.cumsum(ys,dtype=np.int64)]; tp=ptotal-cum[start]; pred=len(y)-start; fp=pred-tp; fn=ptotal-tp; tn=ntotal-fp
    rec=tp/np.maximum(tp+fn,1); prec=tp/np.maximum(tp+fp,1); f2=5*prec*rec/np.maximum(4*prec+rec,1e-12); fpr=fp/np.maximum(fp+tn,1)
    eligible=np.flatnonzero(fpr<=cap); idx=int(eligible[np.argmax(f2[eligible])]) if len(eligible) else len(th)-1
    return metric(y,p,float(th[idx]))

def main():
    OUT.mkdir(parents=True,exist_ok=True); apps=get_apps(); profiles=pd.read_csv(DATA/'financial_profiles.csv')
    joined=apps.merge(profiles,on='SK_ID_CURR',validate='one_to_one'); dates=pd.to_datetime(joined.APPLICATION_DATE)
    base=engineering(joined[BASE]); train_mask,val_mask,_=split_dates(dates); train_idx=np.flatnonzero(train_mask); val_idx=np.flatnonzero(val_mask)
    vdates=dates.iloc[val_idx]; unique=np.sort(vdates.unique()); cal_local=np.flatnonzero(vdates.isin(unique[:int(.45*len(unique))]).to_numpy()); late_local=np.flatnonzero(vdates.isin(unique[int(.45*len(unique)):]).to_numpy())
    y=joined.TARGET.astype(int).to_numpy(); ytrain=y[train_idx]; yval=y[val_idx]
    groups={}; coverage=[]
    for name,build in [('credit_history',build_credit_history),('bureau_monthly',build_bureau),('repayments',build_repayments)]:
        features,info=build(apps); groups[name]=features
        coverage.append({'group':name,**{k:v for k,v in info.items() if k!='features'},'feature_names':json.dumps(info['features'],ensure_ascii=False)})
        pd.DataFrame(coverage).to_csv(COVER_OUT,index=False)
        print('PIT history built',name,'rows before cutoff',info['rows_before_application'],flush=True)
    # Timestamp-free one-to-one tables stay excluded; their snapshots may be postdated.
    coverage.extend([
      {'group':'financial_profiles','rows_total':len(profiles),'rows_before_application':None,'clients_covered':len(profiles),'feature_names':'existing baseline only; no validity/as-of timestamp; intake assumed by baseline'},
      {'group':'assets','rows_total':50000,'rows_before_application':None,'clients_covered':None,'feature_names':'excluded: no as-of/validity date'},
      {'group':'insurance','rows_total':50000,'rows_before_application':None,'clients_covered':None,'feature_names':'excluded: no as-of/validity date'}])
    pd.DataFrame(coverage).to_csv(COVER_OUT,index=False)
    # Remove non-key IDs from the historical feature frames, combine by unique application.
    index=joined.SK_ID_CURR
    histframes={}
    for name,frame in groups.items(): histframes[name]=frame.set_index('SK_ID_CURR').reindex(index).reset_index(drop=True)
    combinations=[('B baseline',[]),('B + credit_history',['credit_history']),('B + bureau_monthly',['bureau_monthly']),
      ('B + repayments',['repayments']),('B + all date-filtered history',list(groups))]
    rows=[]; validation_probs={}; cv_chunks=np.array_split(np.sort(dates.iloc[train_idx].unique()),4)
    folds=[(np.flatnonzero(pd.Series(dates.iloc[train_idx].to_numpy()).isin(np.concatenate(cv_chunks[:k]))),
            np.flatnonzero(pd.Series(dates.iloc[train_idx].to_numpy()).isin(cv_chunks[k]))) for k in range(1,4)]
    for label,names in combinations:
        X=base.copy()
        for name in names: X=pd.concat([X,histframes[name]],axis=1)
        # Three train-only expanding-window validation folds; only PR-AUC is pooled here.
        fold_ap=[]
        for fold,(fit_i,eval_i) in enumerate(folds,1):
            model=make_pipe(X.iloc[train_idx].iloc[fit_i],'logistic',False,{'C':10})
            model.fit(X.iloc[train_idx].iloc[fit_i],ytrain[fit_i])
            pp=model.predict_proba(X.iloc[train_idx].iloc[eval_i])[:,1]
            fold_ap.append(float(average_precision_score(ytrain[eval_i],pp)))
        fit_start=time.perf_counter(); model=make_pipe(X.iloc[train_idx],'logistic',False,{'C':10}); model.fit(X.iloc[train_idx],ytrain)
        cal=CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid'); cal.fit(X.iloc[val_idx].iloc[cal_local],yval[cal_local]); pv=cal.predict_proba(X.iloc[val_idx])[:,1]
        m=choose_point(yval[late_local],pv[late_local]); row={'group':label,'feature_count':X.shape[1],'cv_ap_mean':float(np.mean(fold_ap)),
           'cv_ap_sd':float(np.std(fold_ap,ddof=1)),'cv_ap_by_fold':json.dumps(fold_ap),
           'validation_rows':len(late_local),'training_seconds_full_refit':time.perf_counter()-fit_start,**{f'late_{k}':v for k,v in m.items()},
           'late_pr_auc':average_precision_score(yval[late_local],pv[late_local]),'late_roc_auc':m['roc_auc'],
           'late_brier':m['brier'],'late_fpr':m['fpr'],'late_fnr':m['fnr'],'late_threshold':m['threshold'],
           'late_tn':m['tn'],'late_fp':m['fp'],'late_fn':m['fn'],'late_tp':m['tp'],'historical_test_loaded':False}
        rows.append(row); pd.DataFrame(rows).to_csv(CV_OUT,index=False)
        validation_probs[label]=pv[late_local]
        print('SAVED PIT group',label,'CV AP',round(row['cv_ap_mean'],5),'validation F2',round(m['f2'],5),flush=True)
        if label=='B + all date-filtered history':
            # Compare against the active Week 5 model on the same late validation rows.
            active=joblib.load(ROOT/'models/week5/final_model.joblib')
            Xbase=joined[BASE]
            pb=active.predict_proba(Xbase.iloc[val_idx[late_local]])[:,1]
            vpred=pd.DataFrame({'SK_ID_CURR':joined.SK_ID_CURR.iloc[val_idx[late_local]].to_numpy(),
              'APPLICATION_DATE':dates.iloc[val_idx[late_local]].dt.strftime('%Y-%m-%d').to_numpy(),
              'y_true':yval[late_local],'week5_probability':pb,'pit_history_probability':pv[late_local]})
            vpred.to_csv(OUT/'point_in_time_history_validation_predictions.csv',index=False)
            bm=metric(yval[late_local],pb,.225)
            pd.DataFrame([{'group':'Week 5 active baseline','feature_count':12,'validation_rows':len(late_local),
              **{f'late_{k}':v for k,v in bm.items()},'late_pr_auc':average_precision_score(yval[late_local],pb),
              'late_roc_auc':bm['roc_auc'],'late_brier':bm['brier'],'late_fpr':bm['fpr'],'late_fnr':bm['fnr'],
              'late_threshold':.225,'late_tn':bm['tn'],'late_fp':bm['fp'],'late_fn':bm['fn'],'late_tp':bm['tp'],
              'historical_test_loaded':False}]).to_csv(OUT/'point_in_time_week5_baseline_validation.csv',index=False)
            # ROC/PR figures on the fixed selection window, baseline and PIT candidate.
            fig,ax=plt.subplots(figsize=(6,5))
            for name,prob in [('Week 5',pb),('B + PIT history',pv[late_local])]:
                fpr,tpr,_=roc_curve(yval[late_local],prob); ax.plot(fpr,tpr,label=f'{name} (AUC={roc_auc_score(yval[late_local],prob):.3f})')
            ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='ROC — late validation'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'figures'/'roc_point_in_time_history_validation.png',dpi=140); plt.close(fig)
            fig,ax=plt.subplots(figsize=(6,5))
            for name,prob in [('Week 5',pb),('B + PIT history',pv[late_local])]:
                prec,rec,_=precision_recall_curve(yval[late_local],prob); ax.plot(rec,prec,label=f'{name} (AP={average_precision_score(yval[late_local],prob):.3f})')
            ax.axhline(float(yval[late_local].mean()),ls='--',color='gray',label='Prévalence'); ax.set(xlabel='Recall',ylabel='Precision',title='Precision–Recall — late validation'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'figures'/'pr_point_in_time_history_validation.png',dpi=140); plt.close(fig)
            conf=confusion_matrix(yval[late_local],pv[late_local]>=m['threshold'],labels=[0,1])
            pd.DataFrame(conf,index=['réel 0','réel 1'],columns=['prédit 0','prédit 1']).to_csv(OUT/'confusion_point_in_time_history_validation.csv')
            # 20–100% learning curve proportions are relative to the maximum
            # training portion available in the largest expanding-window fold.
            train_dates=dates.iloc[train_idx].reset_index(drop=True)
            lfolds=[(fit_i,eval_i) for fit_i,eval_i in folds if len(fit_i) and len(eval_i)]
            curve_model=make_pipe(X.iloc[train_idx].reset_index(drop=True),'logistic',False,{'C':10})
            sizes,trsc,vsc=learning_curve(curve_model,X.iloc[train_idx].reset_index(drop=True),ytrain,
                train_sizes=[.2,.4,.6,.8,1.0],cv=lfolds,scoring='average_precision',n_jobs=1)
            curve=pd.DataFrame({'training_rows':sizes,'training_fraction_of_largest_cv_fold':np.linspace(.2,1.,len(sizes)),
              'train_ap_mean':trsc.mean(axis=1),'train_ap_sd':trsc.std(axis=1,ddof=1),
              'validation_ap_mean':vsc.mean(axis=1),'validation_ap_sd':vsc.std(axis=1,ddof=1)})
            curve.to_csv(OUT/'point_in_time_history_learning_curve.csv',index=False)
            fig,ax=plt.subplots(figsize=(6,4)); ax.errorbar(curve.training_rows,curve.train_ap_mean,yerr=curve.train_ap_sd,marker='o',label='Train AP'); ax.errorbar(curve.training_rows,curve.validation_ap_mean,yerr=curve.validation_ap_sd,marker='o',label='Validation AP'); ax.set(xlabel='Observations d’entraînement (max fold CV)',ylabel='PR-AUC',title='Learning curve temporelle — B + historique PIT'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'figures'/'learning_curve_point_in_time_history.png',dpi=140); plt.close(fig)
            # SHAP explains the raw logistic model output before sigmoid calibration.
            import shap
            prep=model.named_steps['prep']; core=model.named_steps['model']; names=list(prep.get_feature_names_out())
            bg=prep.transform(X.iloc[train_idx].sample(min(100,len(train_idx)),random_state=SEED))
            sample=X.iloc[val_idx[late_local]].sample(min(350,len(late_local)),random_state=SEED)
            xs=prep.transform(sample)
            if hasattr(bg,'toarray'): bg=bg.toarray()
            if hasattr(xs,'toarray'): xs=xs.toarray()
            explainer=shap.LinearExplainer(core,bg); explanation=explainer(xs); values=explanation.values
            shap.summary_plot(values,xs,feature_names=names,show=False,max_display=20); plt.tight_layout(); plt.savefig(OUT/'figures'/'shap_point_in_time_history.png',dpi=140,bbox_inches='tight'); plt.close()
            pd.DataFrame({'feature':names,'mean_abs_shap_raw_output':np.abs(values).mean(axis=0)}).sort_values('mean_abs_shap_raw_output',ascending=False).to_csv(OUT/'point_in_time_history_shap_importance.csv',index=False)
            (OUT/'point_in_time_history_shap_status.json').write_text(json.dumps({'available':True,'method':'LinearExplainer','rows_explained':len(sample),'output':'raw Logistic model output before sigmoid calibration; no causal interpretation'},indent=2),encoding='utf-8')
    protocol={'event_cutoffs_strictly_before_application':True,'bureau_monthly':'MONTH_DATE < APPLICATION_DATE; latest and last-observation deltas',
      'repayments':'both DUE_DATE and PAYMENT_DATE strictly before APPLICATION_DATE; delays and late indicators recomputed from dates',
      'credit_history':'CREDIT_START_DATE strictly before APPLICATION_DATE; origination amount and term only; current status/arrears/balance excluded',
      'assets_insurance':'excluded: no as-of/validity timestamp','financial_profiles':'baseline assumption retained; no timestamp in source',
      'target_used_only_as_label':True,'raw_csv_modified':False,'historical_test_loaded':False,
      'provenance':'synthetic dataset; no generator script located; timestamp filtering is the strongest observable PIT proxy, not audit-log proof'}
    (OUT/'point_in_time_protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
