"""Assemble Week 8 candidate audit tables from saved, test-free runs."""
from pathlib import Path
import json, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)); O=ROOT/'reports/week8/ml_optimization'; MODEL=ROOT/'models/week8_optimized'

def old_params(candidate):
    weighted=candidate.endswith('_weighted')
    h=pd.read_csv(O/'hyperparameter_search_results.csv'); rows=h[h.candidate.eq(candidate)]
    tuned=json.loads(rows.sort_values('mean_cv_pr_auc',ascending=False).iloc[0].params) if len(rows) else {}
    tuned={k.replace('model__',''):v for k,v in tuned.items()}
    if 'logistic' in candidate: return {'C':tuned.get('C',10),'solver':'liblinear','max_iter':600,'class_weight':'balanced' if weighted else None,'random_state':42}
    if 'forest' in candidate: return {'n_estimators':48,'max_depth':tuned.get('max_depth',8),'min_samples_leaf':tuned.get('min_samples_leaf',12),'max_features':.8,'class_weight':'balanced_subsample' if weighted else None,'n_jobs':1,'random_state':42}
    if 'xgboost' in candidate: return {'n_estimators':tuned.get('n_estimators',140),'max_depth':tuned.get('max_depth',3),'learning_rate':tuned.get('learning_rate',.04),'min_child_weight':5,'subsample':.85,'colsample_bytree':.85,'reg_lambda':5,'scale_pos_weight':2.0 if weighted else 1.0,'objective':'binary:logistic','eval_metric':'logloss','n_jobs':1,'random_state':42,'tree_method':'hist'}
    return {}

# Formal feature availability audit for the 48-feature reference candidate.
base=['CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS','MONTHLY_INCOME_MAD','MONTHLY_EXPENSES_MAD','EXISTING_DEBT_MAD','OTHER_MONTHLY_PAYMENTS_MAD','SAVINGS_MAD','AVG_ACCOUNT_BALANCE_MAD','INCOME_SOURCE','MONTHLY_FAMILY_EXPENSES_MAD','ADDITIONAL_MONTHLY_INCOME_MAD']
derived=['HOUSEHOLD_INCOME_MAD','TOTAL_COMMITMENTS_MAD','DISPOSABLE_INCOME_MAD','DEBT_TO_HOUSEHOLD_INCOME','COMMITMENTS_TO_HOUSEHOLD_INCOME','LOAN_TO_ANNUAL_HOUSEHOLD_INCOME','SAVINGS_TO_LOAN','BALANCE_TO_HOUSEHOLD_INCOME','ADDITIONAL_INCOME_SHARE','EXPENSE_TO_HOUSEHOLD_INCOME']
credit=['prior_credit_count','prior_credit_orig_amount_sum','prior_credit_orig_amount_mean','prior_credit_term_mean','prior_credit_age_days_mean','prior_credit_age_days_min']
bureau=['bureau_prior_snapshot_count','bureau_latest_snapshot_age_days','bureau_latest_utilization','bureau_latest_balance_mad','bureau_latest_overdue_mad','bureau_latest_active_credit_count','bureau_latest_missed_payment_count_12m','bureau_utilization_change_prev_snapshot','bureau_balance_change_prev_snapshot','bureau_overdue_change_prev_snapshot']
repay=['prior_repayment_count','prior_amount_due_sum_mad','prior_amount_paid_sum_mad','prior_delay_mean_days','prior_delay_max_days','prior_late_count','prior_late_30_count','prior_late_rate','prior_partial_count','prior_amount_paid_to_due_ratio']
high=set(['bureau_latest_overdue_mad','bureau_latest_missed_payment_count_12m','bureau_overdue_change_prev_snapshot','prior_delay_mean_days','prior_delay_max_days','prior_late_count','prior_late_30_count','prior_late_rate','prior_partial_count','prior_amount_paid_to_due_ratio'])
rows=[]
for f in base+derived+credit+bureau+repay:
    if f in {'CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS'}:
        table='credit_applications'; status='Démontrée par la sémantique documentée du champ intake'; risk='Faible à l’échelle du schéma; dataset synthétique sans journal opérationnel'
    elif f in base:
        table='financial_profiles'; status='Incertaine: snapshot supposé à l’intake, sans date as-of'; risk='Modéré'
    elif f in derived:
        table='dérivée de financial_profiles / application'; status='Incertaine: hérite du statut temporel des sources financières'; risk='Modéré'
    elif f in credit:
        table='credit_history'; status='Incertaine: date de début antérieure, disponibilité du snapshot/champs non journalisée'; risk='Modéré'
    elif f in bureau:
        table='bureau_monthly'; status='Élevée' if f in high else 'Incertaine: MONTH_DATE pré-demande, mais available_at / construction fenêtre inconnus'; risk='Élevé' if f in high else 'Modéré'
    else:
        table='repayments'; status='Élevée' if f in high else 'Incertaine: dates paiement/échéance pré-demande, availability_at et lien de prêt non prouvés'; risk='Élevé' if f in high else 'Modéré'
    evidence=('Valeur présente dans la demande et dictionnaire indique intake.' if f in {'CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS'} else
       'Ratio déterministe des entrées de base; aucune observation temporelle indépendante.' if f in derived else
       'Agrégat recalculé avec dates événement < APPLICATION_DATE; aucune trace d’ingestion/correction.' if f in credit+ bureau+repay else
       'Table liée au client sans date de validité dans le CSV.')
    rows.append({'feature':f,'source':table,'availability_class':status,'leakage_risk':risk,'evidence_and_limit':evidence,'included_in_48_reference':True})
pd.DataFrame(rows).to_csv(O/'feature_availability_audit_48.csv',index=False)

# Redundancy/engineering review, including exact relations checked over all source rows.
profiles=pd.read_csv(ROOT/'data/raw/financial_profiles.csv')
checks=[
('HOUSEHOLD_MONTHLY_INCOME_MAD','MONTHLY_INCOME_MAD + ADDITIONAL_MONTHLY_INCOME_MAD',int((~np.isclose(profiles.HOUSEHOLD_MONTHLY_INCOME_MAD,profiles.MONTHLY_INCOME_MAD+profiles.ADDITIONAL_MONTHLY_INCOME_MAD,atol=.01)).sum()),'Exact duplicate of engineered household income; omit from C/D.'),
('TOTAL_MONTHLY_COMMITMENTS_MAD','MONTHLY_EXPENSES_MAD + OTHER_MONTHLY_PAYMENTS_MAD',int((~np.isclose(profiles.TOTAL_MONTHLY_COMMITMENTS_MAD,profiles.MONTHLY_EXPENSES_MAD+profiles.OTHER_MONTHLY_PAYMENTS_MAD,atol=.01)).sum()),'Exact duplicate of engineered total commitments; omit.'),
('DISPOSABLE_INCOME_MAD','HOUSEHOLD_MONTHLY_INCOME_MAD - TOTAL_MONTHLY_COMMITMENTS_MAD',int((~np.isclose(profiles.DISPOSABLE_INCOME_MAD,profiles.HOUSEHOLD_MONTHLY_INCOME_MAD-profiles.TOTAL_MONTHLY_COMMITMENTS_MAD,atol=.01)).sum()),'Exact duplicate of engineered disposable income; omit.'),
('HOUSEHOLD_EXPENSE_RATIO','TOTAL_MONTHLY_COMMITMENTS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD',int((~np.isclose(profiles.HOUSEHOLD_EXPENSE_RATIO,profiles.TOTAL_MONTHLY_COMMITMENTS_MAD/profiles.HOUSEHOLD_MONTHLY_INCOME_MAD,atol=.0002)).sum()),'Rounded duplicate of commitments/income ratio; omit.'),
('SAVINGS_TO_MONTHLY_INCOME','SAVINGS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD',int((~np.isclose(profiles.SAVINGS_TO_MONTHLY_INCOME,profiles.SAVINGS_MAD/profiles.HOUSEHOLD_MONTHLY_INCOME_MAD,atol=.0002)).sum()),'Formula reproduces to tolerance; add one non-duplicate ratio to C (temporal availability still uncertain).'),
('BANK_TENURE_YEARS','No source time series available','NA','Potential stability proxy, but stored in client snapshot without validity date; excluded.'),
('income_stability','Within-person variation across prior dated income observations','NA','No repeated dated income history exists; not measurable, not fabricated.'),
('SAVINGS_TO_EXISTING_DEBT','SAVINGS_MAD / EXISTING_DEBT_MAD','NA','Exploratory engineered ratio; debt periodicity/stock meaning undocumented; zero denominator -> missing.'),
]
pd.DataFrame(checks,columns=['variable_or_group','candidate_formula','mismatch_count_50000_rows','decision']).to_csv(O/'financial_redundancy_and_fe_audit.csv',index=False)

# Core candidate comparison: reuse completed A/B and 30-trial/ensemble runs; append newly trained models.
val=pd.read_csv(O/'validation_model_comparison.csv')
models={'logistic':'LogisticRegression','forest':'RandomForest','xgboost':'XGBoost'}
records=[]
for fs in ['A','B']:
  for oldkind,newkind in models.items():
   for weighting in ['plain','weighted']:
    cand=f'{fs}_{oldkind}_{weighting}'; r=val[val.candidate.eq(cand)]
    if not len(r): continue
    q=r.iloc[0]
    records.append({'candidate':fs,'feature_set':fs,'feature_count':12 if fs=='A' else 22,'model':newkind,'model_variant':f'standard CV-selected {weighting}','features':', '.join(base if fs=='A' else base+derived),'hyperparameters':json.dumps(old_params(cand),sort_keys=True),'cv_ap_mean':q.cv_pr_auc,'cv_ap_sd':q.cv_std,'train_ap_in_sample':np.nan,'threshold':q.threshold,'accuracy':q.accuracy,'precision':q.precision,'recall':q.recall,'f1':q.f1,'f2':q.f2,'roc_auc':q.roc_auc,'pr_auc':q.pr_auc,'brier':q.brier,'fpr':q.fpr,'fnr':q.fnr,'tn':int(q.tn),'fp':int(q.fp),'fn':int(q.fn),'tp':int(q.tp),'train_seconds':q.fit_seconds,'validation_rows':int(q.val_rows),'cv_folds':3,'test_used':False,'source':'validation_model_comparison.csv; historical completed run'})
# New candidate A/B HistGradient/ExtraTrees plus all C/D/E and strict intake subset.
runs=pd.read_csv(O/'week8_targeted_model_runs.csv')
for _,q in runs.iterrows():
    fs=q.feature_set; feature_count=int(q.feature_count)
    hist_features=credit+bureau+repay
    cfeatures=derived+['SAVINGS_TO_MONTHLY_INCOME','SAVINGS_TO_EXISTING_DEBT','log_amount_requested','log_monthly_income','log_existing_debt','log_savings','log_monthly_expenses','interaction_loan_dti','interaction_cashflow_term','interaction_savings_commitment']
    if fs=='A': feat=', '.join(base)
    elif fs=='B': feat=', '.join(base+derived)
    elif fs=='C': feat=', '.join(base+cfeatures)
    elif fs=='D': feat=', '.join(base+cfeatures+hist_features)
    elif fs=='E': feat=', '.join(base+derived+hist_features)
    else: feat=', '.join(['CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS'])
    records.append({'candidate':fs,'feature_set':fs,'feature_count':feature_count,'model':q.model,'model_variant':'targeted temporal CV; selected params by train CV only','features':feat,'hyperparameters':q.params,'cv_ap_mean':q.cv_ap_mean,'cv_ap_sd':q.cv_ap_sd,'train_ap_in_sample':q.train_ap_in_sample,'threshold':q.threshold,'accuracy':q.accuracy,'precision':q.precision,'recall':q.recall,'f1':q.f1,'f2':q.f2,'roc_auc':q.roc_auc,'pr_auc':q.pr_auc,'brier':q.brier,'fpr':q.fpr,'fnr':q.fnr,'tn':int(q.tn),'fp':int(q.fp),'fn':int(q.fn),'tp':int(q.tp),'train_seconds':q.training_seconds,'validation_rows':int(q.validation_rows),'cv_folds':3,'test_used':False,'source':'week8_targeted_model_runs.csv'})
# Add previously completed 30-trial B XGB, resampling, and ensemble results as separate controls.
adv=pd.read_csv(O/'advanced_experiment_results.csv')
xgb30=pd.read_csv(O/'xgboost_b_30trial_search.csv').sort_values('mean_test_score',ascending=False).iloc[0]
xgb30params={k.replace('param_model__',''): (float(xgb30[k]) if isinstance(xgb30[k],np.generic) else xgb30[k]) for k in xgb30.index if str(k).startswith('param_model__') and pd.notna(xgb30[k])}
for _,q in adv.iterrows():
    name=str(q.experiment)
    if name.startswith('XGBoost B'):
        hyper=json.dumps(xgb30params,sort_keys=True)+'; CV AP max parmi 30 configurations'
        fs='B'; model='XGBoost 30-trial CV'
    elif 'Oversampling' in name: fs='B'; model='LogisticRegression + Random Oversampling'; hyper='ROS train-fold only; LR C=10'
    elif 'Undersampling' in name: fs='B'; model='LogisticRegression + Random Undersampling'; hyper='RUS train-fold only; LR C=10'
    elif 'Soft Voting' in name: fs='B'; model='Soft Voting LR/XGBoost'; hyper='LR C=10 + XGBoost 30-trial CV winner; equal probability weights [0.50, 0.50]'
    elif 'Weighted Voting' in name: fs='B'; model='Weighted Voting LR/XGBoost'; hyper='LR C=10 + XGBoost 30-trial CV winner; probability weights [0.25, 0.75]'
    elif 'Stacking' in name: fs='B'; model='Temporal Stacking'; hyper='LR C=10 + XGBoost 30-trial CV winner; expanding-window OOF base predictions; LogisticRegression C=10 meta-model; 22,375 OOF training rows'
    else: continue
    records.append({'candidate':fs,'feature_set':fs,'feature_count':22,'model':model,'model_variant':'completed prior Week 8 experiment','features':'12 initial + 10 financial ratios','hyperparameters':hyper,'cv_ap_mean':q.get('cv_ap_mean') if pd.notna(q.get('cv_ap_mean')) else q.get('cv_ap'),'cv_ap_sd':q.get('cv_ap_sd',np.nan),'threshold':q.late_threshold,'accuracy':q.late_accuracy,'precision':q.late_precision,'recall':q.late_recall,'f1':q.late_f1,'f2':q.late_f2,'roc_auc':q.late_roc_auc,'pr_auc':q.late_pr_auc,'brier':q.late_brier,'fpr':q.late_fpr,'fnr':q.late_fnr,'tn':int(q.late_tn),'fp':int(q.late_fp),'fn':int(q.late_fn),'tp':int(q.late_tp),'train_seconds':q.training_seconds,'validation_rows':5467,'cv_folds':3,'test_used':False,'source':'advanced_experiment_results.csv'})
# Append the same-window active baseline row.
b=pd.read_csv(O/'point_in_time_week5_baseline_validation.csv').iloc[0]
records.append({'candidate':'W5 active','feature_set':'A','feature_count':12,'model':'LogisticRegression Week 5 active','model_variant':'active baseline; threshold frozen 0.225','features':'12 initial variables','hyperparameters':'Week 5 artifact; see reports/week5 and model metadata','cv_ap_mean':np.nan,'cv_ap_sd':np.nan,'threshold':b.late_threshold,'accuracy':b.late_accuracy,'precision':b.late_precision,'recall':b.late_recall,'f1':b.late_f1,'f2':b.late_f2,'roc_auc':b.late_roc_auc,'pr_auc':b.late_pr_auc,'brier':b.late_brier,'fpr':b.late_fpr,'fnr':b.late_fnr,'tn':int(b.late_tn),'fp':int(b.late_fp),'fn':int(b.late_fn),'tp':int(b.late_tp),'train_seconds':np.nan,'validation_rows':5467,'cv_folds':np.nan,'test_used':False,'source':'point_in_time_week5_baseline_validation.csv'})
master=pd.DataFrame(records)
master['objectives_all_met']=(master.accuracy>.82)&(master.roc_auc>.80)&(master.recall>.75)&(master.precision>.50)&(master.f1>.60)&(master.f2>.65)
master['eligibility']='Experimental/unverified source timing'
master.loc[master.feature_set.eq('INTAKE_3'),'eligibility']='Semantically intake documented; synthetic runtime provenance still not audit-logged'
master.loc[master.candidate.eq('W5 active'),'eligibility']='Current fallback; retained active'
master.to_csv(O/'week8_all_candidates_metrics.csv',index=False)

# Threshold operating points, maximum F2 under several false-positive-rate ceilings.
ops=[]
base_preds=pd.read_csv(O/'point_in_time_history_validation_predictions.csv')
ybase=base_preds.y_true.to_numpy()
def addpoints(label,featureset,model,truth,prob,source):
    from src.ml_optimization.point_in_time_history import choose_point
    for cap in [.10,.20,.30]:
        m=choose_point(truth,prob,cap)
        ops.append({'candidate':label,'feature_set':featureset,'model':model,'fpr_cap':cap,**{k:m[k] for k in ['threshold','accuracy','precision','recall','f1','f2','roc_auc','pr_auc','fpr','tn','fp','fn','tp']},'source':source})
# Active week 5 and prior PIT Logistic with saved probabilities.
addpoints('W5 active','A','Week5 Logistic',ybase,base_preds.week5_probability.to_numpy(),'saved common-window predictions')
# Every newly trained targeted model has frozen saved late-validation probabilities.
for _,q in runs.iterrows():
    fn=f"predictions_{q.feature_set}_{q.model}.csv"; pred=pd.read_csv(O/fn)
    addpoints(q.feature_set,q.feature_set,q.model,pred.y_true.to_numpy(),pred.probability.to_numpy(),fn)
# Existing A/B plain models have a saved .005 threshold grid; select from that only.
th=pd.read_csv(O/'threshold_analysis.csv')
for cand in ['A_logistic_plain','A_logistic_weighted','A_forest_plain','A_forest_weighted','A_xgboost_plain','A_xgboost_weighted','B_logistic_plain','B_logistic_weighted','B_forest_plain','B_forest_weighted','B_xgboost_plain','B_xgboost_weighted']:
    sub=th[th.candidate.eq(cand)]
    for cap in [.10,.20,.30]:
        eligible=sub[sub.fpr<=cap]
        if eligible.empty: continue
        q=eligible.sort_values(['f2','precision','threshold'],ascending=[False,False,False]).iloc[0]
        fs=cand[0]; model=cand.split('_')[1]
        ops.append({'candidate':cand,'feature_set':fs,'model':model,'fpr_cap':cap,**{k:q[k] for k in ['threshold','accuracy','precision','recall','f1','f2','roc_auc','pr_auc','fpr','tn','fp','fn','tp']},'source':'saved threshold_analysis.csv (.005 grid)'})
pd.DataFrame(ops).to_csv(O/'week8_threshold_operating_points.csv',index=False)

# Compact objective attainment table for best result by feature set (metrics remain validation-only).
sel=master.groupby('feature_set',dropna=False).apply(lambda g:g.sort_values(['f2','pr_auc'],ascending=False).iloc[0],include_groups=False).reset_index(drop=True)
sel.to_csv(O/'week8_best_by_feature_set.csv',index=False)

# Candidate comparison figure from same late validation. Show A/B/D/E and strict intake best by F2, no test data.
figrows=[]
for fs in ['A','B','C','D','E','INTAKE_3']:
    sub=master[master.feature_set.eq(fs)]
    if len(sub): figrows.append(sub.sort_values(['f2','pr_auc'],ascending=False).iloc[0])
figdf=pd.DataFrame(figrows)
fig,ax=plt.subplots(figsize=(11,5.5)); x=np.arange(len(figdf)); w=.19
for i,(col,label) in enumerate([('accuracy','Accuracy'),('roc_auc','ROC-AUC'),('recall','Recall'),('f2','F2')]):
    ax.bar(x+(i-1.5)*w,figdf[col].astype(float),w,label=label)
ax.set_xticks(x,figdf.feature_set); ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('Meilleur modèle par ensemble — validation tardive; uniquement les variables expérimentales disponibles'); ax.legend(ncol=4,frameon=False); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(O/'figures'/'week8_candidates_metrics.png',dpi=160); plt.close(fig)
print('built',len(master),'candidate rows;',len(ops),'threshold operating points; test not used')
