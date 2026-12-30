"""Week 8 candidate features; every historical event is cut off strictly at intake."""
from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import numpy as np
import pandas as pd

WEEK5_FEATURES=['CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS','MONTHLY_INCOME_MAD',
 'MONTHLY_EXPENSES_MAD','EXISTING_DEBT_MAD','OTHER_MONTHLY_PAYMENTS_MAD','SAVINGS_MAD',
 'AVG_ACCOUNT_BALANCE_MAD','INCOME_SOURCE','MONTHLY_FAMILY_EXPENSES_MAD','ADDITIONAL_MONTHLY_INCOME_MAD']
DERIVED_FEATURES=['HOUSEHOLD_INCOME_MAD','TOTAL_COMMITMENTS_MAD','DISPOSABLE_INCOME_MAD','DEBT_TO_HOUSEHOLD_INCOME',
 'COMMITMENTS_TO_HOUSEHOLD_INCOME','LOAN_TO_ANNUAL_HOUSEHOLD_INCOME','SAVINGS_TO_LOAN',
 'BALANCE_TO_HOUSEHOLD_INCOME','ADDITIONAL_INCOME_SHARE','EXPENSE_TO_HOUSEHOLD_INCOME']
CREDIT_FEATURES=['prior_credit_count','prior_credit_orig_amount_sum','prior_credit_orig_amount_mean',
 'prior_credit_term_mean','prior_credit_age_days_mean','prior_credit_age_days_min']
BUREAU_FEATURES=['bureau_prior_snapshot_count','bureau_latest_snapshot_age_days','bureau_latest_utilization',
 'bureau_latest_balance_mad','bureau_latest_overdue_mad','bureau_latest_active_credit_count',
 'bureau_latest_missed_payment_count_12m','bureau_utilization_change_prev_snapshot',
 'bureau_balance_change_prev_snapshot','bureau_overdue_change_prev_snapshot']
REPAYMENT_FEATURES=['prior_repayment_count','prior_amount_due_sum_mad','prior_amount_paid_sum_mad',
 'prior_delay_mean_days','prior_delay_max_days','prior_late_count','prior_late_30_count','prior_late_rate',
 'prior_partial_count','prior_amount_paid_to_due_ratio']
WEEK8_PIT_FEATURES=WEEK5_FEATURES+DERIVED_FEATURES+CREDIT_FEATURES+BUREAU_FEATURES+REPAYMENT_FEATURES

def _div(a,b):
    a=pd.to_numeric(a,errors='coerce').astype(float); b=pd.to_numeric(b,errors='coerce').astype(float).replace(0,np.nan)
    out=a/b; return out.replace([np.inf,-np.inf],np.nan)

def _only_client(frame: pd.DataFrame | None, client_id: int | None) -> pd.DataFrame:
    if frame is None: return pd.DataFrame()
    data=frame.copy()
    if client_id is not None and 'SK_ID_CURR' in data:
        data=data.loc[data.SK_ID_CURR.eq(client_id)].copy()
    return data

def build_week8_pit_features(application_features: Mapping[str,Any] | pd.Series | pd.DataFrame,
    application_date: Any, *, credit_history: pd.DataFrame | None=None,
    bureau_monthly: pd.DataFrame | None=None, repayments: pd.DataFrame | None=None,
    client_id: int | None=None) -> pd.DataFrame:
    """Return one ordered 48-feature row using only pre-application history.

    Caller must supply the financial/application snapshot believed available at intake.
    Historical statuses/outstanding balances from `credit_history` are deliberately ignored.
    """
    if isinstance(application_features,pd.DataFrame):
        if len(application_features)!=1: raise ValueError('Une seule demande est attendue')
        base=application_features.iloc[0]
    else: base=pd.Series(dict(application_features))
    missing=set(WEEK5_FEATURES)-set(base.index)
    if missing: raise ValueError(f'Features d’intake manquantes: {sorted(missing)}')
    x=base.loc[WEEK5_FEATURES].to_frame().T.copy()
    household=x.MONTHLY_INCOME_MAD+x.ADDITIONAL_MONTHLY_INCOME_MAD
    commitments=x.MONTHLY_EXPENSES_MAD+x.OTHER_MONTHLY_PAYMENTS_MAD
    x['HOUSEHOLD_INCOME_MAD']=household; x['TOTAL_COMMITMENTS_MAD']=commitments
    x['DISPOSABLE_INCOME_MAD']=household-commitments
    x['DEBT_TO_HOUSEHOLD_INCOME']=_div(x.EXISTING_DEBT_MAD,household*12)
    x['COMMITMENTS_TO_HOUSEHOLD_INCOME']=_div(commitments,household)
    x['LOAN_TO_ANNUAL_HOUSEHOLD_INCOME']=_div(x.AMOUNT_REQUESTED_MAD,household*12)
    x['SAVINGS_TO_LOAN']=_div(x.SAVINGS_MAD,x.AMOUNT_REQUESTED_MAD)
    x['BALANCE_TO_HOUSEHOLD_INCOME']=_div(x.AVG_ACCOUNT_BALANCE_MAD,household)
    x['ADDITIONAL_INCOME_SHARE']=_div(x.ADDITIONAL_MONTHLY_INCOME_MAD,household)
    x['EXPENSE_TO_HOUSEHOLD_INCOME']=_div(x.MONTHLY_EXPENSES_MAD,household)
    cutoff=pd.Timestamp(application_date)

    ch=_only_client(credit_history,client_id)
    if not ch.empty:
        ch['CREDIT_START_DATE']=pd.to_datetime(ch.CREDIT_START_DATE,errors='coerce')
        ch=ch.loc[ch.CREDIT_START_DATE.notna() & (ch.CREDIT_START_DATE<cutoff)].copy()
        ch['credit_age_days']=(cutoff-ch.CREDIT_START_DATE).dt.days
        vals={'prior_credit_count':len(ch),
          'prior_credit_orig_amount_sum':pd.to_numeric(ch.CREDIT_AMOUNT_MAD,errors='coerce').sum(),
          'prior_credit_orig_amount_mean':pd.to_numeric(ch.CREDIT_AMOUNT_MAD,errors='coerce').mean(),
          'prior_credit_term_mean':pd.to_numeric(ch.CREDIT_TERM_MONTHS,errors='coerce').mean(),
          'prior_credit_age_days_mean':ch.credit_age_days.mean(),'prior_credit_age_days_min':ch.credit_age_days.min()}
        for k,v in vals.items(): x[k]=v
    else:
        for k in CREDIT_FEATURES: x[k]=np.nan

    bm=_only_client(bureau_monthly,client_id)
    if not bm.empty:
        bm['MONTH_DATE']=pd.to_datetime(bm.MONTH_DATE,errors='coerce')
        bm=bm.loc[bm.MONTH_DATE.notna() & (bm.MONTH_DATE<cutoff)].sort_values('MONTH_DATE')
    if len(bm):
        last=bm.iloc[-1]; prev=bm.iloc[-2] if len(bm)>1 else None
        vals={'bureau_prior_snapshot_count':len(bm),'bureau_latest_snapshot_age_days':(cutoff-last.MONTH_DATE).days,
          'bureau_latest_utilization':last.UTILIZATION_RATE,'bureau_latest_balance_mad':last.ACCOUNT_BALANCE_MAD,
          'bureau_latest_overdue_mad':last.OVERDUE_AMOUNT_MAD,'bureau_latest_active_credit_count':last.ACTIVE_CREDIT_COUNT,
          'bureau_latest_missed_payment_count_12m':last.MISSED_PAYMENT_COUNT_12M,
          'bureau_utilization_change_prev_snapshot':last.UTILIZATION_RATE-prev.UTILIZATION_RATE if prev is not None else np.nan,
          'bureau_balance_change_prev_snapshot':last.ACCOUNT_BALANCE_MAD-prev.ACCOUNT_BALANCE_MAD if prev is not None else np.nan,
          'bureau_overdue_change_prev_snapshot':last.OVERDUE_AMOUNT_MAD-prev.OVERDUE_AMOUNT_MAD if prev is not None else np.nan}
        for k,v in vals.items(): x[k]=v
    else:
        for k in BUREAU_FEATURES: x[k]=np.nan

    rp=_only_client(repayments,client_id)
    if not rp.empty:
        rp['DUE_DATE']=pd.to_datetime(rp.DUE_DATE,errors='coerce'); rp['PAYMENT_DATE']=pd.to_datetime(rp.PAYMENT_DATE,errors='coerce')
        rp=rp.loc[rp.DUE_DATE.notna() & rp.PAYMENT_DATE.notna() & (rp.DUE_DATE<cutoff) & (rp.PAYMENT_DATE<cutoff)].copy()
    if len(rp):
        delay=(rp.PAYMENT_DATE-rp.DUE_DATE).dt.days
        due=pd.to_numeric(rp.AMOUNT_DUE_MAD,errors='coerce'); paid=pd.to_numeric(rp.AMOUNT_PAID_MAD,errors='coerce')
        vals={'prior_repayment_count':len(rp),'prior_amount_due_sum_mad':due.sum(),
          'prior_amount_paid_sum_mad':paid.sum(),'prior_delay_mean_days':delay.mean(),
          'prior_delay_max_days':delay.max(),'prior_late_count':int((delay>0).sum()),
          'prior_late_30_count':int((delay>30).sum()),'prior_late_rate':float((delay>0).mean()),
          'prior_partial_count':int((paid+.01<due).sum()),
          'prior_amount_paid_to_due_ratio':paid.sum()/due.sum() if due.sum()!=0 else np.nan}
        for k,v in vals.items(): x[k]=v
    else:
        for k in REPAYMENT_FEATURES: x[k]=np.nan
    return x.loc[:,WEEK8_PIT_FEATURES]
