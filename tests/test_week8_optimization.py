from __future__ import annotations
import pandas as pd
import pytest
from src.ml.week8_pit_features import WEEK5_FEATURES, WEEK8_PIT_FEATURES, build_week8_pit_features


def _base():
    values = {name: 1.0 for name in WEEK5_FEATURES}
    values.update(CREDIT_TYPE='Personnel', INCOME_SOURCE='Salaried', AMOUNT_REQUESTED_MAD=12000,
                  CREDIT_TERM_MONTHS=12, MONTHLY_INCOME_MAD=10000, MONTHLY_EXPENSES_MAD=3000,
                  EXISTING_DEBT_MAD=2000, OTHER_MONTHLY_PAYMENTS_MAD=500, SAVINGS_MAD=4000,
                  AVG_ACCOUNT_BALANCE_MAD=1000, MONTHLY_FAMILY_EXPENSES_MAD=2500,
                  ADDITIONAL_MONTHLY_INCOME_MAD=2000)
    return values


def test_week8_pit_features_have_exact_order_and_no_infinities():
    result = build_week8_pit_features(_base(), '2024-06-01')
    assert list(result.columns) == WEEK8_PIT_FEATURES
    assert result.shape == (1, 48)
    assert not result.select_dtypes('number').isin([float('inf'), -float('inf')]).any().any()


def test_week8_credit_history_excludes_application_day_and_future_rows():
    history = pd.DataFrame({
        'SK_ID_CURR': [7, 7, 7], 'CREDIT_START_DATE': ['2024-05-01', '2024-06-01', '2024-07-01'],
        'CREDIT_AMOUNT_MAD': [100, 900, 900], 'CREDIT_TERM_MONTHS': [10, 20, 20],
        'CREDIT_STATUS': ['closed', 'bad', 'bad'], 'OUTSTANDING_BALANCE_MAD': [0, 999, 999]})
    result = build_week8_pit_features(_base(), '2024-06-01', credit_history=history, client_id=7)
    assert result.loc[0, 'prior_credit_count'] == 1
    assert result.loc[0, 'prior_credit_orig_amount_sum'] == 100


def test_week8_bureau_uses_latest_strictly_prior_snapshot_and_change():
    bureau = pd.DataFrame({'SK_ID_CURR':[7,7,7], 'MONTH_DATE':['2024-04-01','2024-05-01','2024-06-01'],
        'UTILIZATION_RATE':[.1,.3,.99], 'ACCOUNT_BALANCE_MAD':[100,300,999], 'OVERDUE_AMOUNT_MAD':[0,20,999],
        'ACTIVE_CREDIT_COUNT':[1,2,9], 'MISSED_PAYMENT_COUNT_12M':[0,1,9]})
    result=build_week8_pit_features(_base(),'2024-06-01',bureau_monthly=bureau,client_id=7)
    assert result.loc[0,'bureau_prior_snapshot_count']==2
    assert result.loc[0,'bureau_latest_utilization']==.3
    assert result.loc[0,'bureau_utilization_change_prev_snapshot']==pytest.approx(.2)


def test_week8_repayments_require_due_and_payment_before_application():
    repayments=pd.DataFrame({'SK_ID_CURR':[7,7,7], 'DUE_DATE':['2024-05-01','2024-05-20','2024-04-01'],
        'PAYMENT_DATE':['2024-05-05','2024-05-25','2024-06-01'], 'AMOUNT_DUE_MAD':[10,20,30],
        'AMOUNT_PAID_MAD':[10,15,30], 'PAYMENT_DELAY_DAYS':[0,0,0], 'IS_LATE_PAYMENT':[False]*3})
    result=build_week8_pit_features(_base(),'2024-06-01',repayments=repayments,client_id=7)
    assert result.loc[0,'prior_repayment_count']==2
    assert result.loc[0,'prior_late_count']==2
    assert result.loc[0,'prior_partial_count']==1
