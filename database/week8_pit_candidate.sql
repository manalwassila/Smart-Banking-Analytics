-- DRAFT ONLY: prepared additive registration for the Week 8 PIT candidate.
-- Do not apply until the owner chooses to register the candidate in PostgreSQL.
-- This records an experimental candidate; it does not retire or replace Week 5.
BEGIN;

CREATE INDEX IF NOT EXISTS idx_credit_history_sk_id_curr_start
  ON credit_history (sk_id_curr, credit_start_date);
CREATE INDEX IF NOT EXISTS idx_bureau_monthly_sk_id_curr_month
  ON bureau_monthly (sk_id_curr, month_date);
CREATE INDEX IF NOT EXISTS idx_repayments_sk_id_curr_due_payment
  ON repayments (sk_id_curr, due_date, payment_date);

WITH registered AS (
  INSERT INTO ml_models
    (name, version, algorithm, trained_at, hyperparameters, feature_names,
     classification_threshold, calibration_method, status)
  VALUES (
    'week8_logistic_pit_history', 'week8-pit-1.0.0-candidate', 'LogisticRegression',
    CURRENT_TIMESTAMP,
    '{"C":10,"cv_folds":3,"resampling":"none","cutoff":"strictly_before_application_date"}'::jsonb,
    jsonb_build_array(
      'CREDIT_TYPE','AMOUNT_REQUESTED_MAD','CREDIT_TERM_MONTHS','MONTHLY_INCOME_MAD',
      'MONTHLY_EXPENSES_MAD','EXISTING_DEBT_MAD','OTHER_MONTHLY_PAYMENTS_MAD','SAVINGS_MAD',
      'AVG_ACCOUNT_BALANCE_MAD','INCOME_SOURCE','MONTHLY_FAMILY_EXPENSES_MAD','ADDITIONAL_MONTHLY_INCOME_MAD',
      'HOUSEHOLD_INCOME_MAD','TOTAL_COMMITMENTS_MAD','DISPOSABLE_INCOME_MAD','DEBT_TO_HOUSEHOLD_INCOME',
      'COMMITMENTS_TO_HOUSEHOLD_INCOME','LOAN_TO_ANNUAL_HOUSEHOLD_INCOME','SAVINGS_TO_LOAN',
      'BALANCE_TO_HOUSEHOLD_INCOME','ADDITIONAL_INCOME_SHARE','EXPENSE_TO_HOUSEHOLD_INCOME',
      'prior_credit_count','prior_credit_orig_amount_sum','prior_credit_orig_amount_mean',
      'prior_credit_term_mean','prior_credit_age_days_mean','prior_credit_age_days_min',
      'bureau_prior_snapshot_count','bureau_latest_snapshot_age_days','bureau_latest_utilization',
      'bureau_latest_balance_mad','bureau_latest_overdue_mad','bureau_latest_active_credit_count',
      'bureau_latest_missed_payment_count_12m','bureau_utilization_change_prev_snapshot',
      'bureau_balance_change_prev_snapshot','bureau_overdue_change_prev_snapshot',
      'prior_repayment_count','prior_amount_due_sum_mad','prior_amount_paid_sum_mad',
      'prior_delay_mean_days','prior_delay_max_days','prior_late_count','prior_late_30_count',
      'prior_late_rate','prior_partial_count','prior_amount_paid_to_due_ratio'),
    0.1419589087058381, 'sigmoid', 'candidate'
  )
  ON CONFLICT (name, version) DO UPDATE SET status = 'candidate'
  RETURNING model_id
)
INSERT INTO model_metrics
  (model_id, partition_name, accuracy, precision_default, recall_default, f1_score,
   f2_score, roc_auc, pr_auc, brier_score, log_loss, training_seconds)
SELECT registered.model_id, m.partition_name, m.accuracy, m.precision_default,
       m.recall_default, m.f1_score, m.f2_score, m.roc_auc, m.pr_auc,
       m.brier_score, m.log_loss, m.training_seconds
FROM registered
CROSS JOIN (VALUES
  ('train_cv', NULL, NULL, NULL, NULL, NULL, NULL, 0.7722459906, NULL, NULL, NULL, 2.441181),
  ('validation', 0.8348271447, 0.5397014925, 0.8725868726, 0.6669125784,
   0.7767657673, 0.9230075660, 0.8075856107, 0.0736457746, 0.2494239234, 2.608425)
) AS m(partition_name, accuracy, precision_default, recall_default, f1_score,
       f2_score, roc_auc, pr_auc, brier_score, log_loss, training_seconds)
ON CONFLICT (model_id, partition_name) DO UPDATE SET
  accuracy=EXCLUDED.accuracy,
  precision_default=EXCLUDED.precision_default,
  recall_default=EXCLUDED.recall_default,
  f1_score=EXCLUDED.f1_score,
  f2_score=EXCLUDED.f2_score,
  roc_auc=EXCLUDED.roc_auc,
  pr_auc=EXCLUDED.pr_auc,
  brier_score=EXCLUDED.brier_score,
  log_loss=EXCLUDED.log_loss,
  training_seconds=EXCLUDED.training_seconds;

COMMIT;
