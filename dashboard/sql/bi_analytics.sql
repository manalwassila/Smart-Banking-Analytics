-- Couche BI additive. Chaque vue conserve une granularite declaree.
-- Les tables sources ne sont ni modifiees ni supprimees.
CREATE SCHEMA IF NOT EXISTS bi;

CREATE OR REPLACE VIEW bi.dim_client AS
SELECT sk_id_curr, age, gender, marital_status, education_level, city,
       employment_status, employment_contract, employment_years,
       housing_status, household_size, dependents, bank_tenure_years,
       account_type, number_of_children, dependent_children,
       other_dependents, has_financial_dependents, family_responsibility_level
FROM public.clients;

-- Grain: une ligne par demande. Toutes les jointures ci-dessous sont 1:1.
CREATE OR REPLACE VIEW bi.fact_credit_application AS
SELECT a.sk_id_curr, a.application_date, a.credit_type, a.amount_requested_mad,
       a.credit_term_months, a.interest_rate_annual_pct,
       a.estimated_monthly_installment_mad, a.credit_to_annual_income,
       a.payment_to_income_ratio, a.debt_to_income_ratio, a.target,
       fp.monthly_income_mad, fp.monthly_expenses_mad, fp.existing_debt_mad,
       fp.other_monthly_payments_mad, fp.savings_mad, fp.avg_account_balance_mad,
       fp.income_source, fp.monthly_family_expenses_mad,
       fp.additional_monthly_income_mad, fp.household_monthly_income_mad,
       fp.total_monthly_commitments_mad, fp.disposable_income_mad,
       fp.household_expense_ratio, fp.savings_to_monthly_income
FROM public.credit_applications a
LEFT JOIN public.financial_profiles fp USING (sk_id_curr);

-- Grain: une ligne par prediction enregistre (demande, modele, contexte).
CREATE OR REPLACE VIEW bi.fact_credit_prediction AS
SELECT p.prediction_id, p.sk_id_curr, a.application_date, a.credit_type,
       a.target AS observed_default, p.model_id, m.name AS model_name,
       m.version AS model_version, m.algorithm, m.classification_threshold,
       m.calibration_method, m.status AS model_status, p.probability_default,
       p.predicted_class, p.risk_level, p.predicted_at, p.context
FROM public.credit_predictions p
JOIN public.credit_applications a USING (sk_id_curr)
JOIN public.ml_models m USING (model_id);

CREATE OR REPLACE VIEW bi.dim_model AS
SELECT model_id, name AS model_name, version AS model_version, algorithm,
       trained_at, hyperparameters, feature_names, classification_threshold,
       calibration_method, status
FROM public.ml_models;

-- Grain: une ligne par modele et partition (train_cv/validation/test).
CREATE OR REPLACE VIEW bi.fact_model_metrics AS
SELECT mm.metric_id, mm.model_id, m.name AS model_name, m.version AS model_version,
       m.algorithm, mm.partition_name, mm.accuracy, mm.precision_default,
       mm.recall_default, mm.f1_score, mm.f2_score, mm.roc_auc, mm.pr_auc,
       mm.brier_score, mm.log_loss, mm.training_seconds, mm.evaluated_at
FROM public.model_metrics mm
JOIN public.ml_models m USING (model_id);

-- Grain: une ligne par paiement/echeance; historique uniquement.
CREATE OR REPLACE VIEW bi.fact_repayment AS
SELECT sk_id_instalment, sk_id_curr, instalment_number, due_date, payment_date,
       amount_due_mad, amount_paid_mad, payment_delay_days,
       is_late_payment, is_partial_payment
FROM public.repayments;

-- Grain: une ligne par ancien credit (distinct de la demande courante).
CREATE OR REPLACE VIEW bi.fact_credit_history AS
SELECT sk_id_bureau, sk_id_curr, credit_type, credit_amount_mad,
       credit_term_months, credit_start_date, credit_status,
       overdue_days_max, outstanding_balance_mad
FROM public.credit_history;

-- Grain: une observation de bureau mensuelle par client.
CREATE OR REPLACE VIEW bi.fact_bureau_monthly AS
SELECT sk_id_month, sk_id_curr, month_date, utilization_rate,
       account_balance_mad, overdue_amount_mad, active_credit_count,
       missed_payment_count_12m
FROM public.bureau_monthly;

-- Grain: une contribution SHAP enregistree par prediction et variable.
CREATE OR REPLACE VIEW bi.fact_prediction_explanation AS
SELECT e.explanation_id, p.prediction_id, p.sk_id_curr, p.model_id,
       m.version AS model_version, p.context, p.probability_default,
       p.predicted_class, p.risk_level, e.feature_name, e.feature_value,
       e.shap_contribution, e.contribution_direction
FROM public.prediction_explanations e
JOIN public.credit_predictions p USING (prediction_id)
JOIN public.ml_models m USING (model_id);

-- Cartes portfolio: une seule ligne, sans joindre de faits 1:N.
CREATE OR REPLACE VIEW bi.v_portfolio_overview AS
SELECT (SELECT count(*) FROM public.clients) AS client_count,
       count(*) AS application_count,
       sum(a.amount_requested_mad) AS total_requested_mad,
       avg(a.amount_requested_mad) AS average_requested_mad,
       avg(fp.monthly_income_mad) AS average_monthly_income_mad,
       avg(a.target::numeric) AS observed_default_rate,
       (SELECT count(*) FROM public.credit_predictions) AS prediction_count,
       (SELECT count(DISTINCT sk_id_curr) FROM public.credit_predictions) AS predicted_application_count
FROM public.credit_applications a
LEFT JOIN public.financial_profiles fp USING (sk_id_curr);

-- Analyse observed et predictions restent explicitement separees.
CREATE OR REPLACE VIEW bi.v_default_by_credit_type AS
SELECT credit_type, count(*) AS application_count,
       sum(target) AS observed_defaults,
       avg(target::numeric) AS observed_default_rate
FROM public.credit_applications
GROUP BY credit_type;

CREATE OR REPLACE VIEW bi.v_prediction_by_credit_type AS
SELECT credit_type, context, model_name, model_version,
       count(*) AS scored_rows,
       count(DISTINCT sk_id_curr) AS scored_applications,
       sum(predicted_class) AS predicted_risky_rows,
       avg(probability_default) AS mean_predicted_probability,
       avg(observed_default::numeric) AS observed_default_rate_on_scored_rows
FROM bi.fact_credit_prediction
GROUP BY credit_type, context, model_name, model_version;

-- Profils financiers au grain demande, sans incorporer les remboursements.
CREATE OR REPLACE VIEW bi.v_customer_financial_profile AS
SELECT f.*, c.age, c.gender, c.employment_status, c.employment_contract,
       c.housing_status, c.city
FROM bi.fact_credit_application f
JOIN public.clients c USING (sk_id_curr);

-- Agregation mensuelle au grain mois. Les historiques ne sont pas des features as-of.
CREATE OR REPLACE VIEW bi.v_repayment_monthly AS
SELECT date_trunc('month', due_date)::date AS due_month,
       count(*) AS repayment_count,
       sum(amount_due_mad) AS amount_due_mad,
       sum(amount_paid_mad) AS amount_paid_mad,
       count(*) FILTER (WHERE is_late_payment IS TRUE) AS late_payment_count,
       count(*) FILTER (WHERE is_partial_payment IS TRUE) AS partial_payment_count,
       avg((is_late_payment IS TRUE)::int::numeric) AS late_payment_rate
FROM public.repayments
GROUP BY date_trunc('month', due_date)::date;

-- Performance pre/post S4-S5 a une source locale de rapports (import Power BI).
-- La vue suivante presente seulement les metriques presentes en base.
COMMENT ON VIEW bi.fact_model_metrics IS
'Grain modele/partition. Cette base contient seulement les metriques du modele final; la comparaison baseline/optimisee est dans reports/week5/before_after_validation.csv.';

