-- Additive BI extensions for the isolated UCI semantic model.
ALTER TABLE uci_taiwan.predictions ADD COLUMN IF NOT EXISTS evaluation_fold SMALLINT;
CREATE TABLE IF NOT EXISTS uci_taiwan.shap_importance (
  artifact_sha256 CHAR(64) NOT NULL,
  feature_name TEXT NOT NULL,
  mean_abs_shap DOUBLE PRECISION NOT NULL,
  output_scope TEXT NOT NULL CHECK(output_scope='raw_rf_score'),
  PRIMARY KEY(artifact_sha256,feature_name)
);
CREATE OR REPLACE VIEW uci_taiwan.v_oof_predictions AS
SELECT p.prediction_id,p.id,p.model_key,
       r.manifest->>'evaluation_method' AS method,
       p.context,p.evaluation_fold,p.probability_default,p.predicted_default,
       o.default_next_month AS observed_default,
       CASE WHEN p.predicted_default=1 AND o.default_next_month=1 THEN 'TP'
            WHEN p.predicted_default=0 AND o.default_next_month=0 THEN 'TN'
            WHEN p.predicted_default=1 AND o.default_next_month=0 THEN 'FP' ELSE 'FN' END AS confusion_group
FROM uci_taiwan.predictions p
JOIN uci_taiwan.outcomes o USING(id)
JOIN uci_taiwan.model_registry r USING(model_key)
WHERE p.context='oof_nested_grouped_v1';
CREATE OR REPLACE VIEW uci_taiwan.v_client_profile AS
SELECT c.id,c.limit_bal,c.sex,c.education,c.marriage,c.age,o.default_next_month,
       width_bucket(c.age,18,80,6) AS age_band,
       CASE
         WHEN jsonb_typeof(f.feature_values->'positive_delay_month_count')='number' THEN
           CASE
             WHEN (f.feature_values->>'positive_delay_month_count')::numeric =
                  trunc((f.feature_values->>'positive_delay_month_count')::numeric)
             THEN ((f.feature_values->>'positive_delay_month_count')::numeric)::integer
             ELSE NULL::integer
           END
         ELSE NULL::integer
       END AS positive_delay_month_count,
       (f.feature_values->>'max_positive_delay_months')::numeric AS max_positive_delay_months,
       (f.feature_values->>'payment_sum_to_bill_sum')::numeric AS payment_sum_to_bill_sum,
       CASE c.sex WHEN 1 THEN 'Homme' WHEN 2 THEN 'Femme' ELSE 'Code non documenté ('||c.sex||')' END AS sex_label,
       CASE c.education WHEN 1 THEN 'Études supérieures'
            WHEN 2 THEN 'Université' WHEN 3 THEN 'Lycée' WHEN 4 THEN 'Autres'
            WHEN 5 THEN 'Inconnu (code UCI 5)' WHEN 6 THEN 'Inconnu (code UCI 6)'
            ELSE 'Code non documenté ('||c.education||')' END AS education_label,
       CASE c.marriage WHEN 1 THEN 'Marié(e)' WHEN 2 THEN 'Célibataire'
            WHEN 3 THEN 'Autre' ELSE 'Code non documenté ('||c.marriage||')' END AS marriage_label,
       CASE o.default_next_month WHEN 0 THEN 'Sans défaut le mois suivant'
            WHEN 1 THEN 'Défaut le mois suivant' ELSE 'Code non documenté' END AS default_label,
       CASE width_bucket(c.age,18,80,6)
            WHEN 1 THEN '18–28 ans' WHEN 2 THEN '29–38 ans' WHEN 3 THEN '39–48 ans'
            WHEN 4 THEN '49–59 ans' WHEN 5 THEN '60–69 ans' WHEN 6 THEN '70–79 ans'
            ELSE 'Âge hors des bornes' END AS age_band_label,
       CASE WHEN c.limit_bal <= 50000 THEN '≤ 50 000 TWD'
            WHEN c.limit_bal <= 100000 THEN '50 001–100 000 TWD'
            WHEN c.limit_bal <= 200000 THEN '100 001–200 000 TWD'
            WHEN c.limit_bal <= 500000 THEN '200 001–500 000 TWD'
            ELSE '> 500 000 TWD' END AS credit_limit_band,
       CASE WHEN c.limit_bal <= 50000 THEN 1 WHEN c.limit_bal <= 100000 THEN 2
            WHEN c.limit_bal <= 200000 THEN 3 WHEN c.limit_bal <= 500000 THEN 4 ELSE 5 END AS credit_limit_band_order
FROM uci_taiwan.clients c JOIN uci_taiwan.outcomes o USING(id)
JOIN uci_taiwan.features f USING(id);
CREATE OR REPLACE VIEW uci_taiwan.v_shap_global AS
SELECT feature_name,mean_abs_shap,output_scope
FROM uci_taiwan.shap_importance;
CREATE OR REPLACE VIEW uci_taiwan.v_shap_global_top20 AS
SELECT row_number() OVER(ORDER BY mean_abs_shap DESC,feature_name) AS shap_rank,
       feature_name,mean_abs_shap,output_scope
FROM uci_taiwan.shap_importance
ORDER BY mean_abs_shap DESC,feature_name
LIMIT 20;
CREATE OR REPLACE VIEW uci_taiwan.v_model_metric_detail AS
SELECT m.model_key,r.manifest->>'evaluation_method' AS method,m.partition_name,
       (m.metrics->>'accuracy')::double precision AS accuracy,
       (m.metrics->>'precision')::double precision AS precision,
       (m.metrics->>'recall')::double precision AS recall,
       (m.metrics->>'f1')::double precision AS f1,
       (m.metrics->>'f2')::double precision AS f2,
       (m.metrics->>'specificity')::double precision AS specificity,
       (m.metrics->>'fpr')::double precision AS fpr,
       (m.metrics->>'roc_auc')::double precision AS roc_auc,
       (m.metrics->>'average_precision')::double precision AS average_precision,
       (m.metrics->>'brier')::double precision AS brier,
       (m.metrics->>'log_loss')::double precision AS log_loss,
       COALESCE(m.metrics->>'threshold',m.metrics->>'threshold_from_inner_group',m.metrics->>'median_inner_threshold')::double precision AS selected_threshold,
       (m.metrics->>'median_inner_threshold')::double precision AS median_inner_threshold,
       (m.metrics->'confusion_matrix'->0->>0)::integer AS tn,
       (m.metrics->'confusion_matrix'->0->>1)::integer AS fp,
       (m.metrics->'confusion_matrix'->1->>0)::integer AS fn,
       (m.metrics->'confusion_matrix'->1->>1)::integer AS tp,
       (m.metrics->'threshold_0_5_confusion_matrix'->0->>0)::integer AS tn_at_05,
       (m.metrics->'threshold_0_5_confusion_matrix'->0->>1)::integer AS fp_at_05,
       (m.metrics->'threshold_0_5_confusion_matrix'->1->>0)::integer AS fn_at_05,
       (m.metrics->'threshold_0_5_confusion_matrix'->1->>1)::integer AS tp_at_05,
       CASE WHEN m.partition_name='nested_grouped_oof' THEN 'median_inner_threshold_summary' ELSE 'fold_specific_inner_threshold' END AS threshold_basis
FROM uci_taiwan.metrics m JOIN uci_taiwan.model_registry r USING(model_key)
WHERE left(m.partition_name,7)='nested_';
CREATE OR REPLACE VIEW uci_taiwan.v_payment_status_distribution AS
SELECT h.month_index,h.period_label,h.payment_status,o.default_next_month,
       count(*) AS client_months, count(DISTINCT h.id) AS distinct_clients
FROM uci_taiwan.monthly_history h JOIN uci_taiwan.outcomes o USING(id)
GROUP BY h.month_index,h.period_label,h.payment_status,o.default_next_month;

CREATE OR REPLACE VIEW uci_taiwan.v_model_metric_comparison AS
SELECT * FROM uci_taiwan.v_model_metric_detail
WHERE partition_name='nested_grouped_oof';

CREATE OR REPLACE VIEW uci_taiwan.v_model_metric_folds AS
SELECT * FROM uci_taiwan.v_model_metric_detail
WHERE left(partition_name,12)='nested_fold_';

CREATE OR REPLACE VIEW uci_taiwan.v_model_registry_bi AS
SELECT model_key,artifact_sha256,created_at,
       manifest->>'evaluation_method' AS evaluation_method,
       manifest->>'calibration' AS calibration
FROM uci_taiwan.model_registry;

CREATE OR REPLACE VIEW uci_taiwan.v_data_quality_summary AS
SELECT
  (SELECT count(*) FROM uci_taiwan.clients) AS client_rows,
  (SELECT count(DISTINCT id) FROM uci_taiwan.clients) AS unique_client_ids,
  (SELECT count(*) FROM uci_taiwan.monthly_history) AS monthly_history_rows,
  (SELECT count(*) FROM uci_taiwan.outcomes) AS outcome_rows,
  (SELECT min(feature_count) FROM uci_taiwan.features) AS min_feature_count,
  (SELECT max(feature_count) FROM uci_taiwan.features) AS max_feature_count,
  ((SELECT count(*) FILTER (WHERE limit_bal IS NULL) + count(*) FILTER (WHERE sex IS NULL) + count(*) FILTER (WHERE education IS NULL) + count(*) FILTER (WHERE marriage IS NULL) + count(*) FILTER (WHERE age IS NULL) FROM uci_taiwan.clients)
   + (SELECT count(*) FILTER (WHERE payment_status IS NULL) + count(*) FILTER (WHERE bill_amount IS NULL) + count(*) FILTER (WHERE payment_amount IS NULL) FROM uci_taiwan.monthly_history)
   + (SELECT count(*) FILTER (WHERE default_next_month IS NULL) FROM uci_taiwan.outcomes)) AS source_null_cells_by_row,
  (WITH profiles AS (
      SELECT c.id,c.limit_bal,c.sex,c.education,c.marriage,c.age,o.default_next_month,
             array_agg(h.payment_status ORDER BY h.month_index) AS statuses,
             array_agg(h.bill_amount ORDER BY h.month_index) AS bills,
             array_agg(h.payment_amount ORDER BY h.month_index) AS payments
      FROM uci_taiwan.clients c JOIN uci_taiwan.monthly_history h USING(id)
      JOIN uci_taiwan.outcomes o USING(id)
      GROUP BY c.id,c.limit_bal,c.sex,c.education,c.marriage,c.age,o.default_next_month HAVING count(*)=6
   ), profile_groups AS (
      SELECT count(*) AS profile_rows FROM profiles
      GROUP BY limit_bal,sex,education,marriage,age,default_next_month,statuses,bills,payments HAVING count(*)>1
   ) SELECT COALESCE(sum(profile_rows-1),0) FROM profile_groups) AS repeated_profile_rows;

-- Presentation views keep the imported UCI tables untouched. They expose
-- documented labels and explicit, auditable analytic bins for the PBIP model.
CREATE OR REPLACE VIEW uci_taiwan.v_monthly_history_bi AS
SELECT h.id,h.month_index,h.period_label,h.payment_status,h.bill_amount,h.payment_amount,
       CASE h.payment_status WHEN -2 THEN 'Aucune consommation'
            WHEN -1 THEN 'Paiement à temps' WHEN 0 THEN 'Crédit renouvelable'
            WHEN 1 THEN 'Retard de 1 mois' WHEN 2 THEN 'Retard de 2 mois'
            WHEN 3 THEN 'Retard de 3 mois' WHEN 4 THEN 'Retard de 4 mois'
            WHEN 5 THEN 'Retard de 5 mois' WHEN 6 THEN 'Retard de 6 mois'
            WHEN 7 THEN 'Retard de 7 mois' WHEN 8 THEN 'Retard de 8 mois'
            WHEN 9 THEN 'Retard de 9 mois ou plus'
            ELSE 'Code non documenté ('||h.payment_status||')' END AS payment_status_label,
       (h.payment_status > 0) AS is_delinquent
FROM uci_taiwan.monthly_history h;

CREATE OR REPLACE VIEW uci_taiwan.v_default_distribution_bi AS
SELECT d.default_next_month,d.clients,d.population_share,
       CASE d.default_next_month WHEN 0 THEN 'Sans défaut le mois suivant'
            WHEN 1 THEN 'Défaut le mois suivant' ELSE 'Code non documenté' END AS default_label
FROM uci_taiwan.v_default_distribution d;

CREATE OR REPLACE VIEW uci_taiwan.v_risk_profiles_bi AS
SELECT r.sex,r.education,r.marriage,r.age_band,r.clients,r.observed_default_rate,
       CASE r.sex WHEN 1 THEN 'Homme' WHEN 2 THEN 'Femme' ELSE 'Code non documenté ('||r.sex||')' END AS sex_label,
       CASE r.education WHEN 1 THEN 'Études supérieures' WHEN 2 THEN 'Université'
            WHEN 3 THEN 'Lycée' WHEN 4 THEN 'Autres' WHEN 5 THEN 'Inconnu (code UCI 5)'
            WHEN 6 THEN 'Inconnu (code UCI 6)'
            ELSE 'Code non documenté ('||r.education||')' END AS education_label,
       CASE r.marriage WHEN 1 THEN 'Marié(e)' WHEN 2 THEN 'Célibataire'
            WHEN 3 THEN 'Autre' ELSE 'Code non documenté ('||r.marriage||')' END AS marriage_label,
       CASE r.age_band WHEN 1 THEN '18–28 ans' WHEN 2 THEN '29–38 ans'
            WHEN 3 THEN '39–48 ans' WHEN 4 THEN '49–59 ans'
            WHEN 5 THEN '60–69 ans' WHEN 6 THEN '70–79 ans'
            ELSE 'Âge hors des bornes' END AS age_band_label
FROM uci_taiwan.v_risk_profiles r;

CREATE OR REPLACE VIEW uci_taiwan.v_credit_limit_profile_bi AS
SELECT b.credit_limit_band,b.credit_limit_band_order,count(*) AS clients,
       sum(b.default_next_month)::bigint AS defaults,
       sum(b.default_next_month)::numeric/NULLIF(count(*),0) AS default_rate,
       min(b.limit_bal) AS min_limit,max(b.limit_bal) AS max_limit,avg(b.limit_bal) AS mean_limit
FROM (
  SELECT c.limit_bal,o.default_next_month,
         CASE WHEN c.limit_bal<=50000 THEN '≤ 50 000 TWD'
              WHEN c.limit_bal<=100000 THEN '50 001–100 000 TWD'
              WHEN c.limit_bal<=200000 THEN '100 001–200 000 TWD'
              WHEN c.limit_bal<=500000 THEN '200 001–500 000 TWD'
              ELSE '> 500 000 TWD' END AS credit_limit_band,
         CASE WHEN c.limit_bal<=50000 THEN 1 WHEN c.limit_bal<=100000 THEN 2
              WHEN c.limit_bal<=200000 THEN 3 WHEN c.limit_bal<=500000 THEN 4 ELSE 5 END AS credit_limit_band_order
  FROM uci_taiwan.clients c JOIN uci_taiwan.outcomes o USING(id)
) b
GROUP BY b.credit_limit_band,b.credit_limit_band_order;

CREATE OR REPLACE VIEW uci_taiwan.v_payment_status_distribution_bi AS
SELECT d.month_index,d.period_label,d.payment_status,d.default_next_month,d.client_months,d.distinct_clients,
       CASE d.payment_status WHEN -2 THEN 'Aucune consommation'
            WHEN -1 THEN 'Paiement à temps' WHEN 0 THEN 'Crédit renouvelable'
            WHEN 1 THEN 'Retard de 1 mois' WHEN 2 THEN 'Retard de 2 mois'
            WHEN 3 THEN 'Retard de 3 mois' WHEN 4 THEN 'Retard de 4 mois'
            WHEN 5 THEN 'Retard de 5 mois' WHEN 6 THEN 'Retard de 6 mois'
            WHEN 7 THEN 'Retard de 7 mois' WHEN 8 THEN 'Retard de 8 mois'
            WHEN 9 THEN 'Retard de 9 mois ou plus'
            ELSE 'Code non documenté ('||d.payment_status||')' END AS payment_status_label,
       CASE d.default_next_month WHEN 0 THEN 'Sans défaut le mois suivant'
            WHEN 1 THEN 'Défaut le mois suivant' ELSE 'Code non documenté' END AS default_label
FROM uci_taiwan.v_payment_status_distribution d;

CREATE OR REPLACE VIEW uci_taiwan.v_payment_financials_bi AS
SELECT f.period_label,f.default_next_month,f.client_months,f.mean_bill,f.mean_payment,f.mean_status,
       min(h.month_index) AS month_index,
       CASE f.default_next_month WHEN 0 THEN 'Sans défaut le mois suivant'
            WHEN 1 THEN 'Défaut le mois suivant' ELSE 'Code non documenté' END AS default_label
FROM uci_taiwan.v_payment_financials f
/* period_label already carries its UCI month token; no client rows are joined. */
JOIN LATERAL (SELECT split_part(f.period_label,'-',2)::smallint AS month_index) h ON TRUE
GROUP BY f.period_label,f.default_next_month,f.client_months,f.mean_bill,f.mean_payment,f.mean_status;

CREATE OR REPLACE VIEW uci_taiwan.v_oof_predictions_bi AS
SELECT p.*,
       CASE p.method WHEN 'raw' THEN 'Sans calibration' WHEN 'sigmoid' THEN 'Sigmoïde'
            WHEN 'isotonic' THEN 'Isotonique' ELSE 'Méthode non documentée' END AS method_label,
       CASE p.observed_default WHEN 0 THEN 'Sans défaut le mois suivant'
            WHEN 1 THEN 'Défaut le mois suivant' ELSE 'Code non documenté' END AS observed_default_label,
       CASE p.confusion_group WHEN 'TP' THEN 'Vrai positif' WHEN 'TN' THEN 'Vrai négatif'
            WHEN 'FP' THEN 'Faux positif' ELSE 'Faux négatif' END AS confusion_group_label
FROM uci_taiwan.v_oof_predictions p;

CREATE OR REPLACE VIEW uci_taiwan.v_model_metric_detail_bi AS
SELECT m.*,
       CASE m.method WHEN 'raw' THEN 'Sans calibration' WHEN 'sigmoid' THEN 'Sigmoïde'
            WHEN 'isotonic' THEN 'Isotonique' ELSE 'Méthode non documentée' END AS method_label
FROM uci_taiwan.v_model_metric_detail m;

CREATE OR REPLACE VIEW uci_taiwan.v_model_metric_comparison_bi AS
SELECT * FROM uci_taiwan.v_model_metric_detail_bi
WHERE partition_name='nested_grouped_oof';

CREATE OR REPLACE VIEW uci_taiwan.v_model_metric_folds_bi AS
SELECT * FROM uci_taiwan.v_model_metric_detail_bi
WHERE left(partition_name,12)='nested_fold_';

