-- Week 5 additive model registry and prediction audit tables.
-- Apply only after the base database/schema.sql tables exist.
-- No existing data or table is dropped or rewritten.

CREATE TABLE IF NOT EXISTS ml_models (
  model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  version VARCHAR(40) NOT NULL,
  algorithm VARCHAR(60) NOT NULL,
  trained_at TIMESTAMPTZ NOT NULL,
  hyperparameters JSONB NOT NULL,
  feature_names JSONB NOT NULL,
  classification_threshold NUMERIC(8,7) NOT NULL CHECK (classification_threshold > 0 AND classification_threshold < 1),
  calibration_method VARCHAR(30) NOT NULL,
  status VARCHAR(30) NOT NULL CHECK (status IN ('experimental', 'candidate', 'retired')),
  CONSTRAINT uq_ml_models_name_version UNIQUE (name, version)
);

CREATE TABLE IF NOT EXISTS model_metrics (
  metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  model_id BIGINT NOT NULL REFERENCES ml_models(model_id),
  partition_name VARCHAR(30) NOT NULL CHECK (partition_name IN ('train_cv', 'validation', 'test')),
  accuracy NUMERIC(10,8), precision_default NUMERIC(10,8), recall_default NUMERIC(10,8),
  f1_score NUMERIC(10,8), f2_score NUMERIC(10,8), roc_auc NUMERIC(10,8), pr_auc NUMERIC(10,8),
  brier_score NUMERIC(12,10), log_loss NUMERIC(12,10), training_seconds NUMERIC(14,6),
  evaluated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT uq_model_metrics_run UNIQUE (model_id, partition_name),
  CONSTRAINT chk_metrics_rates CHECK (
    (accuracy IS NULL OR accuracy BETWEEN 0 AND 1) AND
    (precision_default IS NULL OR precision_default BETWEEN 0 AND 1) AND
    (recall_default IS NULL OR recall_default BETWEEN 0 AND 1) AND
    (f1_score IS NULL OR f1_score BETWEEN 0 AND 1) AND
    (f2_score IS NULL OR f2_score BETWEEN 0 AND 1) AND
    (roc_auc IS NULL OR roc_auc BETWEEN 0 AND 1) AND
    (pr_auc IS NULL OR pr_auc BETWEEN 0 AND 1) AND
    (brier_score IS NULL OR brier_score BETWEEN 0 AND 1) AND
    (log_loss IS NULL OR log_loss >= 0) AND
    (training_seconds IS NULL OR training_seconds >= 0)
  )
);

CREATE TABLE IF NOT EXISTS credit_predictions (
  prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  sk_id_curr BIGINT NOT NULL REFERENCES credit_applications(sk_id_curr),
  model_id BIGINT NOT NULL REFERENCES ml_models(model_id),
  probability_default NUMERIC(10,9) NOT NULL CHECK (probability_default BETWEEN 0 AND 1),
  predicted_class SMALLINT NOT NULL CHECK (predicted_class IN (0, 1)),
  risk_level VARCHAR(20) NOT NULL CHECK (risk_level IN ('faible', 'intermédiaire', 'élevé')),
  predicted_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
  context VARCHAR(30) NOT NULL CHECK (context IN ('train', 'validation', 'test', 'simulation', 'production')),
  CONSTRAINT uq_credit_prediction_context UNIQUE (sk_id_curr, model_id, context)
);

CREATE TABLE IF NOT EXISTS prediction_explanations (
  explanation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  prediction_id BIGINT NOT NULL REFERENCES credit_predictions(prediction_id),
  feature_name VARCHAR(150) NOT NULL,
  feature_value TEXT,
  shap_contribution NUMERIC(16,12) NOT NULL,
  contribution_direction VARCHAR(30) NOT NULL CHECK (contribution_direction IN ('augmente le score', 'diminue le score', 'neutre')),
  CONSTRAINT uq_prediction_feature UNIQUE (prediction_id, feature_name)
);

CREATE INDEX IF NOT EXISTS idx_model_metrics_model ON model_metrics(model_id);
CREATE INDEX IF NOT EXISTS idx_credit_predictions_application ON credit_predictions(sk_id_curr);
CREATE INDEX IF NOT EXISTS idx_credit_predictions_model_time ON credit_predictions(model_id, predicted_at);
CREATE INDEX IF NOT EXISTS idx_credit_predictions_context ON credit_predictions(context);
CREATE INDEX IF NOT EXISTS idx_prediction_explanations_prediction ON prediction_explanations(prediction_id);
