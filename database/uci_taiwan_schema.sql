CREATE SCHEMA IF NOT EXISTS uci_taiwan;

CREATE TABLE IF NOT EXISTS uci_taiwan.clients (
  id INTEGER PRIMARY KEY,
  limit_bal NUMERIC NOT NULL,
  sex SMALLINT NOT NULL,
  education SMALLINT NOT NULL,
  marriage SMALLINT NOT NULL,
  age SMALLINT NOT NULL
);
CREATE TABLE IF NOT EXISTS uci_taiwan.monthly_history (
  id INTEGER NOT NULL REFERENCES uci_taiwan.clients(id),
  month_index SMALLINT NOT NULL CHECK(month_index BETWEEN 4 AND 9),
  period_label CHAR(7) NOT NULL,
  payment_status SMALLINT NOT NULL,
  bill_amount NUMERIC NOT NULL,
  payment_amount NUMERIC NOT NULL,
  PRIMARY KEY(id, month_index)
);
CREATE TABLE IF NOT EXISTS uci_taiwan.outcomes (
  id INTEGER PRIMARY KEY REFERENCES uci_taiwan.clients(id),
  default_next_month SMALLINT NOT NULL CHECK(default_next_month IN (0,1))
);
CREATE TABLE IF NOT EXISTS uci_taiwan.features (
  id INTEGER PRIMARY KEY REFERENCES uci_taiwan.clients(id),
  feature_values JSONB NOT NULL,
  feature_count SMALLINT NOT NULL CHECK(feature_count = 67),
  source_sha256 CHAR(64) NOT NULL
);
CREATE TABLE IF NOT EXISTS uci_taiwan.model_registry (
  model_key TEXT PRIMARY KEY, artifact_sha256 CHAR(64) NOT NULL,
  manifest JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS uci_taiwan.metrics (
  metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  model_key TEXT REFERENCES uci_taiwan.model_registry(model_key),
  partition_name TEXT NOT NULL, metrics JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS uci_taiwan.predictions (
  prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  id INTEGER NOT NULL REFERENCES uci_taiwan.clients(id),
  model_key TEXT NOT NULL REFERENCES uci_taiwan.model_registry(model_key),
  probability_default DOUBLE PRECISION NOT NULL CHECK(probability_default BETWEEN 0 AND 1),
  predicted_default SMALLINT NOT NULL CHECK(predicted_default IN (0,1)),
  context TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(id, model_key, context)
);
CREATE TABLE IF NOT EXISTS uci_taiwan.app_analyses (
  analysis_id UUID PRIMARY KEY,
  client_id INTEGER REFERENCES uci_taiwan.clients(id),
  model_key TEXT NOT NULL REFERENCES uci_taiwan.model_registry(model_key),
  probability_default DOUBLE PRECISION NOT NULL CHECK(probability_default BETWEEN 0 AND 1),
  predicted_default SMALLINT NOT NULL CHECK(predicted_default IN (0,1)),
  threshold DOUBLE PRECISION NOT NULL CHECK(threshold BETWEEN 0 AND 1),
  source_payload JSONB NOT NULL,
  result_payload JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_uci_taiwan_month ON uci_taiwan.monthly_history(month_index);
CREATE INDEX IF NOT EXISTS ix_uci_taiwan_prediction_model ON uci_taiwan.predictions(model_key, context);
CREATE INDEX IF NOT EXISTS ix_uci_taiwan_app_analysis_date ON uci_taiwan.app_analyses(created_at DESC);
CREATE OR REPLACE VIEW uci_taiwan.v_portfolio AS
SELECT count(*) AS clients, sum(o.default_next_month) AS defaults,
       avg(o.default_next_month::numeric) AS default_rate
FROM uci_taiwan.clients c JOIN uci_taiwan.outcomes o USING(id);
CREATE OR REPLACE VIEW uci_taiwan.v_monthly_payment_history AS
SELECT month_index, period_label, count(*) AS client_months,
       avg(payment_status::numeric) AS mean_payment_status,
       avg(bill_amount) AS mean_bill_amount, avg(payment_amount) AS mean_payment_amount
FROM uci_taiwan.monthly_history GROUP BY month_index, period_label;
CREATE OR REPLACE VIEW uci_taiwan.v_default_distribution AS
SELECT default_next_month, count(*) AS clients,
       count(*)::numeric / sum(count(*)) OVER () AS population_share
FROM uci_taiwan.outcomes GROUP BY default_next_month;
CREATE OR REPLACE VIEW uci_taiwan.v_credit_limit_profile AS
SELECT default_next_month, count(*) AS clients, avg(limit_bal) AS mean_limit,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY limit_bal) AS median_limit,
       min(limit_bal) AS min_limit, max(limit_bal) AS max_limit
FROM uci_taiwan.clients JOIN uci_taiwan.outcomes USING(id)
GROUP BY default_next_month;
CREATE OR REPLACE VIEW uci_taiwan.v_payment_financials AS
SELECT period_label, default_next_month, count(*) AS client_months,
       avg(bill_amount) AS mean_bill, avg(payment_amount) AS mean_payment,
       avg(payment_status::numeric) AS mean_status
FROM uci_taiwan.monthly_history JOIN uci_taiwan.outcomes USING(id)
GROUP BY period_label, default_next_month;
CREATE OR REPLACE VIEW uci_taiwan.v_risk_profiles AS
SELECT c.sex, c.education, c.marriage, width_bucket(c.age, 18, 80, 6) AS age_band,
       count(*) AS clients, avg(o.default_next_month::numeric) AS observed_default_rate
FROM uci_taiwan.clients c JOIN uci_taiwan.outcomes o USING(id)
GROUP BY c.sex,c.education,c.marriage,width_bucket(c.age,18,80,6);
CREATE OR REPLACE VIEW uci_taiwan.v_model_performance AS
SELECT model_key, partition_name, metrics, created_at FROM uci_taiwan.metrics;
CREATE OR REPLACE VIEW uci_taiwan.v_prediction_errors AS
SELECT p.model_key,p.context,o.default_next_month,p.predicted_default,
       count(*) AS cases,
       count(*) FILTER (WHERE p.predicted_default=1 AND o.default_next_month=1) AS true_positive,
       count(*) FILTER (WHERE p.predicted_default=1 AND o.default_next_month=0) AS false_positive,
       count(*) FILTER (WHERE p.predicted_default=0 AND o.default_next_month=1) AS false_negative,
       count(*) FILTER (WHERE p.predicted_default=0 AND o.default_next_month=0) AS true_negative
FROM uci_taiwan.predictions p JOIN uci_taiwan.outcomes o USING(id)
GROUP BY p.model_key,p.context,o.default_next_month,p.predicted_default;
