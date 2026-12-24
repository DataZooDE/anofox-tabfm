-- Churn with the tabfm SQL dialect: check the model, rank the risk, keep the
-- scores, and make test data. Needs DuckDB 2.0+ and an
-- anofox_tabfm release newer than 2026.12.09.
--
-- Run:  duckdb :memory: < examples/dialect_churn.sql
-- Needs: CALL tabfm_download('classification', model := 'mitra');

LOAD anofox_tabfm;
SET current_dialect = 'tabfm';
SET anofox_tabfm_default_model = 'mitra';

-- 1. 500 customers. Churn is more likely with short tenure, many support
--    tickets and the monthly plan, plus noise. The first 440 have a known
--    outcome; the other 60 are the ones to score.
CREATE TABLE customers AS
WITH base AS (
    SELECT i AS customer_id,
           (1 + hash(i, 1) % 60)::INTEGER AS tenure_months,
           round(15 + (hash(i, 2) % 8500) / 100.0, 2) AS monthly_spend,
           ['monthly', 'yearly', 'two_year'][1 + (hash(i, 3) % 3)::INTEGER] AS plan,
           (hash(i, 4) % 7)::INTEGER AS support_tickets,
           (hash(i, 5) % 100)::INTEGER AS noise
    FROM range(1, 501) t(i)
)
SELECT customer_id, tenure_months, monthly_spend, plan, support_tickets,
       (60 - tenure_months) + 10 * support_tickets
           + CASE plan WHEN 'monthly' THEN 30 ELSE 0 END + noise > 135 AS churned
FROM base;

CREATE TABLE history AS FROM customers WHERE customer_id <= 440;
CREATE TABLE prospects AS SELECT * EXCLUDE (churned) FROM customers WHERE customer_id > 440;

SELECT churned, count(*) AS n FROM history GROUP BY churned ORDER BY churned;

.print 'Cross-validation: accuracy per fold, fold_id -1 is the mean'
CROSS VALIDATE CLASS churned FROM history KEY customer_id FOLDS 5;

.print 'The 10 prospects most likely to churn'
PREDICT CLASS churned FROM history FOR prospects
    FEATURES (tenure_months, monthly_spend, plan, support_tickets)
    KEEP (customer_id)
    MODEL 'mitra'
ORDER BY proba['true'] DESC
LIMIT 10;

-- 2. The nightly job: append this run's scores with the date.
CREATE TABLE churn_scores (run_date DATE, customer_id BIGINT, churned BOOLEAN, churn_probability DOUBLE);

INSERT INTO churn_scores
SELECT current_date, customer_id, yhat, proba['true']
FROM (PREDICT CLASS churned FROM history FOR prospects
          FEATURES (tenure_months, monthly_spend, plan, support_tickets)
          KEEP (customer_id)
          MODEL 'mitra');

SELECT run_date, count(*) AS scored, count(*) FILTER (churned) AS predicted_to_churn
FROM churn_scores GROUP BY run_date;

-- 3. 500 synthetic customers without the id column. This is test data, not
--    anonymised data: a synthetic row can resemble a real one.
CREATE TABLE synthetic_customers AS
GENERATE 500 ROWS FROM (SELECT * EXCLUDE (customer_id) FROM history) MODEL 'mitra' WITH (seed := 7);

.print 'Real and synthetic side by side'
SELECT 'real' AS src, count(*) AS n, avg(tenure_months) AS mean_tenure, avg(monthly_spend) AS mean_spend,
       avg(churned::INT) AS churn_rate
FROM history
UNION ALL
SELECT 'synthetic', count(*), avg(tenure_months), avg(monthly_spend), avg(churned::INT)
FROM synthetic_customers;
