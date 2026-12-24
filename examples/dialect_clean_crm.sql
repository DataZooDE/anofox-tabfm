-- A CRM table with gaps: fill them and predict from the result, with the tabfm
-- SQL dialect. Needs DuckDB 2.0+ and an
-- anofox_tabfm release newer than 2026.12.09.
--
-- Run:  duckdb :memory: < examples/dialect_clean_crm.sql
-- Needs: CALL tabfm_download('classification', model := 'mitra');
--        CALL tabfm_download('regression', model := 'mitra');

LOAD anofox_tabfm;
SET current_dialect = 'tabfm';

-- 1. 300 contacts. Age, income and segment have gaps. `responded` is unknown
--    for the newest 40 contacts.
CREATE TABLE crm_contacts AS
WITH base AS (
    SELECT i AS contact_id,
           (22 + hash(i, 1) % 45)::INTEGER AS age,
           ['private', 'business', 'public'][1 + (hash(i, 2) % 3)::INTEGER] AS segment,
           (hash(i, 3) % 15000)::INTEGER AS income_noise,
           (hash(i, 4) % 100)::INTEGER AS noise
    FROM range(1, 301) t(i)
), complete AS (
    SELECT contact_id, age,
           25000 + age * 600 + income_noise + CASE segment WHEN 'business' THEN 20000 ELSE 0 END AS income,
           segment, noise
    FROM base
)
SELECT contact_id,
       CASE WHEN contact_id % 6 = 0 THEN NULL ELSE age END AS age,
       CASE WHEN contact_id % 5 = 0 THEN NULL ELSE income END AS income,
       CASE WHEN contact_id % 7 = 0 THEN NULL ELSE segment END AS segment,
       CASE WHEN contact_id > 260 THEN NULL
            ELSE income / 1000 + CASE segment WHEN 'business' THEN 20 ELSE 0 END + noise > 130 END AS responded
FROM complete;

SELECT count(*) FILTER (age IS NULL) AS no_age, count(*) FILTER (income IS NULL) AS no_income,
       count(*) FILTER (segment IS NULL) AS no_segment, count(*) FILTER (responded IS NULL) AS to_score
FROM crm_contacts;

-- 2. Look at the filled table on its own. KEEP passes the id and the answer
--    through without letting them influence the fills.
CREATE TABLE crm_filled AS
IMPUTE age, income, segment FROM crm_contacts KEEP (contact_id, responded) MODEL 'mitra';

SELECT count(*) FILTER (age IS NULL OR income IS NULL OR segment IS NULL) AS still_missing FROM crm_filled;

-- 3. The same in one statement, followed by the prediction.
.print 'Contacts without an answer, most likely responders first'
SELECT contact_id, yhat AS will_respond, proba['true'] AS response_probability
FROM (PREDICT CLASS responded
      FROM (IMPUTE age, income, segment FROM crm_contacts KEEP (contact_id, responded) MODEL 'mitra')
      KEEP (contact_id)
      MODEL 'mitra')
WHERE NOT is_training
ORDER BY response_probability DESC
LIMIT 15;
