-- Pricing listings from sold homes with the tabfm SQL dialect. Needs DuckDB 2.0+ and an
-- anofox_tabfm release newer than 2026.12.09.
--
-- Run:  duckdb :memory: < examples/dialect_house_prices.sql
-- Needs: CALL tabfm_download('regression', model := 'mitra');

LOAD anofox_tabfm;
SET current_dialect = 'tabfm';
SET anofox_tabfm_default_model = 'mitra';

-- 1. 420 homes: price follows area, rooms, district and age, plus noise.
--    The first 400 are sold; the other 20 are new listings without a price.
CREATE TABLE homes AS
WITH base AS (
    SELECT i AS home_id,
           (35 + hash(i, 1) % 165)::INTEGER AS area_sqm,
           ['center', 'suburb', 'harbour', 'hillside'][1 + (hash(i, 2) % 4)::INTEGER] AS district,
           (1925 + hash(i, 3) % 100)::INTEGER AS built_year,
           (hash(i, 4) % 40001)::INTEGER - 20000 AS noise
    FROM range(1, 421) t(i)
)
SELECT home_id, area_sqm, greatest(1, area_sqm // 30) AS rooms, district, built_year,
       area_sqm * CASE district WHEN 'center' THEN 5200 WHEN 'harbour' THEN 4700
                                WHEN 'hillside' THEN 3800 ELSE 3100 END
           + (built_year - 1925) * 600 + noise AS price
FROM base;

CREATE TABLE sold_homes AS FROM homes WHERE home_id <= 400;
CREATE TABLE listings AS SELECT * EXCLUDE (price) FROM homes WHERE home_id > 400;

.print 'Estimated prices for the listings'
CREATE TABLE estimates AS
PREDICT VALUE price FROM sold_homes FOR listings
    KEEP (home_id)
    MODEL 'mitra';

SELECT home_id, district, area_sqm, rooms, built_year, round(yhat) AS estimated_price
FROM estimates
ORDER BY home_id;

-- 2. How far off is it on homes it has not seen? Mean absolute error per fold.
.print 'Cross-validation: mean absolute error per fold, fold_id -1 is the mean'
CROSS VALIDATE VALUE price FROM sold_homes KEY home_id FOLDS 3 WITH (metric := 'tabfm_mae');

-- 3. The listings are generated, so their prices are known here. Compare.
SELECT tabfm_mae(h.price, e.yhat) AS listing_mae, avg(h.price) AS mean_price
FROM estimates e JOIN homes h USING (home_id);
