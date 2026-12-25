---
name: anofox-tabfm-predict
description: >
  Zero-shot classification and regression in SQL with the anofox_tabfm DuckDB
  extension (tabular foundation models: TabPFN, Mitra, TabICL, TabDPT, LimiX and
  more). Use when predicting a label or a number for table rows from labelled
  example rows without training a model, writing `tabfm_classify` /
  `tabfm_regress` calls (train/test pair or one table with NULL targets),
  writing `PREDICT CLASS` / `PREDICT VALUE` statements in the SQL dialect (DuckDB 2.0+),
  choosing features or `opts`, keeping a row key with `keep`, reading `yhat` /
  `yhat_score` / `proba`, scoring
  per segment, or bounding memory with `query_batch`.
version: 2026.12.25
user-invocable: false
---

# Anofox TabFM — Predict Cheat Sheet

**Extension:** anofox_tabfm v2026.12.25 | **DuckDB:** v1.5.6 / v2.0 | **Dual naming:** `tabfm_*` and `anofox_tabfm_*` (identical)

A tabular foundation model is an in-context learner: it reads your labelled rows as context and predicts
the rest in one forward pass. There is no fit step, no training loop and no saved model: each call sees
exactly the rows you hand it.

## Critical gotchas

1. **Weights first, and name the model.** The extension ships weight-free graphs. Each model and task needs
   `CALL tabfm_download('<task>', model := '<id>')` once (regression is a separate download). Downloading
   does not select a model: pass `model := '<id>'` in every call or `SET anofox_tabfm_default_model`.
   Picking a model and the licence gate: the `anofox-tabfm-models` skill.
2. **Same feature columns on both sides.** In the train / test form a column on one side only is an error
   naming it. Drop it, add it to the other side, or name the shared columns with `features := [...]`.
   Every column except the target is a feature by default, so **exclude leakage columns**
   (`'(SELECT * EXCLUDE (leak) FROM t)'`).
3. **Keys go in `keep := [...]`, not in the features.** Without it, an `id` column is a feature (noise to
   the model); with `features := [...]` it is dropped from the output. `keep := ['id']` returns the column
   unchanged with every row and never shows it to the model, so the result joins back on it. A kept column
   may exist in `test` only, and must not also be in `features`.
4. **A `test` relation may keep its target column** (a labelled holdout): its values are ignored, never
   reach the model, and come back as `NULL`. Join the actuals back by key.
5. **`data` and `test` are strings**: a table name or a `'(SELECT ...)'` subquery, with quotes inside the
   subquery doubled (`''north''`). Not a bare relation.
6. **Missing target = predict this row** in the single-relation form: `NULL`, and `NaN` in a
   `FLOAT`/`DOUBLE` target. In the train / test form such rows of `data` are ignored (neither context nor
   output). `±Infinity` in the
   target is an error naming the column (`CASE WHEN isfinite(y) THEN y END`). Feature cells may be anything:
   `NULL`, `NaN` and infinities are imputed.
7. **Guardrails are enforced globally**: `anofox_tabfm_max_rows` (10000 rows per call or group) and
   `anofox_tabfm_max_features` (500). The per-model `max_rows` / `max_features` in `tabfm_list_models()` are
   recommendations only; `max_classes` (usually 10) is enforced.
8. **One call per segment.** To predict each group from its own history, `UNION ALL` one call per segment.
   Never a `LATERAL` join per row: it repeats the whole context for every row.
9. **Free text is not a usable feature**: a `VARCHAR` column is a category, so a text unique to each row tells the
   model nothing. Turn it into numbers first with the anofox_decide extension (`decide_probability(message,
   'The customer is angry.', local_only := true)`), save them with `CREATE TABLE`, then predict. Use a hosted decide model only
   if the user agrees that the text is sent to a third party:
   [guide](https://github.com/DataZooDE/anofox-tabfm/blob/main/docs/guides/08-text-features-with-decide.md).
10. **`opts` values are strings**: `MAP{'seed': '42'}`, not `MAP{'seed': 42}`. An unknown key is an error
   listing the valid ones.

## `tabfm_classify` / `tabfm_regress`

```sql
tabfm_classify(data, target [, test] [, features] [, opts] [, model] [, keep])
tabfm_regress (data, target [, test] [, features] [, opts] [, model] [, keep])
```

| argument | type | meaning |
|---|---|---|
| `data` | `VARCHAR` | table name or `'(SELECT ...)'`: the labelled context (and, without `test`, the rows to score) |
| `target` | `VARCHAR` | the column to predict |
| `test` | `VARCHAR` | optional table name or subquery: the rows to score (the train / test form); a target column in it is ignored |
| `features` | `VARCHAR[]` | optional; default every column except the target. A name that matches no column is an error (matching is case-insensitive) |
| `opts` | `MAP(VARCHAR, VARCHAR)` | optional, see below |
| `model` | `VARCHAR` | the model id; default `anofox_tabfm_default_model` |
| `keep` | `VARCHAR[]` | optional pass-through columns (row keys): returned unchanged, never features, any type; may exist in `test` only. Not also in `features` |

**Explicit train / test**, like `clf.fit(X_train, y_train).predict(X_test)`: only the test rows come back.

```sql
SELECT customer_id, yhat AS will_churn, yhat_score
FROM tabfm_classify('history', 'churned', test := 'prospects', keep := ['customer_id'], model := 'mitra');

SELECT home_id, sqft, bedrooms, yhat AS predicted_price
FROM tabfm_regress('sold_homes', 'price', test := 'listings', keep := ['home_id'], model := 'mitra');
```

**Single relation**: the rows whose target is `NULL` are scored; every row comes back, and the context rows
carry in-context fitted values (in-sample, a sanity check only). For tabfm-v1, tabfm-v1-1, tabicl-v2 and
kumo-tabular-* they cost a second pass over the context rows: when you read only `WHERE NOT is_training`,
pass `opts := MAP{'context_values': 'false'}` to skip it (the scored rows are identical either way).

```sql
CREATE TABLE customers_masked AS
SELECT * REPLACE (CASE WHEN id % 4 = 0 THEN NULL ELSE churned END AS churned) FROM customers;

SELECT id, churned, yhat, yhat_score, is_training
FROM tabfm_classify('customers_masked', 'churned', keep := ['id'], model := 'mitra')
WHERE NOT is_training;
```

**Features, options and a subquery**:

```sql
SELECT customer_id, age, plan, usage_gb, yhat, proba   -- the features, plus what keep names
FROM tabfm_classify(
    '(SELECT * FROM history WHERE signup_year >= 2024)', 'churned',
    test     := 'prospects',
    features := ['age', 'plan', 'usage_gb'],
    keep     := ['customer_id'],
    opts     := MAP{'seed': '7', 'softmax_temperature': '0.9'},
    model    := 'mitra');
```

## SQL dialect (DuckDB 2.0+ only)

The SQL dialect needs DuckDB 2.0+ and anofox_tabfm 2026.12.24 or newer. If either is not met or is
unknown, use the function form.

`SET current_dialect = 'tabfm';` adds statements that call the functions above; results are the same.

```text
PREDICT CLASS|VALUE <target> FROM <source> [FOR <source>]
        [FEATURES (col, ...)] [KEEP (col, ...)] [MODEL '<id>'] [WITH (name := constant, ...)]
```

`CLASS` is `tabfm_classify`, `VALUE` is `tabfm_regress`, `FOR` is `test :=`; without `FOR`, rows with a missing
target are scored. `<source>` is a table or view, `(SELECT ...)`, or a `'file.csv'` / `'file.parquet'` literal.
The keys of `proba` are the target labels as text: `proba['true']` for a BOOLEAN target, `proba['1']` for 0/1,
`proba['yes']` for yes/no. A key that does not exist gives `NULL`, without an error.
Clauses come in any order, each once. `WITH` takes `opts` keys, not `model` / `features` / `keep` / `task`.

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
PREDICT CLASS churned FROM history FOR prospects
    FEATURES (tenure_months, monthly_spend, plan, support_tickets) KEEP (customer_id) MODEL 'mitra'
ORDER BY proba['true'] DESC LIMIT 10;

PREDICT VALUE price FROM sold_homes FOR listings
    FEATURES (area_sqm, rooms, district, built_year) KEEP (home_id) MODEL 'mitra';
```

It composes as a `SELECT` does: `FROM (PREDICT ...) p`, CTE bodies, `CREATE TABLE ... AS`, `INSERT INTO`, and as
the source of another statement (`FROM (IMPUTE x, y FROM t KEEP (target))`).
Do not feed `IMPUTE ALL` into `PREDICT` without `FOR`: it fills the target too, so no row is left to score.
There is no `WHERE` after a statement: wrap it.
A source can name an outer CTE: `WITH recent AS (SELECT ...) PREDICT CLASS churned FROM recent FOR prospects`.

**Prefer the function form** when the DuckDB is 1.5.6 (no dialect there), the extension is older than 2026.12.24, or
either version is unknown, when the SQL
runs from application code or prepared statements (no `?` inside a source), when the script must run on both
versions, or when another dialect is in use. **One dialect per session**: `tabfm` and anofox-decide's `decide`
cannot be active together; both extensions' functions work at the same time.

## Output columns

The scored relation's feature columns (all of its columns when `features` is omitted, only the listed
ones otherwise), the `keep` columns, the target column (`NULL` on scored rows), plus:

| column | type | meaning |
|---|---|---|
| `yhat` | the target's type | predicted label (classify) or value (regress) |
| `yhat_score` | `DOUBLE` | top-class probability; `NULL` for regression |
| `is_training` | `BOOLEAN` | `true` for a context row (single-relation form); `false` for every scored row |
| `proba` | `MAP(VARCHAR, DOUBLE)` | label → probability; classification with `output_mode = 'detail'`, the default for `tabfm_classify` |

`proba` keys are the labels as `VARCHAR`
(`'true'` / `'false'` for a `BOOLEAN` target), which is what the probability metrics expect
(`anofox-tabfm-evaluate` skill). Read one probability with `proba['yes']`.

## `opts` keys (predict)

| key | values | default | meaning |
|---|---|---|---|
| `seed` | integer | `42` | RNG seed |
| `output_mode` | `compact`, `detail` | `detail` for classify | `compact` drops `proba` |
| `softmax_temperature` | positive number | `0.9` | temperature on the class probabilities |
| `query_batch` | positive integer | all at once | score the test rows N per forward pass. Every pass re-runs the whole context (except `tabfm_classify`/`tabfm_regress` with an exact context pair on the CPU, which encodes it once), so it multiplies compute by about ceil(test rows / N): use it only against an out-of-memory, with the largest N that fits |
| `task` | `auto`, `classification`, `regression` | set by the function | leave it to `tabfm_classify` / `tabfm_regress` |
| `n_estimators` | `1` | `1` | ensembles are not available yet; above 1 is an error |
| `context_rows` | integer | `''` | accepted, no effect today |
| `context_values` | `true`, `false` | `true` | single-relation form: compute the context rows' fitted values (a second pass for the models that need one); query rows are unchanged either way |
| `model` | model id | | same as `model :=` |

There is no `dist` output mode yet: `tabfm_regress` returns point predictions.

## One model per segment

```sql
SELECT * FROM tabfm_classify(
    '(SELECT * FROM customers WHERE region = ''north'')', 'churned', keep := ['id', 'region'], model := 'mitra')
UNION ALL
SELECT * FROM tabfm_classify(
    '(SELECT * FROM customers WHERE region = ''south'')', 'churned', keep := ['id', 'region'], model := 'mitra');
```

`keep` the segment column (constant within a call, so useless as a feature) and the key. Each branch is one
forward pass over its segment; for many segments generate the `UNION ALL` (e.g. with `string_agg` over the
distinct segment values) rather than writing it by hand, and materialise a filtered source once.

## Large calls and repeated calls

- **Memory:** the context dominates memory, so the first lever is a smaller context (sample it, below).
  Attention cost grows faster than the rows: `mitra` on the CPU peaks at about 0.8 GB with 1,000 context rows
  at 15 features, 1.1 GB at 2,000 and 1.6 GB at 4,000, while `anofox_tabfm_max_rows` allows 10,000.
  `opts := MAP{'query_batch': 'N'}` scores the test rows in batches with the same answers, but re-runs the
  whole context per batch (except models with an exact context pair on the CPU): a last resort against an OOM, not a speed-up
  (`mitra`, 1,000 + 1,000 rows: 2.4x the CPU time at `query_batch` 250, 5.2x at 100).
  `SET anofox_tabfm_max_memory = '16GB'` refuses a call when the process is already that large, or when a
  pass of exactly the same rows x features was measured to cross it; a shape not seen before is unguarded,
  so it cannot stop the first large call of a new size from being OOM-killed.
- **More rows than the guardrail:** `SET anofox_tabfm_max_rows = 20000;` (and check the model's recommended
  `max_rows`), or sample the context: `'(SELECT * FROM big USING SAMPLE 5000 ROWS (reservoir, 42))'`.
- **Scoring against the same training table again and again** can reuse the context on the CPU with `tabicl-v2`,
  Orion BiX/MSP, Kumo small/medium/large, and TabDPT/v1.3. The encoded context is cached and reused from the third identical call on (details in the models skill).
  A GPU runs without the cache, so with a GPU plugin installed pin `SET anofox_tabfm_device = 'cpu';` for
  this pattern. Support rows are sorted by encoded features, then target, on both cache-on and
  cache-off calls. Unordered parallel scans of the same encoded context can hit; fitted values
  return in caller order. First-appearance categorical feature codes can still change with a shuffle.
  Confirm hits with `SELECT model, context_hits, context_misses FROM tabfm_models() WHERE loaded;`.

```sql
SELECT customer_id, yhat
FROM tabfm_classify('(SELECT * FROM history ORDER BY customer_id)', 'churned',
                    test := 'prospects', keep := ['customer_id'], model := 'tabicl-v2',
                    opts := MAP{'query_batch': '128'});
```

## Canonical pipeline

```sql
-- 0. once per machine (needs httpfs): CALL tabfm_download('classification', model := 'mitra');
SET anofox_tabfm_default_model = 'mitra';

-- 1. a deterministic split
CREATE TABLE ctx  AS SELECT * FROM customers WHERE hash(id) % 10 < 7;
CREATE TABLE hold AS SELECT * FROM customers WHERE hash(id) % 10 >= 7;

-- 2. predict the held-out rows; their labels are ignored, and keep := ['id']
--    brings the key back without making it a feature
CREATE TABLE pred AS
SELECT h.id, h.churned AS actual, p.yhat, p.yhat_score, p.proba
FROM tabfm_classify('ctx', 'churned', test := 'hold', keep := ['id']) p
JOIN hold h USING (id);

-- 3. measure (anofox-tabfm-evaluate)
SELECT tabfm_accuracy(actual, yhat) AS acc,
       tabfm_roc_auc(actual::VARCHAR, proba, avg := 'ovr') AS auc
FROM pred;
```

## Errors and fixes

| You see | Do this |
|---|---|
| `N models are registered (...) and none is selected` | add `model := '<id>'` or `SET anofox_tabfm_default_model = '<id>';` |
| `has no downloaded weights for task '<task>'` | `CALL tabfm_download('<task>', model := '<id>');` |
| ``the context relation and the `test` relation must expose the same feature columns`` | drop or add the column, or `features := [...]` |
| `features := [...] names '<x>', which matched no column` | fix the name |
| `keep := [...] names '<x>', which matched no column` | fix the name |
| `keep := [...] names '<x>', but '<x>' is the target` | drop it from `keep`: the target is always in the output |
| `'<x>' is in both features := [...] and keep := [...]` | name it in only one: `keep` to pass it through, `features` to model it |
| `predict group exceeds anofox_tabfm_max_rows` | sample the context, or `SET anofox_tabfm_max_rows = <n>;` |
| `'<model>' supports at most N classes` | fewer classes, or decompose (one-vs-rest); when it adds `'<target>' is DOUBLE: to predict a quantity use tabfm_regress`, do that |
| `task 'regression' requires a numeric target` | cast the target, or use `tabfm_classify` |
| `model '<id>' does not support task '<task>'` | e.g. `orion-bix` is classify-only, `nori-30m`, `nori-1-5` and `nori-1-5-62m` regress-only |
| `unknown option '<key>'` | the message lists the valid keys |
| `... is refused rather than risking an OOM kill` | a smaller context, `CALL tabfm_unload();`, or as a last resort `query_batch` |
