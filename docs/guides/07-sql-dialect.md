# SQL dialect (DuckDB 2.0+)

On DuckDB 2.0 you can write a prediction as a statement instead of a function call:

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
PREDICT CLASS churned FROM history FOR prospects KEEP (customer_id) MODEL 'mitra';
```

You need DuckDB 2.0 and an anofox_tabfm release newer than 2026.12.09. In every new session run
`LOAD anofox_tabfm;`, then `SET current_dialect = 'tabfm';`.

You get four statements: `PREDICT`, `IMPUTE`, `GENERATE` and `CROSS VALIDATE`. Each one calls the matching
`tabfm_*` table function, so the results are those of the function form. Ordinary SQL keeps working while the
dialect is on, and tables or columns called `predict`, `class`, `value`, `model`, `key` or `rows` need no
quoting.

Turn it on for the session with one line, and off again with `RESET current_dialect;`:

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
```

The examples name `model 'mitra'` and assume its weights are downloaded for both tasks
([Getting Started](01-getting-started.md)). On DuckDB 1.5.6 there is no dialect: use the functions
([Functions](../api/01-functions.md)). The churn example below, as a function call, works on both:

```sql
SELECT customer_id, yhat AS will_churn, proba['true'] AS churn_probability
FROM tabfm_classify('history', 'churned', test := 'prospects',
                    features := ['tenure_months', 'monthly_spend', 'plan', 'support_tickets'],
                    keep := ['customer_id'], model := 'mitra')
ORDER BY churn_probability DESC
LIMIT 10;
```

- [Six tasks](#six-tasks)
- [Statements and clauses](#statements-and-clauses)
- [Combining with ordinary SQL](#combining-with-ordinary-sql)
- [Limits](#limits)

Runnable files with their own data: [`dialect_churn.sql`](../../examples/dialect_churn.sql),
[`dialect_house_prices.sql`](../../examples/dialect_house_prices.sql),
[`dialect_clean_crm.sql`](../../examples/dialect_clean_crm.sql).

## Six tasks

### 1. Who is about to churn

These examples use BOOLEAN targets (`churned`, `responded`). The keys of `proba` are the target labels as text:
for a 0/1 target use `proba['1']`, for yes/no use `proba['yes']`.

`history` holds past customers with the outcome in `churned`; `prospects` holds the customers to score.

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
PREDICT CLASS churned FROM history FOR prospects
    FEATURES (tenure_months, monthly_spend, plan, support_tickets)
    KEEP (customer_id)
    MODEL 'mitra'
ORDER BY proba['true'] DESC
LIMIT 10;
```

The result is the 10 customers with the highest churn probability, each with its `customer_id`.

### 2. Price new listings

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
PREDICT VALUE price FROM sold_homes FOR listings
    FEATURES (area_sqm, rooms, district, built_year)
    KEEP (home_id)
    MODEL 'mitra';
```

Each listing comes back with its `home_id` and the estimated price in `yhat`.

### 3. Use a CRM table with gaps

`crm_contacts` has `NULL` values in `age`, `income` and `segment`, and `responded` is unknown for the newest
contacts. One statement fills the gaps and then predicts:

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
SELECT contact_id, yhat AS will_respond, proba['true'] AS response_probability
FROM (PREDICT CLASS responded
      FROM (IMPUTE age, income, segment FROM crm_contacts KEEP (contact_id, responded) MODEL 'mitra')
      KEEP (contact_id)
      MODEL 'mitra')
WHERE NOT is_training
ORDER BY response_probability DESC;
```

The result lists the contacts without an answer, most likely responders first. `responded` is passed through
with `KEEP`, so it cannot influence the filled values.

### 4. Make test data without customer ids

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
CREATE TABLE synthetic_customers AS
GENERATE 500 ROWS FROM (SELECT * EXCLUDE (customer_id) FROM history) MODEL 'mitra';
```

`synthetic_customers` holds 500 generated rows with a `synthetic_id` and no `customer_id`. Generation is not a
privacy mechanism: a synthetic row can resemble a real one ([Generate and impute](05-generate-and-impute.md)).

### 5. Check the model before you use it

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
SET anofox_tabfm_default_model = 'mitra';
CROSS VALIDATE CLASS churned
    FROM (SELECT customer_id, tenure_months, monthly_spend, plan, support_tickets, churned FROM history)
    KEY customer_id
    FOLDS 5;
```

The result has one accuracy per fold, and a row with `fold_id = -1` with the mean and standard deviation.
`KEY` must be a unique, non-NULL column: it assigns the folds and joins the true labels back.

### 6. Score every night

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
CREATE TABLE IF NOT EXISTS churn_scores (run_date DATE, customer_id BIGINT, churned BOOLEAN, churn_probability DOUBLE);

INSERT INTO churn_scores
SELECT current_date, customer_id, yhat, proba['true']
FROM (PREDICT CLASS churned FROM history FOR prospects
          FEATURES (tenure_months, monthly_spend, plan, support_tickets)
          KEEP (customer_id)
          MODEL 'mitra');
```

Every run appends one row per prospect with the run date. A scheduled
job starts a new session, so it has to `LOAD anofox_tabfm` and `SET current_dialect` itself.

## Statements and clauses

```text
PREDICT CLASS|VALUE <target> FROM <source> [FOR <source>] [clauses]
IMPUTE <column>[, <column>...] | ALL FROM <source> [clauses]
GENERATE <n> ROWS FROM <source> [clauses]
CROSS VALIDATE CLASS|VALUE <target> FROM <source> KEY <column> [FOLDS <k>] [WITH (...)]
```

`CLASS` predicts a label, `VALUE` a number. You always have to say which.

| Statement | Function |
|---|---|
| `PREDICT CLASS t FROM a FOR b` | `tabfm_classify('a', 't', test := 'b')` |
| `PREDICT VALUE t FROM a` | `tabfm_regress('a', 't')`: without `FOR`, the rows with a missing target are scored and every row comes back with `is_training` |
| `IMPUTE x, y FROM a` | `tabfm_impute('a', columns := ['x', 'y'])`; `IMPUTE ALL` fills every column with a `NULL` |
| `GENERATE n ROWS FROM a` | `tabfm_generate('a', n)` |
| `CROSS VALIDATE CLASS t FROM a KEY id FOLDS k` | `tabfm_cross_validate('a', 't', 'id', k := k)`; `VALUE` sets `task := 'regression'`; without `FOLDS` the function's default applies |

A `<source>` is one of:

- a table or view name, optionally qualified or quoted;
- a subquery in parentheses: `(SELECT ...)`, or another dialect statement;
- a file name as a string: `'customers.csv'` or `'customers.parquet'`.

Targets and columns are identifiers; quote them when the name needs it. Keywords are case-insensitive.

Clauses come after the source, in any order, each at most once:

| Clause | Meaning | `PREDICT` | `IMPUTE` | `GENERATE` | `CROSS VALIDATE` |
|---|---|:-:|:-:|:-:|:-:|
| `FEATURES (col, ...)` | the columns the model uses | yes | yes | yes | no: select columns in the source |
| `KEEP (col, ...)` | columns passed through unchanged, such as a row key; never features | yes | yes | no | no |
| `MODEL '<id>'` | the model; without it, `anofox_tabfm_default_model` | yes | yes | yes | no: set the default model |
| `WITH (name := constant, ...)` | the function's `opts`; `=` is accepted too | yes | yes | yes | `seed` and `metric` only |

The `WITH` names are the `opts` keys: [predict](../api/05-settings.md#options),
[generate and impute](../api/03-generation.md#options). `model`, `features`, `keep` and `task` are not
accepted there; they have their own syntax.

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
PREDICT CLASS churned FROM history FOR prospects
    KEEP (customer_id) MODEL 'mitra' WITH (seed := 7, output_mode := 'compact');
```

## Combining with ordinary SQL

A statement can stand wherever a `SELECT` can:

| Use | Form |
|---|---|
| sort and cut the result | `PREDICT ... ORDER BY yhat DESC LIMIT 10` |
| filter or join | `SELECT ... FROM (PREDICT ...) p WHERE ...` |
| a CTE | `WITH scored AS (PREDICT ...) SELECT * FROM scored` |
| save | `CREATE TABLE x AS PREDICT ...`, `INSERT INTO x PREDICT ...` |
| see the plan | `EXPLAIN PREDICT ...` |
| feed another statement | `PREDICT CLASS c FROM (IMPUTE x, y FROM raw KEEP (c))` |

Do not feed `IMPUTE ALL` into `PREDICT` without `FOR`: it fills the target too, so no row is left to score. Name the feature columns, and pass the target through with `KEEP`.

There is no `WHERE` directly after a statement. Filter the rows going in with a subquery as the source, and
the rows coming out with `FROM (PREDICT ...)`.

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
WITH scored AS (
    PREDICT VALUE price FROM sold_homes FOR listings
        FEATURES (area_sqm, rooms, district, built_year) KEEP (home_id) MODEL 'mitra'
)
SELECT l.home_id, l.district, s.yhat AS predicted_price
FROM scored s
JOIN listings l USING (home_id)
ORDER BY predicted_price DESC;
```

A source can also name a CTE defined in front of the statement, or use it in a subquery:

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
WITH recent AS (SELECT * FROM history WHERE tenure_months > 12)
PREDICT CLASS churned FROM recent FOR prospects
    FEATURES (tenure_months, monthly_spend, plan, support_tickets)
    KEEP (customer_id)
    MODEL 'mitra';
```

## Limits

- **DuckDB 2.0 or newer.** DuckDB 1.5.6 has no dialect support; the functions are the interface there.
- **One dialect per session.** `current_dialect` holds one name, so the `tabfm` dialect and anofox-decide's
  `decide` dialect cannot be active together. The functions of both extensions work at the same time,
  whichever dialect is set, so switch the dialect or use one side's functions.
- **No prepared parameters inside a source.** The source is passed to the function as text, so
  `FROM (SELECT * FROM t WHERE region = ?)` is an error. Filter into a table or view first.
- **`CROSS VALIDATE` uses the default model.** It has no `MODEL` clause: run
  `SET anofox_tabfm_default_model = 'mitra';` first.
- The other rules of the functions apply unchanged: row and feature limits, weights per task, and their
  error messages. Dialect errors are listed in [Troubleshooting](../api/06-troubleshooting.md#sql-dialect).
