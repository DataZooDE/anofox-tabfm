# Predict from free text with anofox_decide

Tables often hold a text column next to the numbers: a support message, a claim description, a product review.
A tabular model cannot read it. A `VARCHAR` feature is a category to it, and a text that is different in every row
says nothing.

[anofox_decide](https://github.com/DataZooDE/anofox-decide) answers questions about text, one number per question.
Ask it a few questions, save the answers as columns, and predict from those columns and the ordinary ones.

- [The tickets](#the-tickets)
- [1. Turn the text into columns](#1-turn-the-text-into-columns)
- [2. Predict](#2-predict)
- [Which decide model: local or hosted](#which-decide-model-local-or-hosted)
- [Choosing the questions](#choosing-the-questions)
- [Limits](#limits)

## The tickets

16 closed tickets with a known outcome, and 4 new ones (`escalated` is `NULL`). Which of the new ones will escalate?

```sql
CREATE TABLE tickets AS SELECT * FROM (VALUES
  ( 1, 'pro',        0, 'Production is down since 8 am, nobody can log in.',                 true,  30.0),
  ( 2, 'free',       4, 'How do I change my profile picture?',                                false,  1.0),
  ( 3, 'enterprise', 1, 'Third outage this month. We are looking at other vendors.',          true,  52.0),
  ( 4, 'pro',        3, 'Please send me a copy of the October invoice.',                      false,  2.0),
  ( 5, 'free',       3, 'The export button does nothing, but I can work around it.',          false, 14.0),
  ( 6, 'enterprise', 5, 'Can we add ten more seats to our plan?',                             false,  3.0),
  ( 7, 'pro',        2, 'You charged us twice and nobody answers my emails!',                 true,  26.0),
  ( 8, 'free',       1, 'Is there a dark mode?',                                              false,  1.0),
  ( 9, 'enterprise', 0, 'All API calls return error 500, our shop is offline.',               true,  41.0),
  (10, 'pro',        2, 'Where can I find the API documentation?',                            false,  1.5),
  (11, 'free',       4, 'I have asked four times now. This is unacceptable.',                 true,  22.0),
  (12, 'pro',        1, 'Thanks, the new dashboard is great. One small typo on page two.',    false,  4.0),
  (13, 'enterprise', 5, 'Please update our billing address.',                                 false,  2.0),
  (14, 'free',       1, 'The service is unreachable from our office.',                        true,  28.0),
  (15, 'pro',        3, 'Reports load slowly in the morning.',                                false, 16.0),
  (16, 'enterprise', 2, 'Data is missing after your update and my boss is furious.',          true,  47.0),
  (17, 'enterprise', 0, 'Nothing works any more, we had to send the team home.',              NULL,  NULL),
  (18, 'pro',        4, 'Could you tell me when the next webinar takes place?',               NULL,  NULL),
  (19, 'free',       1, 'Still no reply. I want my money back today.',                        NULL,  NULL),
  (20, 'enterprise', 3, 'Which file formats can I import?',                                   NULL,  NULL)
) t(ticket_id, plan, open_days, message, escalated, hours_to_resolve);
```

## 1. Turn the text into columns

Both extensions load into the same session. You need anofox_decide v2026.12.24 or newer; if the community build is still older
(`SELECT extension_name, extension_version FROM duckdb_extensions() WHERE installed`), install it from the
[DataZoo repository](https://github.com/DataZooDE/anofox-decide#installation). The decide model used here runs inside DuckDB; the text stays on your machine.

```sql
INSTALL anofox_tabfm FROM community;
LOAD anofox_tabfm;
INSTALL anofox_decide FROM community;
LOAD anofox_decide;
CALL decide_download('laya-multilingual');        -- once, about 0.7 GB
SET anofox_decide_model = 'laya-multilingual';

CREATE OR REPLACE TABLE ticket_features AS
SELECT ticket_id, plan, open_days, message, escalated, hours_to_resolve,
       decide_probability(message, 'The customer cannot work because something is broken.',
                          local_only := true) AS p_blocked,
       decide_probability(message, 'The customer is angry.', local_only := true) AS p_angry
FROM tickets;
```

**Save the answers with `CREATE TABLE`, as here.** You will predict more than once while you try features and models. From
a saved table that costs nothing; from a view or a subquery, every prediction asks the decide model again about every
row, and a hosted model bills it again.

Look at the columns before you use them:

```sql
SELECT ticket_id, message, open_days, escalated, round(p_blocked, 2) AS p_blocked, round(p_angry, 2) AS p_angry
FROM ticket_features
ORDER BY ticket_id;
```

Some of the 20 rows:

| ticket_id | message | open_days | escalated | p_blocked | p_angry |
|---|---|---|---|---|---|
| 7 | You charged us twice and nobody answers my emails! | 2 | true | 0.60 | 0.65 |
| 9 | All API calls return error 500, our shop is offline. | 0 | true | 0.99 | 0.01 |
| 10 | Where can I find the API documentation? | 2 | false | 0.11 | 0.00 |
| 17 | Nothing works any more, we had to send the team home. | 0 | NULL | 0.62 | 0.13 |
| 19 | Still no reply. I want my money back today. | 1 | NULL | 0.14 | 0.05 |

## 2. Predict

Download the two models once (about 300 MB and 250 MB). `nori-1-5-62m` needs an anofox_tabfm release after v2026.12.24;
on v2026.12.24, use `nori-1-5`.

```sql
CALL tabfm_download('classification', model := 'mitra');
CALL tabfm_download('regression', model := 'nori-1-5-62m');
```

Name the features, so that neither the key, the message nor the second outcome column becomes one:

```sql
SELECT ticket_id, yhat AS will_escalate, round(proba['true'], 2) AS p
FROM tabfm_classify('ticket_features', 'escalated',
                    features := ['plan', 'open_days', 'p_blocked', 'p_angry'],
                    keep := ['ticket_id'], model := 'mitra')
WHERE NOT is_training
ORDER BY ticket_id;
```

The same call without the two text columns, for comparison:

| ticket_id | message | with the text | without |
|---|---|---|---|
| 17 | Nothing works any more, we had to send the team home. | **true**, 0.89 | true, 0.68 |
| 18 | Could you tell me when the next webinar takes place? | false, 0.09 | false, 0.34 |
| 19 | Still no reply. I want my money back today. | **true**, 0.63 | false, 0.49 |
| 20 | Which file formats can I import? | false, 0.12 | false, 0.39 |

(`p` is the probability of an escalation. Measured on a CPU with `laya-multilingual` and `mitra`. Twenty made-up rows show how it
works, not how accurate it is. On your own data, measure it: [Evaluate and compare](03-evaluate-and-compare.md).)

A number works the same way, with a regression model:

```sql
SELECT ticket_id, round(yhat, 1) AS expected_hours
FROM tabfm_regress('ticket_features', 'hours_to_resolve',
                   features := ['plan', 'open_days', 'p_blocked', 'p_angry'],
                   keep := ['ticket_id'], model := 'nori-1-5-62m')
WHERE NOT is_training
ORDER BY ticket_id;
```

On DuckDB 2.0 the first prediction can be written as a statement ([SQL dialect](07-sql-dialect.md)):

```sql
-- DuckDB 2.0+
SET current_dialect = 'tabfm';
SELECT ticket_id, yhat AS will_escalate
FROM (PREDICT CLASS escalated FROM ticket_features
      FEATURES (plan, open_days, p_blocked, p_angry) KEEP (ticket_id) MODEL 'mitra')
WHERE NOT is_training
ORDER BY ticket_id;
```

## Which decide model: local or hosted

For a hosted model, change the setup as below and remove `local_only := true` from step 1. Everything else stays the same.

| | Local model | Hosted model through OpenRouter |
|---|---|---|
| **Your text** | stays on your machine | **is sent to OpenRouter and to the company that runs the model** |
| **Setup** | one download | an API key and an explicit opt-in |
| **Cost** | none | per request; some models are free |
| **Works offline** | yes | no |

```sql
-- hosted: every message in the query is sent to a third party
INSTALL anofox_decide FROM community;
LOAD anofox_decide;
SET anofox_decide_allow_remote = true;            -- off by default
CREATE SECRET (TYPE anofox_decide, SERVICE 'openrouter', API_KEY '...');   -- or set OPENROUTER_API_KEY before starting DuckDB
SELECT decide_register_model('perplexity/pplx-decider-v1.3:free', 'openrouter');
SET anofox_decide_model = 'perplexity/pplx-decider-v1.3:free';
```

Tickets, claims and reviews often contain names, addresses or account numbers. Check that you may send them before you
choose a hosted model, and read what the provider may keep or train on, above all for free models.
`local_only := true`, as in step 1, makes a call fail rather than send text out.

anofox_tabfm itself sends no row to anyone: it downloads model files and predicts on your machine. Like decide, it counts
anonymous usage, which you can [switch off](../../TELEMETRY.md).
decide's [models and providers](https://github.com/DataZooDE/anofox-decide#models--providers) list the
alternatives and their keys.

## Choosing the questions

- **Ask what a person would look for** to guess the outcome: is something broken, is money involved, is the writer angry?
- **Write a plain statement that is true or false**, such as "The customer is angry."
- **Drop a column that is almost the same in every row.** It tells the model nothing.
- **Two to five questions are a good start.** Each one costs one answer per distinct text.
- **Ask only about text that existed when you would have predicted.** A closing note that says "escalated to level 2"
  gives the answer away, and the model will look better than it is.

## Limits

- Use the same questions and the same decide model for old and new rows. After changing either, compute the whole table
  again: answers of two models are not comparable.
- decide's answers are estimates. Look at a few rows, as in step 1, before you trust a column.
