# Models and weights

- [The built-in models](#the-built-in-models)
- [How weights work](#how-weights-work)
- [Managing weights](#managing-weights)
- [Registering your own model](#registering-your-own-model)

## The built-in models

The canonical licence, commercial and gate table is the [Models table in the README](../../README.md#models);
this page repeats it with sizes and notes so it stands on its own. The registry builds every model below in; `SELECT * FROM tabfm_list_models();` returns the same facts
(`model, family, capabilities, license, commercial, max_rows, max_features, max_classes, downloaded,
attribution`; `attribution` is the notice the model's licence asks you to keep, and for Kumo-Tabular the
OpenMDW-1.1 agreement the binary carries).
*Gated* means the download needs `SET anofox_tabfm_accept_hf_license = true` first
([licence acknowledgement](../guides/01-getting-started.md#licence-acknowledgement-and-gated-repositories)).
Sizes are the registry's per-task weight files. The `max_rows` / `max_features` that `tabfm_list_models()`
reports are measured or recommended limits and are **not enforced**; only `max_classes` is. The enforced
row and feature caps are the global `anofox_tabfm_max_rows` / `anofox_tabfm_max_features` settings.

| `model` | by | tasks | licence id | `commercial` | gated | weights | notes |
|---|---|---|---|---|---|---|---|
| `mitra` | AWS AutoGluon | classify, regress | `apache-2.0` | `true` | no | ~303 MB per task | CPU tiled row attention; measured regression RSS 0.763 / 1.069 / 1.621 GiB at 1k / 2k / 4k context rows × 15 features; see CPU budget below |
| `mitra-v2` | AWS AutoGluon | classify, regress | `apache-2.0` | `true` | no | ~303 MB / ~307 MB | recommended up to 32,768 rows and 256 features; the classifier runs mitra's graph; CPU row attention is tiled, but that recommendation is not a measured CPU memory budget |
| `tabdpt` | Layer 6 AI | classify, regress | `apache-2.0` | `true` | no | ~254 MB, one file for both tasks | TabDPT v1.2 |
| `tabdpt-v1-3` | Layer 6 AI | classify, regress | `apache-2.0` | `true` | no | ~252 MB, one file for both tasks | TabDPT v1.3 |
| `tabicl-v2` | Inria (soda-inria) | classify, regress | `bsd-3-clause` | `true` | no | ~110 MB / ~114 MB | the [context cache](#context-cache) model |
| `orion-bix` | Lexsi Labs | classify | `mit` | `true` | no | ~108 MB | classify only |
| `orion-msp` | Lexsi Labs | classify | `mit` | `true` | no | ~112 MB | classify only |
| `nori-30m` | Synthefy | regress | `apache-2.0` | `true` | no | ~117 MB | regress only, so `tabfm_generate` refuses it and `tabfm_impute` fills numeric columns only; recommended at most 5,000 rows and 100 features |
| `nori-1-5` | Synthefy | regress | `apache-2.0` | `true` | no | ~83 MB | Nori 1.5 ("Model v3"), ~20.8 M parameters; regress only, so `tabfm_generate` refuses it and `tabfm_impute` fills numeric columns only; a two-phase encoder; recommended at most 2,000 rows and 100 features (CPU: 2,000 x 20 takes 12 s and 1.3 GB, 1,000 x 100 takes 23 s and 1.6 GB) |
| `nori-1-5-62m` | Synthefy | regress | `apache-2.0` | `true` | no | ~250 MB | Nori 1.5 62M, 62.6 M parameters, another encoder than `nori-1-5`; regress only, with the same consequences; recommended at most 2,000 rows and 100 features |
| `inpriora` | Ant Group | classify, regress | `apache-2.0` | `true` | no | ~472 MB / ~485 MB | 118 M / 121 M parameters; recommended at most 5,000 rows and 100 features (CPU: 2,000 x 20 takes 6 s and 1.2 GB); upstream uses a softmax temperature of 1.0 where tabfm defaults to 0.9: `opts := MAP{'softmax_temperature': '1.0'}` gives its probabilities |
| `kumo-tabular-small` | NVIDIA | classify, regress | `openmdw-1.1` | `true` | no | ~110 MB / ~114 MB | OpenMDW-1.1: keep the agreement and NVIDIA's notice when you distribute ([THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)); recommended at most 5,000 rows |
| `kumo-tabular-medium` | NVIDIA | classify, regress | `openmdw-1.1` | `true` | no | ~246 MB / ~250 MB | as `kumo-tabular-small` |
| `kumo-tabular-large` | NVIDIA | classify, regress | `openmdw-1.1` | `true` | no | ~855 MB / ~863 MB | as `kumo-tabular-small` |
| `tabpfn-v2` | Prior Labs | classify, regress | `apache-2.0` | `true` | yes | ~29 MB / ~44 MB | Prior Labs License v1.1 = Apache-2.0 + attribution |
| `limix-2m` | StableAI | classify, regress | `limix-2m-license-v1.0` | `true` | yes | ~10 MB, one checkpoint for both tasks | Apache-2.0 + Section 10: "Built with StableAI LimiX"; recommended at most 5,000 rows and 100 features (not enforced: `SET anofox_tabfm_max_rows = 5000`) |
| `tabpfn-v2-5` | Prior Labs | classify, regress | `tabpfn-2.5-license-v1.1` | `false` | yes | ~43 MB / ~41 MB | |
| `tabpfn-v2-5-real` | Prior Labs | classify, regress | `tabpfn-2.5-license-v1.1` | `false` | yes | ~43 MB / ~41 MB | |
| `tabpfn-v2-6` | Prior Labs | classify, regress | `tabpfn-2.6-license-v1.0` | `false` | yes | ~43 MB / ~52 MB | recommended up to 50,000 rows and 2,000 features |
| `tabpfn-v3` | Prior Labs | classify, regress | `tabpfn-3-license-v1.0` | `false` | yes | ~213 MB / ~233 MB | |
| `tabpfn-v3-5` | Prior Labs | classify, regress | `tabpfn-3-5-license-v1.0` | `false` | yes | ~876 MB, one file for both tasks | no hosted service |
| `tabpfn-v3-5-fast` | Prior Labs | classify, regress | `tabpfn-3-5-license-v1.0` | `false` | yes | ~334 MB, one file for both tasks | 3.5 with 8 instead of 24 layers; no hosted service |
| `causilo` | Nums AI | classify, regress | `causilo-license-v1.0` | `false` | yes | ~144 MB / ~148 MB | hosted, API or SaaS use needs a separate licence |
| `causilo-1-5` | Nums AI | classify, regress | `nums-ai-model-license` | `false` | yes | ~1.1 GB per task | 275 M / 277 M parameters, upstream's "Light" mode (one member); no commercial or production use of the model or its outputs, no hosted service; recommended at most 5,000 rows and 100 features (CPU: 2,000 x 20 takes 18 s and 2.3 GB) |
| `limix-2` | StableAI | classify, regress | `limix-non-commercial-v1.0` | `false` | yes | ~1.6 GB, one checkpoint for both tasks (plus ~1.6 GB once `tabfm_download` has converted it for the GPUs) | 406 M parameters, one forward, not upstream's ensemble; no commercial use of the model or its outputs, which includes internal business operations, and no hosted service; "Built with StableAI LimiX"; recommended at most 5,000 rows and 100 features (CPU: 2,000 x 20 takes 46 s and 2.6 GB) |
| `exaone-tabular` | LG AI Research | classify, regress | `exaone-nc-1.2` | `false` | yes | ~83 MB / ~85 MB | EXAONE AI Model License 1.2 - NC; recommended at most 3,000 rows and 100 features |
| `tabfm-v1` | Google | classify, regress | `tabfm-non-commercial-v1.0` | `false` | yes | 6.56 GB (classification) | non-commercial, no redistribution |
| `tabfm-v1-1` | Google | classify, regress | `tabfm-non-commercial-v1.0` | `false` | yes | ~821 MB / ~825 MB | same licence as v1, 4x fewer parameters |

Some repositories are also gated by Hugging Face itself (account approval plus a token); that is a
separate step, described in
[Getting Started](../guides/01-getting-started.md#licence-acknowledgement-and-gated-repositories). Per-model
background (how each was ported, what is verified, licences in full, LimiX's attribution duties):
[docs/REAL_MODELS.md](../REAL_MODELS.md). Which backend serves which model:
[GPU](04-gpu.md#backend-support-matrix).

## Mitra CPU row budget

`mitra` and `mitra-v2` use row-attention scratch linear in rows at fixed feature
width. The measured `mitra` regression grid uses 15 features, 500 test rows,
`query_batch=250`, and four inference / DuckDB threads:

| Context rows | Peak RSS | Wall time on shared host |
|---:|---:|---:|
| 1,000 | 0.763 GiB | 126.42 s |
| 2,000 | 1.069 GiB | 388.86 s |
| 4,000 | 1.621 GiB | 764.99 s |

Use 4,000 context rows × 15 features as a measured CPU reference, then measure
larger, wider or concurrent workloads separately. Compute still grows
quadratically with rows. The registry recommendations (10k / 32k rows) and the
global row guardrail are not RAM guarantees. Mitra-v2 shares the tiled path and
passes real-weight numerical parity; the RSS figures above measure Mitra v1
regression specifically. [Method, before/after results and interleaved timing](../ATTENTION_MEMORY_STAGE2.md).

## How weights work

The extension ships only **weight-free** ONNX graphs, compiled into the extension; the weights are your own
Hugging Face download, cached under `anofox_tabfm_cache_dir` (default `~/.cache/anofox-tabfm`). After
`tabfm_download` a model works with no companion files. The engine (preprocess → ggml forward →
decode) is checked against each model's PyTorch reference ([docs/REAL_MODELS.md](../REAL_MODELS.md)); for TabFM v1 per-row outputs match to ~1e-5. A **model
registry** (`model :=`, `tabfm_list_models()`, `tabfm_register_model`) makes another model a data change,
not new C++. For an air-gapped machine, pre-seed the cache directory.

## Pinned model mirror

The default sources for `mitra`, `mitra-v2`, `tabdpt`, `tabdpt-v1-3`, `orion-bix`,
`orion-msp`, `tabicl-v2`, `nori-30m`, `nori-1-5`, `nori-1-5-62m` and all three `kumo-tabular-*` sizes
are [datazoo/anofox-tabfm-models](https://huggingface.co/datazoo/anofox-tabfm-models).
Each model has its own subfolder, source revisions, original-author attribution,
LICENSE/NOTICE and file checksums. Licence gates and existing attribution remain
unchanged; `tabfm_list_models().attribution` also identifies the mirror.

Default files are already in the engine's compute format: unchanged safetensors
remain byte-identical; checkpoint sources are converted ahead of time using the
same native converter and tensor selection as the existing inference path.
There is no first-use conversion for a successful mirror download. No quantized
variant is a default or part of this mirror release. Orion-BiX downloads about
108 MB instead of 315 MB; Orion-MSP about 112 MB instead of 336 MB.

The extension pins an immutable mirror commit (`a8739c7`).
A connection failure or 404 permits fallback; authentication, size or SHA-256
failures do not. Both sources must produce the same verified artifact. For a
checkpoint fallback, its own pinned hash is checked before conversion, then the
converted file must match the mirror artifact's hash. The returned `url` identifies
the source used. Partial or invalid files are not published.

The cache stays under the **original upstream repo and revision**, so changing
the source does not re-download existing weights. A matching converted-only
cache works without the original checkpoint. The default mirror setting does
not change sources for TabPFN (any version), Google TabFM, Causilo, LimiX, EXAONE,
or Inpriora.

For an offline staging mirror, set its root (containing model subfolders):

```sql
SET anofox_tabfm_model_base_url = 'file:///path/to/anofox-tabfm-models';
CALL tabfm_download('classification', model := 'mitra');
```

An HTTPS override is the complete resolve base, including its immutable commit,
for example `https://huggingface.co/datazoo/anofox-tabfm-models/resolve/<commit>`.
`SET anofox_tabfm_model_base_url = '';` restores the bundled pin. A `file://`
mirror needs no httpfs extension. Changing the base never changes expected hashes.
Rebuild instructions and the exact per-model byte comparison are in
[tools/mirror_models/README.md](../../tools/mirror_models/README.md).

## Managing weights

Every lifecycle function takes the task first and `model :=` (or falls back to
`anofox_tabfm_default_model`):

| Call | What it does |
|---|---|
| `CALL tabfm_download(task [, revision], model := '<id>')` | Fetch verified weights into the cache; one row per artifact (`file, url, bytes, status`). Mirrored models download ready safetensors. Existing upstream caches are reused, including converted-only caches; checkpoint-only caches are converted locally without a download. Unmirrored checkpoint models retain their existing conversion rows. |
| `CALL tabfm_load(task, model := '<id>')` | check that the weights are downloaded and fail with the fix if not; the session itself is built on the first predict |
| `CALL tabfm_unload([task], model := '<id>')` | free a loaded session (all of them without a task); memory returns to baseline |
| `CALL tabfm_remove(task [, revision], model := '<id>')` | delete the weights from the cache |
| `SELECT * FROM tabfm_models()` | what is cached and loaded, which device serves it, and its [context cache](#context-cache) |

```sql
CALL tabfm_download('classification', model := 'mitra');
CALL tabfm_load('classification', model := 'mitra');      -- verify the weights are present
CALL tabfm_unload();                                      -- free every loaded session
CALL tabfm_remove('regression', model := 'mitra');        -- delete from the cache
SELECT * FROM tabfm_models();
```
```
┌─────────┬────────────────┬──────────┬──────────────┬───────────┬─────────┬────────────┬─────────┬───────────────┬───────────────┬─────────────────┬──────────────┬────────────────┬────────────────────┐
│  model  │      task      │ revision │     path     │   bytes   │ loaded  │  license   │ device  │ context_cache │ context_bytes │ context_entries │ context_hits │ context_misses │ context_first_seen │
├─────────┼────────────────┼──────────┼──────────────┼───────────┼─────────┼────────────┼─────────┼───────────────┼───────────────┼─────────────────┼──────────────┼────────────────┼────────────────────┤
│ mitra   │ classification │ main     │ …/model.saf… │ 302717904 │ false   │ apache-2.0 │         │ false         │             0 │               0 │            0 │              0 │                  0 │
└─────────┴────────────────┴──────────┴──────────────┴───────────┴─────────┴────────────┴─────────┴───────────────┴───────────────┴─────────────────┴──────────────┴────────────────┴────────────────────┘
```

(Illustrative. After a predict the row shows `loaded = true` and the serving device, e.g. `cpu` or `rocm:0`.
The `context_*` columns are `false` / zero for a session that does not use the [context cache](#context-cache).)

`device` is empty until a predict warms a session; it is how you check that a GPU is used
([GPU acceleration](../guides/04-gpu-acceleration.md#2-check-what-serves-each-model)). To warm a GPU
session ahead of the first query, run one small predict.

For a gated or private HF repo, add a bearer token — no custom credential store:

```sql
CREATE SECRET hf (TYPE http, BEARER_TOKEN 'hf_…', SCOPE 'https://huggingface.co');
```

## Context cache

Most of a `tabicl-v2` call re-encodes the labelled context: 83-98% of its CPU time at a 375- or 1000-row
context ([CONTEXT_CACHE_PLAN.md](../CONTEXT_CACHE_PLAN.md)). The context cache encodes it once and reuses it,
transparently: there is no new function, and every existing query benefits, including repeated scoring
against a fixed training table, cross-validation folds and per-segment `UNION ALL` calls.

- **Which models.** Models that ship an *exact* prepare/query graph pair, on the CPU. These are
  `tabicl-v2`, Kumo small/medium/large, `tabdpt` and `tabdpt-v1-3` (both tasks), plus `orion-bix` and `orion-msp`
  (classification). Other models and GPU sessions use the combined graph.
  The canonical sort also applies to combined execution for these paired models.
- **Exact.** A cached context is keyed by the preprocessed support rows and labels themselves: a 64-bit hash
  finds a candidate, and a full compare accepts it. A changed value, label, row or column is a different key,
  so it is a miss, never a stale answer. Every output row, including fitted context values, is checked against the combined graph:
  zero label flips, raw |Δlogit| ≤ 1e-4, relative regression error ≤ 1e-4.
  Measured errors per model and shape are in the context-cache plan.
- **Canonical support order.** Models with an exact pair sort encoded support features numerically,
  lexicographically, then by target, before scaling, target encoding and the cache key. The sort runs
  with the cache on **and off**. Shuffling the same encoded rows therefore hits, including unordered
  parallel scans; fitted values return in caller order. Signed zero is normalized and equal rows use
  a stable source-index tie break. Categorical feature codes retain first-appearance semantics: a
  shuffle that changes those codes still changes the encoded context and can miss.
  Against earlier caller-order execution, the accepted `tabicl-v2` shift is up to **1.6e-4 log-probability /
  5.2e-5 × std(y)**; cache-on/off parity is still measured on the same canonical sequence
  ([CONTEXT_CACHE_PLAN.md](../CONTEXT_CACHE_PLAN.md#phase-3-canonical-support-order)).
  Orion MSP measured up to 5.716e-4 log-probability shift with zero label flips;
  pair error remains below 1e-4 raw logits. Per-model measurements are in that plan.
  Kumo also keys its categorical mask and real feature width; support length supplies `train_size`.
- **Kept on the second sighting.** `anofox_tabfm_context_cache_admit = 'second'` (default) keeps a context the
  second time its support rows are seen within the last 4096 contexts; the first call encodes it, answers, and
  drops it. A `GROUP BY` of single-use contexts therefore leaves nothing resident. `'first'` keeps every
  context at once (instance-wide, like the budget).
- **Cost.** First use creates prepare and query sessions and can cost more than loading the combined
  graph. A new context and its second sighting both encode support; the second keeps it. From the third
  call on, only query rows run. The measurement artifact retains first, second and warm timings.
- **Memory.** `anofox_tabfm_context_cache_memory` (default `256MB`) bounds the cached contexts per loaded model;
  the least recently used goes first. The budget is instance-wide (one cache per loaded model serves every
  connection) and read when a statement runs. `tabfm_unload()` drops the contexts with the session. With the
  cache on, a model holds prepare and query sessions, each with its own compiled graphs and working
  buffers; both reference the same loaded weight storage. First-call RSS differences, including state,
  are measured per model/shape in the plan. The historical TabICL example was about +200 MB; this is
  not a fixed surcharge for every model.
- **Batches within one call.** `opts := MAP{'query_batch': 'N'}` scores the test rows N at a time against one
  encoded context, so it bounds the peak memory of a large call without re-encoding the context per batch.
  Each pass has a fixed cost that grows with the context (about 60 ms at 2000 support rows), so keep N in the
  hundreds: at S = Q = 2000, `N = 256` cost 0.9x the unbatched call, `N = 16` 1.3x and `N = 1` 8x.
- **Kill switch.** `SET anofox_tabfm_context_cache = false` for the connection (statements bound after it);
  `SET GLOBAL anofox_tabfm_context_cache = false` also stops statements already prepared.
- **Sessions.** The cached session sits beside the combined one, so generation, imputation and connections
  with the kill switch on use the combined graph without evicting the cache.

```sql
SELECT * FROM tabfm_classify('history', 'churned', test := 'prospects', model := 'tabicl-v2',
                             opts := MAP{'query_batch': '128'});
SELECT model, task, context_cache, context_bytes, context_entries, context_hits, context_misses,
       context_first_seen
FROM tabfm_models() WHERE loaded;
```

`context_cache` marks the cached session's row. `context_hits` and `context_misses` count lookups, one per
call (or per group of an aggregate), however many `query_batch` passes the call makes; each miss encodes the
context once. `context_first_seen` counts the misses whose support rows had not been seen recently: under the
default admission those contexts answered their call and were not kept, so `context_misses -
context_first_seen` is the number of contexts kept (or, larger than the budget, dropped). `context_bytes` is
the payload (state tensors, the context rows' outputs and the verbatim key), not
allocator overhead. The counters are read without a common snapshot, so a row read while a call is running
can be momentarily inconsistent.

## Registering your own model

Register a model entirely in SQL, then use it with `model := '<id>'`:

```sql
CALL tabfm_register_model(id := 'my', classification_graph := '/p/g.onnx',
                          classification_weights := '/p/w.safetensors', tensor_map := '/p/map.json',
                          license := 'apache-2.0');
SELECT * FROM tabfm_classify('customers', 'churned', model := 'my');
CALL tabfm_unregister_model('my');
```

Alternatively, pass `manifest := '/models/my/model.json'` as the sole argument
to `tabfm_register_model`. Paths in this local v1/v2 manifest resolve relative
to its directory. Re-registering an id evicts its cached sessions.
Packed CPU checkpoints require `weight_format: "q8_0"` and a
`weights_header_sha256` pin on each task's weights. Their tensor metadata and
packed byte layout are validated before inference; fp32 and packed headers are
not interchangeable. Apple uses ggml for packed matmuls; Accelerate remains
available for eligible F32 tensors. Packed GPU execution is not supported.
No `-q8` candidate passed every gate, so no q8 variant is in the built-in
registry. See [the measured rejection report](../../tools/q8_variants/evidence/stage2/REPORT.md).

For registration through individual named arguments, the fields are:
`id`, `display_name`, `family`, `classification_graph` / `regression_graph` (path or url),
`classification_weights` / `regression_weights`, `classification_weights_url` / `regression_weights_url`,
`classification_weights_bytes` / `regression_weights_bytes`, `weights_repo`, `weights_revision`,
`tensor_map` (or `classification_tensor_map` / `regression_tensor_map`), `license`, `commercial`,
`gate_setting`, `preprocessing_profile`, `max_rows` / `max_features` / `max_classes`, `base_dir`,
`fitted_second_pass` (a list of tasks, `['classification', 'regression']`: the engine scores the context rows a
second time as queries to get their fitted values, for a model whose graph mixes a context row's own label into
that row's output; the manifest field of the same name does the same), `contract_inputs` / `contract_outputs`, the GPU graphs (`classification_ext_graph`,
`regression_ext_graph`: the plain external-data graph every GPU backend reads; `classification_migraphx_graph` /
`regression_migraphx_graph` are still accepted but ignored, since the MIGraphX backend was removed) and, for several files
per task, the parallel lists `classification_files` / `classification_file_urls` /
`classification_file_bytes` (and the `regression_` equivalents). The `preprocessing_profile` suffix decides
how the engine scales inputs: `_raw` passes features and target unscaled (the graph normalises them itself),
`_minmax` z-scores the features and min-max scales a regression target to [0, 1] (what Mitra v1 was trained
on), and any other suffix z-scores both. A registration is kept in memory and is gone when the process ends. A
model registered with the id of a built-in shadows it; a single SQL-registered model becomes the implicit
default.
